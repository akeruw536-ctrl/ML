"""
ML -- machine-learning Rise/Fall bot for Deriv volatility indices.
Production entrypoint: `python run.py`

Built on QE's infrastructure (Deriv client, journal, staking ladder, session
limits, settlement watchdog, restart safety, shadow mode, health endpoint).
New: the market scan and the signal layer.

  every EVAL_INTERVAL seconds, for all indices at once:
    ~110 engineered features -> 12 models -> duration-aware stacker
    -> calibrated P(rise) / P(fall) for 1-10 ticks and 1-10 minutes
    -> paper-trade every confident call (the 70% gate's evidence)
    -> trade only when the chosen side is >= 70% AND that is proven
    -> reward agent (RL) confirms the hold and takes or skips
    -> Deriv quote, staking ladder -> buy (or shadow)

  learning that never stops:
    * every confident prediction is scored at its real expiry tick
    * the reward agent learns from every trade and paper trade
    * the whole model retrains on fresh ticks every RETRAIN_HOURS

Startup: DB -> Deriv -> subscribe ticks -> download HISTORY_DAYS of ticks per
index -> load the saved model or train one (separate process) -> trade.
"""
from __future__ import annotations

import asyncio
import json
import re
import multiprocessing as mp
import os
import signal
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np

from app.config import load_config
from app.data.storage import Storage
from app.deriv.client import BuyAmbiguousError, DerivClient
from app.ml.agent import RewardAgent
from app.ml.dataset import SymbolData
from app.ml.engine import SignalEngine, TickStore
from app.ml.gate import PaperBook, Validator
from app.ml.trainer import load_bundle, save_bundle, train_job
from app.ml.vote import VoteGate
from app.monitoring.logging_utils import setup_logging
from app.state_machine import State, StateMachine
from app.strategy.risk import exposure_allows, session_status, utc_day_start
from app.strategy.staking import build_staking_engine, to_cents

MODEL_VERSION = "ml-v1"
SESSION_CACHE_SECONDS = 3.0
STATS_LOG_INTERVAL_SECONDS = 15 * 60
LIVE_WATCHDOG_INTERVAL_SECONDS = 20
LIVE_WATCHDOG_GRACE_SECONDS = 20
HEALTH_STALE_AFTER_SECONDS = 120
WAITING_LOG_INTERVAL_SECONDS = 300
HISTORY_PAGE = 5000


class Bot:
    def __init__(self):
        self.cfg = load_config()
        c = self.cfg
        self.logger = setup_logging(c.log_level)
        self.sm = StateMachine(self.logger)
        self.storage = Storage(c.database_url, c.sqlite_path, self.logger, schema=c.db_schema)
        self.staking = build_staking_engine(c.staking)
        self.store = TickStore(keep_seconds=(c.history_days + 0.5) * 86400)
        self.validator = Validator(c.min_confidence, c.min_proven_hit, c.min_evidence, c.break_even)
        self.papers = PaperBook(c.paper_min_confidence, c.entry_latency_seconds)
        self.shadow_book = PaperBook(0.0, c.entry_latency_seconds)
        self.vote_gate = VoteGate(c.min_evidence)
        self.vote_papers = PaperBook(0.0, c.entry_latency_seconds)
        self.engine = SignalEngine(c, self.validator, self.papers, self.vote_gate)
        self.agent = RewardAgent()
        self.client: DerivClient | None = None
        self.spacing: dict[str, float] = {}
        self.last_price: dict[str, float] = {}
        self._pending: dict[str, list] = {}           # ticks that arrive while history downloads
        self._live: set[str] = set()                  # symbols whose store is live
        self._next_allowed: dict[str, float] = {}
        self._cooldown_until = 0.0
        self._waiting_logged: dict[str, tuple] = {}
        self._session_cache: tuple | None = None
        self._session_state_logged = "OK"
        self.open_positions: dict[str, str] = {}      # trade_id -> symbol
        self._open_meta: dict[str, dict] = {}
        self._background: set[asyncio.Task] = set()
        self._stop = asyncio.Event()
        self._trade_lock = asyncio.Lock()
        self._training = False
        self._next_retrain = 0.0
        self.last_eval: dict = {}
        self.eval_count = 0
        self.started_at = time.time()
        self._pool: ProcessPoolExecutor | None = None

    # ------------------------------------------------------------- helpers
    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _open_count(self, symbol: str | None = None) -> int:
        if symbol is None:
            return len(self.open_positions)
        return sum(1 for s in self.open_positions.values() if s == symbol)

    # ------------------------------------------------------------- startup
    async def start(self):
        c = self.cfg
        problems = c.validate()
        for p in problems:
            self.logger.error(f"CONFIG PROBLEM: {p}")
        if c.is_live() and problems:
            self.logger.error("Refusing to start in LIVE mode with unresolved config problems. Shadow-only.")
            c.shadow_mode = True
        holds = c.holds()
        self.logger.info(f"ACCOUNT MODE: {c.account_mode}  |  SHADOW MODE: {c.shadow_mode}")
        self.logger.info(f"STRATEGY: Rise/Fall on {len(c.symbols)} indices {c.symbols} | holds: "
                         f"{','.join(f'{d}{u}' for u, d in holds)}")
        self.logger.info(f"RULE: trade only when the calibrated probability of a side is >= {c.min_confidence:.0%} "
                         f"AND proven for that hold (>= {c.min_proven_hit:.0%} won over >= {c.min_evidence} "
                         f"predictions it never trained on) | every call >= {c.paper_min_confidence:.0%} is "
                         f"paper-scored so the proof keeps growing | retrain every {c.retrain_hours:g}h "
                         f"on {c.history_days:g} days of ticks")
        self.logger.info(f"SIGNALS: {c.signal_mode} | feature vote trades the strongest call across all indices when "
                         f">= {c.vote_min_agreement:.0%} of 16 feature groups agree AND such calls have proven they win "
                         f"above break-even at the real payout")
        if hasattr(self.staking, "ladder"):
            self.logger.info(f"STAKE LADDER (after 0,1,2.. losses): {self.staking.ladder()} "
                             f"| target={c.target_profit} stop_loss={c.stop_loss} halt={c.session_halt}")
        self.storage.init_schema()
        retired = self.storage.retire_legacy_shadow_rows()
        if retired:
            self.logger.info(f"Marked {retired} shadow rows without an expiry as UNRESOLVED")

        self.sm.transition(State.CONNECTING)
        self.client = DerivClient(endpoint=c.deriv_endpoint, app_id=c.deriv_app_id, api_token=c.deriv_api_token,
                                  logger=self.logger, on_reconnect=self._on_reconnect)
        await self.client.connect()

        self.sm.transition(State.SYNCING_DATA)
        for symbol in c.symbols:
            self._pending[symbol] = []
            try:
                self.spacing[symbol] = await self.client.get_tick_spacing(symbol) or 2.0
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: could not measure tick spacing ({exc!r}); assuming 2s")
                self.spacing[symbol] = 2.0
            await self.client.subscribe_ticks(symbol, lambda msg, s=symbol: self._on_tick(s, msg))
        for symbol in c.symbols:
            await self._download_history(symbol)

        self.agent_rebuild()
        await self._restore_open_positions()
        self._spawn(self._live_settlement_watchdog(), "live-settlement-watchdog")
        self._spawn(self._save_ticks_loop(), "save-ticks")
        self._spawn(self._stats_loop(), "stats-logger")

        self.sm.transition(State.WARMING_UP)
        bundle = load_bundle(self._bundle_path())
        if bundle is not None and set(bundle.contexts) & set(c.symbols) and \
                time.time() - bundle.trained_at < c.retrain_hours * 3600 and \
                (c.signal_mode == "model" or getattr(bundle, "vote", None) is not None):
            self._install(bundle, source="saved")
        else:
            self.logger.info("No fresh saved model -- training one now (the bot keeps collecting ticks meanwhile)")
            await self._retrain()
        self._spawn(self._eval_loop(), "eval-loop")
        self._spawn(self._retrain_loop(), "retrain-loop")
        self.sm.transition(State.READY)
        self.logger.info("BOT READY -- evaluating every index every "
                         f"{c.eval_interval_seconds:g}s")

    def _bundle_path(self) -> str:
        return os.path.join(self.cfg.model_dir, "bundle.pkl")

    def _tick_dir(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(self.cfg.model_dir)), "ticks")

    async def _download_history(self, symbol: str) -> None:
        """Ticks saved on the volume + whatever Deriv still serves (it keeps
        about 24 hours of ticks), merged. Pages go backwards from now and stop
        at the saved ticks, at HISTORY_DAYS, or when Deriv has nothing older."""
        c = self.cfg
        t_start = time.time()
        want_from = time.time() - c.history_days * 86400
        saved_t, saved_p = TickStore.read_saved(self._tick_dir(), symbol)
        keep_saved = saved_t >= want_from
        saved_t, saved_p = saved_t[keep_saved], saved_p[keep_saved]
        stop_at = max(want_from, float(saved_t[-1])) if len(saved_t) else want_from
        times: list[float] = []
        prices: list[float] = []
        end: int | str = "latest"
        pages = 0
        oldest = float("inf")
        while pages < 400:
            pages += 1
            try:
                t, p = await self.client.get_ticks_page(symbol, end=end, count=HISTORY_PAGE)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: history page failed ({exc!r}); keeping what was downloaded")
                break
            if not t or t[0] >= oldest:          # nothing older: Deriv's history ends here
                break
            new = [(a, b) for a, b in zip(t, p) if a < oldest]
            times = [x[0] for x in new] + times
            prices = [x[1] for x in new] + prices
            oldest = t[0]
            if oldest <= stop_at or len(t) < 10:
                break
            end = int(oldest) - 1
            if pages % 20 == 0:
                self.logger.info(f"{symbol}: {len(times):,} ticks downloaded "
                                 f"({(time.time() - oldest) / 3600:.1f}h back)")
            await asyncio.sleep(0.1)
        pend = self._pending.pop(symbol, [])
        all_t = np.concatenate([saved_t, np.asarray(times, float), np.asarray([x[0] for x in pend], float)])
        all_p = np.concatenate([saved_p, np.asarray(prices, float), np.asarray([x[1] for x in pend], float)])
        keep = all_t >= want_from
        self.store.load(symbol, all_t[keep], all_p[keep])
        self._live.add(symbol)
        n = self.store.count(symbol)
        span = (self.store.last_time(symbol) - self.store.t[symbol][0]) / 3600 if n else 0
        gap = ""
        if len(saved_t) and len(times) and times[0] > saved_t[-1] + 5 * self.spacing.get(symbol, 2.0):
            gap = f" | note: {(times[0] - saved_t[-1]) / 3600:.1f}h gap between saved and downloaded ticks"
        self.logger.info(f"{symbol}: {n:,} ticks of history ({span:.1f}h: {len(saved_t):,} saved + "
                         f"{len(times):,} downloaded, one tick every {self.spacing.get(symbol, 0):g}s) "
                         f"in {time.time() - t_start:.0f}s{gap}")

    async def _save_ticks_loop(self):
        """Every 10 minutes (and at shutdown) the tick history goes to disk, so
        training can use up to HISTORY_DAYS even though Deriv serves ~24h."""
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=600)
            except asyncio.TimeoutError:
                pass
            await self._save_ticks()

    async def _save_ticks(self):
        try:
            for s in list(self._live):
                await asyncio.to_thread(self.store.save, self._tick_dir(), s)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"saving tick history failed (non-fatal): {exc!r}")

    def agent_rebuild(self) -> None:
        rows = self.storage.settled_for_agent()
        for r in rows:
            if r.get("duration") and r.get("duration_unit") and r.get("stake"):
                self.agent.learn(r["rl_context"], int(r["duration"]), r["result"] == "WIN",
                                 float(r["profit_loss"] or 0) / float(r["stake"]))
                if r.get("payout_multiplier"):
                    self.agent.observe_quote(r["symbol"], r["duration_unit"], int(r["duration"]),
                                             float(r["payout_multiplier"]))
        papers = self.storage.recent_predictions(time.time() - self.cfg.history_days * 86400)
        for rec in papers:
            self.agent.learn_paper(rec)
        self.logger.info(f"REWARD AGENT: rebuilt from {len(rows)} settled trades and {len(papers)} paper trades")

    async def _restore_open_positions(self):
        for shadow in (True, False):
            for t in self.storage.open_trades(shadow=shadow):
                if shadow and not t.get("expires_at"):
                    continue
                if not shadow and not t.get("contract_id"):
                    continue
                self.open_positions[t["trade_id"]] = t["symbol"]
                self._open_meta[t["trade_id"]] = {"ctx": t.get("rl_context"), "d": int(t.get("duration") or 0),
                                                  "unit": t.get("duration_unit"), "stake": float(t.get("stake") or 0)}
                if not shadow:
                    await self._track_contract(t["trade_id"], t["symbol"], t["contract_id"])
                else:
                    self._spawn(self._resolve_restored_shadow(t), f"restore-{t['trade_id']}")
        if self.open_positions:
            self.logger.info(f"Restored {len(self.open_positions)} open position(s) from the journal")

    async def _resolve_restored_shadow(self, t: dict) -> None:
        """A shadow trade open across a restart: settle it from tick history."""
        try:
            wait = float(t["expires_at"]) + 5 - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            ticks_t, ticks_p = await self.client.get_ticks_page(
                t["symbol"], end=int(float(t["expires_at"])) + 30, count=5000, start=int(float(t["opened_at"])) - 2)
            book = PaperBook(0.0, self.cfg.entry_latency_seconds)
            book.track(t["trade_id"], t["symbol"], t["duration_unit"] or "m", int(t["duration"] or 1),
                       t["direction"], float(t["opened_at"]) - self.cfg.entry_latency_seconds)
            for tt, pp in zip(ticks_t, ticks_p):
                for rec in book.on_tick(t["symbol"], tt, pp):
                    self._settle_shadow(t["trade_id"], rec)
                    return
            self.logger.warning(f"{t['symbol']}: could not settle restored shadow trade {t['trade_id']}")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"restored shadow trade {t.get('trade_id')} failed to settle: {exc!r}")

    async def _on_reconnect(self):
        """Back-fill ticks missed while disconnected so features have no fake gaps."""
        for symbol in list(self._live):
            last = self.store.last_time(symbol)
            if last is None or time.time() - last < 5:   # no real gap to fill
                continue
            try:
                t, p = await self.client.get_ticks_page(symbol, end="latest", count=5000, start=int(last))
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: back-fill after reconnect failed ({exc!r})")
                continue
            old_t, old_p = self.store.arrays(symbol)
            self.store.load(symbol, np.concatenate([old_t, t]), np.concatenate([old_p, p]))
            if t:
                self.logger.info(f"{symbol}: back-filled {len(t)} ticks missed during the disconnect")

    # ---------------------------------------------------------------- ticks
    def _on_tick(self, symbol: str, msg: dict) -> None:
        tick = msg.get("tick") or {}
        try:
            price, epoch = float(tick["quote"]), float(tick["epoch"])
        except (KeyError, TypeError, ValueError):
            return
        if self._stop.is_set():
            return
        self.last_price[symbol] = price
        if symbol not in self._live:
            self._pending.setdefault(symbol, []).append((epoch, price))
            return
        self.store.append(symbol, epoch, price)
        for rec in self.papers.on_tick(symbol, epoch, price):
            self._on_paper(rec)
        for rec in self.vote_papers.on_tick(symbol, epoch, price):
            self._on_vote_paper(rec)
        for rec in self.shadow_book.on_tick(symbol, epoch, price):
            self._settle_shadow(rec["key"], rec)

    def _on_paper(self, rec: dict) -> None:
        self.validator.add(rec)
        self.agent.learn_paper(rec)
        try:
            self.storage.record_prediction(rec)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"could not store a paper prediction: {exc!r}")

    def _on_vote_paper(self, rec: dict) -> None:
        self.vote_gate.add(rec)
        try:
            self.storage.record_prediction(dict(rec, model_id=f"{rec['model_id']}-vote"))
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"could not store a vote paper prediction: {exc!r}")

    # ------------------------------------------------------------- training
    def _install(self, bundle, source: str) -> None:
        self.engine.set_bundle(bundle)
        papers = self.storage.predictions_for(bundle.model_id)
        self.validator.set_model(bundle.model_id, bundle.test_records + papers)
        self._next_retrain = bundle.trained_at + self.cfg.retrain_hours * 3600
        r = bundle.report
        t = r.get("test", {})
        self.logger.info(f"MODEL {bundle.model_id} ({source}, trained "
                         f"{(time.time() - bundle.trained_at) / 60:.0f} min ago in {r.get('seconds', 0):.0f}s) "
                         f"| models: {', '.join(m.name for m in bundle.models)}")
        if t:
            self.logger.info(f"MODEL TEST (data it never saw): {t.get('n', 0):,} predictions, accuracy "
                             f"{t.get('accuracy', 0):.3f} | at >=70%: {t.get('n_70', 0)} predictions, "
                             f"won {t.get('hit_70')}")
            for row in t.get("calibration", []):
                self.logger.info(f"  calibration {row['p']}: {row['n']:>6} predictions, predicted "
                                 f"{row['predicted']:.3f}, won {row['won']:.3f}")
        vote_papers = self.storage.predictions_for(f"{bundle.model_id}-vote")
        self.vote_gate.set_model(bundle.model_id, list(getattr(bundle, "vote_test_records", [])) + vote_papers)
        vt = r.get("vote_test")
        if vt:
            self.logger.info("FEATURE VOTE TEST (data it never saw): " + " | ".join(
                f">={v['agreement']:.0%} agree: {v['n']} calls, won {v['won'] if v['won'] is not None else '-'}"
                for v in vt) + " | break-even ~51.3%")
        sw = r.get("stacker_weights", {})
        if sw:
            self.logger.info("STACKER weights (log-odds): " + ", ".join(f"{k} {v:+.2f}" for k, v in sw.items()))
        proven = [h for h, v in self.validator.summary(self.cfg.holds())["by_hold"].items() if v["proven"]]
        self.logger.info(f"GATE: holds proven at >=70% right now: {', '.join(proven) if proven else 'none yet'} "
                         f"(+{len(papers)} paper predictions of this model from the journal)")

    async def _retrain(self) -> None:
        if self._training:
            return
        self._training = True
        try:
            data = []
            for s in self.cfg.symbols:
                t, p = self.store.arrays(s)
                if len(t) > 2000:
                    data.append(SymbolData(s, t.copy(), p.copy(), float(self.spacing.get(s, 2.0))))
            if not data:
                self.logger.warning("RETRAIN skipped: no tick history")
                return
            self.logger.info(f"RETRAIN started on {sum(len(d.times) for d in data):,} ticks from {len(data)} indices")
            # a fresh process per training: its memory (~2 GB at full size) goes back when it ends
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            loop = asyncio.get_running_loop()
            t0 = time.time()
            try:
                bundle = await loop.run_in_executor(self._pool, train_job, data, self.cfg.train_stride_seconds,
                                                    self.cfg.entry_latency_seconds, self.cfg.use_deep_models)
            finally:
                self._pool.shutdown(wait=False)
                self._pool = None
            del data
            if bundle is None:
                self.logger.warning(f"RETRAIN produced no model ({time.time() - t0:.0f}s) -- keeping the current one")
                self._next_retrain = time.time() + 1800
                return
            await asyncio.to_thread(save_bundle, bundle, self._bundle_path())
            self._install(bundle, source="new")
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"RETRAIN failed (non-fatal, keeping the current model): {exc!r}")
            self._next_retrain = time.time() + 1800
        finally:
            self._training = False

    async def _retrain_loop(self):
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=60)
                return
            except asyncio.TimeoutError:
                pass
            if time.time() >= self._next_retrain and not self._training:
                await self._retrain()

    # ------------------------------------------------------- the decisions
    async def _eval_loop(self):
        """Evaluate every index every EVAL_INTERVAL seconds. Papers are offered
        for all indices always (the gate's evidence never pauses); trades only
        where nothing blocks them."""
        c = self.cfg
        while not self._stop.is_set():
            t0 = time.time()
            self.sm.reassess_cautions()
            self.papers.drop_stale(time.time())
            try:
                res = await asyncio.to_thread(self.engine.evaluate, self.store, list(self._live),
                                              self.agent.typical_payout)
                self.eval_count += 1
                for offer in res.paper_offers:
                    self.papers.offer(*offer)
                for (mid, sym, unit, d, side, agree, t_dec) in res.vote_offers:   # strongest first
                    if not any(v["symbol"] == sym for v in self.vote_papers.open.values()):
                        self.vote_papers.track(("vote", sym), sym, unit, d, side, t_dec,
                                               model_id=mid, p_side=agree)
                self.last_eval = {"at": int(time.time()), "seconds": round(res.seconds, 2),
                                  "signals": {s: {"side": x.side, "hold": f"{x.duration}{x.unit}",
                                                  "p": round(x.p_side, 3)} for s, x in res.signals.items()},
                                  "best": res.table, "waiting": res.waiting}
                self.last_eval["vote_best"] = res.vote_best
                if c.signal_mode in ("model", "both"):
                    for s, reason in res.waiting.items():
                        self._log_waiting(s, reason)
                    for s, sig in sorted(res.signals.items(), key=lambda kv: -kv[1].p_side):
                        await self._act(sig)
                if c.signal_mode in ("vote", "both"):
                    if res.vote_waiting:
                        self._log_waiting("VOTE", res.vote_waiting)
                    for sig in res.vote_signals:          # strongest call first, any index
                        if self._blocked(sig.symbol) is None:
                            await self._act(sig)
                            break
            except Exception as exc:  # noqa: BLE001
                self.logger.error(f"evaluation failed (non-fatal): {exc!r}")
            delay = max(0.5, c.eval_interval_seconds - (time.time() - t0))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    def _blocked(self, symbol: str) -> str | None:
        now = time.time()
        if self.sm.is_symbol_cautioned(symbol):
            return "caution"
        if self._open_count(symbol) >= self.cfg.max_concurrent_per_symbol:
            return "position open on this index"
        if self._open_count() >= self.cfg.max_concurrent_contracts:
            return "max concurrent contracts"
        if now < self._cooldown_until or now < self._next_allowed.get(symbol, 0.0):
            return "cooldown"
        status, _ = self._session()
        if status != "OK":
            return f"session {status}"
        return None

    async def _act(self, sig) -> None:
        async with self._trade_lock:
            blocked = self._blocked(sig.symbol)
            if blocked:
                self._log_waiting(sig.symbol, f"SIGNAL {sig.side} {sig.duration}{sig.unit} at {sig.p_side:.0%} "
                                              f"held back: {blocked}")
                return
            try:
                await self._trade(sig)
            except Exception as exc:  # noqa: BLE001
                self.logger.error(f"{sig.symbol}: trade attempt failed (non-fatal): {exc!r}")
                self.sm.enter_caution(sig.symbol, f"trade error: {exc!r}", self.cfg.caution_cooldown_seconds)

    async def _trade(self, sig) -> None:
        c = self.cfg
        s, unit = sig.symbol, sig.unit
        is_vote = sig.kind == "vote"
        band_p = sig.agreement if is_vote else sig.p_side
        first = self.agent.decide(s, unit, band_p, sig.duration, sig.proven_alternatives,
                                  kind="vote" if is_vote else "model")
        d = first.duration
        if not first.take:
            self._next_allowed[s] = time.time() + c.quote_cooldown_seconds
            self._log_waiting(s, first.reason)
            return
        shadow = c.shadow_mode
        losses = self.storage.consecutive_losses(None, shadow=shadow)
        stake = to_cents(self.staking.stake_for(consecutive_losses=losses) * self.sm.stake_multiplier(),
                         c.staking.minimum_stake)
        proposal = await self.client.request_rise_fall_proposal(s, sig.side, d, stake, unit=unit)
        payout = float(proposal.get("payout") or 0.0)
        ask = float(proposal.get("ask_price") or stake)
        mult = payout / ask if ask > 0 else 0.0
        self.agent.observe_quote(s, unit, d, mult)
        if is_vote:
            gate = self.vote_gate.status(c.vote_min_agreement, 1.0 / mult if mult > 0 else 1.0)
            p_eff = gate.hit if gate.hit is not None else 0.0
        else:
            gate = self.validator.status(s, unit, d)
            p_eff = min(sig.p_side, gate.hit if gate.hit is not None else sig.p_side)
        refuse = None
        if not proposal.get("id") or mult < c.min_payout_multiplier:
            refuse = f"QUOTE REFUSED: {d}{unit} pays {mult:.3f}x (< {c.min_payout_multiplier:.2f}x floor)"
        elif is_vote and not gate.passed:
            refuse = f"NOT PROVEN AT THIS PAYOUT ({mult:.3f}x): {gate.reason}"
        elif p_eff * mult - 1 <= 0:
            refuse = f"NO EDGE AT THE QUOTE: proven {p_eff:.1%} x {mult:.3f}x payout does not pay"
        if refuse is None:
            confirm = self.agent.decide(s, unit, band_p, d, [d], multiplier=mult,
                                        kind="vote" if is_vote else "model")
            if not confirm.take:
                refuse = confirm.reason
        if refuse:
            self._next_allowed[s] = time.time() + c.quote_cooldown_seconds
            self.storage.record_rejection({"symbol": s, "direction": sig.side, "rejection_reason": refuse[:200],
                                           "calibrated_probability": sig.p_side, "payout": payout})
            self._log_waiting(s, refuse)
            return

        staked_today = self.storage.stake_since(utc_day_start(), shadow=shadow)
        if not exposure_allows(staked_today, stake, c.max_daily_exposure):
            self._log_waiting(s, f"DAILY EXPOSURE CAP ({staked_today:.2f} staked today)")
            return
        now = time.time()
        hold_secs = (d * self.spacing.get(s, 2.0) + 2 * self.spacing.get(s, 2.0)) if unit == "t" else 60.0 * d
        row = {
            "trade_id": str(uuid.uuid4()), "symbol": s, "entry_price": float(sig.price),
            "duration_minutes": d if unit == "m" else None, "duration": d, "duration_unit": unit,
            "stake": stake, "proposal_id": proposal.get("id"), "payout": payout, "payout_multiplier": mult,
            "raw_probability": sig.p_side, "calibrated_probability": sig.p_side,
            "implied_probability": 1 / mult if mult else None, "edge": p_eff - (1 / mult if mult else 1),
            "expected_value": p_eff * mult - 1, "decision_score": sig.p_side, "model_version": MODEL_VERSION,
            "direction": sig.side, "contract_type": "CALL" if sig.side == "RISE" else "PUT",
            "p_side": sig.p_side, "gate_hit": gate.hit, "gate_n": gate.n,
            "model_id": self.engine.bundle.model_id if self.engine.bundle else None,
            "rl_context": first.context,
            "council_json": json.dumps({"signal": sig.kind, "agreement": sig.agreement, "votes": sig.votes,
                                        "models": sig.models, "hold": sig.horizon}),
            "opened_at": now, "expires_at": now + c.entry_latency_seconds + hold_secs,
        }
        meta = {"ctx": first.context, "d": d, "unit": unit, "stake": stake}
        if is_vote:
            n_for = sum(1 for v in sig.votes.values() if v == (1 if sig.side == "RISE" else -1))
            line = (f"{s} VOTE SIGNAL {sig.side} {d}{unit}: {n_for}/{len(sig.votes)} feature groups agree "
                    f"({sig.agreement:.0%} net) | {gate.reason} | {first.reason} | payout {mult:.3f}x stake {stake}")
        else:
            line = (f"{s} SIGNAL {sig.side} {d}{unit}: P={sig.p_side:.1%} | {gate.reason} | {first.reason} "
                    f"| payout {mult:.3f}x stake {stake}")
        if shadow:
            self.storage.record_trade({**row, "shadow": 1, "contract_id": None, "balance_before": None})
            self.open_positions[row["trade_id"]] = s
            self._open_meta[row["trade_id"]] = meta
            self.shadow_book.track(row["trade_id"], s, unit, d, sig.side, now)
            self.logger.info(line + " -> SHADOW TRADE (not executed)")
            return

        buy_started = time.time()
        try:
            buy = await self.client.buy_contract(row["proposal_id"], stake)
        except BuyAmbiguousError as exc:
            self.logger.error(f"{s}: {exc} -- reconciling against portfolio")
            buy = await self._reconcile_ambiguous_buy(s, since=buy_started - 5, stake=stake, payout=payout)
            if buy is None:
                self.sm.enter_caution(s, "ambiguous buy, no contract found", c.caution_cooldown_seconds)
                return
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{s}: buy failed (non-fatal): {exc!r}")
            self.sm.enter_caution(s, f"buy error: {exc!r}", c.caution_cooldown_seconds)
            return
        contract_id = str(buy.get("contract_id"))
        buy_price = _float_or_none(buy.get("buy_price"))
        bal_after = _float_or_none(buy.get("balance_after"))
        bal_before = bal_after + buy_price if (bal_after is not None and buy_price is not None) else None
        if buy_price is not None:
            row["stake"] = buy_price
            meta["stake"] = buy_price
        self.storage.record_trade({**row, "shadow": 0, "contract_id": contract_id, "balance_before": bal_before})
        self.open_positions[row["trade_id"]] = s
        self._open_meta[row["trade_id"]] = meta
        self.logger.info(line + f" -> TRADE EXECUTED contract_id={contract_id}")
        await self._track_contract(row["trade_id"], s, contract_id)

    # --------------------------------------------------------- settlement
    def _settle_shadow(self, trade_id, rec: dict) -> None:
        t = self._open_meta.get(trade_id)
        stake = (t or {}).get("stake") or 0.0
        rows = [r for r in self.storage.open_trades(shadow=True) if r["trade_id"] == trade_id]
        payout = float(rows[0]["payout"] or 0) if rows else 0.0
        profit = (payout - stake) if rec["won"] else -stake
        self._settle(trade_id, rec["symbol"], rec["won"], profit, exit_spot=rec.get("exit"), source="shadow")

    def _apply_contract_update(self, trade_id, symbol, poc, key=None) -> bool:
        if not poc or not poc.get("is_sold"):
            return False
        profit = float(poc.get("profit", 0.0) or 0.0)
        status = str(poc.get("status") or "").lower()
        won = status == "won" if status in ("won", "lost") else profit > 0
        self._settle(trade_id, symbol, won, profit,
                     exit_spot=_float_or_none(poc.get("exit_tick") or poc.get("exit_spot")), source="live")
        if key:
            self._spawn(self.client.forget_subscription(key), f"forget-{key}")
        return True

    async def _track_contract(self, trade_id: str, symbol: str, contract_id: str):
        key = f"contract:{contract_id}"

        def _on_update(msg):
            self._apply_contract_update(trade_id, symbol, msg.get("proposal_open_contract") or {}, key)

        try:
            await self.client.subscribe_contract(contract_id, _on_update)
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: contract subscription failed for {contract_id} "
                              f"(the watchdog will settle it): {exc!r}")

    async def _live_settlement_watchdog(self):
        warned: dict[str, float] = {}
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=LIVE_WATCHDOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                now = time.time()
                for t in self.storage.open_trades(shadow=False):
                    cid, exp = t.get("contract_id"), t.get("expires_at")
                    if not cid or not exp or now < float(exp) + LIVE_WATCHDOG_GRACE_SECONDS:
                        continue
                    try:
                        poc = await self.client.get_contract(cid)
                    except Exception as exc:  # noqa: BLE001
                        if now - warned.get(cid, 0) > 300:
                            warned[cid] = now
                            self.logger.warning(f"watchdog: could not query contract {cid}: {exc!r}")
                        continue
                    if self._apply_contract_update(t["trade_id"], t["symbol"], poc, f"contract:{cid}"):
                        self.logger.warning(f"{t['symbol']} watchdog settled contract {cid} that the stream missed")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"settlement watchdog pass failed (non-fatal): {exc!r}")

    def _settle(self, trade_id, symbol, won: bool, profit: float, *, exit_spot=None, source=""):
        result = "WIN" if won else "LOSS"
        first_time = self.storage.settle_trade(trade_id, result, profit, exit_spot=exit_spot)
        self.open_positions.pop(trade_id, None)
        meta = self._open_meta.pop(trade_id, None)
        self._session_cache = None
        if not first_time:
            return
        if meta and meta.get("ctx") and meta.get("stake"):
            self.agent.learn(meta["ctx"], meta["d"], won, profit / meta["stake"])
        if self.cfg.trade_cooldown_seconds > 0:
            self._cooldown_until = time.time() + self.cfg.trade_cooldown_seconds
        self.logger.info(f"{symbol} SETTLED ({source}): {result} pnl={profit:+.4f}"
                         + (f" exit={exit_spot}" if exit_spot is not None else "")
                         + (f" | agent {'rewarded' if won else 'punished'} for {meta['d']}{meta['unit']} in "
                            f"'{meta['ctx']}'" if meta and meta.get("ctx") else ""))

    async def _reconcile_ambiguous_buy(self, symbol: str, since: float, stake=None, payout=None) -> dict | None:
        known = {t.get("contract_id") for t in self.storage.open_trades(shadow=False)}
        for attempt in range(3):
            try:
                contracts = await self.client.portfolio()
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: portfolio check failed ({exc!r}), attempt {attempt + 1}/3")
                await asyncio.sleep(2)
                continue
            for c in contracts:
                cid = str(c.get("contract_id"))
                sym = c.get("symbol") or c.get("underlying_symbol")
                if (cid not in known and sym == symbol
                        and str(c.get("contract_type", "")).upper() in ("CALL", "PUT")
                        and float(c.get("purchase_time") or 0) >= since
                        and _matches_order(c, stake, payout)):
                    self.logger.warning(f"{symbol}: ambiguous buy DID go through -> contract {cid}")
                    return {"contract_id": cid, "buy_price": c.get("buy_price")}
            return None
        return None

    # ------------------------------------------------------------ session
    def _session(self) -> tuple[str, float]:
        now = time.time()
        if self._session_cache is None or now - self._session_cache[0] > SESSION_CACHE_SECONDS:
            pnl = self.storage.pnl_since(utc_day_start(), shadow=self.cfg.shadow_mode)
            self._session_cache = (now, pnl)
        pnl = self._session_cache[1]
        status = session_status(pnl, self.cfg.target_profit, self.cfg.stop_loss) if self.cfg.session_halt else "OK"
        if status != self._session_state_logged:
            if status == "TARGET":
                self.logger.warning(f"SESSION TARGET REACHED: day P&L {pnl:+.2f} -- trading paused until 00:00 UTC "
                                    f"(paper scoring and learning continue)")
            elif status == "STOP":
                self.logger.warning(f"SESSION STOP-LOSS HIT: day P&L {pnl:+.2f} -- trading paused until 00:00 UTC "
                                    f"(paper scoring and learning continue)")
            else:
                self.logger.info(f"Session limits clear (day P&L {pnl:+.2f}) -- trading resumed")
            self._session_state_logged = status
        return status, pnl

    def _log_waiting(self, symbol: str, reason: str) -> None:
        now = time.time()
        key = re.sub(r"[\d.%]+", "#", reason.split(":")[0].split("(")[0])[:48]   # ignore changing numbers
        last = self._waiting_logged.get(symbol)
        if last is None or last[0] != key or now - last[1] >= WAITING_LOG_INTERVAL_SECONDS:
            self._waiting_logged[symbol] = (key, now)
            self.logger.info(f"{symbol} WAITING: {reason}")

    # -------------------------------------------------------------- stats
    def stats(self) -> dict:
        shadow = self.cfg.shadow_mode
        streak = self.storage.consecutive_losses(None, shadow=shadow)
        status, pnl = self._session()
        b = self.engine.bundle
        return {
            "bot": "ML Rise/Fall", "model_version": MODEL_VERSION,
            "account_mode": self.cfg.account_mode, "shadow_mode": shadow,
            "state": self.sm.state.value, "uptime_seconds": int(time.time() - self.started_at),
            "open_positions": self._open_count(), "open_papers": len(self.papers.open),
            "deriv": {"reconnects": getattr(self.client, "reconnect_count", None)},
            "active_cautions": {k: c.reason for k, c in self.sm.active_cautions().items()},
            "session": {"status": status, "day_pnl": round(pnl, 2),
                        "target_profit": self.cfg.target_profit, "stop_loss": self.cfg.stop_loss},
            "loss_streak": streak, "next_stake": self.staking.stake_for(consecutive_losses=streak),
            "shadow": self.storage.performance_summary(shadow=True),
            "executed": self.storage.performance_summary(shadow=False),
            "model": None if b is None else {
                "id": b.model_id, "trained_minutes_ago": round((time.time() - b.trained_at) / 60),
                "next_retrain_minutes": round(max(0, self._next_retrain - time.time()) / 60),
                "training_now": self._training, "report": b.report},
            "gate": self.validator.summary(self.cfg.holds()),
            "vote_rule": {"signal_mode": self.cfg.signal_mode, "min_agreement": self.cfg.vote_min_agreement,
                          "evidence_by_agreement": self.vote_gate.table(),
                          "strongest_now": (self.last_eval or {}).get("vote_best")},
            "reward_agent": self.agent.summary(),
            "last_evaluation": self.last_eval,
            "ticks": {s: self.store.count(s) for s in self.cfg.symbols},
        }

    async def _stats_loop(self):
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=STATS_LOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                s = self.stats()
                for mode in ("shadow", "executed"):
                    p = s[mode]
                    if p["settled"]:
                        self.logger.info(f"PERFORMANCE[{mode}] settled={p['settled']} win_rate={p['win_rate']} "
                                         f"avg_predicted={p['avg_predicted']} pnl={p['pnl']:+.2f} roi={p['roi']}")
                g = s["gate"]["by_hold"]
                proven = [h for h, v in g.items() if v["proven"]]
                busiest = sorted(g.items(), key=lambda kv: -kv[1]["n_at_70"])[:4]
                self.logger.info(f"GATE: proven holds: {', '.join(proven) if proven else 'none yet'} | "
                                 f"{s['gate']['predictions_scored']:,} predictions scored by this model | most "
                                 f"evidence at >=70%: " + ", ".join(
                                     f"{h} {v['n_at_70']:.0f} (won {v['hit'] if v['hit'] is not None else '-'})"
                                     for h, v in busiest))
                vr = s["vote_rule"]
                self.logger.info("VOTE RULE evidence (test + paper): " + " | ".join(
                    f">={v['agreement']:.0%}: {v['n']} calls won {v['won'] if v['won'] is not None else '-'}"
                    for v in vr["evidence_by_agreement"]) + (
                    f" | strongest now: {vr['strongest_now']['symbol']} {vr['strongest_now']['side']} "
                    f"{vr['strongest_now']['hold']} {vr['strongest_now']['agreement']:.0%}" if vr["strongest_now"] else ""))
                if s["last_evaluation"]:
                    best = s["last_evaluation"].get("best", {})
                    self.logger.info("BEST CALLS NOW: " + " | ".join(
                        f"{k} {v['best_side']} {v['best_hold']} {v['best_p']}" for k, v in best.items() if v["best_p"]))
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"stats logging failed (non-fatal): {exc!r}")

    def is_healthy(self) -> tuple[bool, str]:
        if self.sm.state in (State.INITIALIZING, State.SYNCING_DATA, State.CONNECTING, State.WARMING_UP):
            return True, f"starting: {self.sm.state.value}"
        if self.client is None:
            return False, "not connected"
        age = time.time() - (self.client.last_message_at or 0)
        if age > HEALTH_STALE_AFTER_SECONDS:
            return False, f"no Deriv traffic for {int(age)}s"
        return True, "ok"

    async def run_forever(self):
        await self._stop.wait()

    async def shutdown(self):
        self.logger.info("Shutdown requested -- saving tick history and closing cleanly")
        self._stop.set()
        await self._save_ticks()
        for task in list(self._background):
            task.cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        if self.client:
            await self.client.close()


def _matches_order(contract: dict, stake, payout) -> bool:
    bp, po = _float_or_none(contract.get("buy_price")), _float_or_none(contract.get("payout"))
    if stake is not None and bp is not None and abs(bp - float(stake)) > 0.005:
        return False
    if payout is not None and po is not None and po > 0 and abs(po - float(payout)) / po > 0.01:
        return False
    return True


def _float_or_none(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _start_health_server(port: int, bot: Bot):
    """`/` -> 200 while Deriv traffic flows (and while starting), 503 when stale.
    `/stats` -> JSON: results, the model's test report, the gate, the agent."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/stats" and bot.sm.state.value not in ("INITIALIZING",):
                try:
                    body = json.dumps(bot.stats(), indent=2, default=str).encode()
                    code = 200
                except Exception as exc:  # noqa: BLE001
                    body, code = json.dumps({"error": repr(exc)}).encode(), 500
                self._reply(code, "application/json", body)
                return
            ok, reason = bot.is_healthy()
            self._reply(200 if ok else 503, "text/plain", reason.encode())

        def _reply(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("0.0.0.0", port), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    bot.logger.info(f"Health endpoint listening on :{port} (/ and /stats)")
    return server


async def main():
    bot = Bot()
    _start_health_server(bot.cfg.health_port, bot)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.shutdown()))
        except NotImplementedError:
            pass
    await bot.start()
    await bot.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
