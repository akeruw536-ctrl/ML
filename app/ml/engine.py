"""
Live signal layer: every EVAL_INTERVAL seconds, for every index at once.

  tick store -> features (same code as training) -> 12 base models
  -> duration-aware stacker + calibration -> P(rise), P(fall) for 20 holds
  -> paper-trade every prediction >= PAPER_MIN (the gate's evidence)
  -> candidates: side probability >= 70% AND proven for that hold (gate.py)
  -> the hold: the candidate with the best expected value, using the more
     cautious of its probability and its proven win rate, at its payout
  -> a Signal (or the exact reason for waiting)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from app.ml.features import (
    BAR_TAIL, MIN_TICKS, TICK_TAIL, CrossIndex, bars_from_ticks, compute_block,
)
from app.ml.gate import GateStatus, PaperBook, Validator


class TickStore:
    """Growing per-index tick arrays, trimmed to `keep_seconds`."""

    def __init__(self, keep_seconds: float):
        self.keep = keep_seconds
        self.t: Dict[str, np.ndarray] = {}
        self.p: Dict[str, np.ndarray] = {}
        self.n: Dict[str, int] = {}

    def load(self, symbol: str, times, prices) -> None:
        t = np.asarray(times, dtype=float)
        p = np.asarray(prices, dtype=float)
        o = np.argsort(t, kind="stable")
        t, p = t[o], p[o]
        keep = np.concatenate([[True], np.diff(t) > 0]) if len(t) else np.array([], bool)
        t, p = t[keep], p[keep]
        cap = max(len(t) * 2, 10000)
        self.t[symbol] = np.zeros(cap)
        self.p[symbol] = np.zeros(cap)
        self.t[symbol][:len(t)] = t
        self.p[symbol][:len(t)] = p
        self.n[symbol] = len(t)

    def append(self, symbol: str, t: float, p: float) -> bool:
        if symbol not in self.t:
            self.load(symbol, [], [])
        n = self.n[symbol]
        if n and t <= self.t[symbol][n - 1]:
            return False
        if n >= len(self.t[symbol]):
            lo = int(np.searchsorted(self.t[symbol][:n], t - self.keep))
            keep = n - lo
            cap = max(keep * 2, 10000)
            nt, np_ = np.zeros(cap), np.zeros(cap)
            nt[:keep], np_[:keep] = self.t[symbol][lo:n], self.p[symbol][lo:n]
            self.t[symbol], self.p[symbol], n = nt, np_, keep
        self.t[symbol][n] = t
        self.p[symbol][n] = p
        self.n[symbol] = n + 1
        return True

    def arrays(self, symbol: str, since: Optional[float] = None, last: Optional[int] = None):
        n = self.n.get(symbol, 0)
        t, p = self.t.get(symbol, np.zeros(0))[:n], self.p.get(symbol, np.zeros(0))[:n]
        lo = 0
        if since is not None:
            lo = int(np.searchsorted(t, since))
        if last is not None:
            lo = min(lo, max(0, n - last)) if since is not None else max(0, n - last)
        return t[lo:], p[lo:]

    def save(self, directory: str, symbol: str) -> None:
        """Persist one index's ticks (to the Railway volume) so history outlives
        restarts and grows beyond what Deriv serves (about 24 hours)."""
        import os
        os.makedirs(directory, exist_ok=True)
        t, p = self.arrays(symbol)
        tmp = os.path.join(directory, f"{symbol}.tmp.npz")
        np.savez(tmp, t=t, p=p)
        os.replace(tmp, os.path.join(directory, f"{symbol}.npz"))

    @staticmethod
    def read_saved(directory: str, symbol: str):
        import os
        path = os.path.join(directory, f"{symbol}.npz")
        if not os.path.exists(path):
            return np.zeros(0), np.zeros(0)
        try:
            with np.load(path) as z:
                return z["t"].astype(float), z["p"].astype(float)
        except Exception:  # noqa: BLE001 -- a damaged file is ignored, not fatal
            return np.zeros(0), np.zeros(0)

    def count(self, symbol: str) -> int:
        return self.n.get(symbol, 0)

    def last_time(self, symbol: str) -> Optional[float]:
        n = self.n.get(symbol, 0)
        return float(self.t[symbol][n - 1]) if n else None


@dataclass
class Signal:
    symbol: str
    side: str                      # RISE | FALL
    unit: str                      # t | m
    duration: int
    p_side: float
    gate: GateStatus
    proven_alternatives: List[int]
    models: Dict[str, float]
    horizon: Dict[str, float]
    t: float
    price: float
    kind: str = "model"            # "model" | "vote"
    agreement: Optional[float] = None
    votes: Dict[str, float] = field(default_factory=dict)


@dataclass
class EvalResult:
    signals: Dict[str, Signal] = field(default_factory=dict)
    waiting: Dict[str, str] = field(default_factory=dict)
    paper_offers: List[tuple] = field(default_factory=list)   # applied on the event loop
    vote_offers: List[tuple] = field(default_factory=list)
    vote_signals: List[Signal] = field(default_factory=list)  # strongest first, all indices
    vote_waiting: Optional[str] = None
    vote_best: Optional[dict] = None
    seconds: float = 0.0
    table: Dict[str, dict] = field(default_factory=dict)   # symbol -> best hold summary


class SignalEngine:
    def __init__(self, cfg, validator: Validator, papers: PaperBook, vote_gate=None):
        self.cfg = cfg
        self.validator = validator
        self.papers = papers
        self.vote_gate = vote_gate
        self.bundle = None
        self.cross = CrossIndex()

    def set_bundle(self, bundle) -> None:
        self.bundle = bundle

    def blocks_now(self, store: TickStore, symbols: List[str]) -> dict:
        blocks = {}
        now_t = max((store.last_time(s) or 0) for s in symbols) if symbols else 0
        for s in store.t:                    # cross-index uses every index we hold
            t, p = store.arrays(s, since=now_t - 2400)
            if len(t) > 50:
                self.cross.set(s, t, p)
        for s in symbols:
            ctx = self.bundle.contexts.get(s) if self.bundle else None
            if ctx is None or store.count(s) < MIN_TICKS:
                continue
            tl, pl = store.arrays(s, since=(store.last_time(s) or 0) - BAR_TAIL * 60)
            bars = bars_from_ticks(tl, pl)
            ts, ps = store.arrays(s, last=TICK_TAIL)
            blocks[s] = compute_block(s, ts, ps, np.array([len(ts) - 1]), ctx, self.cross, bars=bars)
        return blocks

    def evaluate(self, store: TickStore, symbols: List[str], payout: callable) -> EvalResult:
        """Pure computation (safe in a worker thread): reads the store and the
        gate, returns signals, waiting reasons and paper offers."""
        t0 = time.time()
        res = EvalResult()
        if self.bundle is None:
            for s in symbols:
                res.waiting[s] = "MODEL TRAINING (first model not ready yet)"
            return res
        blocks = self.blocks_now(store, symbols)
        for s in symbols:
            if s not in blocks:
                res.waiting[s] = ("NOT IN THIS MODEL (retrains soon)" if s not in self.bundle.contexts
                                  else "WARMING UP (not enough ticks yet)")
        if not blocks:
            res.seconds = time.time() - t0
            return res
        pred = self.bundle.predict(blocks)
        holds = set(self.cfg.holds())
        model_cols = [c for c in pred.columns if c.startswith("m_")]
        hcols = [c for c in pred.columns if c.startswith("h_")]
        for s, g in pred.groupby("symbol"):
            b = blocks[s]
            t_dec = float(b.t[0])
            price = float(np.exp(b.aux["lp_full"][b.idx[0]]))
            best_any, cands = None, []
            for _, r in g.iterrows():
                unit, d = r["unit"], int(r["duration"])
                if (unit, d) not in holds:
                    continue
                side = "RISE" if r["p_rise"] >= r["p_fall"] else "FALL"
                p_side = float(max(r["p_rise"], r["p_fall"]))
                if p_side >= self.papers.paper_min:
                    res.paper_offers.append((self.bundle.model_id, s, unit, d, side, p_side, t_dec))
                if best_any is None or p_side > best_any[3]:
                    best_any = (unit, d, side, p_side)
                if p_side < self.cfg.min_confidence:
                    continue
                gs = self.validator.status(s, unit, d)
                if not gs.passed:
                    cands.append((None, unit, d, side, p_side, gs, r))
                    continue
                p_eff = min(p_side, gs.hit if gs.hit is not None else p_side)
                ev = p_eff * payout(s, unit, d) - 1.0
                cands.append((ev, unit, d, side, p_side, gs, r))
            res.table[s] = {"best_hold": f"{best_any[1]}{best_any[0]}" if best_any else None,
                            "best_side": best_any[2] if best_any else None,
                            "best_p": round(best_any[3], 3) if best_any else None}
            ok = [c for c in cands if c[0] is not None]
            if not ok:
                if cands:
                    c = max(cands, key=lambda c: c[4])
                    res.waiting[s] = f"{c[3]} {c[2]}{c[1]} at {c[4]:.0%} but NOT PROVEN: {c[5].reason}"
                elif best_any:
                    res.waiting[s] = (f"NO CONFIDENT CALL: best is {best_any[2]} {best_any[1]}{best_any[0]} "
                                      f"at {best_any[3]:.1%} (needs {self.cfg.min_confidence:.0%})")
                continue
            ev, unit, d, side, p_side, gs, r = max(ok, key=lambda c: c[0])
            alts = sorted(int(c[2]) for c in ok if c[1] == unit and c[3] == side)
            res.signals[s] = Signal(
                s, side, unit, d, p_side, gs, alts,
                {c[2:]: round(float(r[c]) if side == "RISE" else 1 - float(r[c]), 3) for c in model_cols},
                {c: round(float(r[c]), 3) for c in hcols}, t_dec, price)
        if "vote_agree" in pred.columns:
            self._votes(pred, blocks, holds, payout, res)
        res.seconds = time.time() - t0
        return res

    def _votes(self, pred, blocks, holds, payout, res: EvalResult) -> None:
        """Feature vote: paper-score every call at >= VOTE_MIN_AGREEMENT; offer
        the strongest calls across ALL indices and holds, strongest first, once
        the rule has proven it wins above break-even."""
        a_min = self.cfg.vote_min_agreement
        vcols = [c for c in pred.columns if c.startswith("v_")]
        rows = []
        for _, r in pred.iterrows():
            unit, d = r["unit"], int(r["duration"])
            if (unit, d) not in holds or r["vote_side"] == 0:
                continue
            rows.append(r)
        if not rows:
            res.vote_waiting = "no hold has any feature agreement"
            return
        rows.sort(key=lambda r: (-r["vote_agree"], -max(r["p_rise"], r["p_fall"])))
        best = rows[0]
        res.vote_best = {"symbol": best["symbol"], "side": "RISE" if best["vote_side"] > 0 else "FALL",
                         "hold": f"{int(best['duration'])}{best['unit']}", "agreement": round(float(best["vote_agree"]), 3)}
        for r in rows:
            if r["vote_agree"] < a_min:
                break
            side = "RISE" if r["vote_side"] > 0 else "FALL"
            b = blocks[r["symbol"]]
            res.vote_offers.append((self.bundle.model_id, r["symbol"], r["unit"], int(r["duration"]), side,
                                    float(r["vote_agree"]), float(b.t[0])))
        if best["vote_agree"] < a_min:
            res.vote_waiting = (f"strongest call {res.vote_best['symbol']} {res.vote_best['side']} "
                                f"{res.vote_best['hold']} has {best['vote_agree']:.0%} of feature groups agreeing "
                                f"(needs {a_min:.0%})")
            return
        if self.vote_gate is None:
            return
        for r in rows:
            if r["vote_agree"] < a_min:
                break
            s, unit, d = r["symbol"], r["unit"], int(r["duration"])
            be = 1.0 / max(payout(s, unit, d), 1.01)
            gs = self.vote_gate.status(a_min, be)
            if not gs.passed:
                res.vote_waiting = (f"strongest call {res.vote_best['symbol']} {res.vote_best['side']} "
                                    f"{res.vote_best['hold']} at {best['vote_agree']:.0%} agreement, but NOT PROVEN: "
                                    f"{gs.reason}")
                return
            side = "RISE" if r["vote_side"] > 0 else "FALL"
            b = blocks[s]
            p_model = float(r["p_rise"] if side == "RISE" else r["p_fall"])
            res.vote_signals.append(Signal(
                s, side, unit, d, float(gs.hit), gs, [d], {"model_p": round(p_model, 3)},
                {c: round(float(r[c]), 3) for c in pred.columns if c.startswith("h_")},
                float(b.t[0]), float(np.exp(b.aux["lp_full"][b.idx[0]])),
                kind="vote", agreement=float(r["vote_agree"]),
                votes={c[2:]: float(r[c]) for c in vcols}))
