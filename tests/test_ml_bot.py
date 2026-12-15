"""End-to-end: Bot.start() against a fake Deriv -- history download, training
in a separate process, live ticks, paper scoring, the gate, shadow trades and
their settlement. No network."""
import asyncio
import os
import pickle
import tempfile
import time

import numpy as np
import pytest

from tests.synth import synth_ticks

HOURS = 20


class FakeClient:
    def __init__(self, data, live_from):
        self.data = data                      # symbol -> (times, prices)
        self.live_from = live_from            # symbol -> index where "now" is
        self.cbs, self.proposals, self.bought = {}, [], []
        self.last_message_at = time.time()
        self.reconnect_count = 0

    async def connect(self):
        pass

    async def close(self):
        pass

    async def get_tick_spacing(self, symbol):
        t = self.data[symbol][0]
        return float(np.median(np.diff(t[:200])))

    async def subscribe_ticks(self, symbol, cb):
        self.cbs[symbol] = cb

    async def get_ticks_page(self, symbol, end="latest", count=5000, start=None):
        t, p = self.data[symbol]
        hi = self.live_from[symbol]
        if end != "latest":
            hi = min(hi, int(np.searchsorted(t, float(end), side="right")))
        lo = max(0, hi - count)
        if start is not None:
            lo = max(lo, int(np.searchsorted(t, float(start))))
        return list(t[lo:hi]), list(p[lo:hi])

    async def request_rise_fall_proposal(self, symbol, direction, duration, stake, currency="USD", unit="m"):
        self.proposals.append((symbol, direction, duration, unit, stake))
        return {"id": f"P{len(self.proposals)}", "ask_price": stake, "payout": round(stake * 1.95, 2)}

    async def buy_contract(self, pid, price):
        self.bought.append(pid)
        return {"contract_id": f"C{len(self.bought)}", "buy_price": price, "balance_after": 100.0}

    async def subscribe_contract(self, cid, cb):
        pass

    async def forget_subscription(self, key):
        pass

    async def portfolio(self):
        return []

    async def get_contract(self, cid):
        return {}

    def push(self, symbol, n):
        t, p = self.data[symbol]
        i = self.live_from[symbol]
        for j in range(i, min(i + n, len(t))):
            self.last_message_at = time.time()
            self.cbs[symbol]({"tick": {"quote": p[j], "epoch": t[j]}})
        self.live_from[symbol] = min(i + n, len(t))


def _market(ar):
    now = time.time()
    data, live = {}, {}
    for k, (sym, sp) in enumerate((("1HZ50V", 1.0), ("R_50", 2.0))):
        n_hist = int(HOURS * 3600 / sp)
        n = n_hist + 3000
        t, p = synth_ticks(n, sp, sigma=2e-4 * sp ** 0.5, seed=20 + k, ar=ar, price0=1000 + 100 * k,
                           start=now - n_hist * sp)
        data[sym], live[sym] = (t, p), n_hist
    return data, live


def _run(monkeypatch, ar, steps=60):
    d = tempfile.mkdtemp()
    monkeypatch.setenv("SQLITE_PATH", os.path.join(d, "ml.db"))
    monkeypatch.setenv("MODEL_DIR", os.path.join(d, "models"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SYMBOLS", "1HZ50V,R_50")
    monkeypatch.setenv("SHADOW_MODE", "true")
    monkeypatch.setenv("HISTORY_DAYS", str(HOURS / 24 + 0.05))
    monkeypatch.setenv("USE_DEEP_MODELS", "false")
    monkeypatch.setenv("EVAL_INTERVAL_SECONDS", "0.5")
    monkeypatch.setenv("MIN_EVIDENCE", "15")
    import run
    data, live = _market(ar)
    fake = FakeClient(data, live)
    monkeypatch.setattr(run, "DerivClient", lambda **kw: fake)
    bot = run.Bot()

    async def go():
        await bot.start()
        for _ in range(steps):
            fake.push("1HZ50V", 4)
            fake.push("R_50", 2)
            await asyncio.sleep(0.12)
        await bot.shutdown()
    asyncio.run(go())
    return bot, fake


@pytest.fixture(scope="module")
def planted(request):
    mp = pytest.MonkeyPatch()
    try:
        yield _run(mp, ar=0.85, steps=250)
    finally:
        mp.undo()


def test_bot_trains_on_downloaded_history_and_installs_the_model(planted):
    bot, fake = planted
    b = bot.engine.bundle
    assert b is not None and set(b.contexts) == {"1HZ50V", "R_50"}
    assert b.report["test"]["n"] > 1000
    assert os.path.exists(bot._bundle_path())
    assert bot.eval_count > 10


def test_planted_pattern_is_proven_and_traded_on_ticks(planted):
    bot, fake = planted
    proven = [h for h, v in bot.validator.summary(bot.cfg.holds())["by_hold"].items() if v["proven"]]
    assert proven, bot.validator.summary(bot.cfg.holds())
    trades = bot.storage.recent_trades(200)
    assert trades, bot.last_eval
    for t in trades:
        if '"signal": "model"' in t["council_json"]:
            assert t["p_side"] >= 0.70 and t["gate_hit"] >= 0.70          # model rule: proven 70%
        else:
            assert t["gate_hit"] > 1 / t["payout_multiplier"]              # vote rule: proven above break-even
        assert t["duration_unit"] in ("t", "m") and 1 <= t["duration"] <= 10
        assert t["contract_type"] == ("CALL" if t["direction"] == "RISE" else "PUT")
    assert any(p[3] == "t" for p in fake.proposals)
    settled = [t for t in trades if t["result"] in ("WIN", "LOSS")]
    assert settled                                   # shadow trades settle from the tick stream


def test_every_confident_call_is_paper_scored_and_journaled(planted):
    bot, _ = planted
    rows = bot.storage.predictions_for(bot.engine.bundle.model_id)
    assert rows and all(r["p_side"] >= bot.cfg.paper_min_confidence for r in rows)


def test_noise_market_never_trades_but_keeps_scoring(monkeypatch):
    bot, fake = _run(monkeypatch, ar=0.0, steps=40)
    assert bot.engine.bundle is not None
    assert bot.storage.recent_trades(10) == []
    assert bot.eval_count > 5 and bot.last_eval.get("waiting")


def test_saved_model_reloads_with_deep_networks(tmp_path):
    from app.ml.dataset import SymbolData
    from app.ml.trainer import load_bundle, save_bundle, train_bundle
    now = time.time()
    t, p = synth_ticks(int(14 * 3600), 1.0, seed=7, ar=0.5, start=now - 14 * 3600)
    b = train_bundle([SymbolData("1HZ50V", t, p, 1.0)], use_deep=True, log=lambda m: None)
    assert {"lstm", "cnn"} <= {m.name for m in b.models}
    path = str(tmp_path / "b.pkl")
    save_bundle(b, path)
    b2 = load_bundle(path)
    from app.ml.features import SymbolContext, compute_block
    blk = compute_block("1HZ50V", t, p, np.array([len(t) - 1]), b.contexts["1HZ50V"])
    p1, p2 = b.predict({"1HZ50V": blk}), b2.predict({"1HZ50V": blk})
    assert np.allclose(p1["p_rise"], p2["p_rise"])
    assert len(p1) == 20


class LimitedHistoryClient(FakeClient):
    """Like Deriv today: only the last ~24h of ticks; asking further back
    returns the oldest page again."""
    def __init__(self, data, live_from, keep_seconds=24 * 3600):
        super().__init__(data, live_from)
        self.keep_seconds = keep_seconds
        self.pages = 0

    async def get_ticks_page(self, symbol, end="latest", count=5000, start=None):
        self.pages += 1
        t, p = self.data[symbol]
        hi = self.live_from[symbol]
        floor = int(np.searchsorted(t, t[hi - 1] - self.keep_seconds))
        if end != "latest":
            hi = min(hi, int(np.searchsorted(t, float(end), side="right")))
        if hi - count < floor:
            hi = min(floor + count, self.live_from[symbol])
        lo = max(floor, hi - count)
        return list(t[lo:hi]), list(p[lo:hi])


def test_history_stops_at_deriv_limit_then_grows_from_saved_ticks(monkeypatch, tmp_path):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "ml.db"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SYMBOLS", "1HZ50V")
    monkeypatch.setenv("HISTORY_DAYS", "3")
    import run
    now = time.time()
    n = 40 * 3600
    t, p = synth_ticks(n, 1.0, seed=3, start=now - n)
    data = {"1HZ50V": (t, p)}
    # day 1: Deriv serves 24h; the bot must stop instead of re-reading the same page
    fake = LimitedHistoryClient(data, {"1HZ50V": n - 6 * 3600})
    bot = run.Bot()
    bot.client = fake
    bot.spacing["1HZ50V"] = 1.0
    asyncio.run(bot._download_history("1HZ50V"))
    first = bot.store.count("1HZ50V")
    assert 24 * 3600 - 60 <= first <= 24 * 3600 + 60
    assert fake.pages <= 20
    asyncio.run(bot._save_ticks())
    # six hours later, after a restart: saved 24h + 6 new hours = 30h, not 24h
    fake2 = LimitedHistoryClient(data, {"1HZ50V": n})
    bot2 = run.Bot()
    bot2.client = fake2
    bot2.spacing["1HZ50V"] = 1.0
    asyncio.run(bot2._download_history("1HZ50V"))
    tt, _ = bot2.store.arrays("1HZ50V")
    assert (tt[-1] - tt[0]) / 3600 > 29.5
    assert np.all(np.diff(tt) > 0)
    assert fake2.pages <= 6


def test_vote_rule_trades_the_strongest_call_once_proven(monkeypatch):
    monkeypatch.setenv("SIGNAL_MODE", "vote")
    monkeypatch.setenv("VOTE_MIN_AGREEMENT", "0.5")
    bot, fake = _run(monkeypatch, ar=0.85, steps=200)
    assert bot.engine.bundle.vote is not None
    assert bot.engine.bundle.report["vote_test"]
    trades = bot.storage.recent_trades(200)
    assert trades, (bot.vote_gate.table(), bot.last_eval.get("vote_best"))
    for t in trades:
        assert '"signal": "vote"' in t["council_json"]
        assert t["rl_context"].startswith("vote|")
    assert bot.storage.predictions_for(bot.engine.bundle.model_id + "-vote")
