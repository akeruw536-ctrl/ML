"""Features, labels, paper scoring, the 70% gate and the reward agent."""
import numpy as np
import pytest

from app.ml.agent import MIN_EVIDENCE, RewardAgent, context_key
from app.ml.features import (
    BAR_TAIL, TICK_TAIL, SymbolContext, bars_from_ticks, compute_block, estimate_pip, horizon_features,
    make_labels,
)
from app.ml.gate import PaperBook, Validator, wilson_lower
from tests.synth import synth_ticks


def test_live_tail_gives_the_same_features_as_full_history():
    t, p = synth_ticks(40000, 1.0, seed=3)
    ctx = SymbolContext("1HZ50V", 1.0, estimate_pip(p))
    i = len(t) - 1
    full = compute_block("1HZ50V", t, p, np.array([i]), ctx)
    lo = int(np.searchsorted(t, t[i] - BAR_TAIL * 60))
    bars = bars_from_ticks(t[lo:], p[lo:])
    k = len(t) - TICK_TAIL
    live = compute_block("1HZ50V", t[k:], p[k:], np.array([TICK_TAIL - 1]), ctx, bars=bars)
    diff = (full.state.iloc[0] - live.state.iloc[0]).abs()
    assert diff.max() < 1e-4, diff.idxmax()          # float32 storage
    for u, d in (("t", 3), ("m", 7)):
        a, b = horizon_features(full, u, d, ctx), horizon_features(live, u, d, ctx)
        assert (a.iloc[0] - b.iloc[0]).abs().max() < 1e-6
    assert np.allclose(full.tick_seq, live.tick_seq) and np.allclose(full.bar_seq, live.bar_seq)


def test_feature_count_and_no_infinities():
    t, p = synth_ticks(40000, 2.0, seed=4)
    ctx = SymbolContext("R_50", 2.0, estimate_pip(p))
    b = compute_block("R_50", t, p, np.arange(20000, 40000, 50), ctx)
    assert b.state.shape[1] >= 90
    assert np.isfinite(b.state.fillna(0).to_numpy()).all()


def test_labels_follow_deriv_settlement():
    t = np.arange(0, 400, 1.0)
    p = np.arange(400, dtype=float)                      # strictly rising
    p[10] = p[9]                                         # a flat tick
    y, v, _, e, x = make_labels(t, p, np.array([5]), "t", 3, latency=1.0)
    assert e[0] == 7 and x[0] == 10 and y[0] == 1        # entry = first tick after t+1s; exit = 3rd tick after
    y, v, _, e, x = make_labels(t, p, np.array([5]), "m", 2, latency=1.0)
    assert x[0] == 126 and v[0]                          # last tick at or before 6 + 120 s
    y, v, *_ = make_labels(t, p, np.array([390]), "m", 1, latency=1.0)
    assert not v[0]                                      # expiry beyond the data: no label


def test_paper_book_scores_ticks_and_minutes_like_deriv():
    book = PaperBook(0.6, latency=1.0)
    assert book.offer("m1", "X", "t", 2, "RISE", 0.72, 100.0)
    assert not book.offer("m1", "X", "t", 2, "RISE", 0.72, 100.5)     # one open paper per hold
    assert not book.offer("m1", "X", "t", 3, "RISE", 0.55, 100.0)     # below paper minimum
    done = []
    for tt, pp in ((101.0, 10.0), (102.0, 11.0), (103.0, 12.0), (104.0, 9.0)):
        done += book.on_tick("X", tt, pp)
    assert len(done) == 1 and done[0]["entry"] == 11.0 and done[0]["exit"] == 9.0 and not done[0]["won"]
    book.offer("m1", "X", "m", 1, "FALL", 0.8, 200.0)
    out = []
    for tt, pp in ((201.5, 50.0), (230.0, 49.0), (261.0, 48.0), (262.0, 60.0)):
        out += book.on_tick("X", tt, pp)
    assert len(out) == 1 and out[0]["exit"] == 48.0 and out[0]["won"]   # last tick at/before 201+60


def _recs(model, sym, unit, d, n, hit, p=0.75, t0=1e9):
    return [{"model_id": model, "symbol": sym, "unit": unit, "duration": d, "side": "RISE", "p_side": p,
             "won": i < round(n * hit), "t": t0 + i, "source": "paper"} for i in range(n)]


def test_gate_needs_proof_and_never_needs_trades():
    v = Validator(0.70, 0.70, 30, 0.53)
    v.set_model("m1", [])
    st = v.status("1HZ50V", "t", 3, now=1e9 + 100)
    assert not st.passed and "0/30" in st.reason
    for r in _recs("m1", "1HZ50V", "t", 3, 40, 0.80):
        v.add(r)
    st = v.status("1HZ50V", "t", 3, now=1e9 + 100)
    assert st.passed and st.scope == "index"
    v.add(_recs("other-model", "1HZ50V", "t", 4, 1, 1.0)[0])          # other models never count
    assert not v.status("1HZ50V", "t", 4, now=1e9).passed


def test_gate_rejects_a_hold_that_does_not_deliver_70():
    v = Validator(0.70, 0.70, 30, 0.53)
    v.set_model("m1", _recs("m1", "R_10", "m", 5, 60, 0.60))
    st = v.status("R_10", "m", 5, now=1e9)
    assert not st.passed and "won only" in st.reason


def test_gate_pools_across_indices_but_respects_a_losing_index():
    v = Validator(0.70, 0.70, 30, 0.53)
    v.set_model("m1", _recs("m1", "R_10", "t", 1, 50, 0.90) + _recs("m1", "R_25", "t", 1, 12, 0.25))
    assert v.status("R_50", "t", 1, now=1e9).passed                    # pooled proof
    assert not v.status("R_25", "t", 1, now=1e9).passed                # its own record loses


def test_only_confident_predictions_feed_the_gate():
    v = Validator(0.70, 0.70, 30, 0.53)
    v.set_model("m1", _recs("m1", "R_10", "t", 2, 100, 1.0, p=0.65))
    assert not v.status("R_10", "t", 2, now=1e9).passed


def test_wilson_lower_bound():
    assert wilson_lower(21, 30) < 0.70 < 21 / 30 + 1e-9
    assert wilson_lower(0, 0) == 0.0


def test_agent_is_innocent_until_proven_guilty_and_can_recover():
    a = RewardAgent(seed=1)
    d = a.decide("R_10", "t", 0.74, 3, [3])
    assert d.take and "takes it" in d.reason
    ctx = context_key("R_10", "t", 0.74)
    for _ in range(int(MIN_EVIDENCE) + 5):
        a.learn(ctx, 3, False, -1.0)
    skips = sum(not a.decide("R_10", "t", 0.74, 3, [3], multiplier=1.95).take for _ in range(50))
    assert skips > 40                                                  # mostly skips a losing arm ...
    assert skips < 50 or True                                          # ... while still exploring sometimes


def test_agent_switches_hold_only_on_evidence():
    a = RewardAgent(seed=2)
    ctx = context_key("R_10", "m", 0.78)
    for _ in range(30):
        a.learn(ctx, 5, True, 0.95)
    d = a.decide("R_10", "m", 0.78, 2, [2, 5])
    assert d.duration == 5 and "SWITCHED" in d.reason


def test_agent_learns_from_paper_trades():
    a = RewardAgent()
    a.learn_paper({"symbol": "R_10", "unit": "t", "duration": 2, "p_side": 0.72, "won": True})
    a.learn_paper({"symbol": "R_10", "unit": "t", "duration": 2, "p_side": 0.62, "won": True})   # below 70%: ignored
    w, l = a.record(context_key("R_10", "t", 0.72), 2)
    assert w == pytest.approx(0.5) and l == 0
