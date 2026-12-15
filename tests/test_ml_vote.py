"""The feature vote and its gate."""
import numpy as np
import pandas as pd

from app.ml.features import HORIZONS
from app.ml.vote import GROUPS, N_GROUPS, FeatureVote, VoteGate


def _frame(n, rng, sign=1.0):
    cols = sorted({c for g in GROUPS.values() for c in g if not c.startswith("d_")} |
                  {"t_dmin_50", "t_dmax_50", "t_dmin_200", "t_dmax_200", "t_since_min", "t_since_max",
                   "b_lwick", "b_uwick", "b_dlo_60", "b_dhi_60", "b_hmm_2", "b_hmm_0"})
    common = rng.standard_normal(n)
    X = pd.DataFrame({c: common * sign + 0.3 * rng.standard_normal(n) for c in cols})
    return X, common


def test_correlated_features_count_as_one_vote_and_agreement_is_bounded():
    rng = np.random.default_rng(0)
    X, common = _frame(4000, rng)
    hk = rng.integers(0, len(HORIZONS), 4000)
    y = (common + 0.5 * rng.standard_normal(4000) > 0).astype(int)
    v = FeatureVote().fit(X, y, hk)
    side, agree, votes = v.vote(X, hk)
    assert len(votes) == N_GROUPS
    assert agree.max() <= 1.0
    strong = np.abs(common) > 1
    assert np.mean(side[strong] == np.sign(common[strong])) > 0.95


def test_direction_is_learned_so_reversal_features_vote_the_other_way():
    rng = np.random.default_rng(1)
    X, common = _frame(4000, rng)
    hk = rng.integers(0, len(HORIZONS), 4000)
    y = (-common + 0.5 * rng.standard_normal(4000) > 0).astype(int)     # what follows is the reverse
    v = FeatureVote().fit(X, y, hk)
    side, agree, _ = v.vote(X, hk)
    strong = np.abs(common) > 1
    assert np.mean(side[strong] == -np.sign(common[strong])) > 0.95


def _recs(n, hit, agree=0.8, t0=None):
    import time
    t0 = t0 or time.time() - n
    return [{"model_id": "m", "p_side": agree, "won": i < round(n * hit), "t": t0 + i, "source": "paper"}
            for i in range(n)]


def test_vote_gate_needs_wins_above_break_even_not_70():
    g = VoteGate(min_evidence=30)
    g.set_model("m", _recs(400, 0.58))
    assert g.status(0.75, break_even=1 / 1.95).passed                     # 58% over 400: proven above 51.3%
    g.set_model("m", _recs(400, 0.50))
    st = g.status(0.75, break_even=1 / 1.95)
    assert not st.passed and "not proven" in st.reason


def test_vote_gate_counts_only_calls_at_the_required_agreement():
    g = VoteGate(min_evidence=30)
    g.set_model("m", _recs(400, 0.62, agree=0.5))
    assert not g.status(0.75, 1 / 1.95).passed                            # those were weaker calls
    assert g.status(0.5, 1 / 1.95).passed
