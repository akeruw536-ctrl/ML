"""
Feature vote: "do all, or most, of the features support this trade?"

The ~110 features are grouped into 16 independent VOTERS. Features that say
the same thing (momentum over 5, 10, 20 ticks...) sit in one group, so one
fact is never counted many times:

  tick momentum | tick trend (EMAs) | tick stretch (z, Bollinger, CCI)
  tick oscillators (RSI, stochastic, MACD) | tick flow (runs, up-tick share)
  tick range position | minute momentum | minute trend (DI, MACD)
  minute stretch (Bollinger, CCI, stochastic, RSI, OU gap) | candlesticks
  minute range position | HMM regime | other indices | hold projection
  (momentum and drift over the hold) | hold mean-reversion pull | hold cycle

Each group's features are standardised and averaged into one score. Which
way a group's score "supports" is LEARNED on the training slice, separately
for tick and minute holds: e.g. if stretched-up RSI tended to be followed by
a fall, a high RSI votes FALL. A score too close to zero abstains.

  agreement = |votes for RISE - votes for FALL| / 16

So 0.75 means, for example, 14 groups for one side and 2 against.

The rule trades the single strongest-agreement call across all indices and
holds -- but only once calls at that agreement have PROVEN they win above
break-even at the real payout (VoteGate): scored on the model's test slice
and on paper at every real expiry, traded or not.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.ml.features import HORIZONS
from app.ml.gate import GateStatus, wilson_lower

GROUPS: Dict[str, List[str]] = {
    "tick_momentum": ["t_mom_1", "t_mom_2", "t_mom_3", "t_mom_5", "t_mom_10", "t_mom_20", "t_mom_50", "t_mom_100"],
    "tick_trend": ["t_ema_5_20", "t_ema_20_100", "t_ema_slope"],
    "tick_stretch": ["t_z_20", "t_z_100", "t_bb", "t_cci"],
    "tick_oscillators": ["t_rsi", "t_stoch", "t_macd"],
    "tick_flow": ["t_run", "t_up_10", "t_up_50"],
    "tick_range": ["d_t_range_50", "d_t_range_200", "d_t_recency"],
    "minute_momentum": ["b_mom_1", "b_mom_2", "b_mom_3", "b_mom_5", "b_mom_10", "b_mom_15", "b_mom_30", "b_mom_60"],
    "minute_trend": ["b_di", "b_macd"],
    "minute_stretch": ["b_bb", "b_cci", "b_stoch", "b_rsi", "b_ou_gap"],
    "candles": ["b_body", "b_engulf", "b_three", "d_b_wick"],
    "minute_range": ["d_b_range"],
    "regime": ["d_hmm"],
    "other_indices": ["x_rel_60", "x_rel_300", "x_basket_60"],
    "hold_projection": ["h_mom_match", "h_drift_z"],
    "hold_reversion": ["h_ou_pull"],
    "hold_cycle": ["h_cycle"],
}
N_GROUPS = len(GROUPS)
DEAD_ZONE = 0.10           # a group score this close to 0 (in sigmas) abstains


def _derived(X: pd.DataFrame) -> pd.DataFrame:
    g = lambda c: X[c] if c in X else 0.0
    return pd.DataFrame({
        "d_t_range_50": g("t_dmin_50") - g("t_dmax_50"),
        "d_t_range_200": g("t_dmin_200") - g("t_dmax_200"),
        "d_t_recency": g("t_since_min") - g("t_since_max"),
        "d_b_wick": g("b_lwick") - g("b_uwick"),
        "d_b_range": g("b_dlo_60") - g("b_dhi_60"),
        "d_hmm": g("b_hmm_2") - g("b_hmm_0"),
    }, index=X.index)


class FeatureVote:
    def fit(self, X: pd.DataFrame, y_rise: np.ndarray, hk: np.ndarray) -> "FeatureVote":
        A = pd.concat([X, _derived(X)], axis=1)
        self.center, self.scale = {}, {}
        for cols in GROUPS.values():
            for c in cols:
                v = A[c].to_numpy(dtype=float) if c in A else np.zeros(len(A))
                v = v[np.isfinite(v)]
                self.center[c] = float(np.median(v)) if len(v) else 0.0
                self.scale[c] = float(np.std(v)) + 1e-9 if len(v) else 1.0
        scores = self._scores(A)
        is_t = np.array([HORIZONS[k][0] == "t" for k in hk])
        yc = np.asarray(y_rise, dtype=float) - 0.5
        self.sign: Dict[Tuple[str, str], float] = {}
        self.corr: Dict[Tuple[str, str], float] = {}
        for gname in GROUPS:
            for unit, m in (("t", is_t), ("m", ~is_t)):
                s = scores[gname][m]
                ok = np.isfinite(s)
                if ok.sum() < 100 or np.std(s[ok]) == 0:
                    r = 0.0
                else:
                    r = float(np.corrcoef(s[ok], yc[m][ok])[0, 1])
                self.corr[(gname, unit)] = r
                self.sign[(gname, unit)] = 1.0 if r >= 0 else -1.0
        return self

    def _scores(self, A: pd.DataFrame) -> Dict[str, np.ndarray]:
        out = {}
        for gname, cols in GROUPS.items():
            Z = []
            for c in cols:
                v = A[c].to_numpy(dtype=float) if c in A else np.zeros(len(A))
                Z.append((v - self.center[c]) / self.scale[c])
            Z = np.vstack(Z)
            with np.errstate(invalid="ignore"):
                out[gname] = np.clip(np.nanmean(Z, axis=0), -10, 10)
        return out

    def vote(self, X: pd.DataFrame, hk: np.ndarray):
        """Returns (side +1/-1/0, agreement 0..1, per-group votes as a dict of arrays)."""
        A = pd.concat([X.reset_index(drop=True), _derived(X.reset_index(drop=True))], axis=1)
        scores = self._scores(A)
        units = np.array([HORIZONS[k][0] for k in hk])
        total = np.zeros(len(A))
        votes = {}
        for gname in GROUPS:
            s = np.nan_to_num(scores[gname])
            sg = np.where(units == "t", self.sign[(gname, "t")], self.sign[(gname, "m")])
            v = np.where(np.abs(s) < DEAD_ZONE, 0.0, np.sign(s) * sg)
            votes[gname] = v
            total += v
        side = np.sign(total)
        agree = np.abs(total) / N_GROUPS
        return side, agree, votes


class VoteGate:
    """Has the vote rule, at this agreement or stronger, actually won above
    break-even? Evidence: the model's test slice + every paper-scored vote call."""

    def __init__(self, min_evidence: int = 30, halflife_hours: float = 72.0, max_records: int = 100_000):
        self.min_evidence = min_evidence
        self.lam = math.log(2) / (halflife_hours * 3600.0)
        self.model_id: Optional[str] = None
        self._lock = threading.Lock()
        self.records: deque = deque(maxlen=max_records)

    def set_model(self, model_id: str, seed: List[dict]) -> None:
        with self._lock:
            self.model_id = model_id
            self.records = deque(maxlen=self.records.maxlen)
        for r in seed:
            self.add(dict(r, model_id=model_id))

    def add(self, rec: dict) -> None:
        if rec.get("model_id") != self.model_id:
            return
        with self._lock:
            self.records.append((float(rec["p_side"]), float(rec["t"]), bool(rec["won"]),
                                 rec.get("source") == "test"))

    def stats(self, min_agree: float, now: Optional[float] = None) -> Tuple[float, float]:
        now = now or time.time()
        with self._lock:
            recs = list(self.records)
        n = w = 0.0
        for agree, t, won, is_test in recs:
            if agree < min_agree - 1e-9:
                continue
            wt = 1.0 if is_test else math.exp(-self.lam * max(0.0, now - t))
            n += wt
            w += wt * won
        return n, w

    def status(self, min_agree: float, break_even: float) -> GateStatus:
        n, w = self.stats(min_agree)
        label = f"vote rule at >={min_agree:.0%} agreement"
        if n < self.min_evidence:
            return GateStatus(False, f"{label}: {n:.0f}/{self.min_evidence} scored calls so far "
                                     f"(collecting from paper trades)", n, (w / n) if n else None, None, "vote")
        hit = w / n
        lo = wilson_lower(w, n)
        if lo < break_even:
            return GateStatus(False, f"{label}: won {hit:.1%} of {n:.0f} -- not proven above break-even "
                                     f"{break_even:.1%} (cautious {lo:.1%})", n, hit, lo, "vote")
        return GateStatus(True, f"{label}: PROVEN {hit:.1%} over {n:.0f} calls (cautious {lo:.1%} > "
                                f"break-even {break_even:.1%})", n, hit, lo, "vote")

    def table(self) -> List[dict]:
        out = []
        for a in (0.375, 0.5, 0.625, 0.75, 0.875):
            n, w = self.stats(a)
            out.append({"agreement": a, "n": round(n), "won": round(w / n, 3) if n else None})
        return out
