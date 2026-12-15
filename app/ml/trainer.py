"""
Training pipeline and the live model bundle.

  1. build decision points + labels for every index (dataset.py)
  2. split by time: train | calib | test (gaps between, never shuffled)
  3. every base model learns on TRAIN, predicts CALIB and TEST
  4. STACKER (the duration-aware meta-model) learns on CALIB how much to
     trust each model for each hold: inputs are every model's log-odds,
     the same log-odds split by tick/minute holds, the hold itself (one-hot),
     and the key duration features. Cross-fitted in two time folds so the
     isotonic CALIBRATION after it is fitted on predictions it never trained on.
  5. TEST is scored once, at the end: accuracy, log-loss, a calibration table,
     and the hit rate of predictions at >= 70%. Its non-overlapping
     predictions seed the 70% gate (gate.py).

Live: Bundle.predict() turns one decision point per index into P(rise) and
P(fall) for all 20 holds.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ml.dataset import (
    Rows, SymbolData, SymbolSet, build_symbol, long_rows, split_masks, split_times,
)
from app.ml.features import (
    HORIZON_FEATURES, HORIZONS, CrossIndex, FeatureBlock, SymbolContext,
    horizon_features, horizon_name,
)
from app.ml.models import BaseModel, Prep, all_base_models
from app.ml.vote import FeatureVote

STACK_HFEATS = ["h_mom_match", "h_persist", "h_vr", "h_ou_pull", "h_cycle", "h_drift_z", "h_garch_path"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Stacker:
    """Duration-aware meta-model + isotonic calibration."""

    def __init__(self, names: List[str]):
        self.names = names

    def _design(self, P: np.ndarray, hk: np.ndarray, H: pd.DataFrame) -> np.ndarray:
        L = _logit(P)
        is_t = np.array([HORIZONS[k][0] == "t" for k in hk], dtype=float)[:, None]
        onehot = np.zeros((len(hk), len(HORIZONS)))
        onehot[np.arange(len(hk)), hk] = 1.0
        h = np.nan_to_num(H[STACK_HFEATS].to_numpy(dtype=float))
        h = np.clip(h, -10, 10)
        return np.hstack([L, L * is_t, onehot, h, h * is_t])

    def fit(self, P, hk, H, y, t):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        X = self._design(P, hk, H)
        o = np.argsort(t)
        half = len(o) // 2
        a, b = o[:half], o[half:]
        oof = np.zeros(len(y))
        for fit_ix, pred_ix in ((a, b), (b, a)):
            m = LogisticRegression(C=0.3, max_iter=500).fit(X[fit_ix], y[fit_ix])
            oof[pred_ix] = m.predict_proba(X[pred_ix])[:, 1]
        self.model = LogisticRegression(C=0.3, max_iter=500).fit(X, y)
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof, y)
        self.coef = dict(zip(self.names, self.model.coef_[0][:len(self.names)]))
        return self

    def predict(self, P, hk, H) -> np.ndarray:
        raw = self.model.predict_proba(self._design(P, hk, H))[:, 1]
        return np.clip(self.iso.predict(raw), 0.01, 0.99)


@dataclass
class Bundle:
    model_id: str
    trained_at: float
    contexts: Dict[str, SymbolContext]
    prep: Prep
    models: List[BaseModel]
    stacker: Stacker
    tie: Dict[tuple, float]                       # (symbol, hk) -> tie rate
    report: dict = field(default_factory=dict)
    test_records: List[dict] = field(default_factory=list)
    latency: float = 1.0
    vote: Optional[FeatureVote] = None
    vote_test_records: List[dict] = field(default_factory=list)

    # ----------------------------------------------------------- live use
    def predict(self, blocks: Dict[str, FeatureBlock]) -> pd.DataFrame:
        """One decision point per symbol (block row 0) -> 20 holds each."""
        rows = live_rows(blocks, self.contexts)
        if len(rows.y) == 0:
            return pd.DataFrame()
        P = self._base(rows, blocks)
        H = rows.X[HORIZON_FEATURES]
        p_rise = self.stacker.predict(P, rows.hk, H)
        tie = np.array([self.tie.get((s, int(k)), 0.0) for s, k in zip(rows.symbol, rows.hk)])
        p_fall = np.clip(1 - p_rise - tie, 0, 1)
        out = pd.DataFrame({
            "symbol": rows.symbol, "unit": [HORIZONS[k][0] for k in rows.hk],
            "duration": [HORIZONS[k][1] for k in rows.hk], "hk": rows.hk,
            "p_rise": p_rise, "p_fall": p_fall,
        })
        for j, m in enumerate(self.models):
            out[f"m_{m.name}"] = P[:, j]
        for c in ("h_mom_match", "h_persist", "h_ou_pull", "h_cycle", "h_drift_z"):
            out[c] = H[c].to_numpy()
        vote = getattr(self, "vote", None)
        if vote is not None:
            side, agree, votes = vote.vote(rows.X, rows.hk)
            out["vote_side"] = side
            out["vote_agree"] = agree
            for g, v in votes.items():
                out[f"v_{g}"] = v
        return out

    def _base(self, rows: Rows, blocks) -> np.ndarray:
        P = np.full((len(rows.y), len(self.models)), 0.5)
        for j, m in enumerate(self.models):
            try:
                P[:, j] = m.predict(rows, blocks, self.prep)
            except Exception:  # noqa: BLE001 -- one broken model never stops the rest
                P[:, j] = 0.5
        return np.nan_to_num(P, nan=0.5)


def live_rows(blocks: Dict[str, FeatureBlock], contexts: Dict[str, SymbolContext]) -> Rows:
    parts = []
    for sym, b in blocks.items():
        ctx = contexts.get(sym)
        if ctx is None:
            continue
        for k, (u, d) in enumerate(HORIZONS):
            hf = horizon_features(b, u, d, ctx)
            X = pd.concat([b.state.reset_index(drop=True), hf], axis=1)
            parts.append((X, sym, k, b.t))
    if not parts:
        return Rows(pd.DataFrame(), *(np.array([]) for _ in range(7)))
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    n = len(X)
    sym = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
    hk = np.concatenate([np.full(len(p[0]), p[2]) for p in parts])
    t = np.concatenate([p[3] for p in parts])
    point = np.zeros(n, dtype=np.int64)
    return Rows(X, np.zeros(n, np.int8), np.zeros(n, np.int8), np.zeros(n), sym, hk, point, t)


def train_bundle(data: List[SymbolData], stride: float = 15.0, latency: float = 1.0,
                 use_deep: bool = True, log: Callable[[str], None] = print, seed: int = 0) -> Optional[Bundle]:
    t_start = time.time()
    rng = np.random.default_rng(seed)
    cross = CrossIndex()
    for sd in data:
        cross.set(sd.symbol, sd.times, sd.prices)
    sets: List[SymbolSet] = []
    for sd in data:
        s = build_symbol(sd, cross, stride, latency)
        if s is not None:
            sets.append(s)
            log(f"  {sd.symbol}: {len(s.block.idx):,} decision points, pip {s.ctx.pip:g}, "
                f"{len(sd.times):,} ticks over {(sd.times[-1] - sd.times[0]) / 3600:.1f}h")
        else:
            log(f"  {sd.symbol}: not enough history yet -- left out of this training")
    if not sets:
        return None
    cut1, cut2 = split_times(sets)
    masks = {k: {} for k in ("train", "calib", "test")}
    for s in sets:
        tr, ca, te = split_masks(s.block.t, cut1, cut2)
        masks["train"][s.symbol], masks["calib"][s.symbol], masks["test"][s.symbol] = tr, ca, te
    blocks = {s.symbol: s.block for s in sets}
    R_tr = long_rows(sets, masks["train"], 4, rng)
    R_ca = long_rows(sets, masks["calib"], 6, rng)
    R_te = long_rows(sets, masks["test"], None, rng, thin_nonoverlap=True)
    log(f"  rows: train {len(R_tr.y):,} | calib {len(R_ca.y):,} | test {len(R_te.y):,} (non-overlapping) "
        f"| {R_tr.X.shape[1]} features")
    if len(R_tr.y) < 2000 or len(R_ca.y) < 500:
        log("  too few rows to train")
        return None

    prep = Prep().fit(R_tr.X)
    models = all_base_models(use_deep)
    P_ca = np.full((len(R_ca.y), len(models)), 0.5)
    P_te = np.full((len(R_te.y), len(models)), 0.5)
    kept: List[BaseModel] = []
    report_models = {}
    for m in models:
        t0 = time.time()
        try:
            m.fit(R_tr, blocks, prep, rng)
            pc = m.predict(R_ca, blocks, prep)
            pt = m.predict(R_te, blocks, prep) if len(R_te.y) else np.array([])
        except Exception as exc:  # noqa: BLE001
            log(f"  {m.name}: FAILED ({exc!r}) -- left out")
            continue
        j = len(kept)
        kept.append(m)
        P_ca[:, j] = pc
        if len(R_te.y):
            P_te[:, j] = pt
        acc = float(np.mean((pc > 0.5) == (R_ca.y == 1)))
        report_models[m.name] = {"calib_acc": round(acc, 4), "calib_logloss": round(_ll(pc, R_ca.y), 4),
                                 "seconds": round(time.time() - t0, 1)}
        log(f"  {m.name:9s} calib accuracy {acc:.3f}  log-loss {_ll(pc, R_ca.y):.4f}  ({time.time() - t0:.0f}s)")
    P_ca, P_te = P_ca[:, :len(kept)], P_te[:, :len(kept)]
    stacker = Stacker([m.name for m in kept]).fit(P_ca, R_ca.hk, R_ca.X[HORIZON_FEATURES], R_ca.y, R_ca.t)

    tie = {}
    for s in sets:
        tr = masks["train"][s.symbol]
        for k in range(len(HORIZONS)):
            v = s.valid[tr, k]
            tie[(s.symbol, k)] = float(np.mean(s.y[tr, k][v] == 0)) if v.any() else 0.0

    bundle = Bundle(uuid.uuid4().hex[:10], time.time(), {s.symbol: s.ctx for s in sets}, prep, kept,
                    stacker, tie, latency=latency)
    try:
        bundle.vote = FeatureVote().fit(R_tr.X, R_tr.y, R_tr.hk)
    except Exception as exc:  # noqa: BLE001
        log(f"  feature vote: FAILED ({exc!r}) -- vote rule off for this model")
    # ---------------------------------------------------------- honest test
    report = {"models": report_models, "rows": {"train": int(len(R_tr.y)), "calib": int(len(R_ca.y)),
                                                 "test": int(len(R_te.y))}}
    if len(R_te.y):
        pr = stacker.predict(P_te, R_te.hk, R_te.X[HORIZON_FEATURES])
        tie_v = np.array([tie.get((s, int(k)), 0.0) for s, k in zip(R_te.symbol, R_te.hk)])
        pf = np.clip(1 - pr - tie_v, 0, 1)
        side = np.where(pr >= pf, 1, -1)
        p_side = np.where(side == 1, pr, pf)
        won = R_te.yside == side
        report["test"] = test_report(p_side, won, R_te.hk)
        for i in range(len(pr)):
            bundle.test_records.append({
                "symbol": str(R_te.symbol[i]), "unit": HORIZONS[R_te.hk[i]][0],
                "duration": HORIZONS[R_te.hk[i]][1], "side": "RISE" if side[i] == 1 else "FALL",
                "p_side": float(p_side[i]), "won": bool(won[i]), "t": float(R_te.t[i]), "source": "test",
            })
        tr_ = report["test"]
        log(f"  TEST (never seen): {tr_['n']:,} predictions | accuracy {tr_['accuracy']:.3f} "
            f"| at >=70%: {tr_['n_70']} predictions, won {tr_['hit_70'] if tr_['hit_70'] is not None else '-'}")
    if bundle.vote is not None and len(R_te.y):
        vside, vagree, _ = bundle.vote.vote(R_te.X, R_te.hk)
        spacing = {sym: c.spacing for sym, c in bundle.contexts.items()}
        keep = independent_vote_calls(R_te, vside, vagree, spacing)
        for i in keep:
            bundle.vote_test_records.append({
                "symbol": str(R_te.symbol[i]), "unit": HORIZONS[R_te.hk[i]][0], "duration": HORIZONS[R_te.hk[i]][1],
                "side": "RISE" if vside[i] > 0 else "FALL", "p_side": float(vagree[i]),
                "won": bool(R_te.yside[i] == vside[i]), "t": float(R_te.t[i]), "source": "test"})
        vt = []
        for a_min in (0.375, 0.5, 0.625, 0.75, 0.875):
            ks = [i for i in independent_vote_calls(R_te, vside, vagree, spacing, a_min)]
            vt.append({"agreement": a_min, "n": len(ks),
                       "won": round(float(np.mean(R_te.yside[ks] == vside[ks])), 4) if ks else None})
        report["vote_test"] = vt
        report["vote_groups"] = {f"{g}|{u}": round(r, 4) for (g, u), r in bundle.vote.corr.items()}
        log("  FEATURE VOTE on TEST: " + " | ".join(
            f">={v['agreement']:.0%}: {v['n']} calls won {v['won'] if v['won'] is not None else '-'}" for v in vt))
    report["stacker_weights"] = {k: round(float(v), 3) for k, v in stacker.coef.items()}
    report["seconds"] = round(time.time() - t_start, 1)
    bundle.report = report
    return bundle


def independent_vote_calls(R: Rows, vside, vagree, spacing: Dict[str, float], a_min: float = 0.0) -> List[int]:
    """The vote rule's calls as it would actually take them: per index, at each
    decision moment only the strongest hold (holds of one index at one moment
    are near-copies of each other), and the next call only after the previous
    one has expired. These are independent results -- the only honest evidence."""
    out: List[int] = []
    ok = np.flatnonzero((np.asarray(vside) != 0) & (np.asarray(vagree) >= a_min - 1e-9))
    if len(ok) == 0:
        return out
    df = pd.DataFrame({"i": ok, "s": R.symbol[ok], "t": R.t[ok], "a": np.asarray(vagree)[ok]})
    df = df.sort_values(["s", "t", "a"], ascending=[True, True, False]).drop_duplicates(["s", "t"])
    for sym, g in df.groupby("s"):
        free_at = -1e18
        for i, t in zip(g["i"].to_numpy(), g["t"].to_numpy()):
            if t < free_at:
                continue
            u, d = HORIZONS[int(R.hk[i])]
            hold = d * spacing.get(sym, 1.0) if u == "t" else 60.0 * d
            free_at = t + hold + 2.0
            out.append(int(i))
    return sorted(out)


def _ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def test_report(p_side: np.ndarray, won: np.ndarray, hk: np.ndarray) -> dict:
    bins = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.01]
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p_side >= lo) & (p_side < hi)
        if m.any():
            table.append({"p": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()),
                          "predicted": round(float(p_side[m].mean()), 3), "won": round(float(won[m].mean()), 3)})
    m70 = p_side >= 0.70
    per_h = {}
    for k in np.unique(hk):
        mm = hk == k
        per_h[horizon_name(*HORIZONS[k])] = {"n": int(mm.sum()), "accuracy": round(float(won[mm].mean()), 4),
                                             "n_70": int((mm & m70).sum())}
    return {"n": int(len(won)), "accuracy": round(float(won.mean()), 4), "calibration": table,
            "n_70": int(m70.sum()), "hit_70": round(float(won[m70].mean()), 4) if m70.any() else None,
            "by_hold": per_h}


def train_job(data: List[SymbolData], stride: float, latency: float, use_deep: bool) -> Optional[Bundle]:
    """Entry point for the training process (runs outside the bot's event loop)."""
    import datetime
    import os
    import sys
    try:
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    except Exception:  # noqa: BLE001
        pass

    def log(msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{ts} | INFO     | TRAINING | {msg}", flush=True, file=sys.stdout)

    return train_bundle(data, stride=stride, latency=latency, use_deep=use_deep, log=log)


def save_bundle(bundle: Bundle, path: str) -> None:
    import os
    import pickle
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_bundle(path: str) -> Optional[Bundle]:
    import os
    import pickle
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:  # noqa: BLE001 -- a corrupt or incompatible file just means: retrain
        return None
