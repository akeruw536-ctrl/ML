"""
Builds training data from tick history.

Decision points every STRIDE seconds per index. Each point is labelled for
all 20 holds (1-10 ticks, 1-10 minutes) the way Deriv settles Rise/Fall
(see features.make_labels). Time is split, never shuffled:

    |------------- train 70% -------------|gap|-- calib 15% --|gap|-- test 15% --|

gap = the longest hold (10 minutes) so no label reaches across a boundary.
  train -> base models learn
  calib -> the stacker learns how to combine them, isotonic calibration
  test  -> untouched until the end: the honest score that seeds the 70% gate
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.ml.features import (
    HORIZONS, CrossIndex, FeatureBlock, SymbolContext, bars_from_ticks,
    compute_block, estimate_pip, fit_hmm, horizon_features, make_labels,
)

WARMUP_SECONDS = 5 * 3600          # 240 bars for GARCH + margins before the first point
GAP_SECONDS = 11 * 60


@dataclass
class SymbolData:
    symbol: str
    times: np.ndarray
    prices: np.ndarray
    spacing: float


@dataclass
class SymbolSet:
    symbol: str
    ctx: SymbolContext
    block: FeatureBlock
    y: np.ndarray            # (n, 20) +1 / -1 / 0
    valid: np.ndarray        # (n, 20) bool
    ret: np.ndarray          # (n, 20) log return entry->exit
    nt: np.ndarray           # (20,) hold length in ticks


def fit_context(sd: SymbolData) -> SymbolContext:
    ctx = SymbolContext(sd.symbol, sd.spacing, estimate_pip(sd.prices))
    bars = bars_from_ticks(sd.times, sd.prices)
    br = np.diff(np.log(bars["close"].to_numpy()))
    bs = pd.Series(br).rolling(60).std().to_numpy()
    z = br / bs
    z = z[np.isfinite(z)][-6000:]
    fit = fit_hmm(z, 3)
    if fit is not None:
        ctx.hmm_mu, ctx.hmm_sd, ctx.hmm_A = fit
    return ctx


def decision_points(times: np.ndarray, stride: float, start_after: float) -> np.ndarray:
    grid = np.arange(times[0] + start_after, times[-1], stride)
    idx = np.searchsorted(times, grid, side="right") - 1
    return np.unique(idx[idx >= 0])


def build_symbol(sd: SymbolData, cross: CrossIndex, stride: float, latency: float,
                 ctx: Optional[SymbolContext] = None) -> Optional[SymbolSet]:
    if len(sd.times) < 2000 or sd.times[-1] - sd.times[0] < WARMUP_SECONDS + 3600:
        return None
    ctx = ctx or fit_context(sd)
    idx = decision_points(sd.times, stride, WARMUP_SECONDS)
    block = compute_block(sd.symbol, sd.times, sd.prices, idx, ctx, cross)
    n = len(idx)
    y = np.zeros((n, len(HORIZONS)), np.int8)
    valid = np.zeros((n, len(HORIZONS)), bool)
    ret = np.zeros((n, len(HORIZONS)))
    nt = np.zeros(len(HORIZONS))
    for k, (u, d) in enumerate(HORIZONS):
        yy, vv, rr, _, _ = make_labels(sd.times, sd.prices, idx, u, d, latency)
        y[:, k], valid[:, k], ret[:, k] = yy, vv, rr
        nt[k] = d if u == "t" else 60.0 * d / sd.spacing
    return SymbolSet(sd.symbol, ctx, block, y, valid, ret, nt)


def split_times(sets: List[SymbolSet]) -> Tuple[float, float]:
    t0 = min(s.block.t[0] for s in sets)
    t1 = max(s.block.t[-1] for s in sets)
    span = t1 - t0
    return t0 + 0.70 * span, t0 + 0.85 * span


def split_masks(t: np.ndarray, cut1: float, cut2: float):
    train = t < cut1 - GAP_SECONDS
    calib = (t >= cut1) & (t < cut2 - GAP_SECONDS)
    test = t >= cut2
    return train, calib, test


@dataclass
class Rows:
    """Long format: one row per (decision point, hold)."""
    X: pd.DataFrame                  # state + horizon features
    y: np.ndarray                    # 1 = rise won
    yside: np.ndarray                # +1 / -1 / 0 (tie)
    zret: np.ndarray                 # move over the hold in its own sigma
    symbol: np.ndarray
    hk: np.ndarray                   # horizon index 0..19
    point: np.ndarray                # row in that symbol's block
    t: np.ndarray


def long_rows(sets: List[SymbolSet], masks: Dict[str, np.ndarray], horizons_per_point: Optional[int],
              rng: np.random.Generator, thin_nonoverlap: bool = False) -> Rows:
    parts = []
    for s in sets:
        m = masks[s.symbol]
        pts = np.flatnonzero(m)
        if len(pts) == 0:
            continue
        for k, (u, d) in enumerate(HORIZONS):
            sel = pts[s.valid[pts, k]]
            if horizons_per_point is not None:
                keep = rng.random(len(sel)) < horizons_per_point / len(HORIZONS)
                sel = sel[keep]
            if thin_nonoverlap and len(sel):
                hold = (d * s.ctx.spacing if u == "t" else 60.0 * d) + 2.0
                tt = s.block.t[sel]
                kept, last = [], -1e18
                for i, tv in zip(sel, tt):
                    if tv >= last + hold:
                        kept.append(i)
                        last = tv
                sel = np.asarray(kept, dtype=np.int64)
            if len(sel) == 0:
                continue
            sub = _sub_block(s.block, sel)
            hf = horizon_features(sub, u, d, s.ctx)
            X = pd.concat([s.block.state.iloc[sel].reset_index(drop=True), hf], axis=1)
            sig = np.maximum(np.nan_to_num(s.block.aux["sig"][sel], nan=1e-6), 1e-9)
            z = s.ret[sel, k] / (sig * math.sqrt(max(s.nt[k], 1)))
            parts.append((X, (s.y[sel, k] > 0).astype(np.int8), s.y[sel, k], np.clip(z, -6, 6),
                          np.full(len(sel), s.symbol), np.full(len(sel), k), sel, s.block.t[sel]))
    if not parts:
        return Rows(pd.DataFrame(), *(np.array([]) for _ in range(7)))
    X = pd.concat([p[0].astype(np.float32) for p in parts], ignore_index=True)
    cat = lambda j: np.concatenate([p[j] for p in parts])
    return Rows(X, cat(1), cat(2), cat(3), cat(4), cat(5), cat(6), cat(7))


def _sub_block(b: FeatureBlock, sel: np.ndarray) -> FeatureBlock:
    aux = {}
    for k, v in b.aux.items():
        if k.endswith("_full"):
            aux[k] = v
        elif isinstance(v, dict):
            aux[k] = {q: a[sel] for q, a in v.items()}
        elif isinstance(v, list):
            aux[k] = [a[sel] for a in v]
        else:
            aux[k] = np.asarray(v)[sel]
    return FeatureBlock(b.symbol, b.idx[sel], b.t[sel], b.state.iloc[sel].reset_index(drop=True), aux,
                        b.tick_seq[sel], b.bar_seq[sel], b.shape_t[sel], b.shape_b[sel])
