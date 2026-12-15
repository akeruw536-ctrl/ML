"""
Feature engineering for the ML signal layer.

ONE code path for training and live: every feature is computed vectorised
over a price series and read at the decision points. Live, the same
functions run over the recent tail of the tick buffer and the last row is
used. Every window is finite (no long-memory EWMs), so the tail gives the
same numbers the full history would -- tests/test_ml_features.py checks it.

Inputs per symbol: tick times (epoch seconds) and prices. Everything is
expressed in the market's own volatility units, so one model can learn
across all ten indices (a 1-sigma move means the same thing on R_10 and on
1HZ100V).

Three groups:

STATE features (what the market looks like now) -- ~100
  tick scale      momentum over 1..100 ticks, volatility ratios, vol of vol,
                  skew/kurtosis, autocorrelation lags 1-5, variance ratios,
                  Hurst, run length, up-tick share, sign entropy, distance
                  to / time since the recent high & low, EMA spreads and
                  slope, z vs moving averages, RSI, stochastic, CCI,
                  Bollinger %b, MACD, last digit, dominant cycle (FFT)
  minute scale    bar momentum 1..60 minutes, Parkinson & Garman-Klass vol,
                  GARCH(1,1) vol ratio, ADX, RSI, MACD, %b, stochastic, CCI,
                  autocorrelation, variance ratio, Dickey-Fuller t and OU
                  half-life (mean reversion), candlestick patterns, distance
                  to the hour's high/low, HMM regime probabilities
  cross-index     how the other volatility indices moved over 1 and 5
                  minutes, this index relative to them, rolling correlation
  calendar/symbol hour and weekday (cyclic), volatility class, 1s/2s ticks

DURATION features (one row per candidate hold) -- see horizon_features()
  how this market's behaviour projects over exactly that hold: momentum
  measured over a lookback equal to the hold, autocorrelation carried into
  the hold, variance ratio at the hold, OU pull expected within the hold,
  cycle phase advance over the hold, GARCH volatility path over the hold,
  drift-to-noise over the hold, tie risk (pip vs expected move).

SEQUENCES for the LSTM / CNN and SHAPES for pattern matching.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

TICK_TAIL = 2400          # ticks needed live (longest window 1000 + margins)
BAR_TAIL = 420            # 1-minute bars needed live
MIN_TICKS = 1200
MIN_BARS = 130
TICK_SEQ = 64             # LSTM/CNN tick sequence
BAR_SEQ = 30              # LSTM/CNN bar sequence
SHAPE_TICKS = 30          # pattern-matching shapes
SHAPE_BARS = 20
FFT_N = 128

HORIZONS: List[tuple] = [("t", d) for d in range(1, 11)] + [("m", d) for d in range(1, 11)]


def horizon_name(unit: str, d: int) -> str:
    return f"{d}{unit}"


# ----------------------------------------------------------------- symbols
VOL_CLASS = {"R_10": 10, "R_25": 25, "R_50": 50, "R_75": 75, "R_100": 100,
             "1HZ10V": 10, "1HZ25V": 25, "1HZ50V": 50, "1HZ75V": 75, "1HZ100V": 100}


def symbol_static(symbol: str, spacing: float) -> Dict[str, float]:
    v = VOL_CLASS.get(symbol, 50)
    return {"sym_vol_class": v / 100.0, "sym_is_1s": 1.0 if spacing < 1.5 else 0.0}


def estimate_pip(prices: np.ndarray) -> float:
    d = np.abs(np.diff(np.asarray(prices, dtype=float)))
    d = d[d > 0]
    if len(d) == 0:
        return 0.01
    m = float(np.quantile(d, 0.001))
    dec = int(round(-math.log10(max(m, 1e-9))))
    # smallest observed step is a multiple of the pip; snap to a power of ten
    for k in range(max(dec, 0), max(dec, 0) + 3):
        pip = 10.0 ** -k
        if np.all(np.abs(d[:2000] / pip - np.round(d[:2000] / pip)) < 1e-3):
            return pip
    return 10.0 ** -max(dec, 0)


# ------------------------------------------------------------ fitted bits
@dataclass
class SymbolContext:
    """Per-symbol pieces fitted at training time and reused live."""
    symbol: str
    spacing: float = 1.0
    pip: float = 0.01
    hmm_mu: Optional[np.ndarray] = None
    hmm_sd: Optional[np.ndarray] = None
    hmm_A: Optional[np.ndarray] = None


def fit_hmm(x: np.ndarray, k: int = 3, iters: int = 25):
    """Gaussian HMM by Baum-Welch (scaled forward-backward); states sorted by mean."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 200:
        return None
    mu = np.quantile(x, np.linspace(0.15, 0.85, k))
    sd = np.full(k, x.std() + 1e-12) * np.linspace(0.7, 1.3, k)
    A = np.full((k, k), 0.03 / (k - 1)) + np.eye(k) * (0.97 - 0.03 / (k - 1))
    pi = np.full(k, 1.0 / k)
    for _ in range(iters):
        z = (x[:, None] - mu) / sd
        B = np.exp(-0.5 * z * z) / sd + 1e-300
        alpha = np.zeros((n, k)); c = np.zeros(n)
        alpha[0] = pi * B[0]; c[0] = alpha[0].sum(); alpha[0] /= c[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum(); alpha[t] = a / c[t]
        beta = np.ones((n, k))
        for t in range(n - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        g = alpha * beta; g /= g.sum(1, keepdims=True)
        xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
        pi = g[0]
        A = xi.sum(0); A /= A.sum(1, keepdims=True)
        w = g.sum(0) + 1e-12
        mu = (g * x[:, None]).sum(0) / w
        sd = np.sqrt((g * (x[:, None] - mu) ** 2).sum(0) / w) + 1e-12
    o = np.argsort(mu)
    return mu[o], sd[o], A[np.ix_(o, o)]


def hmm_filter(x: np.ndarray, mu, sd, A) -> np.ndarray:
    """Filtered (causal) state probabilities for each step."""
    k = len(mu)
    n = len(x)
    out = np.full((n, k), 1.0 / k)
    p = np.full(k, 1.0 / k)
    for t in range(n):
        if not np.isfinite(x[t]):
            out[t] = p
            continue
        z = (x[t] - mu) / sd
        b = np.exp(-0.5 * z * z) / sd + 1e-300
        p = (p @ A) * b
        s = p.sum()
        p = p / s if s > 0 else np.full(k, 1.0 / k)
        out[t] = p
    return out


# ----------------------------------------------------------------- helpers
def _safe(a):
    a = np.asarray(a, dtype=float)
    a[~np.isfinite(a)] = 0.0
    return a


def _rsi(x: pd.Series, n: int) -> pd.Series:
    d = x.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def bars_from_ticks(times: np.ndarray, prices: np.ndarray) -> pd.DataFrame:
    """1-minute OHLC bars, indexed by minute number (epoch // 60)."""
    m = (np.asarray(times) // 60).astype(np.int64)
    df = pd.DataFrame({"m": m, "p": prices})
    g = df.groupby("m")["p"]
    bars = pd.DataFrame({"open": g.first(), "high": g.max(), "low": g.min(), "close": g.last()})
    full = np.arange(bars.index.min(), bars.index.max() + 1)
    bars = bars.reindex(full)
    bars["close"] = bars["close"].ffill()
    for c in ("open", "high", "low"):
        bars[c] = bars[c].fillna(bars["close"])
    return bars


# ----------------------------------------------------------- tick features
def tick_frame(prices: np.ndarray, pip: float) -> pd.DataFrame:
    p = pd.Series(np.asarray(prices, dtype=float))
    lp = np.log(p)
    r = lp.diff()
    sig = r.rolling(300).std().clip(lower=1e-9)
    f = {}
    for k in (1, 2, 3, 5, 10, 20, 50, 100):
        f[f"t_mom_{k}"] = (lp - lp.shift(k)) / (sig * math.sqrt(k))
    vol1000 = r.rolling(1000).std().clip(lower=1e-9)
    for w in (10, 30, 100, 300):
        f[f"t_vol_{w}"] = np.log(r.rolling(w).std().clip(lower=1e-12) / vol1000)
    v30 = r.rolling(30).std()
    f["t_volvol"] = v30.rolling(300).std() / v30.rolling(300).mean().clip(lower=1e-12)
    f["t_skew"] = r.rolling(100).skew()
    f["t_kurt"] = r.rolling(100).kurt()
    for j in range(1, 6):
        f[f"t_acf_{j}"] = r.rolling(200).corr(r.shift(j))
    var1 = r.rolling(300).var().clip(lower=1e-18)
    for q in range(2, 11):
        f[f"_t_vr_{q}"] = (lp - lp.shift(q)).rolling(300).var() / (q * var1)
    f["t_vr_5"] = f["_t_vr_5"]
    f["t_vr_10"] = f["_t_vr_10"]
    f["t_hurst"] = 0.5 + np.log(f["_t_vr_10"].clip(lower=1e-3)) / (2 * math.log(10))
    s = np.sign(r.fillna(0.0))
    grp = (s != s.shift()).cumsum()
    f["t_run"] = (s.groupby(grp).cumcount() + 1) * s / 10.0
    up = (r > 0).astype(float)
    for w in (10, 50):
        f[f"t_up_{w}"] = up.rolling(w).mean() - 0.5
    q20 = up.rolling(20).mean().clip(1e-6, 1 - 1e-6)
    f["t_entropy"] = -(q20 * np.log2(q20) + (1 - q20) * np.log2(1 - q20))
    for w in (50, 200):
        f[f"t_dmax_{w}"] = (lp.rolling(w).max() - lp) / (sig * math.sqrt(w))
        f[f"t_dmin_{w}"] = (lp - lp.rolling(w).min()) / (sig * math.sqrt(w))
    e5, e20, e100 = (lp.rolling(5).mean(), _ema_w(lp, 20), _ema_w(lp, 100))
    f["t_ema_5_20"] = (e5 - e20) / (sig * math.sqrt(10))
    f["t_ema_20_100"] = (e20 - e100) / (sig * math.sqrt(50))
    f["t_ema_slope"] = (e20 - e20.shift(5)) / (sig * math.sqrt(5))
    for w in (20, 100):
        f[f"t_z_{w}"] = (lp - lp.rolling(w).mean()) / lp.rolling(w).std().clip(lower=1e-12)
    f["t_rsi"] = (_rsi(p, 14) - 50) / 50
    lo14, hi14 = p.rolling(14).min(), p.rolling(14).max()
    f["t_stoch"] = (p - lo14) / (hi14 - lo14).replace(0, np.nan) - 0.5
    sma20 = p.rolling(20).mean()
    mad = (p - sma20).abs().rolling(20).mean()
    f["t_cci"] = (p - sma20) / (0.015 * mad.replace(0, np.nan)) / 100
    sd20 = p.rolling(20).std()
    f["t_bb"] = (p - sma20) / (2 * sd20.replace(0, np.nan))
    macd = _ema_w(lp, 12) - _ema_w(lp, 26)
    f["t_macd"] = (macd - _ema_w(macd, 9)) / sig
    digit = np.round(p / pip).astype("int64") % 10
    f["t_digit"] = digit / 9.0
    f["_sig"] = sig
    f["_lp"] = lp
    f["_r"] = r
    return pd.DataFrame(f)


def _ema_w(x: pd.Series, span: int) -> pd.Series:
    """EMA over a finite window of 4*span values (reproducible from a tail)."""
    n = 4 * span
    w = (1 - 2 / (span + 1)) ** np.arange(n)          # w[0] = newest
    w = w / w.sum()
    v = x.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        vv = np.nan_to_num(v)
        conv = np.convolve(vv, w, mode="valid")         # conv[k] = sum w[j] * v[k+n-1-j]
        out[n - 1:] = conv
        bad = pd.Series(np.isnan(v)).rolling(n).max().to_numpy() > 0
        out[bad] = np.nan
    return pd.Series(out, index=x.index)


def tick_point_features(tf: pd.DataFrame, idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Features only needed at the decision points (expensive windows)."""
    lp = tf["_lp"].to_numpy()
    r = np.nan_to_num(tf["_r"].to_numpy())
    out = {}
    w = 200
    pad = np.concatenate([np.full(w, np.nan), lp])
    win = sliding_window_view(pad, w)[idx + 1]        # window ending at idx
    win = np.where(np.isnan(win), -np.inf, win)
    out["t_since_max"] = (w - 1 - np.argmax(win, axis=1)) / w
    win2 = np.where(np.isinf(win), np.inf, win)
    out["t_since_min"] = (w - 1 - np.argmin(win2, axis=1)) / w
    padr = np.concatenate([np.zeros(FFT_N), r])
    seg = sliding_window_view(padr, FFT_N)[idx + 1]
    seg = seg - seg.mean(1, keepdims=True)
    spec = np.fft.rfft(seg * np.hanning(FFT_N), axis=1)
    pw = np.abs(spec[:, 1:]) ** 2
    k = np.argmax(pw, axis=1)
    tot = pw.sum(1) + 1e-30
    out["t_fft_share"] = pw[np.arange(len(k)), k] / tot
    period = FFT_N / (k + 1)
    out["t_fft_period"] = np.log(period)
    phase = np.angle(spec[np.arange(len(k)), k + 1])
    out["_fft_period"] = period
    out["_fft_phase"] = phase
    return out


# ------------------------------------------------------------ bar features
def bar_frame(bars: pd.DataFrame, ctx: SymbolContext) -> pd.DataFrame:
    o, h, l, c = (bars[k] for k in ("open", "high", "low", "close"))
    lc = np.log(c)
    br = lc.diff()
    bs = br.rolling(60).std().clip(lower=1e-9)
    f = {}
    for k in (1, 2, 3, 5, 10, 15, 30, 60):
        f[f"b_mom_{k}"] = (lc - lc.shift(k)) / (bs * math.sqrt(k))
    hl2 = np.log(h / l) ** 2
    park = lambda w: np.sqrt(hl2.rolling(w).mean() / (4 * math.log(2)))
    f["b_park_5"] = np.log(park(5).clip(lower=1e-12) / bs)
    f["b_park_20"] = np.log(park(20).clip(lower=1e-12) / bs)
    gk = 0.5 * hl2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
    f["b_gk_20"] = np.log(np.sqrt(gk.rolling(20).mean().clip(lower=1e-18)) / bs)
    # GARCH(1,1), variance targeted to the 240-bar mean (finite memory)
    a, b = 0.06, 0.92
    r2 = (br ** 2).to_numpy()
    vl = (br ** 2).rolling(240).mean().to_numpy()
    hh = np.full(len(r2), np.nan)
    hcur = np.nan
    for t in range(len(r2)):
        if not np.isfinite(vl[t]) or not np.isfinite(r2[t]):
            hcur = np.nan
            continue
        if not np.isfinite(hcur):
            hcur = vl[t]
        hcur = (1 - a - b) * vl[t] + a * r2[t] + b * hcur
        hh[t] = hcur
    f["b_garch"] = 0.5 * np.log(np.maximum(hh, 1e-24) / np.maximum(vl, 1e-24))
    f["_garch_h"] = hh
    f["_garch_vl"] = vl
    # ADX(14)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)
    pdi = 100 * pd.Series(pdm, index=bars.index).rolling(14).mean() / atr
    mdi = 100 * pd.Series(mdm, index=bars.index).rolling(14).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    f["b_adx"] = dx.rolling(14).mean() / 100
    f["b_di"] = (pdi - mdi) / 100
    f["b_rsi"] = (_rsi(c, 14) - 50) / 50
    macd = _ema_w(lc, 12) - _ema_w(lc, 26)
    f["b_macd"] = (macd - _ema_w(macd, 9)) / bs
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["b_bb"] = (c - sma20) / (2 * sd20.replace(0, np.nan))
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    f["b_stoch"] = (c - lo14) / (hi14 - lo14).replace(0, np.nan) - 0.5
    tp = (h + l + c) / 3
    tps = tp.rolling(20).mean()
    f["b_cci"] = (tp - tps) / (0.015 * (tp - tps).abs().rolling(20).mean().replace(0, np.nan)) / 100
    for j in (1, 2, 3):
        f[f"b_acf_{j}"] = br.rolling(60).corr(br.shift(j))
    var1 = br.rolling(120).var().clip(lower=1e-18)
    for q in range(2, 11):
        f[f"_b_vr_{q}"] = (lc - lc.shift(q)).rolling(120).var() / (q * var1)
    f["b_vr_5"] = f["_b_vr_5"]
    # Dickey-Fuller / OU over 120 bars by rolling moments
    n = 120
    x = lc.shift(1)
    dxs = lc.diff()
    mx, my = x.rolling(n).mean(), dxs.rolling(n).mean()
    vx = (x * x).rolling(n).mean() - mx * mx
    cxy = (x * dxs).rolling(n).mean() - mx * my
    vy = (dxs * dxs).rolling(n).mean() - my * my
    beta = cxy / vx.replace(0, np.nan)
    resid = (vy - beta * cxy).clip(lower=1e-24) * n / (n - 2)
    se = np.sqrt(resid / (n * vx.replace(0, np.nan)))
    f["b_df_t"] = beta / se
    bneg = beta.where((beta < 0) & (beta > -1))
    hl = math.log(2) / -np.log1p(bneg)
    f["b_ou_hl"] = np.log(hl.fillna(10000.0).clip(upper=10000.0))
    f["_ou_hl"] = hl.fillna(np.inf)
    f["b_ou_gap"] = (lc - lc.rolling(n).mean()) / lc.rolling(n).std().replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)
    body = (c - o) / rng
    f["b_body"] = body
    f["b_uwick"] = (h - np.maximum(o, c)) / rng
    f["b_lwick"] = (np.minimum(o, c) - l) / rng
    prev_body = (c.shift() - o.shift())
    f["b_engulf"] = np.where((np.sign(c - o) != np.sign(prev_body)) & ((c - o).abs() > prev_body.abs()),
                             np.sign(c - o), 0.0)
    f["b_doji"] = (body.abs() < 0.1).astype(float)
    sgn = np.sign(c - o)
    f["b_three"] = np.where((sgn == sgn.shift()) & (sgn == sgn.shift(2)), sgn, 0.0)
    f["b_dhi_60"] = (h.rolling(60).max() - c) / (bs * c * math.sqrt(60))
    f["b_dlo_60"] = (c - l.rolling(60).min()) / (bs * c * math.sqrt(60))
    if ctx.hmm_mu is not None:
        z = (br / bs).to_numpy()
        pr = hmm_filter(z, ctx.hmm_mu, ctx.hmm_sd, ctx.hmm_A)
        for j in range(pr.shape[1]):
            f[f"b_hmm_{j}"] = pr[:, j]
    else:
        for j in range(3):
            f[f"b_hmm_{j}"] = np.full(len(bars), 1 / 3)
    f["_bs"] = bs
    f["_bret_z"] = br / bs
    f["_brange_z"] = np.log(h / l) / bs
    f["_bbody_z"] = np.log(c / o) / bs
    return pd.DataFrame(f, index=bars.index)


# -------------------------------------------------------------- cross-index
class CrossIndex:
    """Normalised moves of every index at arbitrary times."""

    def __init__(self):
        self.series: Dict[str, tuple] = {}

    def set(self, symbol: str, times: np.ndarray, prices: np.ndarray):
        lp = np.log(np.asarray(prices, dtype=float))
        r = np.diff(lp)
        sd = float(np.std(r[-5000:])) if len(r) > 10 else 1e-4
        sp = float(np.median(np.diff(times[-500:]))) if len(times) > 2 else 1.0
        self.series[symbol] = (np.asarray(times, dtype=float), lp, max(sd, 1e-9), max(sp, 0.5))

    def zmove(self, symbol: str, t: np.ndarray, lag: float) -> np.ndarray:
        times, lp, sd, sp = self.series[symbol]
        i1 = np.searchsorted(times, t, side="right") - 1
        i0 = np.searchsorted(times, t - lag, side="right") - 1
        ok = (i0 >= 0) & (i1 >= 0)
        out = np.full(len(t), np.nan)
        out[ok] = (lp[i1[ok]] - lp[i0[ok]]) / (sd * math.sqrt(lag / sp))
        stale = ok & (t - times[np.clip(i1, 0, None)] > 30)
        out[stale] = np.nan
        return out

    def features(self, symbol: str, t: np.ndarray) -> Dict[str, np.ndarray]:
        others = [s for s in self.series if s != symbol]
        out = {}
        for lag, name in ((60, "60"), (300, "300")):
            own = self.zmove(symbol, t, lag) if symbol in self.series else np.full(len(t), np.nan)
            if others:
                m = np.nanmean(np.vstack([self.zmove(s, t, lag) for s in others]), axis=0) \
                    if len(others) > 1 else self.zmove(others[0], t, lag)
            else:
                m = np.zeros(len(t))
            out[f"x_basket_{name}"] = m
            out[f"x_rel_{name}"] = own - m
        if others and symbol in self.series:
            # correlation of own 1-min moves with the basket over the last 30 minutes
            lags = np.arange(30)
            ownm = np.vstack([self.zmove(symbol, t - 60 * k, 60) for k in lags])
            bm = np.nanmean(np.stack([np.vstack([self.zmove(s, t - 60 * k, 60) for k in lags])
                                      for s in others]), axis=0)
            a = ownm - np.nanmean(ownm, 0)
            b = bm - np.nanmean(bm, 0)
            out["x_corr"] = np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0) + 1e-12)
        else:
            out["x_corr"] = np.zeros(len(t))
        return out


# ---------------------------------------------------------- assembly
STATE_DROP_PREFIX = "_"


@dataclass
class FeatureBlock:
    """Everything the models need at a set of decision points."""
    symbol: str
    idx: np.ndarray                     # tick index of each decision point
    t: np.ndarray                       # decision time
    state: pd.DataFrame                 # state features (model inputs)
    aux: Dict[str, np.ndarray]          # helpers for horizon features / labels
    tick_seq: np.ndarray                # (n, TICK_SEQ)
    bar_seq: np.ndarray                 # (n, BAR_SEQ, 3)
    shape_t: np.ndarray                 # (n, SHAPE_TICKS)
    shape_b: np.ndarray                 # (n, SHAPE_BARS)


def compute_block(symbol: str, times: np.ndarray, prices: np.ndarray, idx: np.ndarray,
                  ctx: SymbolContext, cross: Optional[CrossIndex] = None,
                  bars: Optional[pd.DataFrame] = None) -> FeatureBlock:
    """`bars` lets live code pass 1-minute bars built from a longer stretch of
    ticks than the tick tail it computes tick features on."""
    times = np.asarray(times, dtype=float)
    prices = np.asarray(prices, dtype=float)
    idx = np.asarray(idx, dtype=np.int64)
    tf = tick_frame(prices, ctx.pip)
    t = times[idx]
    st: Dict[str, np.ndarray] = {}
    for c in tf.columns:
        if not c.startswith("_"):
            st[c] = tf[c].to_numpy()[idx]
    pt = tick_point_features(tf, idx)
    for k, v in pt.items():
        if not k.startswith("_"):
            st[k] = v
    if bars is None:
        bars = bars_from_ticks(times, prices)
    bf = bar_frame(bars, ctx)
    # last COMPLETED bar before each decision time
    bm = (t // 60).astype(np.int64) - 1
    bpos = np.searchsorted(bf.index.to_numpy(), bm, side="right") - 1
    bpos_ok = bpos >= 0
    bpos_c = np.clip(bpos, 0, None)
    for c in bf.columns:
        if not c.startswith("_"):
            v = bf[c].to_numpy(dtype=float)[bpos_c]
            v[~bpos_ok] = np.nan
            st[c] = v
    st["b_secs"] = (t % 60) / 60.0
    if cross is not None:
        for k, v in cross.features(symbol, t).items():
            st[k] = v
    else:
        for k in ("x_basket_60", "x_rel_60", "x_basket_300", "x_rel_300", "x_corr"):
            st[k] = np.zeros(len(t))
    hr = (t % 86400) / 3600.0
    dow = ((t // 86400) + 4) % 7
    st["c_hour_sin"], st["c_hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    st["c_dow_sin"], st["c_dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    for k, v in symbol_static(symbol, ctx.spacing).items():
        st[k] = np.full(len(t), v)
    state = pd.DataFrame(st)
    state = state.replace([np.inf, -np.inf], np.nan).clip(-50, 50).astype(np.float32)

    aux = {
        "sig": tf["_sig"].to_numpy()[idx],
        "lp_full": np.array(tf["_lp"].to_numpy(), dtype=float, copy=True),
        "tvr": {q: tf[f"_t_vr_{q}"].to_numpy()[idx] for q in range(2, 11)},
        "bvr": {q: _at(bf[f"_b_vr_{q}"].to_numpy(), bpos) for q in range(2, 11)},
        "acf": [st[f"t_acf_{j}"] for j in range(1, 6)],
        "bacf": [st[f"b_acf_{j}"] for j in (1, 2, 3)],
        "ou_hl": _at(bf["_ou_hl"].to_numpy(), bpos, fill=np.inf),
        "ou_gap": st["b_ou_gap"],
        "fft_period": pt["_fft_period"], "fft_phase": pt["_fft_phase"],
        "garch_h": _at(bf["_garch_h"].to_numpy(), bpos), "garch_vl": _at(bf["_garch_vl"].to_numpy(), bpos),
        "bs": _at(bf["_bs"].to_numpy(), bpos),
        "mom100": st["t_mom_100"],
        "rz_full": np.array(np.nan_to_num((tf["_r"] / tf["_sig"]).to_numpy()), dtype=np.float32),
        "bz_full": np.array(np.nan_to_num(bf["_bret_z"].to_numpy()), dtype=float, copy=True),
        "bpos": bpos,
        "bmom10": st["b_mom_10"],
    }

    # sequences
    rz = (tf["_r"] / tf["_sig"]).to_numpy()
    padr = np.concatenate([np.zeros(TICK_SEQ), np.nan_to_num(rz)])
    tick_seq = sliding_window_view(padr, TICK_SEQ)[idx + 1].astype(np.float32)
    bz = np.nan_to_num(np.vstack([bf["_bret_z"].to_numpy(), bf["_brange_z"].to_numpy(),
                                  bf["_bbody_z"].to_numpy()]).T)
    bpad = np.concatenate([np.zeros((BAR_SEQ, 3)), bz])
    bwin = sliding_window_view(bpad, (BAR_SEQ, 3))[:, 0]           # (nbars+1, BAR_SEQ, 3)
    bar_seq = bwin[np.clip(bpos + 1, 0, len(bwin) - 1)].astype(np.float32)
    bar_seq[~bpos_ok] = 0.0
    tick_seq = np.clip(tick_seq, -8, 8)
    bar_seq = np.clip(bar_seq, -8, 8)
    shape_t = np.cumsum(tick_seq[:, -SHAPE_TICKS:], axis=1) / math.sqrt(SHAPE_TICKS)
    shape_b = np.cumsum(bar_seq[:, -SHAPE_BARS:, 0], axis=1) / math.sqrt(SHAPE_BARS)
    return FeatureBlock(symbol, idx, t, state, aux, tick_seq, bar_seq, shape_t, shape_b)


def _at(arr: np.ndarray, pos: np.ndarray, fill=np.nan) -> np.ndarray:
    out = np.asarray(arr, dtype=float)[np.clip(pos, 0, None)]
    out[pos < 0] = fill
    return out


# -------------------------------------------------------- duration features
HORIZON_FEATURES = [
    "h_is_tick", "h_d", "h_log_secs", "h_mom_match", "h_persist", "h_vr", "h_ou_pull",
    "h_ou_ratio", "h_cycle", "h_cycle_ratio", "h_garch_path", "h_drift_z", "h_tie_risk",
]


def horizon_features(block: FeatureBlock, unit: str, d: int, ctx: SymbolContext) -> pd.DataFrame:
    """Features that describe how the current market projects over THIS hold."""
    n = len(block.idx)
    sp = max(ctx.spacing, 0.5)
    secs = d * sp if unit == "t" else 60.0 * d
    nt = max(1, int(round(secs / sp)))                 # hold length in ticks
    a = block.aux
    sig = np.maximum(np.nan_to_num(a["sig"], nan=1e-6), 1e-9)
    lp = a["lp_full"]
    j = np.clip(block.idx - nt, 0, None)
    mom_match = (lp[block.idx] - lp[j]) / (sig * math.sqrt(nt))
    if unit == "t":
        persist = np.nansum(np.vstack(a["acf"][:min(d, 5)]), axis=0)
        vr = a["tvr"][min(max(d, 2), 10)]
    else:
        persist = np.nansum(np.vstack(a["bacf"][:min(d, 3)]), axis=0)
        vr = a["bvr"][min(max(d, 2), 10)]
    hl_min = a["ou_hl"]                                 # in minutes (bars)
    h_min = secs / 60.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        frac = 1 - np.exp(-math.log(2) * h_min / hl_min)
        frac = np.where(np.isfinite(frac), frac, 0.0)
        ou_pull = -frac * np.nan_to_num(a["ou_gap"])
        ou_ratio = np.log(np.clip(hl_min / max(h_min, 1e-6), 1e-3, 1e4))
        period = a["fft_period"]                         # ticks
        cyc = np.cos(a["fft_phase"] + 2 * np.pi * nt / period) - np.cos(a["fft_phase"])
        cyc_ratio = np.log(period / nt)
    # GARCH variance path over the hold (minute scale) relative to long run
    hh, vl = a["garch_h"], a["garch_vl"]
    m = max(1, int(math.ceil(h_min)))
    p = 0.98
    with np.errstate(invalid="ignore", divide="ignore"):
        path = vl[:, None] + (p ** np.arange(m))[None, :] * (hh - vl)[:, None]
        garch_path = 0.5 * np.log(np.maximum(path.mean(1), 1e-24) / np.maximum(vl, 1e-24))
    drift_z = np.nan_to_num(a["mom100"]) / 10.0 * math.sqrt(nt)      # drift per tick * nt / (sig*sqrt nt)
    # tie risk: one pip against the typical move over the hold
    price = np.exp(lp[block.idx])
    tie = ctx.pip / np.maximum(price * sig * math.sqrt(nt), 1e-12)
    out = pd.DataFrame({
        "h_is_tick": np.full(n, 1.0 if unit == "t" else 0.0),
        "h_d": np.full(n, float(d)),
        "h_log_secs": np.full(n, math.log(secs)),
        "h_mom_match": mom_match,
        "h_persist": persist,
        "h_vr": vr,
        "h_ou_pull": ou_pull,
        "h_ou_ratio": ou_ratio,
        "h_cycle": cyc,
        "h_cycle_ratio": cyc_ratio,
        "h_garch_path": garch_path,
        "h_drift_z": drift_z,
        "h_tie_risk": np.log(np.clip(tie, 1e-6, 10)),
    })
    return out.replace([np.inf, -np.inf], np.nan).clip(-50, 50)


# ------------------------------------------------------------------ labels
def make_labels(times: np.ndarray, prices: np.ndarray, idx: np.ndarray, unit: str, d: int,
                latency: float = 1.0):
    """Deriv Rise/Fall settlement as seen from a decision at tick idx:
    entry = first tick after (decision + latency); exit = d-th tick after
    entry (tick contracts) or the last tick at/before purchase + d minutes.
    Returns (y, valid, ret_z_unscaled): y = +1 rise, -1 fall, 0 tie."""
    times = np.asarray(times, dtype=float)
    prices = np.asarray(prices, dtype=float)
    t_buy = times[idx] + latency
    e = np.searchsorted(times, t_buy, side="right")
    if unit == "t":
        x = e + d
        valid = x < len(times)
    else:
        x = np.searchsorted(times, t_buy + 60.0 * d, side="right") - 1
        valid = (x < len(times)) & (times[-1] >= t_buy + 60.0 * d) & (x > e)
    valid &= e < len(times)
    ec, xc = np.clip(e, 0, len(times) - 1), np.clip(x, 0, len(times) - 1)
    move = prices[xc] - prices[ec]
    y = np.sign(move)
    y[~valid] = 0
    lr = np.log(prices[xc] / prices[ec])
    return y.astype(np.int8), valid, lr, ec, xc
