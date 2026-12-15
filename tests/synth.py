"""Synthetic tick generator for offline development and tests."""
import numpy as np

def synth_ticks(n=60000, spacing=1.0, sigma=2e-4, start=1765000000.0, seed=0, ar=0.0, price0=1000.0, decimals=2):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n) * sigma
    r = np.empty(n); prev = 0.0
    for i in range(n):
        prev = ar * prev + e[i]; r[i] = prev
    p = price0 * np.exp(np.cumsum(r))
    p = np.round(p, decimals)
    t = start + np.arange(n) * spacing
    return t, p
