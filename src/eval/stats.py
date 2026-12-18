"""Statistical tests of the v3 pipeline (Stage 8): block bootstrap and Diebold-Mariano with HAC standard errors.

Per-second series are strongly correlated, so one second is not one replicate. Two units are used:
  180 s blocks (the same as the calibration unit) for the main intervals, and whole trips for conservative intervals.
Seeds repeat the training, they are not replicates of the data: losses are averaged over seeds before testing.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def dm_test(d: np.ndarray, trip: np.ndarray, bandwidth: int) -> dict:
    """Two-sided Diebold-Mariano test of H0: E[d] = 0, d = loss A - loss B per second (NaN dropped).

    Bartlett (Newey-West) long-run variance; autocovariances only within a trip.
"""
    ok = ~np.isnan(d)
    n, mean = int(ok.sum()), float(np.nanmean(d))
    e = np.where(ok, d - mean, 0.0)
    s = float(e @ e)
    segs = [e[trip == k] for k in np.unique(trip)]
    for k in range(1, bandwidth + 1):
        w = 1 - k / (bandwidth + 1)
        s += 2 * w * sum(float(x[k:] @ x[:-k]) for x in segs if len(x) > k)
    se = np.sqrt(max(s, 0.0)) / n
    z = mean / se if se > 0 else 0.0
    return {"mean": mean, "se": se, "z": z, "p": float(2 * norm.sf(abs(z))), "n": n}


def holm(p) -> np.ndarray:
    """Holm-corrected p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p); out[o] = np.minimum(adj, 1.0)
    return out


def cluster_ids(trip: np.ndarray, t: np.ndarray, block_s: int | None) -> np.ndarray:
    """Cluster index 0..G-1: blocks [k*block_s, (k+1)*block_s) within a trip, or whole trips."""
    key = trip.astype(np.int64) * 100000 + (0 if block_s is None else t // block_s)
    return np.unique(key, return_inverse=True)[1]


def bootstrap_weights(g: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, G) how many times each cluster is drawn."""
    return np.random.default_rng(seed).multinomial(g, np.full(g, 1 / g), size=n_boot)


def boot_ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted mean sum(num)/sum(den) per bootstrap replicate; num, den: (G, ...)."""
    d = np.tensordot(W, den, 1)
    return np.tensordot(W, num, 1) / np.where(d > 0, d, np.nan)


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2 * 100
    return tuple(float(v) for v in np.nanpercentile(x, [a, 100 - a]))
