"""Regime-aware delayed quantile tracking with a horizon-dependent step (improves intervals at long horizons).

With a delay of h, the errors of up to h steps accumulate before feedback arrives, so a fixed step makes the correction
overshoot the required value and the interval widens. Options tested (GRID):
  eta      base step relative to the scale of the scores
  p        the step at horizon h is multiplied by min(1, (5/h)^p); p = 0 equals the initial version
  scale_q  scale = Q(scale_q) - Q50 of the calibration scores (0.99 in the initial version; 0.90 is more robust to heavy tails)
  init     initial correction from the pooled scores ("global") or from the scores of the same handover regime ("regime")
  asym     one symmetric correction, or separate lower and upper corrections with target alpha/2 each
All options use a constant step per horizon and finite intervals, so the argument of Proposition 3 still holds
(for asym it holds on each side, and the total miss rate is bounded by the sum of both sides).
"""
from __future__ import annotations

import itertools

import numpy as np

ALPHA = 0.1
GRID = [dict(eta=e, p=p, scale_q=s, init=i, asym=a) for e, p, s, i, a in
        itertools.product((0.005, 0.01, 0.02, 0.05), (0.0, 0.5, 1.0), (0.99, 0.90), ("global", "regime"), (False, True))]
V1 = dict(eta=0.02, p=0.0, scale_q=0.99, init="global", asym=False)      # version reported in v4
# Version locked on 12 December 2026 from the CoNEXT '26 trip2 development data: the step is multiplied by min(1, sqrt(5/h)). Because
# the step remains constant for each horizon, Proposition 3 holds with a smaller kappa_h (its bound is looser at large h).
V2 = dict(V1, p=0.5)
MIN_SCORES = 100


def _level(s, a):
    s = np.sort(s)
    return s[min(max(int(np.ceil((len(s) + 1) * (1 - a))) - 1, 0), len(s) - 1)]


def run(q_lo, q_hi, y, cal_lo, cal_hi, cal_group, h, key, group, grid, start_alpha=ALPHA, alpha=ALPHA):
    """Run all configurations in `grid` at once.

    cal_lo = q_lo - y and cal_hi = y - q_hi on the calibration data (positive = miss on that side); cal_group = handover regime.
    key: regime key that is updated (handover x operator), group: handover regime of origin t (for the initial correction).
    start_alpha != alpha is used for stress tests: the initial correction is deliberately too narrow or too wide.
    Return lo, hi, err with shape (T, C).
"""
    T, C = len(y), len(grid)
    asym = np.array([g["asym"] for g in grid])
    tgt = np.where(asym, alpha / 2, alpha)
    both = np.maximum(cal_lo, cal_hi)
    keys, kidx = np.unique(key, return_inverse=True)
    kgroup = np.array([group[np.flatnonzero(kidx == k)[0]] for k in range(len(keys))])
    c = np.empty((len(keys), 2, C)); step = np.empty((2, C))
    for j, g in enumerate(grid):
        for side, s in enumerate((cal_lo, cal_hi) if g["asym"] else (both, both)):
            step[side, j] = g["eta"] * min(1.0, (5 / h) ** g["p"]) * max(np.quantile(s, g["scale_q"]) - np.quantile(s, 0.5), 1e-8)
            a0 = start_alpha / 2 if g["asym"] else start_alpha
            for k in range(len(keys)):
                m = cal_group == kgroup[k]
                c[k, side, j] = _level(s[m] if g["init"] == "regime" and m.sum() >= MIN_SCORES else s, a0)
    lo, hi, err = (np.full((T, C), np.nan) for _ in range(3))
    miss = np.full((T, 2, C), np.nan)
    ok = ~np.isnan(y)
    for t in range(T):
        o = t - h
        if o >= 0 and ok[o]:
            c[kidx[o]] += step * (miss[o] - tgt)
        ck = c[kidx[t]]
        lo[t], hi[t] = q_lo[t] - ck[0], q_hi[t] + ck[1]
        if ok[t]:
            below, above = y[t] < lo[t], y[t] > hi[t]
            e = below | above
            err[t] = e
            miss[t, 0], miss[t, 1] = np.where(asym, below, e), np.where(asym, above, e)
    return lo, hi, err


def interval_score(lo, hi, y, alpha=ALPHA):
    """Interval (Winkler) score: width + miss penalty; smaller is better."""
    y = y[:, None] if lo.ndim == 2 else y
    return np.maximum(hi - lo, 0) + 2 / alpha * np.maximum(np.maximum(lo - y, y - hi), 0)


def worst_regime(err, group, alpha=ALPHA, min_n=100):
    ok = ~np.isnan(err[:, 0])
    d = [np.abs(err[ok & (group == r)].mean(0) - alpha) for r in np.unique(group[ok]) if (ok & (group == r)).sum() >= min_n]
    return np.max(d, axis=0)


def select(scores: np.ndarray, devs: np.ndarray, tol: float = 0.03) -> int:
    """Locked rule: smallest interval score (relative to V1) among the configurations whose mean worst-regime
    deviation is <= tol; if there are none, the smallest deviation. scores, devs: (n_replay, C)."""
    s, d = scores.mean(0), devs.mean(0)
    good = d <= tol
    return int(np.argmin(np.where(good, s, np.inf))) if good.any() else int(np.argmin(d))
