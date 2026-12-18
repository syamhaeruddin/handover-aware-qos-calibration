"""v3 pipeline, Stage 6a (part 1): simultaneous prediction bands across horizons (Equation 2.5).

Score per calibration sample: s_i = max_h s_{i,h} / sigma_h, where s_{i,h} is the CQR score and sigma_h the scale
per horizon (median |s_{i,h}| on the calibration data). One random origin per block is used as a calibration sample
so that the samples are not strongly correlated.
"""
from __future__ import annotations

import numpy as np


def cqr_scores(q_lo, q_hi, y):
    return np.maximum(q_lo - y, y - q_hi)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(scores[~np.isnan(scores)])
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    return np.inf if k >= n else float(s[k])


def fit_simultaneous(q_lo, q_hi, y, alpha: float):
    """q_lo, q_hi, y: (N, H). Return (qhat, sigma) for the simultaneous band."""
    s = cqr_scores(q_lo, q_hi, y)
    ok = ~np.isnan(s).any(axis=1)
    s = s[ok]
    sigma = np.median(np.abs(s), axis=0)
    sigma[sigma < 1e-8] = 1.0
    return conformal_quantile((s / sigma).max(axis=1), alpha), sigma


def fit_per_horizon(q_lo, q_hi, y, alpha: float):
    s = cqr_scores(q_lo, q_hi, y)
    return np.array([conformal_quantile(s[:, j], alpha) for j in range(s.shape[1])])


def fit_bonferroni(q_lo, q_hi, y, alpha: float):
    return fit_per_horizon(q_lo, q_hi, y, alpha / q_lo.shape[1])


def apply_band(q_lo, q_hi, qhat, sigma=None):
    w = qhat * (sigma if sigma is not None else 1.0)
    return q_lo - w, q_hi + w


def sample_one_per_block(blocks_per_trip, valid_per_trip, seed=0):
    """Pick one random valid origin per block. Return a list of (trip_index, t)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, (blocks, valid) in enumerate(zip(blocks_per_trip, valid_per_trip)):
        for s, e in blocks:
            cand = np.flatnonzero(valid[s:e]) + s
            if len(cand):
                out.append((i, int(rng.choice(cand))))
    return out
