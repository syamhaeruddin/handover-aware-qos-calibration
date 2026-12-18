"""Conformalized Quantile Regression (Romano et al., NeurIPS 2019) per horizon and per target,
plus the selection of alarm thresholds with a controlled false alarm rate.
"""
from __future__ import annotations

import numpy as np


def cqr_fit(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Compute the correction qhat per (h, k) from the calibration set.

    q_lo, q_hi, y: (N, H, K). Return qhat: (H, K).
"""
    scores = np.maximum(q_lo - y, y - q_hi)  # (N, H, K)
    n = scores.shape[0]
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(scores, level, axis=0, method="higher")


def cqr_apply(q_lo: np.ndarray, q_hi: np.ndarray, qhat: np.ndarray):
    return q_lo - qhat, q_hi + qhat


def alarm_threshold_for_far(p_cal: np.ndarray, v_cal: np.ndarray, max_far: float) -> np.ndarray:
    """Choose a probability threshold per (h, k) such that the false alarm rate on the calibration set is <= max_far.

    p_cal, v_cal: (N, H, K). Return thr: (H, K).
"""
    H, K = p_cal.shape[1:]
    thr = np.ones((H, K))
    for h in range(H):
        for k in range(K):
            neg = p_cal[:, h, k][v_cal[:, h, k] == 0]
            if len(neg) == 0:
                thr[h, k] = 0.5
                continue
            n = len(neg)
            level = min(1.0, np.ceil((n + 1) * (1 - max_far)) / n)
            thr[h, k] = np.quantile(neg, level, method="higher")
    return thr


def interval_alarm(lo: np.ndarray, hi: np.ndarray, tau: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Conservative alarm from a calibrated interval: alarm if the interval touches the violation region.

    sign=+1 (above): alarm if hi > tau. sign=-1 (below): alarm if lo < tau.
"""
    return np.where(sign > 0, hi > tau, lo < tau).astype(np.float32)
