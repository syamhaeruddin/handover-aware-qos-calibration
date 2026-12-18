"""Definitions of SLA violation labels (point and window)."""
from __future__ import annotations

import numpy as np


def point_violation(y: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    """1 if the value violates the threshold. direction: 'above' (delay) or 'below' (throughput)."""
    if direction == "above":
        return (y > threshold).astype(np.float32)
    if direction == "below":
        return (y < threshold).astype(np.float32)
    raise ValueError(f"unknown direction:{direction}")


def window_violation(v_point: np.ndarray, size: int, frac: float) -> np.ndarray:
    """Window violation: 1 if > frac of the samples in [t, t+size) violate.

    Values at the end of the series (fewer than `size` samples left) are set to NaN.
"""
    n = len(v_point)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < size:
        return out
    c = np.concatenate([[0.0], np.cumsum(v_point, dtype=np.float64)])
    share = (c[size:] - c[:-size]) / size
    out[: n - size + 1] = (share > frac).astype(np.float32)
    return out


def signed_margin(y: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    """Signed distance to the threshold: positive = violation. Used by the consistency term."""
    return (y - threshold) if direction == "above" else (threshold - y)
