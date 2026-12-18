"""v3 pipeline, Stage 3: violation event labels (onset and duration) and onset labels per horizon.

Event e = a run of consecutive seconds in which the QoS violates the threshold tau. Events shorter than
`min_duration` are dropped, and two events separated by a gap <= `merge_gap` are merged.
Seconds with a missing target (NaN) count as non-violations and do not break an event if the gap is
short (they follow the merge_gap rule).
"""
from __future__ import annotations

import numpy as np


def violation(y: np.ndarray, tau: float, direction: str) -> np.ndarray:
    v = (y > tau) if direction == "above" else (y < tau)
    return np.where(np.isnan(y), False, v)


def percentile_threshold(y_train: np.ndarray, pct: float) -> float:
    """Percentile threshold from the training data only (the main threshold of the v3 pipeline)."""
    return float(np.nanpercentile(y_train, pct))


def find_events(viol: np.ndarray, min_duration: int, merge_gap: int) -> list[tuple[int, int]]:
    """Return a list of (onset, end_exclusive)."""
    v = np.asarray(viol, dtype=bool)
    if not v.any():
        return []
    d = np.diff(np.r_[0, v.astype(int), 0])
    runs = list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_duration]


def onset_labels(n: int, events: list[tuple[int, int]], horizons: list[int]) -> np.ndarray:
    """Onset-head label at origin t: 1 if an event onset lies in (t, t+h]. Shape (n, H).

    Origins that are already inside an event are set to NaN (not an early-warning task).
    The end of the series without enough future (t + h >= n) is also NaN.
"""
    H = len(horizons)
    lab = np.zeros((n, H), dtype=np.float32)
    onset_mark = np.zeros(n + 1, dtype=np.int64)
    in_event = np.zeros(n, dtype=bool)
    for s, e in events:
        onset_mark[s] = 1
        in_event[s:e] = True
    cum = np.cumsum(onset_mark)  # cum[i] = number of onsets in [0, i]
    for j, h in enumerate(horizons):
        t = np.arange(n)
        hi = np.minimum(t + h, n - 1)
        lab[:, j] = (cum[hi] - cum[t]) > 0
        lab[t + h >= n, j] = np.nan
    lab[in_event] = np.nan
    return lab
