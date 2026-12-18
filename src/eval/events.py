"""v3 pipeline: event-based warning metrics (Equations 2.10–2.11) and coverage."""
from __future__ import annotations

import numpy as np


def lead_times(alarm: np.ndarray, events: list[tuple[int, int]], window: int) -> np.ndarray:
    """Lead time of each event: l_e = s_e - min{t in [s_e - V, s_e] : a_t = 1}; -inf if there is no alarm."""
    out = np.full(len(events), -np.inf)
    for i, (s, _) in enumerate(events):
        lo = max(0, s - window)
        idx = np.flatnonzero(alarm[lo:s + 1])
        if len(idx):
            out[i] = s - (lo + idx[0])
    return out


def miss_rates(leads: np.ndarray, lead_targets: list[int]) -> np.ndarray:
    """MR(L) = fraction of events with lead time < L. NaN if there are no events."""
    if len(leads) == 0:
        return np.full(len(lead_targets), np.nan)
    return np.array([np.mean(leads < L) for L in lead_targets])


def false_alarm_rate(alarm: np.ndarray, events: list[tuple[int, int]], window: int) -> float:
    """Fraction of alarm seconds that are not followed by an onset within `window` seconds and do not lie inside an event."""
    n = len(alarm)
    useful = np.zeros(n, dtype=bool)
    for s, e in events:
        useful[max(0, s - window):e] = True
    a = alarm.astype(bool)
    return float((a & ~useful).sum() / max(1, a.sum()))


def unit_risks(alarm: np.ndarray, events: list[tuple[int, int]], units: list[tuple[int, int]],
               lead_targets: list[int], window: int):
    """Risks per calibration unit (block). An event is counted in the block that contains its onset.

    Return miss (n_units, n_L) with NaN for blocks without events, and tia (n_units,).
"""
    leads = lead_times(alarm, events, window)
    onsets = np.array([s for s, _ in events])
    miss = np.full((len(units), len(lead_targets)), np.nan)
    tia = np.zeros(len(units))
    for u, (s, e) in enumerate(units):
        tia[u] = alarm[s:e].mean()
        sel = (onsets >= s) & (onsets < e) if len(onsets) else np.zeros(0, bool)
        if sel.any():
            miss[u] = miss_rates(leads[sel], lead_targets)
    return miss, tia


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """y, lo, hi: (N, H). Marginal coverage per horizon and simultaneous coverage (all horizons at once)."""
    inside = (y >= lo) & (y <= hi)
    ok = ~np.isnan(y) & ~np.isnan(lo) & ~np.isnan(hi)  # origins without a prediction (t < L-1) are not counted
    marg = np.array([inside[ok[:, j], j].mean() if ok[:, j].any() else np.nan for j in range(y.shape[1])])
    rows = ok.all(axis=1)
    simul = inside[rows].all(axis=1).mean() if rows.any() else np.nan
    return marg, simul, np.nanmean(hi - lo, axis=0)
