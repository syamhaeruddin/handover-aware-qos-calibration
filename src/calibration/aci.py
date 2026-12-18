"""v3 pipeline, Stage 6b: delayed ACI (tau-DACI, El Halabi & Brandt, 2026) and a regime-aware version.

Equation 3.2: alpha_{t+h} = alpha_t + gamma (alpha - err_t), where err_t becomes known only at t+h.
Interval at time t: [q_lo - Q(1-alpha_t), q_hi + Q(1-alpha_t)], Q = quantile of the CQR calibration scores.

Variants:
  static            no updates (ordinary CQR)
  oracle            ACI without delay (uses err_t immediately) -> ideal upper bound, LEAKS, for reference only
  delayed           global tau-DACI per horizon
  regime_delayed    one alpha per handover/operator regime, updated when the label of a forecast from that regime arrives
"""
from __future__ import annotations

import numpy as np


def _q(scores_sorted: np.ndarray, a: float) -> float:
    """Conservative (1-a) quantile of the calibration scores; a<=0 -> +inf, a>=1 -> -inf."""
    n = len(scores_sorted)
    if a <= 0:
        return np.inf
    if a >= 1:
        return -np.inf
    k = int(np.ceil((n + 1) * (1 - a))) - 1
    return np.inf if k >= n else float(scores_sorted[max(k, 0)])


def run_aci(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, cal_scores: np.ndarray, h: int,
            alpha: float, gamma: float, variant: str = "delayed", regime: np.ndarray | None = None,
            cal_groups: dict | None = None, group: np.ndarray | None = None):
    """Replay one chronological series for a single horizon h.

    q_lo, q_hi, y: (T,) forecasts issued at origin t for time t+h; y NaN = no label.
    cal_groups + group: calibration conditioned on the handover regime (in the style of HA-CP, Sirhan, 2026): calibration
    scores are chosen by the regime of origin t; a regime without its own scores uses the pooled scores.
    Return lo, hi, err (NaN where y is NaN), alpha_t.
"""
    s = np.sort(cal_scores)
    sg = {} if cal_groups is None else {k: np.sort(v) for k, v in cal_groups.items()}
    T = len(y)
    lo, hi, err, at = (np.full(T, np.nan) for _ in range(4))
    if variant == "regime_delayed":
        assert regime is not None
        a_r = {}
    a_phase = np.full(T + h + 1, alpha)  # tau-DACI: the alpha for origin t is stored in a_phase[t]
    a_glob = alpha
    pending = []  # (time at which the label becomes available, origin t)
    for t in range(T):
        # 1) apply the updates whose labels are available at time t (origin t-h)
        if variant == "regime_delayed":
            while pending and pending[0][0] <= t:
                _, o = pending.pop(0)
                if not np.isnan(err[o]):
                    r = regime[o]
                    a_r[r] = a_r.get(r, alpha) + gamma * (alpha - err[o])
        # 2) choose alpha for origin t
        if variant == "static":
            a = alpha
        elif variant == "oracle":
            a = a_glob
        elif variant == "delayed":
            a = a_phase[t]
        else:
            a = a_r.get(regime[t], alpha)
        at[t] = a
        qq = _q(s if cal_groups is None else sg.get(group[t], s), a)
        lo[t], hi[t] = q_lo[t] - qq, q_hi[t] + qq
        if not np.isnan(y[t]):
            err[t] = float(not (lo[t] <= y[t] <= hi[t]))
        # 3) schedule the update
        e = 0.0 if np.isnan(err[t]) else err[t]
        if variant == "oracle":
            a_glob = a_glob + gamma * (alpha - e) if not np.isnan(err[t]) else a_glob
        elif variant == "delayed":
            a_phase[t + h] = a + gamma * (alpha - e) if not np.isnan(err[t]) else a
        elif variant == "regime_delayed":
            pending.append((t + h, t))
    return lo, hi, err, at


def long_run_bound(T: int, h: int, gamma: float, alpha1: float) -> float:
    """Proposition 2 (El Halabi & Brandt, 2026, Eq. 11) with the same initial alpha in every phase."""
    return h * max(alpha1, 1 - alpha1) / (gamma * T) + h / T


def regime_bound(n_r: int, h: int, gamma: float, alpha: float, alpha1: float | None = None) -> float:
    """Long-run bound per regime for the regime_delayed variant (Proposition 3).

    Each label of regime r updates alpha_r by gamma (alpha - err), so once all labels have arrived
        sum_i (err_i - alpha) = (initial alpha_r - final alpha_r) / gamma.
    If alpha_r >= 1 the interval is empty (err = 1) and if alpha_r <= 0 it is infinite (err = 0), so alpha_r can keep
    moving away from [0, 1] only because of pending labels, at most h of them, plus one step:
        -gamma (1-alpha)(h+1) <= alpha_r <= 1 + gamma alpha (h+1).
    Holds for any data sequence; n_r = number of labelled forecasts in regime r.
"""
    a1 = alpha if alpha1 is None else alpha1
    up = a1 + gamma * (1 - alpha) * (h + 1)          # initial alpha minus the lower bound
    down = 1 + gamma * alpha * (h + 1) - a1          # upper bound minus initial alpha
    return max(up, down) / (gamma * n_r)


def run_quantile_tracking(q_lo, q_hi, y, cal_scores, h: int, alpha: float, eta: float,
                          regime: np.ndarray | None = None):
    """Delayed quantile tracking: the correction width c_r is updated, not alpha_r.

    c_r <- c_r + eta * scale * (err - alpha) when the label arrives (h seconds after the forecast), with scale = Q99 - Q50
    of the calibration scores and initial c_r = the ordinary conformal quantile. Unlike ACI, the interval is always finite, so
    coverage cannot be reached through infinite intervals. Follows quantile tracking in conformal PID
    (Angelopoulos, Candes & Tibshirani, 2023), with label delay and regime conditioning added.
    regime=None -> one c for everything. Return lo, hi, err, c_t.
"""
    s = np.sort(cal_scores)
    step = eta * max(float(np.quantile(s, 0.99) - np.quantile(s, 0.5)), 1e-8)
    c0 = _q(s, alpha)
    c0 = float(s[-1]) if not np.isfinite(c0) else c0
    T = len(y)
    reg = np.zeros(T, dtype=int) if regime is None else regime
    lo, hi, err, ct = (np.full(T, np.nan) for _ in range(4))
    c = {}
    for t in range(T):
        o = t - h                                   # the label of origin o becomes known only now
        if o >= 0 and not np.isnan(err[o]):
            c[reg[o]] = c.get(reg[o], c0) + step * (err[o] - alpha)
        ct[t] = c.get(reg[t], c0)
        lo[t], hi[t] = q_lo[t] - ct[t], q_hi[t] + ct[t]
        if not np.isnan(y[t]):
            err[t] = float(not (lo[t] <= y[t] <= hi[t]))
    return lo, hi, err, ct


def qt_regime_bound(n_r: int, h: int, kappa: float, alpha: float, s_min: float, s_max: float) -> float:
    """Long-run bound per regime for delayed quantile tracking (Proposition 3).

    This is a regime-wise application of Proposition 9 in Wang, Zhou & Dobriban (arXiv 2611.38217), not a new theorem.
    kappa = absolute step (eta * scale). The scores lie in [s_min, s_max] and the initial c lies in the same range.
    A miss occurs exactly when score > c, so c >= s_max never misses and c < s_min always misses.
    c can leave that range only because of at most h pending labels plus one step, hence
    |sum (err - alpha)| = |final c - initial c| / kappa <= (s_max - s_min)/kappa + (h+1) max(alpha, 1-alpha).
"""
    return ((s_max - s_min) / kappa + (h + 1) * max(alpha, 1 - alpha)) / n_r
