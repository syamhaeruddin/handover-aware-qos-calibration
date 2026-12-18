"""Evaluation metrics per horizon (all inputs on the original scale, shape (N, H, K))."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def point_metrics(y, yhat, y_train_naive_mae=None):
    err = yhat - y
    out = {
        "MAE": np.mean(np.abs(err), axis=0),
        "RMSE": np.sqrt(np.mean(err ** 2, axis=0)),
        "sMAPE": np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(yhat) + 1e-8), axis=0) * 100,
    }
    if y_train_naive_mae is not None:  # MASE: divided by the persistence MAE on the training data, shape (K,)
        out["MASE"] = out["MAE"] / y_train_naive_mae
    return out


def quantile_metrics(y, q, quantiles):
    """q: (N, H, K, Q). Mean pinball loss (~ CRPS approximation when the quantiles are dense enough)."""
    qs = np.asarray(quantiles)
    diff = y[..., None] - q
    pin = np.maximum(qs * diff, (qs - 1) * diff).mean(axis=(0, 3))
    return {"pinball": pin}


def interval_metrics(y, lo, hi):
    return {
        "coverage": np.mean((y >= lo) & (y <= hi), axis=0),
        "width": np.mean(hi - lo, axis=0),
    }


def expected_calibration_error(p, v, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - v[m].mean())
    return ece


def classification_metrics(p, v, alarm):
    """p, v, alarm: (N, H, K). Return a dict of arrays (H, K)."""
    H, K = p.shape[1:]
    keys = ["PR_AUC", "ROC_AUC", "F1", "recall", "FAR", "Brier", "ECE", "prevalence"]
    out = {k: np.full((H, K), np.nan) for k in keys}
    for h in range(H):
        for k in range(K):
            ph, vh, ah = p[:, h, k], v[:, h, k], alarm[:, h, k]
            out["prevalence"][h, k] = vh.mean()
            out["Brier"][h, k] = np.mean((ph - vh) ** 2)
            out["ECE"][h, k] = expected_calibration_error(ph, vh)
            out["F1"][h, k] = f1_score(vh, ah, zero_division=0)
            out["recall"][h, k] = ah[vh == 1].mean() if (vh == 1).any() else np.nan
            out["FAR"][h, k] = ah[vh == 0].mean() if (vh == 0).any() else np.nan
            if 0 < vh.mean() < 1:
                out["PR_AUC"][h, k] = average_precision_score(vh, ph)
                out["ROC_AUC"][h, k] = roc_auc_score(vh, ph)
    return out


def onset_detection(alarm_series, label_series, horizons):
    """Event-based evaluation for ONE segment with consecutive origins.

    alarm_series, label_series: (T, H) for one target; row t = origin t, column h = h-th horizon.
    Onset = time u at which the label changes 0 -> 1 (seen at the smallest horizon).
    Lead time of an onset = largest horizon h with an alarm at origin (u - h) for horizon h.
    Return (fraction of onsets detected early, mean lead time of the detected onsets).
"""
    h0 = horizons[0]
    truth = np.full(len(label_series) + h0, np.nan)
    truth[h0:] = label_series[:, 0]  # label at time t+h0
    onsets = [u for u in range(1, len(truth)) if truth[u - 1] == 0 and truth[u] == 1]
    leads = []
    for u in onsets:
        best = 0
        for j, h in enumerate(horizons):
            o = u - h
            if 0 <= o < len(alarm_series) and alarm_series[o, j] == 1:
                best = max(best, h)
        leads.append(best)
    leads = np.asarray(leads)
    if len(leads) == 0:
        return np.nan, np.nan
    detected = leads > 0
    return detected.mean(), (leads[detected].mean() if detected.any() else 0.0)
