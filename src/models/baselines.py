"""Non-neural reference models: persistence (residual quantiles) and quantile LightGBM.

All work on the same normalised scale as the multi-task model and predict the difference from the last observed
value, so the comparison is not affected by different starting points. Only past data are used:
the features at origin t are computed from the window [t-L+1, t] within one trip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 5, 10, 20, 30)
WINS = (5, 15, 60)


def tabular(x: np.ndarray, L: int) -> np.ndarray:
    """x: (n, F) normalised features of one trip, column 0 = past target."""
    d = pd.DataFrame(x)
    y = d[0]
    parts = [d]
    parts += [(y - y.shift(k)).rename(f"d{k}") for k in LAGS if k < L]
    for w in WINS:
        w = min(w, L)
        r = y.rolling(w, min_periods=1)
        parts += [(y - r.mean()).rename(f"m{w}"), r.std().rename(f"s{w}"), (r.min() - y).rename(f"lo{w}"),
                  (r.max() - y).rename(f"hi{w}")]
    parts.append(d.iloc[:, 1:].rolling(min(15, L), min_periods=1).mean().add_prefix("c15_"))
    return pd.concat(parts, axis=1).to_numpy(np.float32)


def _origins(trs, L):
    """The same origins as the training samples of the neural networks: all labels present and a complete window."""
    out = []
    for tr in trs:
        ok = ~np.isnan(tr.y_future_n).any(axis=1) & ~np.isnan(tr.onset).any(axis=1)
        ok[: L - 1] = False
        out.append(ok)
    return out


def _stack(trs, xs, L, feats=True):
    ok = _origins(trs, L)
    X = np.concatenate([tabular(x, L)[o] for x, o in zip(xs, ok)]) if feats else None
    R = np.concatenate([(tr.y_future_n - tr.last_n[:, None])[o] for tr, o in zip(trs, ok)])
    V = np.concatenate([tr.onset[o] for tr, o in zip(trs, ok)])
    return X, R, V


def fit_persistence(train, val, quantiles, L, seed=0, **_):
    """Last value + empirical quantiles of the differences in the training data; onset score = training onset frequency (constant)."""
    _, R, V = _stack(*train, L, feats=False)
    dq = np.quantile(R, quantiles, axis=0).T                    # (H, Q)
    base = V.mean(0)

    def predict(tr, x):
        q = tr.last_n[:, None, None] + dq[None]
        return q, np.repeat(base[None], tr.n, 0)
    return predict, {"val_loss": None, "rounds": 0}


def fit_lightgbm(train, val, quantiles, L, seed=0, threads=4, **_):
    import lightgbm as lgb
    Xt, Rt, Vt = _stack(*train, L)
    Xv, Rv, Vv = _stack(*val, L)
    base = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, seed=seed, num_threads=threads, verbosity=-1, deterministic=True,
                force_row_wise=True)

    def fit(params, yt, yv):
        dt = lgb.Dataset(Xt, yt)
        return lgb.train({**base, **params}, dt, 400, valid_sets=[lgb.Dataset(Xv, yv, reference=dt)],
                         callbacks=[lgb.early_stopping(20, verbose=False)])
    H = Rt.shape[1]
    mq = [[fit({"objective": "quantile", "alpha": a}, Rt[:, j], Rv[:, j]) for a in quantiles] for j in range(H)]
    mc = [fit({"objective": "binary"}, Vt[:, j], Vv[:, j]) if 0 < Vt[:, j].mean() < 1 and len(np.unique(Vv[:, j])) > 1
          else float(Vt[:, j].mean()) for j in range(H)]
    loss = np.mean([m.best_score["valid_0"]["quantile"] for r in mq for m in r])

    def predict(tr, x):
        F = tabular(x, L)
        q = np.stack([np.stack([m.predict(F, num_threads=threads) for m in r], -1) for r in mq], 1)  # (n, H, Q)
        p = np.stack([np.full(tr.n, m) if isinstance(m, float) else m.predict(F, num_threads=threads) for m in mc], 1)
        return np.sort(q, -1) + tr.last_n[:, None, None], p
    return predict, {"val_loss": float(loss), "rounds": int(np.mean([m.best_iteration for r in mq for m in r]))}


def make_zeroshot(name: str):
    """Zero-shot foundation models; their forecasts are computed once by scripts/zeroshot_v3.py and read here."""

    def fit(train, val, quantiles, L, seed=0, cfg=None, y_mu=0.0, y_sd=1.0, tau_n=None, sign=1.0, **_):
        from scipy.stats import norm
        assert list(quantiles) == [0.05, 0.5, 0.95]
        d = cfg["data"]
        z = np.load(f"data/processed/zeroshot/{name}_{d['dataset']}_{d['task']}.npz")
        q_all, trip, y_all = z["q"], z["trip"], z["y"]

        def predict(tr, x):
            m = trip == tr.trip_id
            if m.sum() != tr.n or not np.allclose(y_all[m], tr.y, atol=1e-3, equal_nan=True):
                raise ValueError(f"forecasts{name} are not aligned with trip{tr.trip_id}; recompute them")
            q = np.sort((q_all[m] - y_mu) / y_sd, -1)
            # onset score = probability of crossing the threshold at t+h, from a two-sided normal distribution matched to the quantiles
            gap = float(np.ravel(tau_n)[0]) - q[..., 1]
            side = np.where(gap > 0, q[..., 2] - q[..., 1], q[..., 1] - q[..., 0]) / norm.ppf(0.95)
            c = norm.cdf(gap / np.maximum(side, 1e-6))
            return q, (1 - c) if sign > 0 else c
        return predict, {"val_loss": None, "rounds": 0}
    return fit


BASELINES = {"persistence": fit_persistence, "lightgbm": fit_lightgbm,
             "chronos2": make_zeroshot("chronos2"), "timesfm": make_zeroshot("timesfm")}
