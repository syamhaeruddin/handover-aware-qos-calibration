"""v3 pipeline, Stage 6a: joint calibration across horizons with Learn-then-Test (Angelopoulos et al., 2021).

Alarm policy (Equation 3.1): a_t(lambda) = 1{ max_h [p_{t,h} - lambda_h] >= 0 },
with lambda_h = base + slope * (j / (H-1)), j = horizon index.
Risks per block: MR(L) for each lead-time limit L, and TIA. P-values come from
Hoeffding–Bentkus (HB) or betting (Waudby-Smith & Ramdas, 2024), followed by FWER control with
Bonferroni or fixed-sequence testing (order learned on one half of the blocks, tested on the other half).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom

from src.eval.events import unit_risks


def lambda_grid(n_base: int = 40, slopes=(-0.3, -0.15, 0.0, 0.15, 0.3)) -> np.ndarray:
    base = np.linspace(0.02, 0.98, n_base)
    return np.array([(b, s) for s in slopes for b in base])


def alarm_policy(p: np.ndarray, lam: tuple[float, float]) -> np.ndarray:
    """p: (T, H) onset scores (NaN = no prediction -> no alarm)."""
    H = p.shape[1]
    thr = lam[0] + lam[1] * np.linspace(0, 1, H)
    return (np.nan_to_num(p, nan=-np.inf) - thr >= 0).any(axis=1)


def _h1(a, b):
    a = np.clip(a, 1e-12, 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def pval_hb(losses: np.ndarray, alpha: float) -> float:
    """Hoeffding–Bentkus p-value for H0: E[loss] > alpha, loss in [0,1]."""
    x = losses[~np.isnan(losses)]
    n = len(x)
    if n == 0:
        return 1.0
    r = x.mean()
    p_h = np.exp(-n * _h1(min(r, alpha), alpha))
    p_b = np.e * binom.cdf(np.ceil(n * r), n, alpha)
    return float(min(1.0, p_h, p_b))


def pval_betting(losses: np.ndarray, alpha: float, seed: int = 0) -> float:
    """Betting p-value (hedged capital, one-sided) for H0: E[loss] >= alpha, loss in [0,1].

    K_t = prod_i (1 + l_i (alpha - X_i)), where l_i is predictable (depends on the data before i),
    0 <= l_i <= c / (1 - alpha) so that K_t >= 0. p = 1 / max_t K_t (Ville's inequality).
"""
    x = losses[~np.isnan(losses)]
    if len(x) == 0:
        return 1.0
    x = np.random.default_rng(seed).permutation(x)
    cap, kmax, mu, var = 1.0, 1.0, 0.5, 0.25
    for i, xi in enumerate(x, start=1):
        lam = np.clip((alpha - mu) / (var + (alpha - mu) ** 2 + 1e-12), 0.0, 0.5 / (1 - alpha))
        cap *= 1 + lam * (alpha - xi)
        kmax = max(kmax, cap)
        mu = (mu * i + xi) / (i + 1)
        var = (var * i + (xi - mu) ** 2) / (i + 1)
    return float(min(1.0, 1.0 / kmax))


def risks_for_lambda(p_trips, events_trips, units_trips, lam, lead_targets, window):
    """Combine the risks per block over all calibration trips."""
    M, T = [], []
    for p, ev, un in zip(p_trips, events_trips, units_trips):
        if not un:
            continue
        m, t = unit_risks(alarm_policy(p, lam), ev, un, lead_targets, window)
        M.append(m); T.append(t)
    return np.concatenate(M), np.concatenate(T)


def ltt_select(p_trips, events_trips, units_trips, cfg: dict, seed: int = 0, R=None) -> dict:
    """Choose lambda with the joint guarantee MR(L) <= alpha_L for all L and TIA <= beta, w.p. >= 1-delta."""
    L = list(cfg["lead_targets"])
    alpha_L = np.array([cfg["alpha_lead"][str(l)] if str(l) in cfg["alpha_lead"] else cfg["alpha_lead"][l] for l in L])
    beta, delta = float(cfg["beta_tia"]), float(cfg["delta"])
    pfun = pval_betting if cfg.get("bound", "hb") == "betting" else pval_hb
    grid = lambda_grid(cfg.get("n_base", 40), tuple(cfg.get("slopes", (-0.3, -0.15, 0.0, 0.15, 0.3))))

    if R is None:
        R = risk_table(p_trips, events_trips, units_trips, cfg)
    n_units = len(R[0][1])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_units)
    half = {"learn": perm[: n_units // 2], "test": perm[n_units // 2:]}

    def pmax(miss, tia, idx):
        ps = [pfun(miss[idx, j], alpha_L[j]) for j in range(len(L))] + [pfun(tia[idx], beta)]
        return max(ps)

    method = cfg.get("fwer", "fst_split")
    if method == "bonferroni":
        pv = np.array([pmax(m, t, np.arange(n_units)) for m, t in R])
        valid = np.flatnonzero(pv <= delta / len(grid))
    else:  # fixed-sequence: order from the p-values on the 'learn' half, sequential testing on the 'test' half
        order = np.argsort([pmax(m, t, half["learn"]) for m, t in R], kind="stable")
        valid = []
        for i in order:
            if pmax(*R[i], half["test"]) <= delta:
                valid.append(i)
            else:
                break
        valid = np.array(valid, dtype=int)

    tia_hat = np.array([t.mean() for _, t in R])
    mr_hat = np.array([np.nanmean(m, axis=0) for m, _ in R])
    n_ev_units = int(np.sum(~np.isnan(R[0][0][:, 0])))
    if len(valid) == 0:
        return {"certified": False, "lambda": None, "n_units": n_units, "n_event_units": n_ev_units,
                "best_uncertified": tuple(grid[int(np.argmin(np.nanmax(mr_hat / alpha_L, axis=1)))])}
    best = valid[np.argmin(tia_hat[valid])]
    return {"certified": True, "lambda": tuple(grid[best]), "n_units": n_units, "n_event_units": n_ev_units,
            "cal_TIA": float(tia_hat[best]), "cal_MR": mr_hat[best].tolist(), "n_valid": int(len(valid))}


def risk_table(p_trips, events_trips, units_trips, cfg: dict):
    """Risks per block for the whole lambda grid (independent of alpha, beta and the type of bound)."""
    grid = lambda_grid(cfg.get("n_base", 40), tuple(cfg.get("slopes", (-0.3, -0.15, 0.0, 0.15, 0.3))))
    return [risks_for_lambda(p_trips, events_trips, units_trips, tuple(l), list(cfg["lead_targets"]),
                             int(cfg["pre_onset_window"])) for l in grid]


def certifiable_frontier(p_trips, events_trips, units_trips, cfg: dict, seed: int = 0,
                         alphas=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6), betas=(0.3, 0.5), bounds=("hb", "betting")):
    """Data for the curve 'certifiable target vs number of units'.

    Each row is one target (the same alpha for all L, TIA budget beta) tested on its own.
    This is a descriptive analysis: choosing the best target after looking at this table does NOT inherit the 1-delta guarantee.
"""
    R = risk_table(p_trips, events_trips, units_trips, cfg)
    res = []
    for bound in bounds:
        for b in betas:
            for a in alphas:
                c = {**cfg, "alpha_lead": {str(L): a for L in cfg["lead_targets"]}, "beta_tia": b, "bound": bound}
                r = ltt_select(p_trips, events_trips, units_trips, c, seed, R=R)
                res.append({"bound": bound, "beta": b, "alpha": a, "certified": r["certified"],
                            "n_units": r["n_units"], "n_event_units": r["n_event_units"]})
    return res
