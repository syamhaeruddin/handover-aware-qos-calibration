"""v3 pipeline for one task and one fold:
trips -> event labels -> normalisation (training data) -> multi-task model (quantiles + onset score)
-> simultaneous bands + LTT (Stage 6a) -> delayed ACI (Stage 6b) -> event metrics on the test data.
"""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch

from src.calibration import aci as ACI
from src.calibration import band as B
from src.calibration.ltt import alarm_policy, certifiable_frontier, ltt_select
from src.data.events import find_events, onset_labels, percentile_threshold, violation
from src.data.splits import make_blocks
from src.eval import events as EV
from src.models.baselines import BASELINES
from src.models.multitask import DLinearMultiTask, SLALoss, SLAMultiTask

# calibration variants stored per second for the statistical tests (main parameters)
KEY_VARIANTS = ("static", "ha_static", "delayed", "ha_delayed", "regime_delayed", "qt_delayed", "qt_regime_delayed")
HA_MIN_SCORES = 100   # regimes with fewer calibration scores use the pooled scores


# ----------------------------------------------------------------------------- data per trip
class Trip:
    """One trip ready for use: normalised features, target (transformed scale), onset labels."""

    def __init__(self, g: pd.DataFrame, feat_cols, cfg, tau_raw, direction):
        self.trip_id = int(g.trip_id.iloc[0])
        self.operator = g.operator.iloc[0]
        self.y_raw = g.y.to_numpy(np.float64)
        self.y = _fwd(self.y_raw, cfg)
        self.feats_raw = g[feat_cols].to_numpy(np.float64)
        self.regime = g.regime.to_numpy()
        self.n = len(g)
        H = cfg["window"]["horizons"]
        e = cfg["events"]
        self.events = find_events(violation(self.y_raw, tau_raw, direction), e["min_duration"], e["merge_gap"])
        self.onset = onset_labels(self.n, self.events, H)  # (n, H)
        idx = np.arange(self.n)[:, None] + np.asarray(H)[None, :]
        self.y_future = np.where(idx < self.n, self.y[np.minimum(idx, self.n - 1)], np.nan)  # (n, H)
        self.y_future_raw = np.where(idx < self.n, self.y_raw[np.minimum(idx, self.n - 1)], np.nan)


def _fwd(y, cfg):
    return np.log(np.maximum(y, float(cfg["data"].get("y_floor", 1e-6)))) if cfg["data"].get("y_transform") == "log" else y


def _inv(y, cfg):
    return np.exp(y) if cfg["data"].get("y_transform") == "log" else y


def feature_columns(trips_df: pd.DataFrame, cfg) -> list[str]:
    trips_df["log_secs_since_ho"] = np.log1p(trips_df["secs_since_ho"])
    trips_df["y_feat"] = _fwd(trips_df["y"].to_numpy(), cfg)
    trips_df["y_missing"] = trips_df["y"].isna().astype(float)
    return ["y_feat", "y_missing", "handover", "log_secs_since_ho", *cfg["data"]["covariates"]]


class OriginTensors:
    """All training samples on the GPU. x = features [t-L+1, t], y = target at t+h, v = onset label at origin t.

    Windows are built from indices per batch, so nothing is copied from CPU to GPU during training.
"""

    def __init__(self, trips, xs, L, device):
        starts = np.cumsum([0] + [len(x) for x in xs])
        idx = []
        for s, tr in zip(starts, trips):
            ok = ~np.isnan(tr.y_future_n).any(axis=1) & ~np.isnan(tr.onset).any(axis=1)
            ok[: L - 1] = False                     # windows never cross a trip boundary
            idx.append(np.flatnonzero(ok) + s)
        as_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.X = as_t(np.concatenate(xs))
        self.Y = as_t(np.nan_to_num(np.concatenate([tr.y_future_n for tr in trips]))).unsqueeze(-1)
        self.V = as_t(np.nan_to_num(np.concatenate([tr.onset for tr in trips]))).unsqueeze(-1)
        self.last = as_t(np.concatenate([tr.last_n for tr in trips])).unsqueeze(-1)
        self.idx = torch.as_tensor(np.concatenate(idx), device=device)
        self.off = torch.arange(-L + 1, 1, device=device)

    def __len__(self):
        return len(self.idx)

    def batches(self, size, shuffle):
        order = self.idx[torch.randperm(len(self.idx), device=self.idx.device)] if shuffle else self.idx
        for b in order.split(size):
            yield self.X[b[:, None] + self.off], self.last[b], self.Y[b], self.V[b]


# ----------------------------------------------------------------------------- main
def run_fold(trips_df: pd.DataFrame, fold: dict, cfg: dict, seed: int = 0, verbose: bool = False,
             save_arrays: str | None = None, predictions_only: bool = False) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    H = cfg["window"]["horizons"]; L = cfg["window"]["lookback"]
    from src.data.trips import TASKS
    direction = TASKS[cfg["data"]["task"]]["sla"]
    sign = 1.0 if direction == "above" else -1.0

    feat_cols = feature_columns(trips_df, cfg)
    by = {k: trips_df[trips_df.trip_id.isin(fold[k])] for k in ("train", "val", "cal", "test")}

    # threshold from the training data only
    ev = cfg["events"]
    if ev["threshold"] == "percentile":
        tau_raw = percentile_threshold(by["train"].y.to_numpy(), ev["percentile"][direction])
    else:
        tau_raw = float(ev["fixed"])

    # normalisation from the training data only
    Xtr = by["train"][feat_cols].to_numpy(np.float64)
    # covariates that are entirely empty in the training data give NaN here and become 0 (unused) in prep()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd < 1e-8] = 1.0
    y_mu, y_sd = mu[0], sd[0]

    clip = float(cfg["data"].get("feature_clip") or np.inf)

    def prep(df):
        trs, xs = [], []
        for _, g in df.groupby("trip_id", sort=False):
            tr = Trip(g, feat_cols, cfg, tau_raw, direction)
            tr.y_future_n = (tr.y_future - y_mu) / y_sd
            # last value already observed at origin t (past only); 0 = training mean if there is none yet
            tr.last_n = np.nan_to_num((pd.Series(tr.y).ffill().to_numpy() - y_mu) / y_sd)
            trs.append(tr)
            xs.append(np.clip(np.nan_to_num((tr.feats_raw - mu) / sd), -clip, clip))
        order = np.argsort([g.timestamp.iloc[0] for _, g in df.groupby("trip_id", sort=False)])
        return [trs[i] for i in order], [xs[i] for i in order]

    T = {k: prep(by[k]) for k in by}
    tau_n = (_fwd(np.array([tau_raw]), cfg) - y_mu) / y_sd

    # ------------------------------------------------------------------ train the multi-task model
    mc, lc, tc = cfg["model"], cfg["loss"], cfg["train"]
    ds_tr = OriginTensors(*T["train"], L, device)
    ds_va = OriginTensors(*T["val"], L, device)
    if len(ds_tr) == 0 or len(ds_va) == 0:
        raise ValueError(f"fold{fold.get('fold')}: no training/validation samples")
    base_fit = BASELINES.get(mc["backbone"])
    if base_fit:
        t0 = time.time()
        base_predict, meta = base_fit(T["train"], T["val"], mc["quantiles"], L, seed=seed, cfg=cfg,
                                      y_mu=y_mu, y_sd=y_sd, tau_n=tau_n, sign=sign)
        train_time, best, ep = time.time() - t0, meta["val_loss"] or np.nan, meta["rounds"] - 1
    elif mc["backbone"] == "dlinear":
        model = DLinearMultiTask(len(feat_cols), H, mc["quantiles"], L).to(device)
    else:
        model = SLAMultiTask(len(feat_cols), 1, H, mc["quantiles"], mc["backbone"], mc["d_model"],
                             mc["n_layers"], mc["dropout"], L).to(device)
    if not base_fit:
        crit = SLALoss(mc["quantiles"], tau_n, np.array([sign]), lc["lambda_cls"], lc["mu_cons"],
                       lc["focal_gamma"], lc.get("horizon_weights")).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]))
        residual = bool(mc.get("residual", False))
        best, state, wait, t0 = np.inf, None, 0, time.time()
        for ep in range(tc["epochs"]):
            model.train()
            for x, la, y, v in ds_tr.batches(tc["batch_size"], shuffle=True):
                loss, _ = crit(*model(x, la if residual else None), y, v)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                vl = sum(crit(*model(x, la if residual else None), y, v)[0].item() * len(x)
                         for x, la, y, v in ds_va.batches(tc["batch_size"] * 4, shuffle=False)) / len(ds_va)
            if verbose:
                print(f"  epoch {ep + 1:3d} val_loss {vl:.4f}")
            if vl < best - 1e-5:
                best, state, wait = vl, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= tc["patience"]:
                    break
        model.load_state_dict(state)
        train_time = time.time() - t0

    # ------------------------------------------------------------------ predict every origin (in time order)
    @torch.no_grad()
    def predict(trs, xs):
        if not base_fit:
            model.eval()
        out = []
        for tr, x in zip(trs, xs):
            q = np.full((tr.n, len(H), len(mc["quantiles"])), np.nan)
            p = np.full((tr.n, len(H)), np.nan)
            if base_fit:
                t_start = time.time()
                qq, pp = base_predict(tr, x)
                q[L - 1:], p[L - 1:] = qq[L - 1:] * y_sd + y_mu, pp[L - 1:]
                tr.latency_ms = 1000 * (time.time() - t_start) / max(1, tr.n)
            elif tr.n >= L:
                last = torch.as_tensor(tr.last_n[L - 1:, None], dtype=torch.float32, device=device)
                win = np.lib.stride_tricks.sliding_window_view(x, L, axis=0).transpose(0, 2, 1)
                t_start = time.time()
                qq, lg = [], []
                for s in range(0, len(win), 4096):
                    a, b = model(torch.as_tensor(np.ascontiguousarray(win[s:s + 4096]), dtype=torch.float32, device=device),
                                 last[s:s + 4096] if residual else None)
                    qq.append(a[:, :, 0, :].cpu().numpy()); lg.append(torch.sigmoid(b[:, :, 0]).cpu().numpy())
                q[L - 1:] = np.concatenate(qq) * y_sd + y_mu
                p[L - 1:] = np.concatenate(lg)
                tr.latency_ms = 1000 * (time.time() - t_start) / max(1, len(win))
            out.append((q, p))
        return out

    P = {k: predict(*T[k]) for k in ("cal", "test")}
    if predictions_only:
        return {k: [dict(trip=tr.trip_id, operator=tr.operator, regime=tr.regime, y=tr.y_future, q=q, p=p, onset=tr.onset, events=tr.events)
                    for tr, (q, p) in zip(T[k][0], P[k])] for k in P}
    lo_i, mid_i, hi_i = 0, len(mc["quantiles"]) // 2, len(mc["quantiles"]) - 1
    blk, gap = cfg["split"]["block_s"], cfg["split"]["block_gap_s"]
    cal_trs, test_trs = T["cal"][0], T["test"][0]
    blocks_cal = [make_blocks(tr.n, blk, gap) for tr in cal_trs]

    # ------------------------------------------------------------------ 6a(1): prediction bands
    alpha = cfg["conformal"]["alpha"]
    valid_cal = [~np.isnan(tr.y_future).any(axis=1) & ~np.isnan(q[:, :, 0]).any(axis=1)
                 for tr, (q, _) in zip(cal_trs, P["cal"])]
    pick = B.sample_one_per_block(blocks_cal, valid_cal, seed)
    qlo_c = np.array([P["cal"][i][0][t, :, lo_i] for i, t in pick])
    qhi_c = np.array([P["cal"][i][0][t, :, hi_i] for i, t in pick])
    y_c = np.array([cal_trs[i].y_future[t] for i, t in pick])
    qhat_s, sig = B.fit_simultaneous(qlo_c, qhi_c, y_c, alpha)
    qhat_h = B.fit_per_horizon(qlo_c, qhi_c, y_c, alpha)
    qhat_b = B.fit_bonferroni(qlo_c, qhi_c, y_c, alpha)

    q_te = np.concatenate([q for q, _ in P["test"]])
    y_te = np.concatenate([tr.y_future for tr in test_trs])
    yr_te = np.concatenate([tr.y_future_raw for tr in test_trs])
    bands = {}
    for name, (qh, sg) in {"per_horizon": (qhat_h, None), "bonferroni": (qhat_b, None),
                           "simultaneous": (qhat_s, sig)}.items():
        lo, hi = B.apply_band(q_te[..., lo_i], q_te[..., hi_i], qh, sg)
        m, s_, w = EV.coverage(y_te, lo, hi)
        bands[name] = {"coverage": m.tolist(), "simultaneous_coverage": float(s_), "width_log": w.tolist()}
    lo_raw, hi_raw = q_te[..., lo_i], q_te[..., hi_i]
    m, s_, _ = EV.coverage(y_te, lo_raw, hi_raw)
    bands["raw_quantiles"] = {"coverage": m.tolist(), "simultaneous_coverage": float(s_)}

    # ------------------------------------------------------------------ 6a(2): LTT and reference policies
    lt = cfg["ltt"]
    p_cal = [p for _, p in P["cal"]]
    ev_cal = [tr.events for tr in cal_trs]
    sel_joint = ltt_select(p_cal, ev_cal, blocks_cal, lt, seed)
    sel_trip_units = ltt_select(p_cal, ev_cal, [[(0, tr.n)] for tr in cal_trs], lt, seed)  # ablation
    frontier = certifiable_frontier(p_cal, ev_cal, blocks_cal, lt, seed)
    j_main = H.index(lt["calm_main_horizon"])
    calm_cfg = {**lt, "lead_targets": [lt["calm_main_horizon"]],
                "alpha_lead": {str(lt["calm_main_horizon"]): lt["alpha_lead"][str(lt["calm_main_horizon"])]},
                "slopes": [0.0]}
    p_cal_main = [np.where(np.arange(len(H))[None, :] == j_main, p, np.nan) for p in p_cal]
    sel_calm = ltt_select(p_cal_main, ev_cal, blocks_cal, calm_cfg, seed)

    def evaluate_policy(lam, only_main=False):
        if lam is None:
            return None
        leads, tia_num, tia_den, far = [], 0.0, 0, []
        miss_b, tia_b = [], []
        for tr, (_, p) in zip(test_trs, P["test"]):
            pp = np.where(np.arange(len(H))[None, :] == j_main, p, np.nan) if only_main else p
            a = alarm_policy(pp, lam)
            leads.append(EV.lead_times(a, tr.events, lt["pre_onset_window"]))
            tia_num += a.sum(); tia_den += tr.n
            mb, tb = EV.unit_risks(a, tr.events, make_blocks(tr.n, blk, gap), lt["lead_targets"], lt["pre_onset_window"])
            miss_b.append(mb); tia_b.append(tb)
            far.append(EV.false_alarm_rate(a, tr.events, lt["pre_onset_window"]))
        leads = np.concatenate(leads)
        fin = leads[np.isfinite(leads)]
        miss_b = np.concatenate(miss_b)
        mr_block = [float(np.nanmean(c)) if (~np.isnan(c)).any() else None for c in miss_b.T]
        return {"MR": EV.miss_rates(leads, lt["lead_targets"]).tolist(), "TIA": tia_num / tia_den,
                # mean per block = the quantity guaranteed by LTT
                "MR_block": mr_block, "TIA_block": float(np.mean(np.concatenate(tia_b))),
                "FAR": float(np.mean(far)), "n_events": int(len(leads)),
                "lead_median": float(np.median(fin)) if len(fin) else None,
                "lead_quartiles": np.percentile(fin, [25, 75]).tolist() if len(fin) else None}

    policies = {
        "joint_ltt": {**sel_joint, "test": evaluate_policy(sel_joint["lambda"])},
        "joint_ltt_trip_units": {**sel_trip_units, "test": evaluate_policy(sel_trip_units["lambda"])},
        "calm_style": {**sel_calm, "test": evaluate_policy(sel_calm["lambda"], only_main=True)},
        "heuristic_p05": {"lambda": (0.5, 0.0), "test": evaluate_policy((0.5, 0.0))},
    }

    # ------------------------------------------------------------------ 6b: delayed ACI
    ac = cfg["aci"]
    aci_res = {}
    reg_te = np.concatenate([tr.regime for tr in test_trs])
    op_te = np.concatenate([np.full(tr.n, hash(tr.operator) % 97) for tr in test_trs])
    regime_key = reg_te * 100 + op_te
    saved = {}
    for j, h in enumerate(H):
        cs, cr = [], []
        for tr, (q, _) in zip(cal_trs, P["cal"]):
            s = B.cqr_scores(q[:, j, lo_i], q[:, j, hi_i], tr.y_future[:, j])
            cs.append(s[~np.isnan(s)]); cr.append(tr.regime[~np.isnan(s)])
        cs, cr = np.concatenate(cs), np.concatenate(cr)
        groups = {r: cs[cr == r] for r in np.unique(cr) if (cr == r).sum() >= HA_MIN_SCORES}
        y_j = np.where(np.isnan(q_te[:, j, lo_i]), np.nan, y_te[:, j])  # no prediction = no label
        a_ = (q_te[:, j, lo_i], q_te[:, j, hi_i], y_j, cs, h, alpha)
        runs = [(f"h{h}_g{g}_{var}", var, g) for g in ac["gammas"] for var in ac["variants"]]
        runs += [(f"h{h}_e{e}_{var}", var, e) for e in ac["qt_etas"] for var in ("qt_delayed", "qt_regime_delayed")]
        runs += [(f"h{h}_g{g}_{var}", var, g) for g in ac["gammas"] for var in ("ha_static", "ha_delayed")]
        for key, var, g in runs:
            if var.startswith("qt"):
                lo, hi, err, _ = ACI.run_quantile_tracking(*a_, g, regime_key if "regime" in var else None)
            elif var.startswith("ha_"):
                lo, hi, err, _ = ACI.run_aci(*a_, g, var[3:], cal_groups=groups, group=reg_te)
            else:
                lo, hi, err, _ = ACI.run_aci(*a_, g, var, regime_key)
            ok = ~np.isnan(err)
            if var in KEY_VARIANTS and g == (ac["qt_primary"] if var.startswith("qt") else ac["gamma_primary"]):
                saved[f"err_{var}_h{h}"] = np.where(ok, err, -1).astype(np.int8)
                saved[f"wid_{var}_h{h}"] = np.maximum(hi - lo, 0.0).astype(np.float32)
            w = np.maximum(hi[ok] - lo[ok], 0.0)                         # empty interval = width 0
            # an infinite interval (alpha_t <= 0) always covers; an empty interval always misses
            fin = w[np.isfinite(w)]
            aci_res[key] = {
                "miscoverage": float(err[ok].mean()),
                "miscoverage_by_regime": {int(r): float(err[ok & (reg_te == r)].mean()) for r in np.unique(reg_te[ok])},
                "width_log": float(fin.mean()) if len(fin) else None,
                "width_log_median": float(np.median(w)),                # including the infinite ones
                "infinite_frac": float(np.mean(np.isposinf(w))), "empty_frac": float(np.mean(hi[ok] < lo[ok])),
                "bound_prop2": ACI.long_run_bound(int(ok.sum()), h, g, alpha) if var == "delayed" else None}

    # ------------------------------------------------------------------ point accuracy
    med = _inv(q_te[..., mid_i], cfg)
    okp = ~np.isnan(yr_te) & ~np.isnan(med)
    mae = [float(np.mean(np.abs(med[okp[:, j], j] - yr_te[okp[:, j], j]))) for j in range(len(H))]
    qs = np.asarray(mc["quantiles"])
    diff = y_te[..., None] - q_te
    pin = np.nanmean(np.maximum(qs * diff, (qs - 1) * diff), axis=(0, 2))
    # persistence (last value) as the reference
    last = np.concatenate([pd.Series(tr.y_raw).ffill().to_numpy() for tr in test_trs])
    mae_pers = [float(np.nanmean(np.abs(last[okp[:, j]] - yr_te[okp[:, j], j]))) for j in range(len(H))]

    if save_arrays:
        np.savez_compressed(
            save_arrays, q=q_te.astype(np.float32), p=np.concatenate([p for _, p in P["test"]]).astype(np.float32),
            y=y_te.astype(np.float32), last=np.concatenate([pd.Series(tr.y).ffill().to_numpy() for tr in test_trs]).astype(np.float32),
            regime=reg_te.astype(np.int8), trip=np.concatenate([np.full(tr.n, tr.trip_id) for tr in test_trs]).astype(np.int32),
            t=np.concatenate([np.arange(tr.n) for tr in test_trs]).astype(np.int32), horizons=np.array(H), **saved)

    return _json({
        "task": cfg["data"]["task"], "fold": fold.get("fold"), "scenario": fold.get("scenario", "cross_trip"),
        "seed": seed, "backbone": mc["backbone"], "tau_raw": tau_raw, "direction": direction,
        "n_trips": {k: len(T[k][0]) for k in T}, "n_train_samples": len(ds_tr),
        "n_events": {k: int(sum(len(tr.events) for tr in T[k][0])) for k in T},
        "n_cal_blocks": int(sum(len(b) for b in blocks_cal)), "best_val_loss": float(best), "train_time_s": train_time, "epochs_run": ep + 1,
        "latency_ms_per_origin": float(np.mean([getattr(tr, "latency_ms", np.nan) for tr in test_trs])),
        "MAE": mae, "MAE_persistence": mae_pers, "pinball_log": pin.tolist(),
        "bands": bands, "policies": policies, "ltt_frontier": frontier, "aci": aci_res,
    })


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o
