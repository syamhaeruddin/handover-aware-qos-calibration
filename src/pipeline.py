"""Full pipeline: split -> normalisation -> training -> conformal calibration -> evaluation."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.calibration.conformal import alarm_threshold_for_far, cqr_apply, cqr_fit, interval_alarm
from src.data.sla import point_violation, window_violation
from src.data.windowing import MultiHorizonDataset, Scaler, chronological_split
from src.eval import metrics as M
from src.models.multitask import SLALoss, SLAMultiTask


def build_arrays(df: pd.DataFrame, cfg: dict):
    """Split a long DataFrame by segment and by part (train/val/cal/test)."""
    c = cfg["data"]["columns"]
    targets = c["targets"]
    feat_cols = [*targets, *c["covariates"]] + [k for k in ("hour_sin", "hour_cos", "dow") if k in df.columns]
    rules = cfg["sla"]["rules"]
    label_type = cfg["sla"].get("label_type", "point")

    parts = {k: {"x": [], "y": [], "v": []} for k in ("train", "val", "cal", "test")}
    for _, g in df.groupby("segment_id", sort=True):
        x = g[feat_cols].to_numpy(np.float64)
        y = g[targets].to_numpy(np.float64)
        v = np.stack([point_violation(y[:, j], float(rules[t]["threshold"]), rules[t]["direction"])
                      for j, t in enumerate(targets)], axis=1)
        v[np.isnan(y)] = np.nan
        if label_type == "window":
            w = cfg["sla"]["window"]
            v = np.stack([window_violation(np.nan_to_num(v[:, j]), w["size"], w["frac"])
                          for j in range(len(targets))], axis=1)
        for name, sl in zip(parts, chronological_split(len(g), cfg["split"]["ratios"])):
            parts[name]["x"].append(x[sl]); parts[name]["y"].append(y[sl]); parts[name]["v"].append(v[sl])

    scaler = Scaler.fit(np.concatenate(parts["train"]["x"]))
    tidx = list(range(len(targets)))  # target = first feature columns
    for p in parts.values():
        p["x"] = [scaler.transform(a) for a in p["x"]]
        p["y"] = [(a - scaler.mean[tidx]) / scaler.std[tidx] for a in p["y"]]
    return parts, scaler, feat_cols, tidx


def make_loader(part, cfg, shuffle):
    ds = MultiHorizonDataset(part["x"], part["y"], part["v"], cfg["window"]["lookback"], cfg["window"]["horizons"])
    return ds, DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=shuffle, drop_last=False)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    Q, P, Y, V = [], [], [], []
    for x, y, v in loader:
        q, logit = model(x.to(device))
        Q.append(q.cpu().numpy()); P.append(torch.sigmoid(logit).cpu().numpy())
        Y.append(y.numpy()); V.append(v.numpy())
    return np.concatenate(Q), np.concatenate(P), np.concatenate(Y), np.concatenate(V)


def run(df: pd.DataFrame, cfg: dict, seed: int = 0, out_dir: str | None = None, verbose: bool = True):
    torch.manual_seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts, scaler, feat_cols, tidx = build_arrays(df, cfg)
    targets = cfg["data"]["columns"]["targets"]
    rules = cfg["sla"]["rules"]
    tau = np.array([float(rules[t]["threshold"]) for t in targets])
    sign = np.array([1.0 if rules[t]["direction"] == "above" else -1.0 for t in targets])
    tau_norm = (tau - scaler.mean[tidx]) / scaler.std[tidx]

    ds_tr, dl_tr = make_loader(parts["train"], cfg, True)
    _, dl_va = make_loader(parts["val"], cfg, False)
    _, dl_ca = make_loader(parts["cal"], cfg, False)
    _, dl_te = make_loader(parts["test"], cfg, False)

    mc, lc = cfg["model"], cfg["loss"]
    model = SLAMultiTask(len(feat_cols), len(targets), cfg["window"]["horizons"], mc["quantiles"],
                         mc["backbone"], mc["d_model"], mc["n_layers"], mc["dropout"],
                         cfg["window"]["lookback"]).to(device)
    crit = SLALoss(mc["quantiles"], tau_norm, sign, lc["lambda_cls"], lc["mu_cons"], lc["focal_gamma"],
                   lc.get("horizon_weights")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]))

    best, best_state, wait, t0 = np.inf, None, 0, time.time()
    for ep in range(cfg["train"]["epochs"]):
        model.train()
        for x, y, v in dl_tr:
            q, logit = model(x.to(device))
            loss, _ = crit(q, logit, y.to(device), v.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([crit(*model(x.to(device)), y.to(device), v.to(device))[0].item() for x, y, v in dl_va])
        if verbose:
            print(f"epoch {ep + 1:3d}  val_loss {vl:.4f}")
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["train"]["patience"]:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # --- predict and return to the original scale ---
    def denorm(a):  # a: (..., K)
        return a * scaler.std[tidx] + scaler.mean[tidx]

    qs = mc["quantiles"]
    lo_i, mid_i, hi_i = 0, int(np.argmin(np.abs(np.array(qs) - 0.5))), len(qs) - 1
    q_ca, p_ca, y_ca, v_ca = predict(model, dl_ca, device)
    q_te, p_te, y_te, v_te = predict(model, dl_te, device)
    q_ca = denorm(np.moveaxis(q_ca, -1, 0)); q_ca = np.moveaxis(q_ca, 0, -1)
    q_te = denorm(np.moveaxis(q_te, -1, 0)); q_te = np.moveaxis(q_te, 0, -1)
    y_ca, y_te = denorm(y_ca), denorm(y_te)

    # --- conformal ---
    alpha = cfg["conformal"]["alpha"]
    qhat = cqr_fit(q_ca[..., lo_i], q_ca[..., hi_i], y_ca, alpha)
    lo, hi = cqr_apply(q_te[..., lo_i], q_te[..., hi_i], qhat)
    thr = alarm_threshold_for_far(p_ca, v_ca, cfg["conformal"].get("max_far", 0.1))

    # --- alarm ---
    alarm_cls = (p_te >= thr).astype(np.float32)                              # classification head
    alarm_reg = np.where(sign > 0, q_te[..., mid_i] > tau, q_te[..., mid_i] < tau).astype(np.float32)  # regression, then threshold
    alarm_int = interval_alarm(lo, hi, tau, sign)                              # conformal interval

    # persistence MAE on the training data for MASE (1-step horizon)
    y_tr = np.concatenate([scaler.inverse(a, tidx) for a in parts["train"]["y"]])
    naive_mae = np.nanmean(np.abs(np.diff(y_tr, axis=0)), axis=0)

    res = {
        "seed": seed, "backbone": mc["backbone"], "n_train": len(ds_tr), "train_time_s": train_time,
        "n_params": sum(p.numel() for p in model.parameters()),
        "horizons": cfg["window"]["horizons"], "targets": targets,
        "point": M.point_metrics(y_te, q_te[..., mid_i], naive_mae),
        "quantile": M.quantile_metrics(y_te, q_te, qs),
        "interval_raw": M.interval_metrics(y_te, q_te[..., lo_i], q_te[..., hi_i]),
        "interval_conformal": M.interval_metrics(y_te, lo, hi),
        "cls_head": M.classification_metrics(p_te, v_te, alarm_cls),
        "reg_then_threshold": M.classification_metrics(alarm_reg, v_te, alarm_reg),
        "interval_alarm": M.classification_metrics(alarm_int, v_te, alarm_int),
    }
    res = _to_json(res)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(out_dir) / f"{mc['backbone']}_seed{seed}.json", "w") as f:
            json.dump(res, f, indent=2)
    return res


def _to_json(o):
    if isinstance(o, dict):
        return {k: _to_json(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return np.where(np.isnan(o), None, o).tolist() if o.dtype.kind == "f" else o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o
