"""v3 pipeline, Stage 3: trips per measurement campaign, 1-second grid, handover detection.

In Berlin V2X each trip (operator, device, measurement) measures only one campaign:
downlink datarate, uplink datarate, or delay (ping). Each target is therefore modelled
as a separate task, only on the trips of the campaign that measures it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# task -> (campaign filter, target column, violation direction)
TASKS = {
    "datarate_dl": {"measured_qos": "datarate", "direction": "downlink", "target": "datarate", "sla": "below"},
    "datarate_ul": {"measured_qos": "datarate", "direction": "uplink", "target": "datarate", "sla": "below"},
    "delay": {"measured_qos": "delay", "direction": None, "target": "ping_ms", "sla": "above"},
}


def regime_of(secs_since_ho: np.ndarray, edges: list[float]) -> np.ndarray:
    """Handover regime: index of the interval [edges[i], edges[i+1]) containing the seconds since the last handover."""
    return np.clip(np.searchsorted(np.asarray(edges[1:]), secs_since_ho, side="right"), 0, len(edges) - 2)


def build_trips(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a long DataFrame on a 1-second grid for one task.

    Output columns: trip_id, trip_key, operator, device, t (seconds since the start of the trip), timestamp,
    y (target, original scale), covariates, cell_id, handover (0/1), secs_since_ho, regime.
    A recording is cut into several trips when there is a gap of > max_gap_s seconds.
"""
    d = cfg["data"]
    task = TASKS[d["task"]]
    cov = list(d["covariates"])
    df = raw
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.rename_axis("timestamp").reset_index()
    m = df["measured_qos"] == task["measured_qos"]
    if task["direction"] is not None:
        m &= df["direction"] == task["direction"]
    if d.get("operator_filter") is not None:
        m &= df["operator"] == d["operator_filter"]
    df = df.loc[m, ["timestamp", "operator", "device", "measurement", task["target"], d["cell_col"], *cov, *(["ho_since"] if "ho_since" in df else [])]]
    df = df.rename(columns={task["target"]: "y", d["cell_col"]: "cell_id"})

    out, trip_id = [], 0
    for (op, dev, meas), g in df.groupby(["operator", "device", "measurement"], sort=True):
        g = g.set_index("timestamp").sort_index()
        g = g[~g.index.duplicated()]
        num = g[["y", *cov]].resample("1s").mean()
        cell = g["cell_id"].resample("1s").last()
        present = g["y"].resample("1s").count() + g[cov[0]].resample("1s").count() > 0
        num["cell_id"] = cell
        if "ho_since" in g:
            num["ho_since"] = g["ho_since"].resample("1s").last()
        # cut at long gaps without any measurement
        gap_run = (~present).groupby(present.cumsum()).cumsum()
        cut = (gap_run > d["max_gap_s"]).to_numpy()
        piece = np.cumsum(np.r_[0, np.diff(cut.astype(int)) == -1])
        num = num.loc[~cut]
        piece = piece[~cut]
        for p in np.unique(piece):
            s = num.loc[piece == p].copy()
            if len(s) < d["min_trip_s"]:
                continue
            # fill short gaps with past values only (no leakage from the future)
            s[cov] = s[cov].ffill(limit=d["ffill_limit"])
            s["cell_id"] = s["cell_id"].ffill()
            ho = (s["cell_id"] != s["cell_id"].shift()) & s["cell_id"].notna() & s["cell_id"].shift().notna()
            s["handover"] = ho.astype(np.int8).to_numpy()
            s["secs_since_ho"] = _secs_since(s["handover"].to_numpy(), cap=d["ho_cap_s"])
            if "ho_since" in s:                      # history of cell changes before the segment starts (CoNEXT '26)
                s["secs_since_ho"] = s.pop("ho_since").fillna(d["ho_cap_s"]).clip(upper=d["ho_cap_s"]).astype(float)
            s["regime"] = regime_of(s["secs_since_ho"].to_numpy(), d["regime_edges"])
            s["t"] = np.arange(len(s))
            s["trip_id"], s["trip_key"] = trip_id, f"op{op}-{dev}-m{meas}-p{p}"
            s["operator"], s["device"] = op, dev
            out.append(s.rename_axis("timestamp").reset_index())
            trip_id += 1
    res = pd.concat(out, ignore_index=True)
    if d.get("y_clip") is not None:  # extreme outliers (e.g. a 110 s ping) are clipped to a physical limit
        res["y"] = res["y"].clip(upper=float(d["y_clip"]))
    return res


def _secs_since(ho: np.ndarray, cap: int) -> np.ndarray:
    """Seconds since the last handover; before the first handover the value is `cap`."""
    out = np.empty(len(ho), dtype=np.float64)
    last = None
    for i, h in enumerate(ho):
        if h:
            last = i
        out[i] = cap if last is None else min(i - last, cap)
    return out


def summarize(trips: pd.DataFrame) -> pd.DataFrame:
    g = trips.groupby("trip_id")
    return pd.DataFrame({
        "trip_key": g.trip_key.first(), "operator": g.operator.first(), "device": g.device.first(),
        "start": g.timestamp.first(), "len_s": g.size(), "y_valid": g.y.count(),
        "handovers": g.handover.sum(),
    })
