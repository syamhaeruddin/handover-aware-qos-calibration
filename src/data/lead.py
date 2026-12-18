"""RQ4: features of the lead vehicle in the Berlin V2X convoy (pc4 ahead of pc1 on operator 1, pc2 ahead of pc3 on operator 2).

All features at second t use only the recordings of both cars up to second t. `delay_s` shifts the recording of the lead car into the past:
0 = the RQ4 variant, 120 = placebo (same number and type of features, outdated information).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAIRS = {"pc1": "pc4", "pc3": "pc2"}
LEAD = ["l_y", "l_ymin10", "l_dy5", "l_snr", "l_rsrp", "l_ho", "l_samecell", "l_dist", "l_lag", "l_present"]
NEAR, MAX_LAG, MAX_DIST = 25.0, 300, 500.0


def positions(raw: pd.DataFrame) -> dict:
    d = raw.rename_axis("timestamp").reset_index() if isinstance(raw.index, pd.DatetimeIndex) else raw
    out = {}
    for k, g in d.groupby(["measurement", "device"]):
        g = g.drop_duplicates("timestamp").set_index("timestamp").sort_index()[["Latitude", "Longitude"]].resample("1s").mean().ffill(limit=3)
        out[(str(k[0]), k[1])] = pd.DataFrame({"x": (g.Longitude - 13.3) * 111320 * np.cos(np.radians(52.5)), "y": (g.Latitude - 52.5) * 110540})
    return out


def lag_behind(F: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Seconds since the lead car first arrived (on its most recent visit) within radius NEAR of the follower's current position; NaN if > MAX_LAG."""
    out = np.full(len(F), np.nan)
    for t in range(len(F)):
        a = max(0, t - MAX_LAG)
        near = np.hypot(*(L[a:t + 1] - F[t]).T) < NEAR
        idx = np.flatnonzero(near)
        if len(idx):
            k = idx[-1]
            while k > 0 and near[k - 1]:
                k -= 1
            out[t] = t - (a + k)
    return out


def add_lead(trips: pd.DataFrame, raw: pd.DataFrame, cfg: dict, delay_s: int = 0) -> pd.DataFrame:
    pos, floor = positions(raw), float(cfg["data"].get("y_floor", 1e-6))
    T = trips.copy()
    for c in LEAD:
        T[c] = np.nan
    T["l_present"] = 0.0
    ses = T.trip_key.str.extract(r"-m(\w+)-p\d+$")[0]
    for (m, dev), g in T.groupby([ses, "device"]):
        lead = T[(ses == m) & (T.device == PAIRS.get(dev))]
        if not len(lead):
            continue
        ts = pd.DatetimeIndex(g.timestamp)
        l = lead.set_index("timestamp").sort_index()
        ly = np.log(np.maximum(l.y, floor)).ffill(limit=3)
        grid = pd.date_range(min(ts.min(), l.index.min()), max(ts.max(), l.index.max()), freq="1s")
        S = pd.DataFrame({"l_y": ly, "l_snr": l["PCell_SNR_1"], "l_rsrp": l["PCell_RSRP_max"], "l_ho": np.log1p(l.secs_since_ho), "cell": l.cell_id}).reindex(grid)
        S["l_ymin10"] = S.l_y.rolling(10, min_periods=1).min(); S["l_dy5"] = S.l_y - S.l_y.shift(5)
        S = S.shift(delay_s).reindex(ts)
        pf, pl = (pos[(m, d)].reindex(ts).to_numpy() for d in (dev, PAIRS[dev]))
        dist, lag = np.hypot(*(pl - pf).T), lag_behind(pf, pl)
        present = S.l_y.notna().to_numpy() & ((dist <= MAX_DIST) | ~np.isnan(lag))
        S["l_dist"], S["l_lag"] = np.minimum(dist, MAX_DIST), np.where(np.isnan(lag), MAX_LAG, lag)
        S["l_samecell"] = np.where(S.cell.isna(), np.nan, (S.cell.to_numpy() == g.cell_id.to_numpy()).astype(float))
        S.loc[~present, :] = np.nan
        T.loc[g.index, LEAD[:-1]] = S[LEAD[:-1]].to_numpy(float); T.loc[g.index, "l_present"] = present.astype(float)
    return T
