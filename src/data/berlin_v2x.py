"""Preprocess Berlin V2X (cellular data) into 1-second time series per segment.

Column names come from the config; check them first with scripts/inspect_berlin_v2x.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    # Berlin V2X stores time as a DatetimeIndex (Europe/Berlin); turn it into a `timestamp` column.
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.rename_axis("timestamp").reset_index()
    return df


def to_segments(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a long DataFrame: `segment_id` column, time (index), targets, covariates.

    Steps: select columns -> resample each segment to `resample` (mean) ->
    interpolate short gaps -> drop rows that are still empty.
"""
    c = cfg["data"]["columns"]
    keep = [c["time"], *c["segment"], *c["targets"], *c["covariates"]]
    missing = [k for k in keep if k not in df.columns]
    if missing:
        raise KeyError(
            f"Columns not found:{missing}. Run scripts/inspect_berlin_v2x.py"
            "and adjust the data.columns section of configs/*.yaml."
        )
    df = df[keep].copy()
    if cfg["data"].get("operator_filter") is not None and "operator" in df.columns:
        df = df[df["operator"] == cfg["data"]["operator_filter"]]
    df[c["time"]] = pd.to_datetime(df[c["time"]])

    num_cols = [*c["targets"], *c["covariates"]]
    out = []
    for seg_id, (key, g) in enumerate(df.groupby(c["segment"], sort=True)):
        g = g.set_index(c["time"]).sort_index()[num_cols]
        g = g.resample(cfg["data"]["resample"]).mean()
        g = g.interpolate(limit=cfg["data"]["max_gap_fill"], limit_area="inside")
        g["segment_id"] = seg_id
        g["segment_key"] = str(key)
        out.append(g)
    res = pd.concat(out)
    if cfg["data"]["columns"].get("calendar", False):
        res["hour_sin"] = np.sin(2 * np.pi * res.index.hour / 24)
        res["hour_cos"] = np.cos(2 * np.pi * res.index.hour / 24)
        res["dow"] = res.index.dayofweek.astype(float)
    return res
