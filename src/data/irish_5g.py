"""Reader for Irish 5G (Raca et al., MMSys 2020) into the same raw schema as Berlin V2X for the v3 pipeline.

Only the Download/Driving traces are used: in the Netflix and Amazon Prime traces the bitrate is limited by the
video player (zero between video chunks), so a low bitrate there is not a network degradation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.conext26 import load_conext26
from src.data.v2i import load_v2i

NUM = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "Speed"]


def load_irish(root: str) -> pd.DataFrame:
    """One CSV file = one trip. Output: 1 s DatetimeIndex, datarate in bit/s."""
    files = sorted(Path(root).glob("Download/Driving/**/*.csv"))
    if not files:
        raise FileNotFoundError(f"No Download/Driving CSV files in{root}")
    out = []
    for i, f in enumerate(files):
        d = pd.read_csv(f, na_values="-")
        d["timestamp"] = pd.to_datetime(d["Timestamp"], format="%Y.%m.%d_%H.%M.%S")
        d["datarate"] = d["DL_bitrate"].astype(float) * 1000.0      # kbps -> bit/s
        d.loc[d["State"] == "I", "datarate"] = np.nan               # idle = no download in progress, not a degradation
        d["is_5g"] = (d["NetworkMode"] == "5G").astype(float)
        g = d.groupby("timestamp")                                  # some seconds are recorded twice
        s = g[[*NUM, "is_5g", "datarate"]].mean()
        s["RAWCELLID"] = g["RAWCELLID"].last()
        # the logger samples every +-1.15 s, so about 13% of the seconds are empty: fill 1 s with the PAST value
        s = s.resample("1s").asfreq().ffill(limit=1)
        s["operator"], s["device"], s["measurement"] = 1, "irish", i
        s["measured_qos"], s["direction"] = "datarate", "downlink"
        out.append(s)
    return pd.concat(out)


def load_raw_v3(cfg: dict) -> pd.DataFrame:
    """Choose the reader according to data.dataset (berlin_v2x | irish_5g | v2i)."""
    d = cfg["data"]
    if d.get("dataset", "berlin_v2x") == "irish_5g":
        return load_irish(d["raw_path"])
    if d["dataset"] == "v2i":
        return load_v2i(d["raw_path"])
    if d["dataset"].startswith("conext26"):
        return load_conext26(d["raw_path"])
    return pd.read_parquet(d["raw_path"])
