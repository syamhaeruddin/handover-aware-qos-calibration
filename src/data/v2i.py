"""Reader for V2I Munich (Huawei MRC; Boban et al. 2022, used by Skocaj et al. 2023): an additional case study.

One continuous 50-minute recording, one car, one base station, no cell ID column -> no handovers. Cross-calibration by trip is
therefore not possible; a chronological split is used (training < validation < calibration < test) with two rolling
origins and a 60 s gap between the parts, so that the labels of one part do not touch the next.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["ue", "lon", "lat", "alt", "Speed", "gps_time", "DL_SNR", "dl_mcs", "dl_mbps", "UL_SINR", "ul_mcs", "ul_mbps"]
ROLES = ("train", "val", "cal", "test")
# end of each part as a fraction of the recording; the test parts of the two folds do not overlap
CUTS = ((0.35, 0.45, 0.60, 0.80), (0.50, 0.60, 0.80, 1.00))


def load_v2i(root: str, purge_s: int = 60) -> pd.DataFrame:
    d = pd.read_csv(next(Path(root).glob("*.csv")), skiprows=1, header=0, names=COLS)   # row 1 = licence text
    d["timestamp"] = pd.to_datetime("2022-01-01 " + d["gps_time"].astype(int).astype(str).str.zfill(6),
                                    format="%Y-%m-%d %H%M%S")      # the date is not recorded; only the clock time is meaningful
    s = d.groupby("timestamp")[["UL_SINR", "DL_SNR", "Speed"]].mean()
    s["datarate"] = d.groupby("timestamp")["ul_mbps"].mean() * 1e6   # Mbps -> bit/s
    s = s.resample("1s").asfreq().ffill(limit=1)                     # 2 s jumps: fill with the past value
    s["cell"], s["operator"], s["device"] = 0, 1, "v2i"
    s["measured_qos"], s["direction"] = "datarate", "uplink"
    out = []
    for k, cuts in enumerate(CUTS):
        e = (np.array(cuts) * len(s)).astype(int)
        for r, (a, b) in enumerate(zip([0, *(e[:-1] + purge_s)], e)):
            out.append(s.iloc[a:b].assign(measurement=10 * k + r))
    return pd.concat(out)


def v2i_folds(info: pd.DataFrame) -> list[dict]:
    """Folds from the measurement code = 10 * fold + role."""
    meas = info.trip_key.str.extract(r"-m(\d+)-")[0].astype(int)
    return [{"fold": k, "scenario": "chronological",
             **{role: info.index[meas == 10 * k + r].to_numpy() for r, role in enumerate(ROLES)}}
            for k in range(len(CUTS))]
