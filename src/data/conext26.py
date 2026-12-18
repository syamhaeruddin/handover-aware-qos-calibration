"""Reader for CoNEXT '26 (NUWiNS, Zenodo 23677824) into the raw v3 schema: one segment = one direction in one run.

Each run contains about 120 s of saturated download followed by 120 s of saturated upload. Segment boundaries follow the dominant
direction (15 s rolling median); gaps of up to 15 s are merged, then 2 s are removed at each end. This segmentation uses the whole
run, so an outage right at the end of a segment may be cut off (a known limitation). Values inside a segment are not changed.
Disturbances of >= 8 s can produce short pieces of the opposite direction; build_trips drops them (min_trip_s = 80).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

S = "Smart Phone Smart Throughput Mobile Network {} Throughput [Mbps]"
COV = {"lte_rsrp": "LTE KPI PCell Serving RSRP[dBm]", "lte_rsrq": "LTE KPI PCell Serving RSRQ[dB]", "lte_sinr": "LTE KPI PCell SINR[dB]",
       "nr_rsrp": "5G KPI PCell RF Serving SS-RSRP [dBm]", "nr_rsrq": "5G KPI PCell RF Serving SS-RSRQ [dB]",
       "nr_sinr": "5G KPI PCell RF Serving SS-SINR [dB]", "speed": "GPS Speed (km/h)"}
PCI = {"lte": "LTE KPI PCell Serving PCI", "nr": "5G KPI PCell RF Serving PCI"}
OPS = {"AT&T": 1, "T-Mobile": 2, "Verizon": 3}


def segments(dl: np.ndarray, ul: np.ndarray, gap: int = 15, trim: int = 2) -> list[tuple[str, int, int]]:
    """Intervals [a, b) per direction from the per-second throughput."""
    m = pd.DataFrame({"d": dl, "u": ul}).fillna(0).rolling(15, center=True, min_periods=1).median()
    out = []
    for name, w in (("downlink", m.d > 3 * m.u), ("uplink", m.u > 3 * m.d)):
        i = np.flatnonzero(w.to_numpy())
        if len(i):
            cut = np.flatnonzero(np.diff(i) > gap)
            out += [(name, a + trim, b + 1 - trim) for a, b in zip(i[np.r_[0, cut + 1]], i[np.r_[cut, len(i) - 1]]) if b + 1 - a > 2 * trim]
    return out


def _runs(root: str, join_s: float = 2.0):
    """One run per output item. Recording fragments of the same operator with gaps <= join_s are joined (T-Mobile in trip3 is split
    into thousands of contiguous fragments). Spaces before the unit in column names (trip4) are normalised."""
    R = []
    need = [S.format("DL"), S.format("UL"), "Operator", "Timestamp", *COV.values(), *PCI.values()]
    norm = {c.replace(" [", "["): c for c in need}
    for i, f in enumerate(sorted(Path(root).glob("run_*.parquet"))):
        d = pd.read_parquet(f)
        d = d.rename(columns={c: norm[c.replace(" [", "[")] for c in d if c.replace(" [", "[") in norm})
        d = d[[c for c in need if c in d]]
        if len(d):
            R.append((d["Operator"].iloc[0], d.Timestamp.min(), d.Timestamp.max(), i, d))
    out, end, last = [], None, None
    for op, a, b, i, d in sorted(R, key=lambda r: (str(r[0]), r[1], r[3])):
        if op == last and a - end <= join_s:
            out[-1][1].append(d); end = max(end, b)
        else:
            out.append((i, [d])); end = b
        last = op
    for _, ds in sorted(out, key=lambda r: r[0]):
        yield ds[0] if len(ds) == 1 else pd.concat(ds, ignore_index=True).sort_values("Timestamp", kind="stable", ignore_index=True)


def load_conext26(root: str) -> pd.DataFrame:
    out, k = [], 0
    for d in _runs(root):
        op = OPS.get(d["Operator"].iloc[0])
        if op is None or d.Timestamp.max() - d.Timestamp.min() < 60 or S.format("DL") not in d or S.format("UL") not in d:
            continue
        sec = np.floor(d.Timestamp).astype("int64")
        num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, d.index)
        full = np.arange(sec.min(), sec.max() + 1)
        s = pd.DataFrame({n: num(c).groupby(sec).mean() for n, c in COV.items()} | {"dl": num(S.format("DL")).groupby(sec).mean(),
                         "ul": num(S.format("UL")).groupby(sec).mean()} | {n: num(c).groupby(sec).last() for n, c in PCI.items()}).reindex(full)
        s["is_5g"] = s.nr.notna().astype(float)
        # cell change = LTE or 5G PCI moves from one observed value to another observed value; computed over the whole run
        ho = np.zeros(len(s), bool)
        for n in PCI:
            p = s[n].ffill()
            ho |= ((p != p.shift()) & p.notna() & p.shift().notna()).to_numpy()
        s["cell_id"] = np.cumsum(ho)
        last = pd.Series(np.where(ho, np.arange(len(s)), np.nan)).ffill().to_numpy()
        s["ho_since"] = np.arange(len(s)) - last                    # NaN before the first change in the run
        s.index = pd.to_datetime(s.index, unit="s")
        for name, a, b in segments(s.dl.to_numpy(), s.ul.to_numpy()):
            g = s.iloc[a:b].copy()
            g["datarate"] = (g.dl if name == "downlink" else g.ul) * 1e6      # Mbps -> bit/s
            g["operator"], g["device"], g["measurement"] = op, f"op{op}", k
            g["measured_qos"], g["direction"] = "datarate", name
            out.append(g.drop(columns=["dl", "ul", *PCI]))
            k += 1
    return pd.concat(out)


def day_folds(info: pd.DataFrame, cal_frac: float, val_frac: float, seed: int = 0) -> list[dict]:
    """One recording day (all operators) becomes the test data; the rest is used for training, validation and calibration."""
    rng, day, out = np.random.default_rng(seed), info.start.dt.floor("D"), []
    for i, d in enumerate(sorted(day.unique())):
        p = {"train": [], "val": [], "cal": []}
        for _, g in info[day != d].groupby("operator"):
            ids = rng.permutation(g.index.to_numpy()); nc = max(1, round(cal_frac * len(ids))); nv = max(1, round(val_frac * (len(ids) - nc)))
            p["cal"] += [*ids[:nc]]; p["val"] += [*ids[nc:nc + nv]]; p["train"] += [*ids[nc + nv:]]
        out.append({"fold": i, "scenario": "cross_trip", "test": info.index[day == d].to_numpy(), **{a: np.array(b) for a, b in p.items()}})
    return out
