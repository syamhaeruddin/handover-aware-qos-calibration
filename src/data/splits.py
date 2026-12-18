"""v3 pipeline, Stage 4: cross-calibration by trip, sub-trip blocks, transfer scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd


def trip_folds(trip_info: pd.DataFrame, k: int, cal_frac: float, val_frac: float, seed: int = 0) -> list[dict]:
    """K folds by trip, stratified by operator.

    For test fold i, the remaining trips are divided into calibration (cal_frac), then validation
    (val_frac of the rest) and training. The four sets are always disjoint.
    trip_info: index = trip_id, column operator.
"""
    rng = np.random.default_rng(seed)
    fold_of = pd.Series(-1, index=trip_info.index)
    for _, g in trip_info.groupby("operator"):
        ids = rng.permutation(g.index.to_numpy())
        for i, tid in enumerate(ids):
            fold_of[tid] = i % k
    folds = []
    for i in range(k):
        test = fold_of.index[fold_of == i].to_numpy()
        rest = trip_info.loc[fold_of != i]
        cal, val, tr = [], [], []
        for _, g in rest.groupby("operator"):
            ids = rng.permutation(g.index.to_numpy())
            n_cal = max(1, int(round(cal_frac * len(ids))))
            n_val = max(1, int(round(val_frac * (len(ids) - n_cal))))
            cal += list(ids[:n_cal]); val += list(ids[n_cal:n_cal + n_val]); tr += list(ids[n_cal + n_val:])
        folds.append({"fold": i, "train": np.array(tr), "val": np.array(val), "cal": np.array(cal), "test": test})
    return folds


def transfer_splits(trip_info: pd.DataFrame, val_frac: float, cal_frac: float, seed: int = 0) -> list[dict]:
    """Transfer scenarios that separate the operator effect from the vehicle effect.

    within_vehicle_transfer: train+calibrate on car a, test on car b with the SAME operator.
    cross_operator_transfer: train+calibrate on car a, test on car c with a DIFFERENT operator.
    The difference in performance loss between the two scenarios estimates the operator effect.
"""
    rng = np.random.default_rng(seed)
    out = []
    devs = trip_info.groupby("device").operator.first()
    for a, op_a in devs.items():
        src = rng.permutation(trip_info.index[trip_info.device == a].to_numpy())
        n_cal = max(1, int(round(cal_frac * len(src))))
        n_val = max(1, int(round(val_frac * (len(src) - n_cal))))
        base = {"cal": src[:n_cal], "val": src[n_cal:n_cal + n_val], "train": src[n_cal + n_val:]}
        for b, op_b in devs.items():
            if b == a:
                continue
            kind = "within_operator" if op_b == op_a else "cross_operator"
            out.append({**base, "fold": f"{a}->{b}", "scenario": kind,
                        "test": trip_info.index[trip_info.device == b].to_numpy()})
    return out


def make_blocks(n: int, block_len: int, gap: int, offset: int = 0) -> list[tuple[int, int]]:
    """Split the indices [0, n) into blocks [s, s+block_len) separated by a gap of `gap` seconds.

    The gap must be at least the longest horizon so that the labels of one block do not overlap the next block.
    A remainder shorter than half a block is dropped.
"""
    blocks, s = [], offset
    while s < n:
        e = min(s + block_len, n)
        if e - s >= block_len // 2:
            blocks.append((s, e))
        s = e + gap
    return blocks


def measurement_of(trip_info: pd.DataFrame) -> pd.Series:
    """Recording session number (measurement column) of each trip, from the trip_key 'op1-pc1-m0-p0'."""
    return trip_info.trip_key.str.extract(r"-m(\w+)-p\d+$")[0]


def session_folds(trip_info: pd.DataFrame, k: int, cal_frac: float, val_frac: float, seed: int = 0) -> list[dict]:
    """Like trip_folds, but a whole recording session belongs to one set only.

    The Berlin V2X cars record simultaneously in a convoy, so trip-wise splits place cars that are at the
    same place and time in both the training and the test data.
"""
    rng, m = np.random.default_rng(seed), measurement_of(trip_info)
    ids = lambda s: trip_info.index[m.isin(s)].to_numpy()
    order = rng.permutation(np.array(sorted(m.unique())))
    folds = []
    for i in range(k):
        rest = rng.permutation([x for j, x in enumerate(order) if j % k != i])
        n_cal = max(1, int(round(cal_frac * len(rest)))); n_val = max(1, int(round(val_frac * (len(rest) - n_cal))))
        folds.append({"fold": i, "test": ids(order[i::k]), "cal": ids(rest[:n_cal]), "val": ids(rest[n_cal:n_cal + n_val]), "train": ids(rest[n_cal + n_val:])})
    return folds


def session_transfer(trip_info: pd.DataFrame, val_frac: float, cal_frac: float, seed: int = 0) -> list[dict]:
    """Cross-vehicle and cross-operator transfer with one test session that is absent from the source car's data.

    Direction a -> b is tested per session; a direction is skipped if the source car lacks three other sessions
    (training, validation, calibration).
"""
    if "y_valid" in trip_info:                         # trips without a single label (e.g. pc2 session 1, delay) cannot be used
        trip_info = trip_info[trip_info.y_valid > 0]
    rng, m, out = np.random.default_rng(seed), measurement_of(trip_info), []
    dev = trip_info.groupby("device").operator.first()
    for a in dev.index:
        for s in sorted(m.unique()):
            src = trip_info.index[(trip_info.device == a) & (m != s)]
            ses = rng.permutation(np.array(sorted(m[src].unique())))
            if len(ses) < 3:
                continue
            n_cal = max(1, int(round(cal_frac * len(ses)))); n_val = max(1, int(round(val_frac * (len(ses) - n_cal))))
            part = {"cal": ses[:n_cal], "val": ses[n_cal:n_cal + n_val], "train": ses[n_cal + n_val:]}
            base = {p: src[m[src].isin(x)].to_numpy() for p, x in part.items()}
            for b in dev.index:
                te = trip_info.index[(trip_info.device == b) & (m == s)].to_numpy()
                if b != a and len(te):
                    out.append({**base, "fold": f"{a}->{b}_m{s}", "scenario": "within_operator" if dev[b] == dev[a] else "cross_operator", "test": te})
    return out
