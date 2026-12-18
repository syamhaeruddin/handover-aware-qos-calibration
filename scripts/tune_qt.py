"""Tune the online calibration per fold ONLY on its calibration trips, then evaluate once on the test data.

Rules (locked before the test results were seen): the calibration trips are split in two; scores are taken from one half and the
other half is replayed, then the halves are swapped. Each replay is repeated with an initial correction that is right (alpha 0.10),
too narrow (0.30) and too wide (0.03) to mimic an operator shift. Selection: qt_adaptive.select.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3 import finish, load_config  # noqa: E402
from src.calibration import aci as ACI  # noqa: E402
from src.calibration import qt_adaptive as QA  # noqa: E402
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.splits import transfer_splits, trip_folds  # noqa: E402
from src.data.trips import build_trips, summarize  # noqa: E402
from src.pipeline_v3 import run_fold  # noqa: E402

STARTS = (0.10, 0.30, 0.03)
BERLIN, IRISH = "configs/berlin_v2x_v3.yaml", "configs/irish_5g_v3.yaml"
JOBS = [(IRISH, "datarate_dl", "cross_trip")] + [(BERLIN, t, s) for s in ("cross_trip", "transfer") for t in ("datarate_dl", "datarate_ul", "delay")]


def flat(trs, j):
    q = np.concatenate([t["q"][:, j] for t in trs])
    y = np.concatenate([t["y"][:, j] for t in trs])
    g = np.concatenate([t["regime"] for t in trs])
    op = np.concatenate([np.full(len(t["y"]), t["operator"]) for t in trs])
    trip = np.concatenate([np.full(len(t["y"]), t["trip"]) for t in trs])
    tt = np.concatenate([np.arange(len(t["y"])) for t in trs])
    y = np.where(np.isnan(q[:, 0]), np.nan, y)
    return dict(lo=q[:, 0], hi=q[:, -1], y=y, g=g, key=g * 100 + op.astype(int), trip=trip, t=tt)


def cal_scores(d):
    ok = ~np.isnan(d["y"])
    return (d["lo"] - d["y"])[ok], (d["y"] - d["hi"])[ok], d["g"][ok]


def replay(cal, te, h, grid, start):
    return QA.run(te["lo"], te["hi"], te["y"], *cal_scores(cal), h, te["key"], te["g"], grid, start_alpha=start)


def tune(cal_trs, H):
    """Return the index of the configuration selected from the calibration trips only."""
    if len(cal_trs) >= 2:
        halves = [(cal_trs[::2], cal_trs[1::2]), (cal_trs[1::2], cal_trs[::2])]
    else:                                             # a single trip: first half and second half
        tr, n = cal_trs[0], len(cal_trs[0]["y"]) // 2
        cut = lambda a, b: [{k: (v[a:b] if k in ("regime", "y", "q") else v) for k, v in tr.items()}]
        halves = [(cut(0, n), cut(n + 60, None)), (cut(n + 60, None), cut(0, n))]
    v1 = QA.GRID.index(QA.V1)
    S, D = [], []
    for a, b in halves:
        for j, h in enumerate(H):
            ca, te = flat(a, j), flat(b, j)
            for st in STARTS:
                lo, hi, err = replay(ca, te, h, QA.GRID, st)
                s = np.nanmean(QA.interval_score(lo, hi, te["y"]), 0)
                S.append(s / s[v1]); D.append(QA.worst_regime(err, te["g"]))
    S, D = np.array(S), np.array(D)
    return QA.select(S, D), S.mean(0), D.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lightgbm,chronos2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default="results/runs/v5")
    ap.add_argument("--tune-only", action="store_true", help="write the selection without computing anything on the test data")
    a = ap.parse_args()
    for path, task, sc in JOBS:
        trips = None
        for bb in a.models.split(","):
            cfg = load_config(path, task, bb)
            H, s = cfg["window"]["horizons"], cfg["split"]
            seeds = [int(x) for x in a.seeds.split(",")] if bb not in ("chronos2", "timesfm", "persistence") else [0]
            if trips is None:
                trips = build_trips(load_raw_v3(cfg), cfg); info = summarize(trips)
            folds = trip_folds(info, s["k_folds"], s["cal_frac"], s["val_frac"]) if sc == "cross_trip" else transfer_splits(info, s["val_frac"], s["cal_frac"])
            for f in folds:
                for seed in seeds:
                    out = Path(a.out) / cfg["data"]["dataset"] / task / sc / bb / f"fold{f['fold']}_seed{seed}.npz".replace(">", "_")
                    meta = out.with_suffix(".json")
                    if (meta if a.tune_only else out).exists():
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    P = run_fold(trips, f, cfg, seed, predictions_only=True)
                    i, S, D = tune(P["cal"], H)
                    meta.write_text(json.dumps(dict(config=QA.GRID[i], score_relative=S[i], deviation_cal=D[i], n_cal_trips=len(P["cal"]),
                                                    scenario=f.get("scenario", "cross_trip"))), encoding="utf-8")
                    print(f"{task} {sc} {bb} fold {f['fold']} seed {seed}: {QA.GRID[i]} score{S[i]:.3f} deviation{D[i]:.3f}", flush=True)
                    if a.tune_only:
                        continue
                    sv = {}
                    for j, h in enumerate(H):
                        ca, te = flat(P["cal"], j), flat(P["test"], j)
                        lo, hi, err = replay(ca, te, h, [QA.GRID[i], QA.V1], 0.10)
                        R = {"v2": (lo[:, 0], hi[:, 0], err[:, 0]), "v1": (lo[:, 1], hi[:, 1], err[:, 1])}
                        cl, ch, cg = cal_scores(ca); cs = np.maximum(cl, ch)
                        gr = {r: cs[cg == r] for r in np.unique(cg) if (cg == r).sum() >= 100}
                        z = (te["lo"], te["hi"], te["y"], cs, h, 0.1, 0.01)
                        R["static"] = ACI.run_aci(*z, "static")[:3]
                        R["ha_static"] = ACI.run_aci(*z, "static", cal_groups=gr, group=te["g"])[:3]
                        R["ha_delayed"] = ACI.run_aci(*z, "delayed", cal_groups=gr, group=te["g"])[:3]
                        for v, (l_, u_, e_) in R.items():
                            sv[f"err_{v}_h{h}"] = np.where(np.isnan(e_), -1, e_).astype(np.int8)
                            sv[f"is_{v}_h{h}"] = QA.interval_score(l_, u_, te["y"]).astype(np.float32)
                            sv[f"w_{v}_h{h}"] = np.maximum(u_ - l_, 0).astype(np.float32)
                    np.savez_compressed(out, trip=te["trip"], t=te["t"], regime=te["g"], **sv)
    finish(0)


if __name__ == "__main__":
    main()
