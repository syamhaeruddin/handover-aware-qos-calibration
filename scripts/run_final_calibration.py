"""Compute the final version (V2, step x min(1, sqrt(5/h))) on Berlin V2X and Irish 5G with the method that is ALREADY locked.

No tuning. Folds, seeds and models are the same as in v5. Both data sets had been seen while the method was developed,
so the results are supplementary (not a confirmatory test); the confirmatory test is in docs/confirmation_protocol_conext26.md.
Safe to stop and restart. Stops by itself when the computer is almost out of memory.
"""
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_conext26 import replay  # noqa: E402
from run_v3 import finish, load_config  # noqa: E402
from src.calibration import qt_adaptive as QA  # noqa: E402
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.splits import session_folds, session_transfer, transfer_splits, trip_folds  # noqa: E402
from src.data.trips import build_trips, summarize  # noqa: E402
from src.pipeline_v3 import run_fold  # noqa: E402
from tune_qt import JOBS, flat  # noqa: E402


def free_commit_gb():
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"a{i}", ctypes.c_ulonglong) for i in range(7)]
    m = M(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.a3 / 1e9                                    # ullAvailPageFile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/runs/v6"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--session", action="store_true", help="split by recording session, Berlin V2X only")
    ap.add_argument("--min-free-gb", type=float, default=1.0); ap.add_argument("--limit", type=int)
    a, n = ap.parse_args(), 0
    for path, task, sc in JOBS:
        if a.session and "berlin" not in path:
            continue
        trips = None
        for bb in ("chronos2", "lightgbm"):
            cfg = load_config(path, task, bb); H, s = cfg["window"]["horizons"], cfg["split"]
            if trips is None:
                trips = build_trips(load_raw_v3(cfg), cfg); info = summarize(trips)
            folds = trip_folds(info, s["k_folds"], s["cal_frac"], s["val_frac"]) if sc == "cross_trip" else transfer_splits(info, s["val_frac"], s["cal_frac"])
            if a.session:
                folds = session_folds(info, s["k_folds"], s["cal_frac"], s["val_frac"]) if sc == "cross_trip" else session_transfer(info, s["val_frac"], s["cal_frac"])
            for f in folds:
                for seed in range((2 if a.session and sc == "transfer" else a.seeds) if bb == "lightgbm" else 1):
                    out = Path(a.out) / cfg["data"]["dataset"] / task / sc / bb / f"fold{f['fold']}_seed{seed}.npz".replace(">", "_")
                    if out.exists():
                        continue
                    if free_commit_gb() < a.min_free_gb:
                        print(f"STOP: free commit memory{free_commit_gb():.1f} GB", flush=True); finish(3)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    P = run_fold(trips, f, cfg, seed, predictions_only=True)
                    sv = {}
                    for j, h in enumerate(H):
                        ca, te = flat(P["cal"], j), flat(P["test"], j)
                        for v, (lo, hi, e) in replay(ca, te, h).items():
                            sv[f"err_{v}_h{h}"] = np.where(np.isnan(e), -1, e).astype(np.int8)
                            sv[f"is_{v}_h{h}"] = QA.interval_score(lo, hi, te["y"]).astype(np.float32)
                    out.with_suffix(".json").write_text(json.dumps(dict(scenario=f.get("scenario", "cross_trip"), V1=QA.V1, V2=QA.V2)), encoding="utf-8")
                    tmp = out.with_suffix(".tmp.npz"); np.savez_compressed(tmp, trip=te["trip"], regime=te["g"], **sv); tmp.replace(out)
                    n += 1; print(task, sc, bb, out.stem, f"free{free_commit_gb():.1f} GB", flush=True)
                    if a.limit and n >= a.limit:
                        finish(0)
    finish(0)


if __name__ == "__main__":
    main()
