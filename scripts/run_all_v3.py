"""Full queue of v3 experiments. Safe to stop (Ctrl+C) and restart: finished runs are skipped.

  python scripts/run_all_v3.py --dry-run     # show the queue and the remaining work
  python scripts/run_all_v3.py               # cross-trip + transfer, all tasks and backbones
  python scripts/run_all_v3.py --only cross_trip
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3 import config_hash, finish, is_done, load_config, run  # noqa: E402

BERLIN, IRISH, V2I = "configs/berlin_v2x_v3.yaml", "configs/irish_5g_v3.yaml", "configs/v2i_v3.yaml"
BACKBONES = ["persistence", "lstm", "tcn", "patchtst", "itransformer", "dlinear", "lightgbm", "chronos2", "timesfm"]
TASKS = ["datarate_dl", "datarate_ul", "delay"]
# Irish 5G has a single operator and a single vehicle, so it has no transfer scenario
JOBS = ([(V2I, "datarate_ul", b, "chronological") for b in BACKBONES]
        + [(BERLIN, t, b, "cross_trip") for t in TASKS for b in BACKBONES]
        + [(IRISH, "datarate_dl", b, "cross_trip") for b in BACKBONES]
        + [(BERLIN, t, b, "transfer") for t in TASKS for b in BACKBONES])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["cross_trip", "transfer", "chronological"])
    ap.add_argument("--models", help="comma-separated; use it to divide the queue over several processes")
    ap.add_argument("--out", default="results/runs/v4")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--session", action="store_true", help="Berlin V2X only, split by recording session")
    a = ap.parse_args()
    jobs = [j for j in JOBS if a.only in (None, j[3]) and (not a.models or j[2] in a.models.split(","))]
    if a.session:
        jobs = [j for j in jobs if j[0] == BERLIN]
    failed, t0 = 0, time.time()
    for i, (path, task, bb, scen) in enumerate(jobs, 1):
        cfg = load_config(path, task, bb)
        if a.dry_run:
            ds = cfg["data"]["dataset"]
            n_fold = cfg["split"]["k_folds"] if scen == "cross_trip" else 2 if scen == "chronological" else 12     # 12 = 4 vehicles x 3 destinations
            done = sum(is_done(p, config_hash(cfg)) for p in (Path(a.out) / ds / task / scen / bb).glob("*.json"))
            print(f"{i:2d}. {ds:11s} {task:12s} {scen:11s} {bb:9s} finished{done}/{n_fold * len(cfg['train']['seeds'])}")
            continue
        print(f"\n=== {i}/{len(jobs)} | elapsed{(time.time() - t0) / 3600:.1f} h ===", flush=True)
        failed += run(cfg, scen, a.out, session=a.session)
    if not a.dry_run:
        print(f"\nDone. Failed:{failed}. Summarise with: python scripts/summarize_v3.py", flush=True)
    finish(1 if failed else 0)


if __name__ == "__main__":
    main()
