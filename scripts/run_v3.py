"""Run the v3 pipeline: one task, K cross folds by trip (or the transfer scenarios), several seeds.

Safe to stop and restart: folds already finished with the same configuration are skipped.

  python scripts/run_v3.py --config configs/berlin_v2x_v3.yaml --task delay --backbone lstm
  python scripts/run_v3.py --config configs/berlin_v2x_v3.yaml --task datarate_dl --scenario transfer
  python scripts/run_v3.py --config configs/irish_5g_v3.yaml
  python scripts/run_v3.py --config configs/berlin_v2x_v3.yaml --quick      # 1 fold, 1 seed, 2 epochs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.splits import session_folds, session_transfer, transfer_splits, trip_folds  # noqa: E402
from src.data.trips import build_trips, summarize  # noqa: E402
from src.data.v2i import v2i_folds  # noqa: E402
from src.pipeline_v3 import run_fold  # noqa: E402


def load_config(path, task=None, backbone=None, quick=False) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if task:
        cfg["data"]["task"] = task
    if backbone:
        cfg["model"]["backbone"] = backbone
    if cfg["model"]["backbone"] in ("persistence", "chronos2", "timesfm"):
        cfg["train"]["seeds"] = [0]          # no training; the seed only affects the sampling of calibration points
    over = cfg.pop("task_overrides", {})
    if cfg["data"].get("dataset") == "irish_5g" and cfg["data"]["task"] != "datarate_dl":
        raise SystemExit("Irish 5G only supports the task datarate_dl")
    for sec, vals in over.get(cfg["data"]["task"], {}).items():
        cfg[sec].update(vals)
    if quick:
        cfg["train"]["epochs"], cfg["train"]["seeds"] = 2, [0]
    return cfg


def config_hash(cfg: dict) -> str:
    """Configuration fingerprint; the list of seeds is left out so that adding seeds does not repeat earlier ones."""
    c = {**cfg, "train": {k: v for k, v in cfg["train"].items() if k != "seeds"}}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def is_done(path: Path, h: str) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("config_hash") == h
    except (OSError, ValueError):
        return False


def run(cfg: dict, scenario: str = "cross_trip", out_root: str = "results/runs/v3", quick: bool = False, session: bool = False) -> int:
    """Return the number of failed folds. session=True: a whole recording session belongs to one set only (Berlin V2X)."""
    trips = build_trips(load_raw_v3(cfg), cfg)
    info = summarize(trips)
    ds, task, bb = cfg["data"].get("dataset", "berlin_v2x"), cfg["data"]["task"], cfg["model"]["backbone"]
    print(f"[{ds}/{task}/{scenario}/{bb}] {len(info)} trips,{len(trips):,} seconds", flush=True)
    s = cfg["split"]
    folds = (v2i_folds(info) if scenario == "chronological"
             else trip_folds(info, s["k_folds"], s["cal_frac"], s["val_frac"]) if scenario == "cross_trip"
             else transfer_splits(info, s["val_frac"], s["cal_frac"]))
    if session:
        folds = session_folds(info, s["k_folds"], s["cal_frac"], s["val_frac"]) if scenario == "cross_trip" else session_transfer(info, s["val_frac"], s["cal_frac"])
        if scenario == "transfer":                   # 12 directions x several test sessions, hence 2 seeds as in v6_sessions
            cfg["train"]["seeds"] = cfg["train"]["seeds"][:2]
    folds = folds[:1] if quick else folds
    out = Path(out_root) / ds / task / scenario / bb
    out.mkdir(parents=True, exist_ok=True)
    h, failed = config_hash(cfg), 0
    for f in folds:
        for seed in cfg["train"]["seeds"]:
            path = out / f"fold{f['fold']}_seed{seed}.json".replace(">", "_")
            if is_done(path, h):
                continue
            if session and free_commit_gb() < 1.0:
                print(f"STOP: free commit memory{free_commit_gb():.1f} GB", flush=True); finish(3)
            t0 = time.time()
            try:
                r = run_fold(trips, f, cfg, seed, save_arrays=str(path.with_suffix(".npz")))
            except Exception as e:  # one failed fold does not stop the queue
                failed += 1
                print(f"  FAILED fold{f['fold']} seed {seed}: {e!r}", flush=True)
                continue
            r.update(dataset=ds, config_hash=h, total_time_s=time.time() - t0)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            print(f"  fold {f['fold']} seed {seed}: test events{r['n_events']['test']}, calibration blocks"
                  f"{r['n_cal_blocks']}, LTT={r['policies']['joint_ltt']['certified']}, simultaneous coverage"
                  f"{r['bands']['simultaneous']['simultaneous_coverage']:.3f}, epoch {r['epochs_run']}, "
                  f"{r['total_time_s']:.0f} s", flush=True)
    return failed


def free_commit_gb() -> float:
    """Commit memory that is still free (Windows); the computer is shared with other experiments."""
    import ctypes
    m = (ctypes.c_ulonglong * 8)(); ctypes.cast(m, ctypes.POINTER(ctypes.c_ulong))[0] = 64
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m[4] / 1e9


def finish(code: int):
    """Exit without tearing down CUDA. On Windows with torch 2.14.1+cu130 the process sometimes crashes
    (0xC0000409) when the interpreter shuts down, after all results have been saved, which gives a misleading exit code."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":  # os._exit still runs the DLL detach, which is where the crash occurs
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess(ctypes.c_void_p(k.GetCurrentProcess()), code)
    os._exit(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task")
    ap.add_argument("--backbone")
    ap.add_argument("--scenario", default="cross_trip", choices=["cross_trip", "transfer", "chronological"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config, a.task, a.backbone, a.quick)
    out = a.out or ("results/runs/v3_quick" if a.quick else "results/runs/v3")
    finish(1 if run(cfg, a.scenario, out, a.quick) else 0)


if __name__ == "__main__":
    main()
