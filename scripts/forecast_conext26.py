"""Store the calibration and test quantile forecasts per CoNEXT '26 fold, so that calibration can be developed without retraining.

  python scripts/forecast_conext26.py --config configs/conext26_v3.yaml --out data/processed/forecasts/trip2
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3 import finish, load_config  # noqa: E402
from src.data.conext26 import day_folds  # noqa: E402
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.splits import transfer_splits  # noqa: E402
from src.data.trips import build_trips, summarize  # noqa: E402
from src.pipeline_v3 import run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/conext26_v3.yaml")
ap.add_argument("--out", default="data/processed/forecasts/trip2")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
raw = None
for task in ("datarate_dl", "datarate_ul"):
    for bb in ("chronos2", "lightgbm"):
        cfg = load_config(a.config, task, bb)
        raw = load_raw_v3(cfg) if raw is None else raw
        trips = build_trips(raw, cfg); info = summarize(trips); s = cfg["split"]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        info.assign(date=info.start.dt.strftime("%Y-%m-%d"))[["date"]].to_parquet(Path(a.out) / f"date_{task}.parquet")
        for f in transfer_splits(info, s["val_frac"], s["cal_frac"]) + day_folds(info, s["cal_frac"], s["val_frac"]):
            for seed in range(a.seeds if bb == "lightgbm" else 1):
                p = Path(a.out) / f"{task}__{bb}__{f['scenario']}__{str(f['fold']).replace('>', '_')}__{seed}.pkl"
                if p.exists():
                    continue
                p.parent.mkdir(parents=True, exist_ok=True)
                P = run_fold(trips, f, cfg, seed, predictions_only=True)
                p.write_bytes(pickle.dumps({k: P[k] for k in ("cal", "test")}))
                print(p.name, len(P["cal"]), len(P["test"]), flush=True)
finish(0)
