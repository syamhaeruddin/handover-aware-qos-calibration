"""Train the multi-task model for all seeds in the config and store the metrics in results/.

python scripts/train.py --config configs/berlin_v2x.yaml [--backbone patchtst]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--backbone", default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
if a.backbone:
    cfg["model"]["backbone"] = a.backbone

df = pd.read_parquet(cfg["data"]["processed_path"])
out = ROOT / "results" / "runs" / Path(a.config).stem
for seed in cfg["train"]["seeds"]:
    print(f"=== backbone={cfg['model']['backbone']} seed={seed} ===")
    run(df, cfg, seed=seed, out_dir=str(out))
print(f"Results saved in{out}")
