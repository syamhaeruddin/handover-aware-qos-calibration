"""python scripts/preprocess.py --config configs/berlin_v2x.yaml"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.berlin_v2x import load_raw, to_segments  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
cfg = yaml.safe_load(open(ap.parse_args().config))

df = to_segments(load_raw(cfg["data"]["raw_path"]), cfg)
Path(cfg["data"]["processed_path"]).parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(cfg["data"]["processed_path"])
targets = cfg["data"]["columns"]["targets"]
print(f"Saved{len(df):,} rows,{df['segment_id'].nunique()} segments ->{cfg['data']['processed_path']}")
print(df[targets].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).T)
