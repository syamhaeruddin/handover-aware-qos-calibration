"""Quick test of the whole pipeline with synthetic data (no data set download needed).

The synthetic series mimic QoS patterns: delay rises when SINR drops, throughput falls, with random spikes.
Run from the project folder:  python scripts/smoke_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import run  # noqa: E402


def synthetic(n_segments=4, length=3000, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(n_segments):
        t = np.arange(length)
        sinr = 15 + 6 * np.sin(2 * np.pi * t / 400 + s) + rng.normal(0, 1.5, length)
        sinr = pd.Series(sinr).rolling(5, min_periods=1).mean().to_numpy()
        spikes = (rng.random(length) < 0.01).astype(float)
        spikes = np.convolve(spikes, np.ones(15), mode="same")
        delay = 40 + 3 * np.maximum(0, 15 - sinr) ** 1.5 + 60 * spikes + rng.gamma(2, 3, length)
        rate = 2.5e7 * np.clip(sinr / 25, 0.05, None) * (1 - 0.6 * np.clip(spikes, 0, 1)) + rng.normal(0, 1e6, length)
        frames.append(pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=length, freq="1s") + pd.Timedelta(hours=s),
            "operator": 1, "device": s, "measurement": 0,
            "ping_ms": delay, "datarate": rate, "PCell_SNR_1": sinr, "PCell_RSRP_max": -90 + sinr + rng.normal(0, 2, length),
            "PCell_RSRQ_max": -10 + 0.3 * sinr, "PCell_RSSI_max": -60 + rng.normal(0, 2, length),
            "PCell_Downlink_Average_MCS": np.clip(sinr, 0, 28).round(), "PCell_Downlink_Num_RBs": rng.integers(10, 50, length), "speed_kmh": 10.0,
        }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    from src.data.berlin_v2x import to_segments

    cfg = yaml.safe_load(open(ROOT / "configs" / "berlin_v2x.yaml"))
    cfg["train"]["epochs"] = 3
    cfg["model"]["d_model"] = 32
    df = to_segments(synthetic(), cfg)
    for bb in ["lstm", "tcn", "patchtst"]:
        cfg["model"]["backbone"] = bb
        res = run(df, cfg, seed=0, verbose=False)
        mae = np.array(res["point"]["MAE"])
        cov = np.array(res["interval_conformal"]["coverage"], dtype=float)
        prauc = np.array(res["cls_head"]["PR_AUC"], dtype=float)
        print(f"[{bb}] params={res['n_params']}  delay MAE per h={np.round(mae[:, 0], 1)}  "
              f"coverage (target {1 - cfg['conformal']['alpha']:.2f})={np.round(cov[:, 0], 2)}  "
              f"delay PR-AUC={np.round(prauc[:, 0], 2)}")
    print("Smoke test finished: the pipeline runs from data to metrics.")
