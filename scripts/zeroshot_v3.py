"""Zero-shot forecasts of Chronos-2 and TimesFM 2.5 for every origin second, stored once per data set and task.

Run in a separate environment:  .venv_tsfm/Scripts/python scripts/zeroshot_v3.py --model chronos2
The input is only the log-scale target history up to origin t (univariate, at most 512 seconds within the same trip).
This is longer than the 60-second window of the trained models: a natural setting for foundation models, noted in the article.
TimesFM only outputs the quantiles 0.1-0.9; the 0.05 and 0.95 quantiles are extrapolated with normal tails from the median.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3 import finish, load_config  # noqa: E402
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.trips import build_trips  # noqa: E402
from src.pipeline_v3 import _fwd  # noqa: E402

CTX = 512
JOBS = [("configs/v2i_v3.yaml", "datarate_ul"), ("configs/irish_5g_v3.yaml", "datarate_dl"),
        ("configs/conext26_v3.yaml", "datarate_dl"), ("configs/conext26_v3.yaml", "datarate_ul"),
        *[(f"configs/conext26_trip{k}_v3.yaml", t) for k in (3, 4) for t in ("datarate_dl", "datarate_ul")],
        *[("configs/berlin_v2x_v3.yaml", t) for t in ("datarate_dl", "datarate_ul", "delay")]]
TAIL = 1.6448536 / 1.2815516          # z(0.95) / z(0.90)


def loader(name):
    """Return a function: list of contexts, H -> quantiles (N, H_max, 3) for 0.05, 0.5, 0.95."""
    if name == "chronos2":
        from chronos import Chronos2Pipeline
        m = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", dtype=torch.float32)

        def f(ctx, hmax):
            q, _ = m.predict_quantiles([torch.tensor(c) for c in ctx], prediction_length=hmax,
                                       quantile_levels=[0.05, 0.5, 0.95], batch_size=len(ctx))
            return np.stack([x[0].float().cpu().numpy() for x in q])
        return f
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    m.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=128, normalize_inputs=True, per_core_batch_size=128,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=False, fix_quantile_crossing=True))

    def f(ctx, hmax):
        _, q = m.forecast(horizon=hmax, inputs=[np.asarray(c) for c in ctx])
        med, lo, hi = q[..., 5], q[..., 1], q[..., 9]         # index 0 = mean, 1..9 = quantiles 0.1..0.9
        return np.stack([med + (lo - med) * TAIL, med, med + (hi - med) * TAIL], -1)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["chronos2", "timesfm"])
    ap.add_argument("--limit", type=int, help="first N origins only (trial run)")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    f = loader(a.model)
    for path, task in JOBS:
        cfg = load_config(path, task)
        out = Path("data/processed/zeroshot") / f"{a.model}_{cfg['data']['dataset']}_{task}.npz"
        if out.exists() and not a.limit:
            continue
        H, L = cfg["window"]["horizons"], cfg["window"]["lookback"]
        trips = build_trips(load_raw_v3(cfg), cfg)
        y = _fwd(trips.y.to_numpy(np.float64), cfg)
        tid, t = trips.trip_id.to_numpy(), trips.t.to_numpy()
        yf = trips.assign(z=y).groupby("trip_id").z.ffill().to_numpy()     # past values only
        start = np.arange(len(y)) - t
        org = np.flatnonzero(t >= L - 1)[: a.limit]
        q = np.full((len(y), len(H), 3), np.nan, np.float32)
        t0 = time.time()
        for s in range(0, len(org), a.batch):
            b = org[s:s + a.batch]
            ctx = []
            for i in b:
                c = yf[max(start[i], i - CTX + 1): i + 1].astype(np.float32)
                c = c[~np.isnan(c)]
                ctx.append(c if len(c) else np.zeros(1, np.float32))
            q[b] = f(ctx, max(H))[:, np.array(H) - 1]
        dt = time.time() - t0
        print(f"{a.model} {cfg['data']['dataset']}/{task}: {len(org):,} origins,{dt:.0f} s, {1000 * dt / len(org):.2f} ms per origin", flush=True)
        e = [np.nanmean(np.abs(q[:-h, j, 1] - y[h:])[(tid[:-h] == tid[h:])]) for j, h in enumerate(H)]
        p = [np.nanmean(np.where(np.isnan(q[:-h, j, 1]), np.nan, np.abs(yf[:-h] - y[h:]))[(tid[:-h] == tid[h:])]) for j, h in enumerate(H)]
        print("   model log MAE", np.round(e, 3), "persistence", np.round(p, 3), flush=True)
        if not a.limit:
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, q=q, trip=tid, t=t, y=y.astype(np.float32), ms=1000 * dt / len(org))
    finish(0)


if __name__ == "__main__":
    main()
