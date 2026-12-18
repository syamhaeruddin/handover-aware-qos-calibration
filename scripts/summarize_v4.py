"""v4 summary: worst-regime deviation per fold (not pooled over folds) and paired comparisons.

Pooling folds in calibration_tests.csv can hide errors that cancel out (one fold too wide, another too narrow), so here the
deviation is computed per fold and then averaged.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import bootstrap_weights, ci  # noqa: E402

OURS, HS = "qt_regime_delayed", (1, 5, 10, 30, 60)
VARS = ("static", "ha_static", "delayed", "ha_delayed", "regime_delayed", "qt_delayed", OURS)
rows = []
for f in glob.glob("results/runs/v4/**/*.json", recursive=True):
    r = json.load(open(f, encoding="utf-8"))
    for h in HS:
        for v in VARS:
            a = r["aci"][f"h{h}_{'e0.02' if v.startswith('qt') else 'g0.01'}_{v}"]
            rows.append((r["dataset"], r["task"], r["scenario"], r["backbone"], str(r["fold"]), r["seed"], h, v, a["miscoverage"],
                         max(abs(z - .1) for z in a["miscoverage_by_regime"].values()), a["infinite_frac"], a["width_log_median"]))
K = ["ds", "task", "scenario", "model", "fold"]
D = pd.DataFrame(rows, columns=[*K, "seed", "h", "variant", "mis", "reg", "inf", "width"])
D["absmis"] = (D.mis - .1).abs()
D = D.groupby([*K, "h", "variant"])[["mis", "absmis", "reg", "inf", "width"]].mean().reset_index()     # seeds first
out = []
for (ds, task, sc), g in D.groupby(["ds", "task", "scenario"]):
    # bootstrap unit = fold (transfer direction); models and horizons are averaged within it
    P = g.pivot_table(index="fold", columns="variant", values="reg")
    W = bootstrap_weights(len(P), 5000) / len(P)
    for v in VARS:
        d = (P[v] - P[OURS]).to_numpy()
        lo, hi = ci(W @ d)
        m = g[g.variant == v]
        out.append(dict(ds=ds, task=task, scenario=sc, variant=v, miscoverage=m.mis.mean(), deviation=m.absmis.mean(), regime_deviation=P[v].mean(),
                        infinite=m.inf.mean(), diff_vs_proposed=d.mean(), lo=lo, hi=hi, folds_proposed_better=f"{(d > 0).sum()}/{len(d)}"))
T = pd.DataFrame(out)
T.to_csv("results/tables/calibration_summary_per_fold.csv", index=False)
print(T.round(3).to_string())
