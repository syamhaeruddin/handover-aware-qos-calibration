"""Collect all JSON results of the v3 pipeline into a CSV per run and a summary with mean ± standard deviation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def row(r: dict) -> dict:
    d = {"dataset": r["dataset"], "task": r["task"], "scenario": r["scenario"], "backbone": r["backbone"],
         "fold": r["fold"], "seed": r["seed"], "config_hash": r["config_hash"], "tau": r["tau_raw"],
         "events_test": r["n_events"]["test"], "cal_blocks": r["n_cal_blocks"],
         "MAE_h10": r["MAE"][2], "MAE_persist_h10": r["MAE_persistence"][2]}
    for b in ("per_horizon", "bonferroni", "simultaneous"):
        d[f"simcov_{b}"] = r["bands"][b]["simultaneous_coverage"]
    for name, p in r["policies"].items():
        if "certified" in p:
            d[f"{name}_certified"] = float(p["certified"])
        t = p["test"]
        if t:
            d[f"{name}_TIA"] = t["TIA"]
            d.update({f"{name}_MR{L}": m for L, m in zip((5, 10, 30), t["MR"])})
    for v, g in (("static", "g0.01"), ("oracle", "g0.01"), ("delayed", "g0.01"), ("regime_delayed", "g0.01"),
                 ("qt_delayed", "e0.02"), ("qt_regime_delayed", "e0.02")):
        for h in (10, 60):
            a = r["aci"][f"h{h}_{g}_{v}"]
            d[f"aci_h{h}_{v}"], d[f"aci_h{h}_{v}_inf"] = a["miscoverage"], a["infinite_frac"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs/v3")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    rs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.runs).rglob("*.json"))]
    rs = [r for r in rs if "config_hash" in r]
    if not rs:
        raise SystemExit(f"No results yet in{a.runs}")
    df = pd.DataFrame([row(r) for r in rs])
    keys = ["dataset", "task", "scenario", "backbone"]
    if (df.groupby(keys).config_hash.nunique() > 1).any():
        print("WARNING: one group contains results from different configurations; rerun run_all_v3.py")
    num = [c for c in df.select_dtypes("number").columns if c not in ("fold", "seed")]
    # average over seeds first, then folds: seeds are not independent replicates of the data
    per_fold = df.groupby([*keys, "fold"])[num].mean()
    agg = per_fold.groupby(level=keys).agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "v3_per_run.csv", index=False)
    agg.reset_index().to_csv(out / "v3_summary.csv", index=False)
    show = ["simcov_simultaneous", "joint_ltt_certified", "heuristic_p05_TIA", "aci_h10_static", "aci_h10_regime_delayed", "aci_h60_regime_delayed_inf",
            "aci_h10_qt_regime_delayed"]
    print(agg[[f"{c}_mean" for c in show]].round(3).to_string())
    print(f"\n{len(df)} runs ->{out / 'v3_per_run.csv'} and{out / 'v3_summary.csv'}")


if __name__ == "__main__":
    main()
