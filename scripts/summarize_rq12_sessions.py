"""RQ1 and RQ2 on Berlin V2X: session-wise splits (v7_sessions) compared with the earlier trip-wise splits (v4).

Run after: python scripts/stats_v3.py --runs results/runs/v7_sessions --session
"""
import json
from pathlib import Path

import pandas as pd

KEY = ["task", "scenario", "model", "reference", "h"]


def verdict(d):
    """-1 better, 1 worse, 0 no difference. dm: DM + Holm only (earlier rule); strict: the session/trip bootstrap interval must also exclude zero."""
    s = (d.diff_percent > 0).astype(int) * 2 - 1; dm = d.dm_p_holm < .05
    return s.where(dm, 0), s.where(dm & (d.trip_lo * d.trip_hi > 0), 0)


def rq1():
    new, old = pd.read_csv("results/tables/forecast_tests_sessions.csv"), pd.read_csv("results/tables/forecast_tests.csv"); old = old[old.ds == "berlin_v2x"]
    out = []
    for nm, d in (("trip_wise", old), ("session", new)):
        d = d.copy(); d["dm"], d["strict"] = verdict(d)
        for (m, ref), g in d.groupby(["model", "reference"]):
            out.append(dict(splitting=nm, model=m, reference=ref, n=len(g), mean_diff=g.diff_percent.mean(), **{f"{r}_{k}": int((g[r] == v).sum()) for r in ("dm", "strict") for k, v in (("better", -1), ("worse", 1))}))
    T = pd.DataFrame(out).pivot(index=["reference", "model"], columns="splitting"); print(T.round(2).to_string())
    P = new[new.reference == "persistence"].copy(); P["dm"], P["strict"] = verdict(P)
    print(P[P.model.isin(["lightgbm", "chronos2"])].pivot_table(index=["scenario", "task", "model"], columns="h", values=["diff_percent", "strict"]).round(1).to_string())
    T.to_csv("results/tables/rq1_sessions_summary.csv")


def rq2():
    R, F = [], []
    for nm, root in (("trip_wise", "results/runs/v4/berlin_v2x"), ("session", "results/runs/v7_sessions/berlin_v2x")):
        for f in Path(root).rglob("*.json"):
            r = json.loads(f.read_text(encoding="utf-8")); k = dict(splitting=nm, task=r["task"], scenario=r["scenario"], model=r["backbone"], fold=str(r["fold"]), seed=r["seed"])
            for n, p in r["policies"].items():
                t = p["test"]
                R.append(dict(k, policy=n, certified=p.get("certified"), unit=p.get("n_units"), event_units=p.get("n_event_units"), **(dict(MR5=t["MR"][0], MR10=t["MR"][1], MR30=t["MR"][2], TIA=t["TIA"]) if t else {})))
            b = r["bands"]; R.append(dict(k, policy="band", **{f"cov_{n}": b[n]["simultaneous_coverage"] for n in ("raw_quantiles", "per_horizon", "bonferroni", "simultaneous")}))
            F += [dict(k, **x) for x in r["ltt_frontier"]]
    R, F = pd.DataFrame(R), pd.DataFrame(F); R["certified"] = pd.to_numeric(R.certified)
    G = R.groupby(["splitting", "scenario", "policy"]).agg(run=("seed", "size"), **{c: (c, "mean") for c in R.columns[7:]}); print(G.round(3).to_string())
    X = F.groupby(["splitting", "scenario", "bound", "beta", "alpha"]).certified.mean().unstack("alpha"); print(X.round(3).to_string())
    G.to_csv("results/tables/rq2_sessions_policies.csv"); X.to_csv("results/tables/rq2_sessions_map.csv")


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 60); rq1(); rq2()
