"""Additional tables for the article: ablation of the online variants on Berlin V2X (session-wise splits) and miss rates per handover regime.

Descriptive, no tuning: everything is read from existing runs (v7_sessions, v6_sessions, CoNEXT '26 forecasts).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
H, NR = (1, 5, 10, 30, 60), 4
A = ("static", "delayed", "regime_delayed", "qt_delayed", "qt_regime_delayed", "ha_static", "ha_delayed")


def rates(e, g):
    ok = e >= 0
    return np.bincount(g[ok], e[ok].astype(float), NR), np.bincount(g[ok], minlength=NR)


def berlin():
    rows = []
    for f in sorted(Path("results/runs/v7_sessions/berlin_v2x").rglob("*.npz")):
        if f.parent.name not in ("lightgbm", "chronos2"):
            continue
        sc = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["scenario"]; z = np.load(f); g = z["regime"]
        f6 = Path(str(f).replace("v7_sessions", "v6_sessions")); z6 = np.load(f6) if f6.exists() else None
        for j, h in enumerate(H):
            lo, hi, y = z["q"][:, j, 0].astype(float), z["q"][:, j, 2].astype(float), z["y"][:, j].astype(float)
            for v in A:
                e, w = z[f"err_{v}_h{h}"], z[f"wid_{v}_h{h}"].astype(float); c = (w - (hi - lo)) / 2; ok = e >= 0
                with np.errstate(invalid="ignore"):
                    s = w + 20 * np.maximum(np.maximum((lo - c) - y, y - (hi + c)), 0)
                k, n = rates(e, g); rows.append((f.parts[-4], sc, f.parent.name, f.stem, h, v, *k, *n, np.mean(s[ok]), np.isinf(w[ok]).mean()))
            if z6 is not None:
                for v in ("V1", "V2"):
                    e = z6[f"err_{v}_h{h}"]; k, n = rates(e, z6["regime"]); rows.append((f.parts[-4], sc, f.parent.name, f.stem, h, v, *k, *n, z6[f"is_{v}_h{h}"][e >= 0].mean(), 0.0))
    return pd.DataFrame(rows, columns=["task", "scenario", "model", "fold", "h", "variant", *[f"e{r}" for r in range(NR)], *[f"n{r}" for r in range(NR)], "score", "inf"])


def regime_table(D, by):
    E, N = [f"e{r}" for r in range(NR)], [f"n{r}" for r in range(NR)]
    S = D.groupby(by)[E + N].sum()
    return pd.DataFrame(S[E].to_numpy() / S[N].to_numpy(), S.index, ["0-5", "5-15", "15-60", ">60"])


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 300, "display.max_columns", 40)
    D = berlin(); print("files", D.fold.nunique(), len(D), "V2 present", (D.variant == "V2").sum())
    n = D[[f"n{r}" for r in range(NR)]].to_numpy(); e = D[[f"e{r}" for r in range(NR)]].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        D["dev"] = np.where(n >= 100, np.abs(e / n - .1), -1).max(1)
    D["seed"] = D.fold.str.split("_seed").str[1]; D["fold_id"] = D.fold.str.split("_seed").str[0]; D["direction"] = D.fold_id.str.split("_m").str[0]
    X = D.copy(); X["key"] = X.task + X.scenario + X.model + X.fold + X.h.astype(str)
    X["ratio"] = X.score / X.key.map(X[X.variant == "static"].set_index("key").score)
    # deviation: counts are pooled per transfer direction first (as in summarize_v6), then averaged
    P = D.groupby(["task", "scenario", "model", "direction", "seed", "h", "variant"])[[f"e{r}" for r in range(NR)] + [f"n{r}" for r in range(NR)]].sum().reset_index()
    n = P[[f"n{r}" for r in range(NR)]].to_numpy(); e = P[[f"e{r}" for r in range(NR)]].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        P["dev"] = np.where(n >= 100, np.abs(e / n - .1), -1).max(1)
    P = P[P.dev >= 0].groupby(["task", "scenario", "model", "direction", "h", "variant"]).dev.mean().reset_index()
    T = P.groupby(["scenario", "variant", "h"]).dev.mean().unstack("h"); T["average"] = T.mean(axis=1); print(T.round(4).to_string())
    I = X.groupby(["scenario", "variant"]).agg(inf=("inf", "mean"), run_inf=("inf", lambda s: (s > 0).mean())); print(I.round(5).to_string())
    T.to_csv("results/tables/article_ablation_sessions.csv"); I.to_csv("results/tables/article_infinite_sessions.csv")
    R = regime_table(D[D.variant.isin(["static", "ha_delayed", "V2"])], ["scenario", "model", "h", "variant"]); R.to_csv("results/tables/article_regimes_berlin.csv"); print(R.xs("cross_operator").round(3).to_string())
    from confirm_conext26 import collect
    C = collect(["trip3", "trip4"]); C.to_csv("results/tables/article_conext_per_day.csv", index=False)
    R = regime_table(C, ["scenario", "model", "h", "variant"]); R.to_csv("results/tables/article_regimes_conext.csv"); print(R.xs("cross_operator").round(3).to_string())
    C["n"] = C[[f"n{r}" for r in range(NR)]].sum(axis=1); J = C.groupby(["scenario", "model", "variant"])[["inf", "n"]].sum(); print((J.inf if False else J["inf"] / J["n"]).round(6).to_string())
