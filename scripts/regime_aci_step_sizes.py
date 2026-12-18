"""Additional analysis AFTER the confirmatory test (post hoc, no tuning), with infinite intervals CAPPED at the largest score in the pool: a baseline closer to HA-CP+ACI (Sirhan, 2026, Algorithm 1).

The locked baseline (ha_delayed) uses one score pool per regime but a single series of ACI levels. Here the ACI level is also kept per regime:
  frozen_capped_*   scores per regime (fixed) + level per regime, labels delayed by h seconds
  sliding_capped_*  the same, but new scores enter the regime pool when their labels arrive (window = initial pool size, at least 100)
The locked value of gamma is 0.01; Sirhan uses 0.02. The scores are CQR scores, not normalised residuals as in Sirhan.
"""
import pickle, sys
from bisect import bisect_left, insort
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirm_conext26 import H, NR, metrics, replay
from src.calibration import qt_adaptive as QA
from tune_qt import cal_scores, flat
from src.calibration import aci as ACI


def sliding(te, cs, gr, h, gam, alpha=.1, frozen=False, cap=True):
    lo, hi, y, g = te["lo"], te["hi"], te["y"], te["g"]; T = len(y); s = np.maximum(lo - y, y - hi)
    P = {r: deque(gr.get(r, cs)) for r in range(NR)}; S = {r: sorted(P[r]) for r in P}; W = {r: max(len(P[r]), 100) for r in P}
    a = dict.fromkeys(range(NR), alpha); c, e = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        o = t - h
        if o >= 0 and not np.isnan(e[o]):
            r = g[o]; a[r] += gam * (alpha - e[o])
            if not frozen:
                P[r].append(s[o]); insort(S[r], s[o])
            if len(P[r]) > W[r]:
                S[r].pop(bisect_left(S[r], P[r].popleft()))
        r = g[t]; c[t] = ACI._q(S[r], a[r])
        if cap:
            c[t] = min(max(c[t], S[r][0]), S[r][-1])
        if not np.isnan(y[t]):
            e[t] = float(s[t] > c[t])
    return lo - c, hi + c, e


rows = []
for trip in ("trip3", "trip4"):
    root = Path("data/processed/forecasts", trip); day = {t: pd.read_parquet(root / f"date_{t}.parquet").date for t in ("datarate_dl", "datarate_ul")}
    for f in sorted(root.glob("*cross_operator*.pkl")):
        task, bb, sc, fold, seed = f.stem.split("__"); Z = pickle.loads(f.read_bytes())
        for j, h in enumerate(H):
            ca, te = flat(Z["cal"], j), flat(Z["test"], j); ok = ~np.isnan(te["y"]); d = day[task].reindex(te["trip"]).to_numpy()
            cl, ch, cg = cal_scores(ca); cs = np.maximum(cl, ch); gr = {r: cs[cg == r] for r in np.unique(cg) if (cg == r).sum() >= 100}
            R = {v: x for v, x in replay(ca, te, h).items() if v in ("static", "V1", "V2")}
            for gm in (.002, .005, .01):
                R[f"sliding_capped_{gm}"] = sliding(te, cs, gr, h, gm)
            for v, (a, b, e) in R.items():
                s = QA.interval_score(a, b, te["y"]); w = b - a; fin = np.isfinite(w)
                for dd in np.unique(d[ok]):
                    m = ok & (d == dd); q = m & fin
                    rows.append((trip, task, bb, fold, int(seed), h, v, f"{trip} {dd}", *np.bincount(te["g"][m], e[m], NR), *np.bincount(te["g"][m], minlength=NR), s[m].sum(), np.isinf(w[m]).sum()))
        print(f.stem, flush=True)
D = pd.DataFrame(rows, columns=["trip", "task", "model", "fold", "seed", "h", "variant", "date", *[f"e{r}" for r in range(NR)], *[f"n{r}" for r in range(NR)], "score", "inf"])
days = sorted(D.date.unique()); D["date"] = D.date.map({d: i for i, d in enumerate(days)}); G = ["trip", "task", "model", "fold", "seed", "h", "variant"]
D["sel"] = D.groupby(G).ngroup(); sel = D.drop_duplicates("sel").sort_values("sel")[G].reset_index(drop=True)
def stats(w):
    dev, _ = metrics(D, w); T = sel.assign(dev=dev); return T[T.dev >= 0].groupby(["trip", "task", "model", "fold", "h", "variant"]).dev.mean().unstack("variant")
T = stats(np.ones(len(days))); rng = np.random.default_rng(0); grp = [np.array([i for i, d in enumerate(days) if d.startswith(t)]) for t in ("trip3", "trip4")]
dif = lambda T: T.rsub(T["V2"], axis=0).mean()
bt = np.array([dif(stats(np.sum([np.bincount(rng.choice(g, len(g)), minlength=len(days)) for g in grp], 0).astype(float))).to_numpy() for _ in range(2000)])
I = D.groupby("variant")[["inf"] + [f"n{r}" for r in range(NR)]].sum(); per = D.groupby(["variant", "trip", "task", "model", "fold", "seed", "h"]).inf.sum()
D.to_parquet("results/tables/article_regime_aci_steps_per_day.parquet")
def score(w):
    _, sc = metrics(D, w); T = sel.assign(sc=sc).groupby(["trip", "task", "model", "fold", "h", "variant"]).sc.mean().unstack("variant"); return T.div(T["static"], axis=0)
Q = score(np.ones(len(days))); Q.groupby(["model", "h"]).mean().to_csv("results/tables/article_regime_aci_steps_score_h.csv")
ds = lambda Q: pd.concat([Q.rsub(Q["V2"], axis=0).mean(), Q.rsub(Q["V2"], axis=0).xs(60, level="h").mean()], keys=["all", "60s"])
rng = np.random.default_rng(0)
bs = np.array([ds(score(np.sum([np.bincount(rng.choice(g, len(g)), minlength=len(days)) for g in grp], 0).astype(float))).to_numpy() for _ in range(2000)])
SS = pd.DataFrame({"V2_minus": ds(Q), "lo": np.percentile(bs, 2.5, 0), "hi": np.percentile(bs, 97.5, 0)}); SS.to_csv("results/tables/article_regime_aci_steps_score_ci.csv")
O = pd.DataFrame({"dev": T.mean(), "V2_minus": dif(T), "lo": np.percentile(bt, 2.5, 0), "hi": np.percentile(bt, 97.5, 0), "dev60": T.xs(60, level="h").mean(), "score": Q.mean(), "score60": Q.xs(60, level="h").mean()})
O.to_csv("results/tables/article_regime_aci_steps.csv"); T.groupby(["model", "h"]).mean().to_csv("results/tables/article_regime_aci_steps_h.csv")
pd.set_option("display.width", 220); print(O.round(4).to_string()); print(SS.round(4).to_string()); print(T.groupby(["model", "h"]).mean().round(4).to_string()); print(Q.groupby(["model", "h"]).mean().round(4).to_string())
