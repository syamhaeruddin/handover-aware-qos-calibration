"""Confirmatory test following docs/confirmation_protocol_conext26.md. Input: forecasts from scripts/forecast_conext26.py.

  python scripts/confirm_conext26.py trip3 trip4      # confirmatory test
  python scripts/confirm_conext26.py trip2            # dry run on the development data (not evidence)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.calibration import aci as ACI  # noqa: E402
from src.calibration import qt_adaptive as QA  # noqa: E402
from src.eval.stats import holm  # noqa: E402
from tune_qt import cal_scores, flat  # noqa: E402

H, B, NR = (1, 5, 10, 30, 60), 5000, 4
VAR = ("static", "ha_static", "ha_delayed", "V1", "V2")


def replay(ca, te, h):
    cl, ch, cg = cal_scores(ca); cs = np.maximum(cl, ch)
    gr = {r: cs[cg == r] for r in np.unique(cg) if (cg == r).sum() >= 100}
    z = (te["lo"], te["hi"], te["y"], cs, h, 0.1, 0.01)
    R = {"static": ACI.run_aci(*z, "static")[:3], "ha_static": ACI.run_aci(*z, "static", cal_groups=gr, group=te["g"])[:3],
         "ha_delayed": ACI.run_aci(*z, "delayed", cal_groups=gr, group=te["g"])[:3]}
    lo, hi, e = QA.run(te["lo"], te["hi"], te["y"], cl, ch, cg, h, te["key"], te["g"], [QA.V1, QA.V2])
    for i, v in enumerate(("V1", "V2")):
        R[v] = (lo[:, i], hi[:, i], e[:, i])
    return R


def collect(trips, root="data/processed/forecasts"):
    """Totals per day: errors and counts per regime, interval score. One row = cell (trip, target, model, direction, seed, h, variant, date)."""
    rows = []
    for trip in trips:
        day = {t: pd.read_parquet(f"{root}/{trip}/date_{t}.parquet").date for t in ("datarate_dl", "datarate_ul")}
        for f in sorted(Path(root, trip).glob("*.pkl")):
            task, bb, sc, fold, seed = f.stem.split("__")
            P = pickle.loads(f.read_bytes())
            for j, h in enumerate(H):
                ca, te = flat(P["cal"], j), flat(P["test"], j)
                ok = ~np.isnan(te["y"]); d = day[task].reindex(te["trip"]).to_numpy()
                for v, (a, b, e) in replay(ca, te, h).items():
                    s = QA.interval_score(a, b, te["y"])
                    for dd in np.unique(d[ok]):
                        m = ok & (d == dd)
                        rows.append((trip, task, bb, sc, fold, int(seed), h, v, dd, *np.bincount(te["g"][m], e[m], NR), *np.bincount(te["g"][m], minlength=NR), s[m].sum(), np.isinf(b[m] - a[m]).sum()))
    return pd.DataFrame(rows, columns=["trip", "task", "model", "scenario", "fold", "seed", "h", "variant", "date", *[f"e{r}" for r in range(NR)], *[f"n{r}" for r in range(NR)], "score", "inf"])


def metrics(D, w):
    """w: weight per day. Return the worst-regime deviation and the score ratio per cell x variant."""
    E, N = [f"e{r}" for r in range(NR)], [f"n{r}" for r in range(NR)]
    k = w[D.date.to_numpy()][:, None] if isinstance(w, np.ndarray) else None
    X = np.concatenate([D[E + N + ["score"]].to_numpy(float)], 1) * k
    S = np.zeros((D.sel.max() + 1, X.shape[1])); np.add.at(S, D.sel.to_numpy(), X)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.where(S[:, NR:2 * NR] >= 100, np.abs(S[:, :NR] / S[:, NR:2 * NR] - 0.1), -1).max(1)
        sc = S[:, -1] / S[:, NR:2 * NR].sum(1)
    return dev, sc


def main(trips):
    D = collect(trips)
    D["date"] = D.trip + " " + D.date.astype(str)
    days = sorted(D.date.unique()); D["date"] = D.date.map({d: i for i, d in enumerate(days)})
    G = ["trip", "task", "model", "scenario", "fold", "seed", "h", "variant"]
    D["sel"] = D.groupby(G).ngroup()
    sel = D.drop_duplicates("sel").sort_values("sel")[G].reset_index(drop=True)
    C = G[:-1][:5] + ["h"]                                  # average over seeds

    def stats(w):
        dev, sc = metrics(D, w)
        T = sel.assign(dev=dev, sc=sc); T = T[T.dev >= 0].groupby([*C, "variant"])[["dev", "sc"]].mean().unstack("variant")
        x = T[T.index.get_level_values("scenario") == "cross_operator"]; l = x[x.index.get_level_values("h") == 60]
        r = l.sc.div(l.sc["static"], axis=0)
        return T, np.array([(x.dev["V1"] - x.dev["ha_delayed"]).mean(), (x.dev["V2"] - x.dev["ha_delayed"]).mean(), (r["V2"] - r["V1"]).mean(), l.dev["V2"].mean()])
    T, est = stats(np.ones(len(days)))
    rng = np.random.default_rng(0); grp = [np.array([i for i, d in enumerate(days) if d.startswith(t)]) for t in trips]
    boot = np.array([stats(np.sum([np.bincount(rng.choice(g, len(g)), minlength=len(days)) for g in grp], 0).astype(float))[1] for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    p = np.minimum(1, 2 * np.minimum((boot >= 0).mean(0), (boot <= 0).mean(0)) + 1 / len(boot))
    R = pd.DataFrame(dict(test=["C1a V1 - HA-ACI (deviation)", "C1b V2 - HA-ACI (deviation)", "C2 V2 - V1 (score at 60 s)", "C3 deviation of V2 at 60 s"], estimate=est, lo=lo, hi=hi))
    R["p_holm"] = [*holm(p[:3]), np.nan]
    R["passed"] = [*((R.hi[:3] < 0) & (R.p_holm[:3] < 0.05)), est[3] <= 0.03]
    tag = "_".join(trips)
    R.to_csv(f"results/tables/conext26_{tag}_tests.csv", index=False)
    A = T.copy(); A["sc"] = A.sc.div(A.sc["static"], axis=0).to_numpy()
    A = A.groupby(["scenario", "model", "h"]).mean().round(3); A.to_csv(f"results/tables/conext26_{tag}_summary.csv")
    print(len(days), "date"); print(R.round(4).to_string()); print(A.to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    main(sys.argv[1:])
