"""Summary of the final version (V2) on Berlin V2X and Irish 5G. The rules were written before the results were seen.

Same measures as in the confirmatory test: worst-regime miscoverage deviation per fold and interval score relative to static
(averaged over seeds first). 95% intervals: 2,000 bootstrap replicates over test trips (a trip used by several folds is kept
together), stratified by data set, task and car. These data had been seen before: the results are supplementary, not confirmatory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H, NR, B = (1, 5, 10, 30, 60), 4, 2000
VAR = ("static", "ha_static", "ha_delayed", "V1", "V2")
K = ["ds", "task", "scenario", "model", "fold", "h"]


def sessions():
    """(task, trip_id) -> Berlin V2X recording session."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
    from run_v3 import load_config
    from src.data.irish_5g import load_raw_v3
    from src.data.splits import measurement_of
    from src.data.trips import build_trips, summarize
    out = {}
    for t in ("datarate_dl", "datarate_ul", "delay"):
        c = load_config("configs/berlin_v2x_v3.yaml", t)
        out.update({(t, k): f"m{v}" for k, v in measurement_of(summarize(build_trips(load_raw_v3(c), c))).items()})
    return out


def main(root="results/runs/v6", tag="v6"):
    """tag other than v6: the Berlin bootstrap unit is the whole recording session (cars in the convoy record simultaneously, so they are not independent)."""
    rows, ses = [], sessions() if tag != "v6" else {}
    for f in sorted(Path(root).rglob("*.npz")):
        ds, task, sc, bb = f.relative_to(root).parts[:4]
        sk = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["scenario"] if sc == "transfer" else "cross_trip"
        fold, seed = f.stem.split("_seed"); fold = fold.split("_m")[0]; z = np.load(f); trip, g = z["trip"], z["regime"]
        ut, ti = np.unique(trip, return_inverse=True)
        for h in H:
            for v in VAR:
                e, s = z[f"err_{v}_h{h}"], z[f"is_{v}_h{h}"]; ok = e >= 0
                c = ti[ok] * NR + g[ok]; n = len(ut) * NR
                E, N = (np.bincount(c, w, n).reshape(-1, NR) for w in (e[ok].astype(float), None))
                S = np.bincount(ti[ok], s[ok].astype(float), len(ut))
                I = np.bincount(ti[ok], np.isinf(s[ok]), len(ut))
                rows += [(ds, task, sk, bb, fold, int(seed), h, v, f"{ds}|{task}|{ses.get((task, t), t) if 'berlin' in ds else t}", *E[i], *N[i], S[i], I[i]) for i, t in enumerate(ut)]
    EN = [f"e{r}" for r in range(NR)] + [f"n{r}" for r in range(NR)]
    D = pd.DataFrame(rows, columns=[*K[:5], "seed", "h", "variant", "unit", *EN, "score", "inf"])
    D["sel"] = D.groupby([*K, "seed", "variant"]).ngroup()
    sel = D.drop_duplicates("sel").sort_values("sel")[[*K, "seed", "variant"]].reset_index(drop=True)
    units = np.array(sorted(D.unit.unique())); ui = D.unit.map({u: i for i, u in enumerate(units)}).to_numpy()
    X, si = D[[*EN, "score", "inf"]].to_numpy(float), D.sel.to_numpy()
    # strata: trips that always appear in the same transfer test folds = the same car
    tr = D[(D.scenario != "cross_trip") & (tag == "v6")].groupby("unit").fold.agg(lambda x: "".join(sorted(set(x)))[:200])
    strata = pd.Series([u.rsplit("|", 1)[0] + str(tr.get(u, "")) for u in units])
    grp = [np.flatnonzero(strata == s) for s in strata.unique()]
    print(len(units), "test trips,", len(grp), "strata", [len(g) for g in grp])

    def stats(w):
        k = w[ui]
        S = np.stack([np.bincount(si, X[:, c] * k if c < 2 * NR else np.where(k > 0, X[:, c] * np.maximum(k, 1e-12), 0), len(sel)) for c in range(X.shape[1])], 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            n = S[:, NR:2 * NR]
            dev = np.where(n >= 100, np.abs(S[:, :NR] / n - .1), np.nan); tot = n.sum(1)
            dev = np.where(np.isnan(dev).all(1), np.nan, np.nanmax(np.where(np.isnan(dev), -1, dev), 1))
            T = sel.assign(dev=dev, sc=S[:, -2] / tot, inf=S[:, -1] / tot, mis=S[:, :NR].sum(1) / tot)
        T = T.groupby([*K, "variant"])[["dev", "sc", "inf", "mis"]].mean().unstack("variant")
        for v in VAR[1:]:
            T[("sc", v)] = T[("sc", v)] / T[("sc", "static")]
        T[("sc", "static")] = 1.0
        return T
    G = lambda T: T.groupby([np.where(T.index.get_level_values("scenario") == "cross_trip", "no_transfer", T.index.get_level_values("scenario")), T.index.get_level_values("ds"), T.index.get_level_values("model"), T.index.get_level_values("h")])

    def contrasts(T):
        A = pd.DataFrame({"dev_V1-ACI": T.dev.V1 - T.dev.ha_delayed, "dev_V2-ACI": T.dev.V2 - T.dev.ha_delayed, "dev_V2-V1": T.dev.V2 - T.dev.V1,
                          "sc_V2-V1": T.sc.V2 - T.sc.V1, "sc_V2-static": T.sc.V2 - 1, "dev_V2": T.dev.V2})
        return A
    T = stats(np.ones(len(units)))
    R = G(T).mean(); R.to_csv(f"results/tables/{tag}_summary.csv"); T.to_csv(f"results/tables/{tag}_per_fold.csv")
    A0 = contrasts(T); gA = lambda A: pd.concat([G(A).mean(), G(A).mean().groupby(level=[0, 1]).mean().assign(model="all", h=0).set_index(["model", "h"], append=True)])
    est, rng, boot = gA(A0), np.random.default_rng(0), []
    for _ in range(B):
        w = np.zeros(len(units))
        for g in grp:
            w += np.bincount(rng.choice(g, len(g)), minlength=len(units))
        boot.append(gA(contrasts(stats(w))).to_numpy())
    lo, hi = np.nanpercentile(np.stack(boot), [2.5, 97.5], 0)
    O = pd.concat({"estimate": est, "lo": pd.DataFrame(lo, est.index, est.columns), "hi": pd.DataFrame(hi, est.index, est.columns)}, axis=1)
    O.to_csv(f"results/tables/{tag}_ci.csv")
    pd.set_option("display.width", 230, "display.max_rows", 400, "display.max_columns", 50)
    print(R.round(3).to_string()); print(O.swaplevel(axis=1).sort_index(axis=1).round(4).to_string())
    n = A0["dev_V2-ACI"]; print("fold-horizon pairs with deviation V2 < HA-ACI:", {k: f"{(x < 0).sum()}/{len(x)}" for k, x in n.groupby([np.where(n.index.get_level_values('scenario') == 'cross_trip', 'no_transfer', 'transfer')])})


if __name__ == "__main__":
    main(*sys.argv[1:])
