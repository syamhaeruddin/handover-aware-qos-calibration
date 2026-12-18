"""DEVELOPMENT (trip2 only): compare improvements of delayed quantile tracking at long horizons.

Families tested:
  stale : the error is computed against the correction at issue time (initial version; Proposition 3 holds)
  now   : the error is recomputed against the correction AT THE TIME the label arrives (the score is known, so this is possible).
          Removes repeated updates while labels are pending, but the guarantee of Proposition 3 does not apply directly
  scale : the score is divided by the base width q95 - q05 at that second, so the correction is relative
"""
import glob
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.calibration import aci as ACI  # noqa: E402
from src.calibration import qt_adaptive as QA  # noqa: E402
from tune_qt import cal_scores, flat  # noqa: E402

H = (1, 5, 10, 30, 60)
GRID = [dict(err=e, rel=r, eta=n, p=p) for e, r, n, p in itertools.product(("stale", "now"), (False, True), (0.005, 0.01, 0.02, 0.05), (0.0, 0.5))]
V1 = dict(err="stale", rel=False, eta=0.02, p=0.0)
name = lambda g: f"{g['err']}{'_rel' if g['rel'] else ''}_e{g['eta']}_p{g['p']}"


def track(ca, te, h, grid, alpha=0.1):
    """Return lo, hi, err (T, C)."""
    C, T = len(grid), len(te["y"])
    rel = np.array([g["rel"] for g in grid]); now = np.array([g["err"] == "now" for g in grid])
    cl, ch, _ = cal_scores(ca)
    w_ca = np.maximum(ca["hi"] - ca["lo"], 1e-3)[~np.isnan(ca["y"])]
    s_ca = np.maximum(cl, ch)
    c0, k = np.empty(C), np.empty(C)
    for j, g in enumerate(grid):
        s = s_ca / w_ca if g["rel"] else s_ca
        c0[j] = QA._level(s, alpha)
        k[j] = g["eta"] * min(1, (5 / h) ** g["p"]) * max(np.quantile(s, .99) - np.quantile(s, .5), 1e-8)
    w = np.maximum(te["hi"] - te["lo"], 1e-3)
    s = np.maximum(te["lo"] - te["y"], te["y"] - te["hi"])
    keys, ki = np.unique(te["key"], return_inverse=True)
    c = np.tile(c0, (len(keys), 1)); used = np.full((T, C), np.nan); ok = ~np.isnan(s)
    for t in range(T):
        o = t - h
        if o >= 0 and ok[o]:
            so = np.where(rel, s[o] / w[o], s[o]); r = ki[o]
            c[r] += k * ((so > np.where(now, c[r], used[o])) - alpha)
        used[t] = c[ki[t]]
    adj = used * np.where(rel, w[:, None], 1)
    e = np.where(ok[:, None], s[:, None] > adj, np.nan)
    return te["lo"][:, None] - adj, te["hi"][:, None] + adj, e


def main(root="data/processed/forecasts/trip2", out="results/tables/conext26_trip2_development.csv"):
    rows = []
    for f in sorted(glob.glob(f"{root}/*.pkl")):
        task, bb, sc, fold, seed = Path(f).stem.split("__")
        P = pickle.loads(Path(f).read_bytes())                       # file produced by our own script
        for j, h in enumerate(H):
            ca, te = flat(P["cal"], j), flat(P["test"], j)
            lo, hi, e = track(ca, te, h, GRID)
            R = {name(g): (lo[:, i], hi[:, i], e[:, i]) for i, g in enumerate(GRID)}
            cl, ch, cg = cal_scores(ca); cs = np.maximum(cl, ch)
            gr = {r: cs[cg == r] for r in np.unique(cg) if (cg == r).sum() >= 100}
            z = (te["lo"], te["hi"], te["y"], cs, h, 0.1, 0.01)
            R["static"] = ACI.run_aci(*z, "static")[:3]
            R["ha_static"] = ACI.run_aci(*z, "static", cal_groups=gr, group=te["g"])[:3]
            R["ha_delayed"] = ACI.run_aci(*z, "delayed", cal_groups=gr, group=te["g"])[:3]
            R["regime_delayed"] = ACI.run_aci(*z, "regime_delayed", te["key"])[:3]
            ok = ~np.isnan(te["y"])
            for v, (a, b, e) in R.items():
                s = QA.interval_score(a, b, te["y"])[ok]
                rows.append((task, bb, sc, fold, seed, h, v, np.mean(e[ok]), QA.worst_regime(np.asarray(e, float)[:, None], te["g"])[0], s.mean(), np.median((b - a)[ok]), np.isinf((b - a)[ok]).mean()))
    D = pd.DataFrame(rows, columns="task model scenario fold seed h variant mis reg score width inf".split())
    K = ["task", "model", "scenario", "fold", "seed", "h"]
    st = D[D.variant == "static"].set_index(K).score
    D["rel"] = D.score.to_numpy() / st.reindex(pd.MultiIndex.from_frame(D[K])).to_numpy()
    D.to_csv(out, index=False)
    return D


if __name__ == "__main__":
    D = main()
    pd.set_option("display.width", 220, "display.max_rows", 300)
    for sc, x in D.groupby("scenario"):
        for c in ("rel", "reg", "mis"):
            print(sc, c); print(x.pivot_table(index="variant", columns=["model", "h"], values=c).round(3).to_string())
