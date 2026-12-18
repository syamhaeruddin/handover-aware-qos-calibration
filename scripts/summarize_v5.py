"""v5 summary: the version tuned on calibration data (v2) against the initial version (v1), static and the Sirhan-style baseline, for the
main base models LightGBM and Chronos-2. Unit = fold (averaged over seeds first), bootstrap over folds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import bootstrap_weights, ci  # noqa: E402

root, rows = Path("results/runs/v5"), []
for f in sorted(root.rglob("*.npz")):
    ds, task, _, bb = f.relative_to(root).parts[:4]
    sc = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["scenario"]
    z = np.load(f)
    for h in (1, 5, 10, 30, 60):
        for v in ("static", "ha_static", "ha_delayed", "v1", "v2"):
            e, s, w = z[f"err_{v}_h{h}"], z[f"is_{v}_h{h}"], z[f"w_{v}_h{h}"]
            ok = e >= 0
            dev = max(abs(e[ok & (z["regime"] == r)].mean() - .1) for r in np.unique(z["regime"][ok]))
            rows.append((ds, task, sc, bb, f.stem.split("_seed")[0], h, v, e[ok].mean(), dev, s[ok].mean(), np.median(w[ok]), np.isinf(w[ok]).mean()))
K = ["ds", "task", "scenario", "model", "fold", "h"]
D = pd.DataFrame(rows, columns=[*K, "variant", "mis", "reg", "score", "width", "inf"])
D = D.groupby([*K, "variant"]).mean(numeric_only=True).reset_index()
st = D[D.variant == "static"].set_index(K).score
D["score_rel"] = D.score.to_numpy() / st.reindex(pd.MultiIndex.from_frame(D[K])).to_numpy()
D["group"] = np.where(D.scenario == "cross_trip", "no_transfer", "transfer")
D.to_csv("results/tables/v5_per_fold.csv", index=False)
out = []
for (g, bb, h), x in D.groupby(["group", "model", "h"]):
    x = x.assign(unit=x.ds + x.task + x.fold)
    W = None
    for v, y in x.groupby("variant"):
        r = dict(group=g, model=bb, h=h, variant=v, mis=y.mis.mean(), regime_deviation=y.reg.mean(), score_rel=y.score_rel.mean(), inf=y.inf.mean())
        for c in ("reg", "score_rel"):
            P = x.pivot(index="unit", columns="variant", values=c)
            W = bootstrap_weights(len(P), 5000) / len(P)
            r[f"{c}_v2_min_lo"], r[f"{c}_v2_min_hi"] = ci(W @ (P["v2"] - P[v]).to_numpy())       # negative = v2 is better
        out.append(r)
T = pd.DataFrame(out)
T.to_csv("results/tables/v5_summary.csv", index=False)
pd.set_option("display.width", 220)
for c in ("mis", "regime_deviation", "score_rel", "inf"):
    print(c); print(T.pivot_table(index=["group", "model", "h"], columns="variant", values=c).round(3).to_string())
print(T[T.variant != "v2"].round(3).to_string())
