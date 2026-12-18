"""Statistical tests on the per-second output (.npz files) of run_all_v3.py.

  python scripts/stats_v3.py                          # all results in results/runs/v4
Output: results/tables/forecast_tests.csv (models vs references) and calibration_tests.csv (calibration variants).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import stats as S  # noqa: E402

QS, ALPHA, BLOCK, HS = np.array([0.05, 0.5, 0.95]), 0.1, 180, (1, 5, 10, 30, 60)
VARS = ("static", "ha_static", "delayed", "ha_delayed", "regime_delayed", "qt_delayed", "qt_regime_delayed")
OURS = "qt_regime_delayed"


def scenario_of(name: str, sc: str) -> str:
    """The 'transfer' folder holds two scenarios; pc1/pc4 use operator 1, pc2/pc3 use operator 2."""
    if sc != "transfer":
        return sc
    a, b = name.split("_seed")[0].split("_m")[0].replace("fold", "").split("-_")
    op = {"pc1": 1, "pc4": 1, "pc2": 2, "pc3": 2}
    return "within_operator" if op[a] == op[b] else "cross_operator"


def collect(root: Path) -> dict:
    """{(ds, task, scenario): {model: {fold: [files per seed]}}}"""
    out = {}
    for f in sorted(root.rglob("*.npz")):
        ds, task, sc, bb = f.relative_to(root).parts[:4]
        if not f.with_suffix(".json").exists():
            continue
        fold = f.stem.split("_seed")[0]
        out.setdefault((ds, task, scenario_of(f.stem, sc)), {}).setdefault(bb, {}).setdefault(fold, []).append(f)
    return out


def losses(files) -> dict:
    """Pinball loss (log scale) per second, averaged over seeds, pooled over folds."""
    L, trip, t = [], [], []
    for i, (fold, fs) in enumerate(sorted(files.items())):
        acc = 0
        for f in fs:
            z = np.load(f)
            d = z["y"][..., None] - z["q"]
            acc = acc + np.maximum(QS * d, (QS - 1) * d).mean(-1)
        L.append(acc / len(fs)); trip.append(z["trip"] + 1000 * i); t.append(z["t"])
    return {"L": np.concatenate(L), "trip": np.concatenate(trip), "t": np.concatenate(t)}


def real_trip(trip):            # the same trip is tested from several sources in the transfer scenarios
    return trip % 1000


def forecast_tests(groups, n_boot, ses=None):
    """ses: {(task, trip_id): session}; when given, the conservative bootstrap unit is the whole recording session."""
    rows = []
    for key, models in groups.items():
        unit = (lambda x: x) if ses is None else np.vectorize(lambda k, t=key[1]: int(ses[(t, k)][1:]))
        R = {m: losses(f) for m, f in models.items()}
        folds = {m: tuple(sorted(f)) for m, f in models.items()}
        for m in R:
            for ref in ("persistence", "lightgbm"):
                if m == ref or ref not in R or folds[m] != folds[ref]:
                    continue
                for j, h in enumerate(HS):
                    a, b = R[m]["L"][:, j], R[ref]["L"][:, j]
                    d = (a - b).astype(float)
                    r = S.dm_test(d, R[m]["trip"], max(h, BLOCK))
                    row = dict(zip(("ds", "task", "scenario"), key), model=m, reference=ref, h=h,
                               diff_percent=100 * r["mean"] / np.nanmean(b), dm_z=r["z"], dm_p=r["p"])
                    for nm, bl in (("block", BLOCK), ("trip", None)):
                        g = S.cluster_ids(real_trip(R[m]["trip"]) if bl else unit(real_trip(R[m]["trip"])), R[m]["t"], bl)
                        G, ok = g.max() + 1, ~np.isnan(d)
                        num = np.stack([np.bincount(g[ok], x[ok], G) for x in (a, b)], 1)
                        W = S.bootstrap_weights(G, n_boot)
                        s = W @ num
                        row[f"{nm}_lo"], row[f"{nm}_hi"] = S.ci(100 * (s[:, 0] / s[:, 1] - 1)); row[f"n_{nm}"] = G
                    rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):   # one family of tests per data set, task, scenario and reference model
        df["dm_p_holm"] = df.groupby(["ds", "task", "scenario", "reference"]).dm_p.transform(S.holm)
    return df


def calibration_tests(groups, n_boot):
    rows = []
    for key, models in groups.items():
        for m, files in models.items():
            for h in HS:
                j = HS.index(h)
                acc, inf, wink = {}, {v: [] for v in VARS}, {}
                parts = []
                for i, (fold, fs) in enumerate(sorted(files.items())):
                    for f in fs:
                        z = np.load(f)
                        parts.append({k: z[k] for k in ("trip", "t", "regime")} | {"z": {v: (z[f"err_{v}_h{h}"], z[f"wid_{v}_h{h}"]) for v in VARS},
                                     "y": z["y"][:, j], "lo": z["q"][:, j, 0], "hi": z["q"][:, j, 2]})
                trip = np.concatenate([p["trip"] for p in parts]); t = np.concatenate([p["t"] for p in parts])
                reg = np.concatenate([p["regime"] for p in parts])
                cl = {nm: S.cluster_ids(trip, t, bl) for nm, bl in (("block", BLOCK), ("trip", None))}
                W = {nm: S.bootstrap_weights(g.max() + 1, n_boot) for nm, g in cl.items()}
                boots, point = {nm: {} for nm in cl}, {}
                for v in VARS:
                    e = np.concatenate([p["z"][v][0] for p in parts]).astype(float)
                    w = np.concatenate([p["z"][v][1] for p in parts]).astype(float)
                    y, lo, hi = (np.concatenate([p[c] for p in parts]).astype(float) for c in ("y", "lo", "hi"))
                    c = (w - (hi - lo)) / 2                                    # the correction used by this variant
                    sc = w + 2 / ALPHA * np.maximum(np.maximum((lo - c) - y, y - (hi + c)), 0)   # Winkler interval score
                    ok = e >= 0
                    def rates(g, w_=None):
                        G = g.max() + 1
                        idx = g[ok] * 4 + reg[ok]
                        n = np.bincount(idx, minlength=4 * G).reshape(G, 4).astype(float)
                        k = np.bincount(idx, e[ok], 4 * G).reshape(G, 4)
                        return k, n
                    k, n = rates(cl["block"])
                    mis = k.sum() / n.sum()
                    with np.errstate(invalid="ignore"):
                        pr = k.sum(0) / n.sum(0)
                    dev = np.nanmax(np.abs(pr - ALPHA))
                    fin = np.isfinite(sc[ok])
                    point[v] = dict(miscoverage=mis, regime_deviation=dev, deviation=abs(mis - ALPHA), width_median=float(np.median(w[ok])),
                                    infinite=float(np.mean(np.isinf(w[ok]))), interval_score=float(sc[ok].mean()) if fin.all() else np.inf)
                    for nm, g in cl.items():
                        k, n = rates(g)
                        kb, nb = W[nm] @ k, W[nm] @ n
                        with np.errstate(invalid="ignore"):
                            dv = np.nanmax(np.abs(kb / np.where(nb > 0, nb, np.nan) - ALPHA), 1)
                        boots[nm][v] = (kb.sum(1) / nb.sum(1), dv)
                for v in VARS:
                    row = dict(zip(("ds", "task", "scenario"), key), model=m, h=h, variant=v, **point[v])
                    for nm in cl:
                        mb, db = boots[nm][v]
                        row[f"mis_{nm}_lo"], row[f"mis_{nm}_hi"] = S.ci(mb)
                        # reduction in worst-regime deviation achieved by the proposed method (positive = proposed is better)
                        row[f"reduction_{nm}_lo"], row[f"reduction_{nm}_hi"] = S.ci(db - boots[nm][OURS][1])
                    row["reduction"] = point[v]["regime_deviation"] - point[OURS]["regime_deviation"]
                    rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs/v4")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--session", action="store_true", help="forecast tests only, bootstrap by recording session")
    a = ap.parse_args()
    G = collect(Path(a.runs))
    if a.session:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from summarize_v6 import sessions
        forecast_tests(G, a.boot, sessions()).to_csv(Path(a.out) / "forecast_tests_sessions.csv", index=False)
        return
    F, C = forecast_tests(G, a.boot), calibration_tests(G, a.boot)
    F.to_csv(Path(a.out) / "forecast_tests.csv", index=False); C.to_csv(Path(a.out) / "calibration_tests.csv", index=False)
    print(F.round(3).to_string(max_rows=60)); print(C.round(3).to_string(max_rows=80))


if __name__ == "__main__":
    main()
