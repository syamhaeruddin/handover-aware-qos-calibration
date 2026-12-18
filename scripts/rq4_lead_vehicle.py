"""RQ4 following docs/rq4_design.md: LightGBM without lead-car features, with lead-car features, and with outdated features (placebo)."""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3 import finish, load_config  # noqa: E402
from src.data.events import find_events, percentile_threshold, violation  # noqa: E402
from src.data.irish_5g import load_raw_v3  # noqa: E402
from src.data.lead import LEAD, PAIRS, add_lead  # noqa: E402
from src.data.splits import measurement_of  # noqa: E402
from src.data.trips import TASKS, build_trips, summarize  # noqa: E402
from src.eval.events import lead_times  # noqa: E402
from src.eval.stats import holm  # noqa: E402
from src.pipeline_v3 import run_fold  # noqa: E402

ARMS, BUDGETS, V, H = {"no_lead": None, "lead": 0, "placebo": 120}, (0.3, 0.1), 60, (1, 5, 10, 30, 60)
TASK, ROOT = ("datarate_dl", "datarate_ul", "delay"), Path("results/runs/rq4")


def folds(info):
    m = measurement_of(info); follow = info.device.isin(PAIRS)
    has = sorted({s for s in m.unique() if any(((m == s) & (info.device == a)).any() and ((m == s) & (info.device == b)).any() for a, b in PAIRS.items())})
    for i, s in enumerate(has):
        v = has[(i + 1) % len(has)]
        te = info.index[(m == s) & follow & info.device.map(lambda d: ((m == s) & (info.device == PAIRS.get(d))).any())]
        yield s, dict(fold=s, test=te.to_numpy(), val=info.index[m == v].to_numpy(), cal=info.index[m == v].to_numpy(), train=info.index[~m.isin([s, v])].to_numpy())


def compute(seeds):
    from run_final_calibration import free_commit_gb
    for task in TASK:
        cfg0 = load_config("configs/berlin_v2x_v3.yaml", task, "lightgbm"); raw = load_raw_v3(cfg0); base = build_trips(raw, cfg0); info = summarize(base)
        for arm, d in ARMS.items():
            T, cfg = (base.copy() if d is None else add_lead(base, raw, cfg0, d)), load_config("configs/berlin_v2x_v3.yaml", task, "lightgbm")
            cfg["data"]["covariates"] = [*cfg["data"]["covariates"], *([] if d is None else LEAD)]
            for s, f in folds(info):
                for seed in range(seeds):
                    out = ROOT / task / arm / f"m{s}_s{seed}.pkl"
                    if out.exists():
                        continue
                    if free_commit_gb() < 1:
                        print("STOP: memory"); finish(3)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(pickle.dumps(run_fold(T, f, cfg, seed, predictions_only=True)["test"])); print(task, arm, s, seed, flush=True)


def events_table():
    rows, pin = [], []
    for task in TASK:
        cfg = load_config("configs/berlin_v2x_v3.yaml", task, "lightgbm"); raw = load_raw_v3(cfg); T = add_lead(build_trips(raw, cfg), raw, cfg); info = summarize(T)
        present = {k: g.l_present.to_numpy() > 0 for k, g in T.groupby("trip_id")}
        for arm in ARMS:
            for f in sorted((ROOT / task / arm).glob("*.pkl")):
                s, seed = f.stem.split("_s")
                for tr in pickle.loads(f.read_bytes()):
                    score, el = np.where(np.isnan(tr["p"]).any(1), np.nan, tr["p"].max(1)), present[tr["trip"]]
                    ok = el & ~np.isnan(score)
                    if ok.sum() < 300:
                        continue
                    ev = [e for e in tr["events"] if e[0] >= V and ok[max(0, e[0] - V):e[0]].mean() > .5]
                    L = {}
                    for b in BUDGETS:
                        # same alarm budget for every variant: threshold = score quantile on the test trip itself
                        a = ok & (score >= np.quantile(score[ok], 1 - b)); lt = lead_times(a, ev, V); L[b] = np.where(np.isfinite(lt), lt, 0)
                        L[f"tia{b}"] = a[ok].mean()
                    rows += [(task, arm, s, int(seed), info.trip_key[tr["trip"]], e[0], *(L[b][i] for b in BUDGETS), *(L[f"tia{b}"] for b in BUDGETS)) for i, e in enumerate(ev)]
                    for j, h in enumerate(H):
                        y, q = tr["y"][:, j], tr["q"][:, j]; k = el & ~np.isnan(y) & ~np.isnan(q[:, 0]); d = y[k, None] - q[k]; qs = np.array([.05, .5, .95])
                        pin.append((task, arm, s, int(seed), tr["trip"], h, np.maximum(qs * d, (qs - 1) * d).mean()))
    return (pd.DataFrame(rows, columns=["task", "variant", "session", "seed", "trip", "onset", "L30", "L10", "tia30", "tia10"]),
            pd.DataFrame(pin, columns=["task", "variant", "session", "seed", "trip", "h", "pinball"]))


def ceiling():
    """How often the lead car had already started a violation 1-30 seconds before the follower; reference: onsets shifted by 120 seconds."""
    out = []
    for task in TASK:
        cfg = load_config("configs/berlin_v2x_v3.yaml", task, "lightgbm"); T = build_trips(load_raw_v3(cfg), cfg); ev, ses = cfg["events"], T.trip_key.str.extract(r"-m(\w+)-p")[0]
        sla = TASKS[task]["sla"]; tau = percentile_threshold(T.y.to_numpy(), ev["percentile"][sla]); n = hit = fake = 0; gaps = []
        for (m, dev), g in T[T.device.isin(PAIRS)].groupby([ses, "device"]):
            l = T[(ses == m) & (T.device == PAIRS[dev])]
            on = lambda d: np.array([t.timestamp() for _, x in d.groupby("trip_id") for t in (x.timestamp.iloc[e[0]] for e in find_events(violation(x.y.to_numpy(), tau, sla), ev["min_duration"], ev["merge_gap"]))])
            if not len(l):
                continue
            F, L = on(g), on(l)
            for t in F:
                d = t - L; n += 1; k = d[(d >= 1) & (d <= 30)]; hit += len(k) > 0; gaps += [k.min()] if len(k) else []; dd = t - 120 - L; fake += ((dd >= 1) & (dd <= 30)).any()
        out.append((task, n, hit / n, fake / n, np.median(gaps)))
    return pd.DataFrame(out, columns=["task", "events", "lead_first", "chance", "median_seconds"])


def report(B=5000):
    E, P = events_table(); C = ceiling(); rng = np.random.default_rng(0)
    M = E.groupby(["task", "session", "trip", "onset", "variant"])[["L30", "L10"]].mean().unstack("variant"); res = []
    for task, X in M.groupby("task"):
        for b in ("L30", "L10"):
            for alt, ref in (("lead", "no_lead"), ("placebo", "no_lead"), ("lead", "placebo")):
                d = X[(b, alt)] - X[(b, ref)]; g = [v.to_numpy() for _, v in d.groupby("session")]
                bo = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(B)]
                res.append((task, b, f"{alt}-{ref}", len(d), len(g), X[(b, ref)].median(), X[(b, alt)].median(), X[(b, ref)].mean(), X[(b, alt)].mean(), d.mean(), *np.percentile(bo, [2.5, 97.5]), wilcoxon(d).pvalue if (d != 0).any() else 1.0))
    R = pd.DataFrame(res, columns=["task", "budget", "contrast", "events", "session", "median_ref", "median_alt", "mean_ref", "mean_alt", "difference", "lo", "hi", "p"])
    k = (R.budget == "L30") & (R.contrast == "lead-no_lead"); R.loc[k, "p_holm"] = holm(R.p[k].to_numpy())
    Q = P.groupby(["task", "h", "session", "variant"]).pinball.mean().unstack("variant"); Q = Q.div(Q.no_lead, axis=0).groupby(["task", "h"]).mean()
    for n, x in (("tests", R), ("upper_bound", C)):
        x.to_csv(f"results/tables/rq4_{n}.csv", index=False)
    Q.to_csv("results/tables/rq4_pinball.csv")
    pd.set_option("display.width", 230, "display.max_columns", 30); print(E.groupby(["task", "variant"])[["tia30", "tia10"]].mean().round(3)); print(R.round(4).to_string()); print(Q.round(4).to_string()); print(C.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
    if a.report:
        report()
    else:
        compute(a.seeds); finish(0)
