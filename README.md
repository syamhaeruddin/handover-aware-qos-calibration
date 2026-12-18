# Handover-aware online calibration of multi-horizon QoS intervals

Code and result tables for a study of online conformal calibration of cellular QoS forecasts (throughput and delay) in
connected vehicles, with handover and operator regimes and labels that arrive with the delay of the forecast horizon.

Author: Haeruddin, Universitas Internasional Batam

## Method

*Delayed regime-wise quantile tracking* (DRQT) keeps one additive interval correction per horizon and regime (time since the last
handover x operator). When the label of a forecast arrives, the correction of the regime in which that forecast was issued
is updated:

```
c[h, r] <- c[h, r] + kappa_h * (miss - alpha),   kappa_h = eta * min(1, sqrt(5 / h)) * (Q99 - Q50)
```

with `eta = 0.02` and `alpha = 0.10`. Intervals are finite by construction. The code calls this version `V2`; `V1` is the same rule with a
constant step.

Implementation: [`src/calibration/qt_adaptive.py`](src/calibration/qt_adaptive.py). Baselines:
[`src/calibration/aci.py`](src/calibration/aci.py) and `scripts/regime_aci_*.py`.

## Main results

Confirmatory test on 12 recording days and three US operators, cross-operator transfer, LightGBM and Chronos-2, horizons from 1 to 60 s.
Method, code and criteria were fixed beforehand ([protocol](docs/confirmation_protocol_conext26.md)).

| Method | Worst-regime deviation from the 10% target | 60 s interval score (static = 1) | Infinite intervals |
|---|---|---|---|
| Static CQR | 0.048 | 1.000 | 0 |
| HA-ACI (protocol baseline: scores per regime, one shared ACI level) | 0.026 | infinite | 0.06% |
| DRQT (`V2`) | 0.003 | 0.998 | 0 |
| *Post hoc:* ACI level per regime, step 0.01 | 0.002 | infinite | 2.8% |
| *Post hoc:* the same, capped, step 0.01 | 0.002 | 1.159 | 0 |
| *Post hoc:* the same, capped, step 0.002 | 0.004 | 1.009 | 0 |

Points to keep in mind when reading these numbers:

- Most of the gain over the protocol baseline comes from keeping the online state per regime, which Sirhan (Network 6(4) 92, 2026) already
  does for next-second throughput. A capped regime-wise ACI with a small step performs about as well as DRQT.
- The post hoc baselines were added after the confirmatory test, and their steps were not tuned on development data.
- The long-run bound (Proposition 3 in the code) is a regime-wise application of Proposition 9 in Wang, Zhou & Dobriban
  (arXiv 2611.38217), not a new theorem.
- On Berlin V2X and Irish 5G the gains are smaller, and under-coverage remains just after handovers in cross-operator tests in Berlin.

## Data

Raw data are not included. Download them from the original sources and check them against the recorded checksums.

| Data set | Role | Source |
|---|---|---|
| CoNEXT '26 handover data (US driving) | trip2: development; trip3 and trip4: confirmation | [Zenodo 23677824](https://zenodo.org/records/23677824) |
| Berlin V2X | supplementary test, RQ1, RQ2, RQ4 | [IEEE DataPort](https://ieee-dataport.org/open-access/berlin-v2x) (free IEEE account) |
| Irish 5G | supplementary test | [uccmisl/5Gdataset](https://github.com/uccmisl/5Gdataset) |
| V2I Munich | additional case study | [IEEE DataPort](https://ieee-dataport.org/documents/huaweimrcv2imeasurementdata) (subscription) |

Details are in `data/raw/<data set>/README.md`.

## Installation

Tested on Windows 11 with Python 3.12.10 and an NVIDIA RTX 3060 (12 GB).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python scripts\smoke_test.py
```

`requirements-lock.txt` lists the exact versions used. The zero-shot models (Chronos-2, TimesFM 2.5) run in a separate environment,
`.venv_tsfm`; see `scripts/zeroshot_v3.py`.

## Reproducing the results

Run all commands from the repository root.

Zero-shot forecasts, needed once for all data sets (after the US archives have been extracted as below):

```powershell
.venv_tsfm/Scripts/python scripts/zeroshot_v3.py --model chronos2
.venv_tsfm/Scripts/python scripts/zeroshot_v3.py --model timesfm
```

US driving data (confirmatory test and post hoc comparison), for `trip3` and likewise for `trip4`:

```powershell
python -I scripts/extract_conext26.py data/raw/conext26_handover/trip3_2023_all_df.tar.gz data/interim/conext26/trip3
python scripts/forecast_conext26.py --config configs/conext26_trip3_v3.yaml --out data/processed/forecasts/trip3
```

```powershell
python scripts/confirm_conext26.py trip3 trip4
python scripts/regime_aci_uncapped.py
python scripts/regime_aci_capped.py
python scripts/regime_aci_step_sizes.py
```

Berlin V2X and Irish 5G:

```powershell
python scripts/run_final_calibration.py                                          # trip-wise splits
python scripts/run_final_calibration.py --session --out results/runs/v6_sessions   # session-wise splits (main Berlin results)
python scripts/summarize_v6.py results/runs/v6_sessions v6_sessions
python scripts/run_all_v3.py --session --out results/runs/v7_sessions              # RQ1 and RQ2
python scripts/stats_v3.py --runs results/runs/v7_sessions --session
python scripts/summarize_rq12_sessions.py
python scripts/rq4_lead_vehicle.py
python scripts/article_tables.py
```

## Repository layout

| Path | Content |
|---|---|
| `src/data` | readers, trips and handovers, event labels, splits |
| `src/models` | LightGBM, persistence, zero-shot models, multi-task networks |
| `src/calibration` | CQR, delayed ACI, quantile tracking, simultaneous bands, Learn-then-Test |
| `src/eval` | metrics, Diebold-Mariano test, block bootstrap |
| `scripts` | experiments and summaries |
| `configs` | one file per data set |
| `docs` | protocol, analysis rules and results, including those that did not support the hypotheses |
| `results/tables` | result tables |

`v1` to `v7` in file names are development stages. The current results are `conext26_trip3_trip4_*`, `article_*`, `v6_sessions_*`, and, for Irish 5G,
`v6_*`. Tables `v3_*`, `v5_*` and the Berlin part of `v6_*` use trip-wise splits and are kept for comparison
([why](docs/berlin_session_splits.md)).
