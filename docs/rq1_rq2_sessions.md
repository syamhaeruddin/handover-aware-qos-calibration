# RQ1 and RQ2 on Berlin V2X with session-wise splits (written 15 December 2026, before computation)

Reason: [berlin_session_splits.md](berlin_session_splits.md). Only the data splits change (`session_folds`, `session_transfer`). The nine models,
parameters, targets and thresholds are the same as in v4; there is no tuning. Without transfer: 5 folds, 5 seeds (zero-shot models and persistence: 1 seed).
Transfer: one test session per fold, 2 seeds. Output: `results/runs/v7_sessions`. V2I and Irish 5G are not repeated because they are not affected.

Reporting rule: the session-wise results become the main Berlin V2X numbers, whatever their direction; the earlier results are reported for comparison.
- RQ1: pinball loss relative to LightGBM and persistence per horizon (9 combinations of target x scenario, 5 horizons = 45 per model). Reported in two
  ways: Diebold-Mariano + Holm only (earlier rule), and a strict rule in which the 95% bootstrap interval over whole sessions must also exclude
  zero. Claims rest on the strict rule, because the cars of one session are not independent.
- H1 (horizon part): supported if the main model beats persistence under the strict rule at a horizon of 10 s for every target without transfer.
  The part of H1 on the onset score of the multi-task model is not tested here.
- RQ2: proportion of runs certified at the main target, and the certification map (alpha 0.05-0.6; beta 0.3 and 0.5).
- The choice of LightGBM and Chronos-2 as base models is not changed automatically; if their ranking changes, this is reported.

## Results (2,910 runs, finished 16 December 2026, none failed): the conclusions of RQ1 and RQ2 do not change

RQ1, strict rule (DM + Holm and a session bootstrap interval that excludes zero), 45 comparisons per model; earlier numbers in parentheses:
- Against persistence: LightGBM is better in 43 (42), Chronos-2 in 37 (36), TimesFM in 34 (34); none is ever worse.
- The multi-task LSTM is worse than LightGBM in 43 of 45 (44). PatchTST 45, DLinear 44, TCN 41, iTransformer 37.
- Chronos-2 against LightGBM: better in 16 (15), worse in 6 (5), no difference in the rest. Chronos-2 is better under cross-operator transfer and for
  delay; LightGBM is better for throughput without transfer at short horizons.
- The horizon part of H1 is supported: at 10 s without transfer, LightGBM reduces the pinball loss by 14.3% (downlink), 15.8% (uplink) and 27.9% (delay),
  Chronos-2 by 10.5%, 9.7% and 29.2%, all under the strict rule. LightGBM is still better at 60 s (11.0%, 15.3%, 22.9%).

RQ2: the main target is certified in 0 of 2,910 runs (earlier 0 of 1,683). In the map without transfer, with beta 0.5 and the betting bound, 22% of the runs
are certified at alpha 0.5 and 42% at alpha 0.6 (earlier 19% and 40%); with beta 0.3 at most 4%. Under transfer at most 2%.
Simultaneous coverage of the joint bands: 0.907 without transfer, 0.916 cross-vehicle, 0.886 cross-operator (target 0.90).
H2 is still not supported. Technical correction after the computation: a text column was included in an average in `summarize_rq12_sessions.py` (the
numbers of the runs did not change).
