# Check: splitting Berlin V2X by recording session (written 15 December 2026, before computation)

Problem: the Berlin V2X cars record simultaneously in a convoy. The splits of v1 to v6 separate trips (car x session), not sessions.
As a result, 55 of the 63 cross-trip test trips and 131 of the 189 transfer test pairs have another car from the same session in the
training, validation or calibration data. The v6 bootstrap intervals also treat the cars of one session as independent.

Correction: (1) a whole session belongs to one set only (`session_folds`, `session_transfer`); (2) the bootstrap resamples whole sessions.
The calibration method is neither changed nor tuned. Cross-trip: 5 folds, 5 seeds. Transfer: one test session per fold, 2 LightGBM seeds,
results pooled per direction. Output: `results/runs/v6_sessions`.

Reporting rule: the session-wise results become the main Berlin V2X numbers, whatever their direction; the earlier v6 numbers are reported
for comparison with a note on this problem. Numbers to check: (a) worst-regime deviation of V2 minus HA-ACI per scenario, (b) 60-second
interval scores of V1 and V2 relative to static, (c) deviation of V2 at 60 seconds against the limit of 0.03.
Irish 5G is not affected (one phone). CoNEXT '26 was tested across operators in the same car and also by day; see its protocol.

Deviation from the plan (15 December 2026, after interim results had been seen): the computation stopped because trip pc2 of session 1 has
no delay labels. Trips without labels were removed from `session_transfer`. Only delay transfer is affected, and all of it was recomputed.

## Results (573 runs, 15 December 2026)

Tables: `results/tables/v6_sessions_*.csv`; 95% intervals from a bootstrap over whole sessions.

Worst-regime deviation of V2 minus HA-ACI (mean over models, targets and horizons; earlier trip-wise value in the last column):

| Scenario | Session-wise | 95% interval | Trip-wise |
|---|---|---|---|
| no transfer | -0.010 | [-0.013, -0.008] | -0.009 |
| cross-vehicle | -0.013 | [-0.020, -0.010] | -0.026 |
| cross-operator | -0.009 | [-0.016, -0.008] | -0.027 |

60 s interval score relative to static, V1 -> V2:

| Scenario | LightGBM | Chronos-2 |
|---|---|---|
| no transfer | 1.08 -> 1.01 | 1.11 -> 1.02 |
| cross-vehicle | 1.10 -> 1.01 | 1.17 -> 1.03 |
| cross-operator | 1.04 -> 0.96 | 1.26 -> 1.04 |

Deviation of V2 at 60 s (LightGBM, Chronos-2): no transfer 0.023 and 0.014; cross-vehicle 0.040 and 0.024; cross-operator 0.071 and 0.021.
The limit of 0.03 is exceeded by LightGBM in both transfer scenarios.

Unfavourable results: for cross-operator transfer with LightGBM at 1 s, the deviation of the proposed method (0.046) is larger than that of
HA-ACI (0.031; interval of the difference +0.005 to +0.019), and at 5-10 s there is no difference. The earlier v6 advantage under transfer was
about two to three times too large. Part of the drop may come from restarting the online calibration state in every test session rather than
from the removed overlap; the two causes were not separated.

CoNEXT '26: the confirmatory cross-operator test uses operators recorded in the same car at the same time, so there is temporal overlap there
too. The secondary scenario by day has no overlap: the deviation of V2 is smaller than that of HA-ACI in 10 of 10 combinations of model and
horizon (mean 0.010 compared with 0.021). This analysis is descriptive, as stated in the protocol.
