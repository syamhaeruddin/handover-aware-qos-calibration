# Final version (V2) on Berlin V2X and Irish 5G (336 runs, finished 14 December 2026)

> **Partly superseded (15 December 2026):** the Berlin V2X numbers below use trip-wise splits that overlap in time. The main Berlin
> numbers are now in [berlin_session_splits.md](berlin_session_splits.md). The Irish 5G numbers remain valid.

No tuning; code in `scripts/run_final_calibration.py` and `scripts/summarize_v6.py` (written before the results existed). Static, HA-ACI and V1
are identical to v5 in 336 of 336 files. Both data sets had been seen while the method was developed, so these results are supplementary,
not confirmatory. Tables: `results/tables/v6_*.csv`. 95% intervals from a bootstrap over test trips.

60-second interval score relative to static (V1 -> V2):

| Scenario | LightGBM | Chronos-2 |
|---|---|---|
| Berlin, cross-operator | 1.19 -> 0.97 | 1.43 -> 1.07 |
| Berlin, cross-vehicle | 1.15 -> 1.00 | 1.29 -> 1.05 |
| Berlin, no transfer | 1.14 -> 1.01 | 1.12 -> 1.02 |
| Irish 5G | 1.04 -> 1.00 | 1.09 -> 1.02 |

Worst-regime deviation of V2 minus HA-ACI (mean over models and horizons): cross-operator -0.027 [-0.027, -0.021], cross-vehicle
-0.026 [-0.027, -0.018], Berlin without transfer -0.009 [-0.015, -0.009], Irish -0.014 [-0.017, -0.004].

Unfavourable results:
- Cross-operator, LightGBM, 60 s: the deviation of V2 is 0.036 (30 s: 0.031), above the limit of 0.03 used in the confirmatory test; V1: 0.017.
- V2 trades some regime accuracy for narrower intervals: its deviation is slightly larger than that of V1 at h >= 10.
- For Chronos-2, cross-operator, 60 s, the interval score is still 7% worse than static.
- Irish 5G, Chronos-2, 1, 30 and 60 s: the interval of the difference to HA-ACI sometimes includes zero (only 14 trips).
