# Protocol of the confirmatory test on CoNEXT '26 (12 December 2026)

> This is an English translation of the original protocol. The protocol, its amendments and the code were committed before the confirmation
> data were opened, in a private development repository; the commit hashes below refer to that repository. The protocol was not
> registered externally. Names were aligned with the article: criteria K1a to K3 are now C1a to C3, and "Sirhan + delayed ACI" is now HA-ACI.

Written before any model or calibration was run on this data set. What had been seen were only run durations, the structure of the
tests, the completeness of the columns, and the number of cell changes in trip2.

## Role of the data
- trip2 (Boston-Chicago, May 2023): development. Improvements of the 60-second intervals may be designed and tuned here.
- trip3 (August 2023) and trip4 (November 2024): confirmation. Not opened before the method and the code are locked by a commit.
- trip1 (2022) is not used: it belongs to the same campaign as IMC '23, whose throughput tests last only 30-35 seconds.

## Units and targets
- Each run contains about 120 seconds of saturated download followed by 120 seconds of saturated upload. One segment = one direction in one run.
- Targets: DL and UL throughput at 1 Hz (log scale). A forecast origin and its label must lie in the same segment.
- The input history uses the data available within the segment (at least 10 seconds), because segments last only about 120 seconds.
- The state of the online calibration is carried over between segments in chronological order per operator.
- Regime: seconds since the last change of LTE or 5G PCI (same bins as for Berlin) x operator.

## Scenarios
Cross-operator (6 directions) and within-operator by day. Base models: LightGBM and Chronos-2. Horizons 1, 5, 10, 30, 60 seconds.

## Locked methods (12 December 2026, after development on trip2)
- V1: regime-wise delayed quantile tracking, eta = 0.02.
- V2: the same, but the step at horizon h is multiplied by min(1, sqrt(5/h)). No other parameter changes and there is no tuning
  per fold. Chosen from 32 variants on trip2 because its 60-second interval score dropped to about that of static calibration,
  its regime deviation stayed below 0.03 under transfer, and Proposition 3 still holds.

## Confirmatory hypotheses (trip3 and trip4, cross-operator, LightGBM and Chronos-2)
- C1a and C1b: the worst-regime miscoverage deviation of V1 (C1a) and V2 (C1b) is smaller than that of HA-ACI (handover-conditioned
  scores in the style of Sirhan + delayed ACI), averaged over targets, models, directions and horizons.
- C2: the 60-second interval score of V2 is smaller than that of V1 (ratio to static calibration).
- C3: the worst-regime deviation of V2 at 60 seconds is at most 0.03 (point estimate).

Test: `scripts/confirm_conext26.py`. 5,000 bootstrap replicates with the recording day as the unit (all operators, directions and models
of a day are kept together), stratified by trip; two-sided p-values with Holm correction over C1a, C1b and C2; LightGBM seeds
are averaged first. Secondary analyses (descriptive): per horizon, scenario by day, fraction of infinite intervals.
All results are reported, including unfavourable ones. The method does not change after trip3 or trip4 is opened; if the code
has to be corrected because of a technical error, the change and its reason are recorded here.

## Known limitations
Throughput is measured with saturated downloads, not application traffic. The three operators are recorded in the same car, so the operator
effect is separate from the route effect. Short segments limit the number of forecast origins at the 60-second horizon.

## Amendments
- 12 December 2026, before trip3 and trip4 were downloaded or opened: criterion C3 was changed from the upper confidence limit to the
  point estimate. A dry run on trip2 showed that the worst deviation (a maximum of absolute values) always grows in bootstrap samples,
  so that its estimate lies at the lower edge of its own interval (0.015 with interval 0.015 to 0.053). The interval is still reported.
  The C1 intervals use the same quantity and are read with the same caution.
- V2 was selected on trip2, so the trip2 results are not evidence.
- 13 December 2026, after trip3 and trip4 were extracted but before any model or calibration was run on them. What had been seen were
  only run durations, the number of segments, the number of cell changes and the completeness of the columns. Two technical errors in the
  data loader were corrected: (1) trip4 writes LTE column names with a space before the unit, so the LTE covariates were read as empty; the
  column names are now normalised. (2) The T-Mobile recordings in trip3 are split into 7,957 contiguous fragments (median gap 0 s);
  fragments of the same operator with gaps <= 2 s are joined. The same rule applies to all trips. The number of T-Mobile segments in trip3
  rose from 62/36 to 240/252 (DL/UL). Side effect: about 5% more segments in trip2. V1, V2, the criteria and the test script were not
  changed and V2 was not selected again; the stored trip2 tables come from the earlier loader (commit e871e8f).
- The columns Handover_5G and Handover_LTE are no longer extracted (not used by the loader); the pickle reader was made memory-efficient.

## Confirmatory results (13 December 2026, single run, code at commit 4d3184b)
12 recording days (4 in trip3, 8 in trip4), cross-operator, LightGBM and Chronos-2. Details: `results/tables/conext26_trip3_trip4_*.csv`.

| Test | Estimate | 95% interval | Holm p | Met |
|---|---|---|---|---|
| C1a: V1 - HA-ACI, worst-regime deviation | -0.0245 | -0.0295 to -0.0218 | 0.0006 | yes |
| C1b: V2 - HA-ACI, worst-regime deviation | -0.0234 | -0.0268 to -0.0199 | 0.0006 | yes |
| C2: V2 - V1, 60 s interval score relative to static | -0.0490 | -0.0550 to -0.0444 | 0.0006 | yes |
| C3: deviation of V2 at 60 s <= 0.03 | 0.0082 | 0.0103 to 0.0245 | - | yes |

C3 also meets the original criterion (upper limit <= 0.03), so the amendment does not determine the conclusion. The p-values are limited
by the bootstrap resolution (5,000 replicates) and rest on only 12 days. In terms of the interval score, V2 equals static calibration
(0.998-0.999 at 60 s) rather than beating it, and it is slightly worse for Chronos-2 at horizons of 5-30 s (1.013-1.017).

## Post hoc comparison (17 December 2026)
HA-CP+ACI (Sirhan, 2026, Algorithm 1) keeps both the score pool and the ACI level per regime, whereas the locked baseline `ha_delayed` keeps
only the score pool per regime. A closer implementation was therefore tested on the same forecasts (cross-operator, 12 days;
`scripts/regime_aci_*.py`, tables `article_regime_aci_*`):
- level per regime, step 0.01: deviation 0.0017 (V2: 0.0029) with 2.8% infinite intervals; step 0.02: 0.0013 with 8.0%;
- capped at the largest score in the pool, 60 s interval score: 1.159 (step 0.01), 1.059 (0.005) and 1.009 (0.002, deviation 0.0035); V2: 0.998.

The advantage over the locked baseline therefore comes mainly from the online state kept per regime, not from quantile tracking as such.
