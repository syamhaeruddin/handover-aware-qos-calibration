# Design of the RQ4 test: the vehicle ahead (written 15 December 2026, before any RQ4 model was trained)

What had been seen: only positions and times. Convoy order pc4, pc2, pc3, pc1. Pairs on the same operator: pc1 follows pc4 (median
distance mostly 41-87 m, 2-5 seconds), pc3 follows pc2 (median 11-22 m, 0-1 second). Expectation: a small benefit, because the lead car is only
a few seconds ahead. In session 11 the pairs are about 2.3 km apart, so almost all of it is not eligible.

- Data: Berlin V2X, three targets. Test = the follower's trip in one session; validation = another session; training = the rest (whole sessions).
- LightGBM variants: without lead-car features; with 10 lead-car features (`src/data/lead.py`); placebo = the same features, outdated by 120 seconds.
  Same training data, seeds (5) and parameters. Only seconds in which the lead car is present (distance <= 500 m or passed <= 300 seconds ago) are evaluated.
- Alarm: the highest onset score over the five horizons. The alarm budget is equal across variants: threshold = score quantile on the
  test trip. This measures discrimination at an equal budget, not a threshold that is ready for use. Main budget 30%, sensitivity 10%.
- Lead time per event: seconds from the first alarm within the 60 seconds before the onset; missed = 0; averaged over seeds.
- H4 is supported for a target if all three hold: (a) Wilcoxon signed-rank test lead vs no_lead, budget 30%, Holm p (3 targets) < 0.05 with a
  positive direction; (b) the 95% interval of the mean difference from a bootstrap over whole sessions lies above zero; (c) mean difference lead - placebo > 0.
- Secondary: pinball loss per horizon relative to the variant without lead-car features; how often the lead car starts a violation 1-30 seconds earlier,
  compared with chance (120-second shift). There are only 4-7 sessions per target, so the precision of the intervals is limited.

## Results (240 runs, 15 December 2026): H4 is not supported for any of the three targets

Sessions with eligible events: downlink 5, uplink 3, delay 6 (fewer than the expected 4-7 in one case).

| Target | Mean lead-time difference at 30% budget (s) | 95% interval | Holm p | Difference at 10% budget (s) |
|---|---|---|---|---|
| downlink | -1.0 | [-3.3, 2.1] | 0.99 | +0.2 |
| uplink | -0.1 | [-1.8, 1.8] | 0.99 | -2.9 |
| delay | -5.6 | [-12.7, 0.9] | < 0.001 (negative direction) | -8.8 |

The pinball loss changes by less than 2% at all horizons.

Measurement notes: at the 30% budget the median lead time without lead-car features is already 55-59 s out of at most 60 s, which leaves little
room for improvement. The first-alarm measure also favours fragmented alarms; for delay, the lead-car features make alarms less fragmented (155
compared with 241 per hour). Additional check after the results had been seen (post hoc): the AUC for onsets within 30 s changes by -0.004 (downlink),
+0.021 (uplink) and -0.029 (delay).

Upper bound: for downlink and uplink the lead car starts a violation 1-30 s earlier in 51% and 43% of the events (chance: 29% and 16%),
but for delay in 6% (chance: 8%). There is thus a signal for datarate, but LightGBM does not turn it into additional lead time in such a
dense convoy. These results do not test vehicles that are far ahead.
