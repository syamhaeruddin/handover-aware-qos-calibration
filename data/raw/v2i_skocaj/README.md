# V2I Munich (used by Skocaj et al., IEEE Communications Magazine 61(9), 2023)

- Page: https://ieee-dataport.org/documents/huaweimrcv2imeasurementdata (DOI 10.21227/r1wm-6a24)
- Type: Standard Dataset (requires an IEEE DataPort subscription).
- Expected location: `data/raw/Huawei_MRC_V2I_measurement_data` (the checksums are relative to `data/raw`). Obtained on 2026-12-11.
- Licence: Open Data Commons Attribution (ODC-By); cite Boban, Jiao & Gharba (VTC2022-Spring).

## Notes from the inspection (2026-12-11)
- 3,033 rows, 12 columns, no missing values; one car, one continuous recording 15:36:34-16:27:06 (50.5 minutes), no gap > 2 seconds.
- The first CSV row is the licence text: read with `skiprows=1`. There are 105 duplicated timestamps and 105 jumps of 2 seconds.
- UL throughput: 70.6% of the samples lie exactly at the upper limit of 39.17 Mbps. DL throughput is almost constant (about 2.08 Mbps, MCS fixed at 4)
  and unsuitable as a target.
- UL events (duration >= 2 s, merge gap 3 s): 11 at both the P10 (36.1 Mbps) and the P5 (16.8 Mbps) threshold, repeating about every 290 seconds.
- There is no cell identity column and only one base station, so there are no handovers and no operator changes.
