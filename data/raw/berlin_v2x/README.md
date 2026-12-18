# Berlin V2X (Hernangómez et al., VTC2023-Spring)

- Page: https://ieee-dataport.org/open-access/berlin-v2x (open access; the download requires a free IEEE account)
- Paper: https://arxiv.org/abs/2212.10343. Supporting code: https://github.com/fraunhoferhhi/BerlinV2X
- Downloaded on 2026-12-09.
- Files: `cellular_dataframe.parquet` (207,434 rows x 159 columns) and `sidelink_dataframe.parquet` (325,868 x 66). Checksums in `SHA256SUMS`.
- Metadata (`metadata/`: cellular_info.csv, sidelink_info.csv, berlin_protocol.csv, portmap.csv, sidelink_scenarios.csv,
  BerlinV2X-README.pdf) downloaded on 2026-12-09 from github.com/fraunhoferhhi/BerlinV2X (folders metadata and docs).

## Notes from the first inspection (cellular)
- DatetimeIndex, time zone Europe/Berlin, 22-24 June 2021, 1-second resolution.
- Operator 1 = cars pc1 and pc4; operator 2 = cars pc2 and pc3. The operator effect is mixed with the car effect.
- 58 trips (operator x device x measurement), 29 per operator, median duration about 58 minutes.
- `measured_qos` = `datarate` (129,586 rows) or `delay` (77,848 rows), and `direction` = uplink/downlink. Datarate and delay campaigns alternate,
  so UL throughput, DL throughput and ping are not always available at the same time.
- Important columns: `ping_ms`, `datarate`, `jitter`, `PCell_RSRP/RSRQ/RSSI/SNR_*`, `PCell_Downlink/Uplink_Num_RBs`, `PCell_Downlink_Average_MCS`,
  `PCell_Cell_ID`/`PCell_Cell_Identity` (handover detection), `speed_kmh`, `Latitude`, `Longitude`, `Pos in Ref Round`, `area`,
  `drive_mode` (platoon/1x2/2x2), `scenario`, `operator`, `device`, `measurement`.
