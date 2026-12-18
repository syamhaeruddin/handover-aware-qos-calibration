# Irish 5G (Raca, Leahy, Sreenan & Quinlan, MMSys 2020)

- Source: https://github.com/uccmisl/5Gdataset (master branch, zip archive)
- Downloaded on 2026-12-09
- Original file: `5Gdataset-master.zip` (checksum in `SHA256SUMS`)
- Content after extraction: `5Gdataset-master/5G-production-dataset/{Amazon_Prime,Netflix,Download}/{Static,Driving}/*.csv`
  (83 CSV files, about 23 MB; `__MACOSX` and `.DS_Store` removed)
- Columns: Timestamp, Longitude, Latitude, Speed, Operatorname, CellID, NetworkMode, RSRP, RSRQ, SNR, CQI, RSSI, DL_bitrate, UL_bitrate, State,
  PINGAVG/MIN/MAX/STDEV/LOSS, CELLHEX, NODEHEX, LACHEX, RAWCELLID, NRxRSRP, NRxRSRQ
- 1-second resolution. Missing values are written as `-`. Handovers can be detected from changes of CellID/RAWCELLID.
- Role: supplementary test. Only the Download/Driving traces are used.
- Licence: see `LICENSE` in the original archive.
