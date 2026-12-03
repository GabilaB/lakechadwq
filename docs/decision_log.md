# Decision log

One line per decision: what, why, date. Append only.

| Date | Decision | Reason |
|---|---|---|
| 2026-12 | Field set (11 samples) is an external validation and local-calibration set, not a training set | n = 11 cannot support ANN/RF training or honest model selection |
| 2026-12 | Old manuscript metrics are not carried into the new paper | Source data (896 points) and trained models are unavailable, so results cannot be reproduced |
| 2026-12 | Parquet hash removed from manifest; raw CSV hash only | Parquet bytes differ across pyarrow versions and broke the CI drift check |
| 2026-12 | Chl-a values equal to 0.27 ug/L flagged `chla_at_floor` and treated as censored | 6 of 11 values sit at the lab's lowest reported value |
| 2026-12 | Holding time stored per sample (13-15 d, collection to analysis start) | Chl-a degrades in storage; caveat must come from data, not prose |
| 2026-12 | Match-up window +/-3 days, same-day flagged separately | Balances sample size against water-quality change between sampling and overpass |
| 2026-12 | 3x3 median with CV <= 0.15 on the red band | Window homogeneity screen, ocean-colour convention |
| 2026-12 | Open water confirmed by MNDWI > 0, not by SCL water class | SCL often labels turbid river water as bare soil |
| 2026-12 | Failed match-ups stay in the table with `qc_reason` | Exclusions must be auditable and countable for the paper |
| 2026-12 | Scale/offset read from STAC raster metadata | S2 baseline >= 04.00 has a -0.1 offset; hard-coded scaling would bias reflectance |
| 2026-12 | Match-up logic is sensor- and I/O-agnostic; STAC/COG and GEE are adapters | One tested core, two extraction paths that can be cross-checked |
