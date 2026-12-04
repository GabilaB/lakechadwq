# Decision log

One line per decision: what, why, date. Append only.

| Date | Decision | Reason |
|---|---|---|
| 2026-12 | Field set (11 samples) is an external validation and local-calibration set, not a training set | n = 11 cannot support ANN/RF training or honest model selection |
| 2026-12 | Old manuscript metrics are not carried into the new paper | Source data (896 points) and trained models are unavailable, so results cannot be reproduced |
| 2026-12 | Parquet hash removed from manifest; raw CSV hash only | Parquet bytes differ across pyarrow versions and broke the CI drift check |
| 2026-12 | Chl-a values equal to 0.27 ug/L flagged `chla_at_floor` and treated as censored | 6 of 11 values sit at the lab's lowest reported value |
| 2026-12 | Holding time stored per sample (13-15 d, collection to analysis start) | Chl-a degrades in storage; caveat must come from data, not prose |
| 2026-12 | Match-up window +/-10 days (protocol); lag reported in bins 0, 1-3, 4-7, 8-10 d as sensitivity | No rain or major event within 10 days of sampling per field team; to be supported with a CHIRPS/IMERG rainfall check. Supersedes the earlier +/-3 d default |
| 2026-12 | 3x3 median with CV <= 0.15 on the red band | Window homogeneity screen, ocean-colour convention |
| 2026-12 | Open water confirmed by MNDWI > 0, not by SCL water class | SCL often labels turbid river water as bare soil |
| 2026-12 | Failed match-ups stay in the table with `qc_reason` | Exclusions must be auditable and countable for the paper |
| 2026-12 | CORRECTION: Sentinel-2 STAC offset (-0.1) is NOT applied; scale 0.0001 only | Pixel check at site 5 (2026-04-24, baseline 05.12): raw DN 692/1305/1021/332/791 x 0.0001 matches GEE S2_SR_HARMONIZED (0.0731/0.1287/0.1044/0.0382/0.0820) within 0.005; with the offset every band is ~0.10 low. Earlier entry that read the offset from STAC was wrong. Pinned by a regression test. Landsat keeps STAC scale/offset (unverified) |
| 2026-12 | Match-up logic is sensor- and I/O-agnostic; STAC/COG and GEE are adapters | One tested core, two extraction paths that can be cross-checked |
| 2026-12 | Coordinates for IDs 7-11 replaced with the GEE site script values | Earlier transcription of 7-11 was wrong (IDs 8 and 11 are in the Lake Chad pool at ~14.56E, 12.8N, not on the river). Pinned by a test |
| 2026-12 | Contract bounds widened to lon 14.4-15.2, lat 11.9-12.9 | Extent now includes the lake pool |
| 2026-12 | CV uses denominator max(|mean|, 0.02); negative reflectance tolerance -0.01 | CV is unstable near zero mean; residual atmospheric-correction noise over dark water |
| 2026-12 | Off-tile scenes recorded as `no_data_at_point`, excluded from failure reasons | A coverage gap must not be read as cloud |
| 2026-12 | No scene-level cloud filter in the STAC search; point-level QA decides | A 42%-cloud scene can be clear at a given point; SCL class counts stored per window |


## Step 3 - benchmark design (v0.3.0)

**Fixed before the first real run (configs/benchmark.yaml is the pre-analysis plan).**
- Headline target is turbidity. Chl-a gets a detection analysis only: 6 of 11 lab values sit at the
  0.27 ug/L floor (censored), so no regression is fitted to them.
- Predictors are single-variable only (red, green, NIR, red/green, NIR/green, Dogliotti 2015). With
  n=11, any multi-band fit would over-fit. Candidates are fixed in the config, not chosen after looking.
- Validation is leave-one-out. Predictor selection is nested inside each outer fold, so choosing the
  best predictor cannot leak the held-out sample (guarded by a pure-noise test).
- Every model is compared with a leave-one-out mean baseline. `skill_vs_mean` = 1 - SSE/SSE_baseline;
  zero means no better than predicting the mean of the other samples.
- Significance uses exact-style Monte Carlo permutation tests (add-one corrected, seeded) with Holm
  adjustment across the screened predictors. With 11 points the tests have low power, so a null
  result is reported as "no detectable relationship at this n and range", not as "no relationship".
- Sensitivity scenarios (config): all samples; without ID 1 (bare-soil SCL, shoreline); without the
  27 April scene (42 percent cloud, high NIR); and both removed. They are reported side by side and
  never used to drop points from the headline unless the reason was fixed here first.
- Repeatability: where two acquisitions pass QC for the same sample, their reflectances are compared.
  Same-date pairs (tile overlap) measure extraction noise; different-date pairs also include real change.
- Published coefficients (Dogliotti 2015) are stored in configs/published_models.yaml with
  `verified: false`. They were entered from memory of the paper and MUST be checked against it
  before any number from them is quoted. Provenance JSON records the flag.
- Sentinel-2 L2A BOA reflectance is used in place of water-leaving reflectance, and B4/B8 stand in for
  the 645/859 nm bands the algorithm was calibrated on. Both are stated limitations.
