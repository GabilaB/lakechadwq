# lakechadwq

Lake Chad water-quality retrieval pipeline. Currently: Steps 1 to 3 (field-data contracts, satellite match-ups, benchmark).

## Status
| Step | Scope | State |
|---|---|---|
| 1 | Field-data contracts, validation, CI | done |
| 2 | Satellite match-ups (STAC/COG reader, QA, sensor-agnostic runner) | done, run live on Sentinel-2 |
| 3 | Benchmark and local calibration, LOOCV | done, first run complete (turbidity: no predictor beats the LOO mean at n = 11; chl-a detection tentative) |
| 4 | Manuscript rewrite | planned |
| 5 | Production layer: versioning, drift, API | planned |

## Data
11 surface samples, 25-27 April 2026: IDs 1-7 river reach, 9-10 delta transition, 8 and 11 Lake Chad pool; Dschang lab. Six of 11 chlorophyll-a values equal the 0.27 ug/L floor and are flagged `chla_at_floor` (censored). Holding time 13-15 days.

## Run
    pip install -e ".[dev]"
    python -m lakechadwq.ingest
    pytest
    pip install -e ".[live]"
    python -m lakechadwq.matchup.live --dry-run     # list candidate scenes first
    python -m lakechadwq.matchup.live --family s2
    python -m lakechadwq.benchmark --figure         # writes results/benchmark_s2/

See `docs/decision_log.md` and `docs/data_lineage.md`.

## TLS on managed networks
GDAL does not use the Windows certificate store. Point it at a CA bundle with `LAKECHADWQ_CA_BUNDLE`. Do not disable verification (`GDAL_HTTP_UNSAFESSL`) except as a short diagnostic.
