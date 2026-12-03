# lakechadwq

Field-data contracts and validation tooling for the Lake Chad water-quality retrieval study.

## Status
Move 1 of 5: data contract and CI. Satellite match-ups, benchmarking and serving follow.

## Data
`data/raw/field_samples_2026-04.csv`: 11 surface samples, collected 25-27 April 2026 along the Chari reach,
analysed at the University of Dschang (URASCE). Turbidity in NTU, chlorophyll-a in ug/L.
Six of 11 chlorophyll-a values equal 0.27 ug/L, the lowest reported value. They are flagged `chla_at_floor`
and treated as censored, not as measurements. Lab analysis began 10 May 2026, so holding time is 13-15 days.

## Run
    pip install -e ".[dev]"
    python -m lakechadwq.ingest      # validate and write data/processed/
    pytest

Every change is checked by CI: lint, tests on Python 3.10 and 3.12, and a rebuild that fails if the
processed dataset differs from the committed manifest.
