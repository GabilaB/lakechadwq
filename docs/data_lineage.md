# Data lineage

1. Water samples collected 25-27 April 2026 along the Chari reach (surface; sampling protocol to be documented by the field team).
2. University of Dschang, URASCE/LABASCE. Samples received 8 May 2026, analysis from 10 May, certificate dated 24 May 2026. Turbidity (NTU), chlorophyll-a (ug/L).
3. Transcribed with coordinates to `data/raw/field_samples_2026-04.csv` (hashed in the manifest).
4. `python -m lakechadwq.ingest` validates against the contract and writes `data/processed/field_samples.parquet`.
5. `python -m lakechadwq.matchup.live` joins each sample to satellite scenes and writes `data/processed/matchups_<family>.parquet`, carrying every protocol parameter as `cfg_*` columns.

Open items: sampling depth, replicate count, sample preservation, Chl-a method and detection limit (none appear on the lab certificate).

Coordinates: authoritative source is the field GPS table as held in the GEE site-browser script; IDs 7-11 in the first transcription were incorrect and were replaced (see decision log).


## Benchmark outputs (results/benchmark_s2/)
Written by `python -m lakechadwq.benchmark`. Inputs: data/processed/field_samples.parquet and
data/processed/matchups_s2.parquet. provenance.json records package version, SHA-256 of the joined
dataset and of both configs, the seed, permutation count, and whether published coefficients are verified.
Files: summary, loo_predictions, feature_screen, selection, scenarios, chla_detection,
repeatability_pairs, repeatability_summary, dataset, skipped_features.
