import json

import pandas as pd

from lakechadwq import ingest


def test_parquet_roundtrip_and_manifest(tmp_path):
    out, man = tmp_path / "s.parquet", tmp_path / "s.manifest.json"
    df = ingest.run(out=out, manifest=man)
    back = pd.read_parquet(out)
    assert len(back) == len(df) == 11
    m = json.loads(man.read_text())
    assert m["n_rows"] == 11 and m["chla_at_floor_n"] == 6
    assert m["raw_sha256"] == ingest.sha256(ingest.RAW)
