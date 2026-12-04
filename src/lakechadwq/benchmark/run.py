"""Benchmark orchestration: dataset join, scenarios, metrics tables, provenance, CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import __version__
from .features import compute_features
from .loo import fit_line, loo_linear, loo_mean, nested_loo
from .metrics import auc_perm_p, holm_adjust, spearman_perm_p, summarize
from .published import CONFIG_PATH as PUBLISHED_PATH
from .published import load_published
from .repeatability import repeatability, repeatability_summary

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "benchmark.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_dataset(field: pd.DataFrame, matchups: pd.DataFrame) -> pd.DataFrame:
    """One row per sample: field measurements joined to its selected, QC-passing match-up."""
    sel = matchups[matchups["selected"]]
    if sel["sample_id"].duplicated().any():
        raise ValueError("more than one selected match-up for a sample")
    df = field.merge(sel, on="sample_id", how="inner", validate="one_to_one")
    df["scene_date"] = pd.to_datetime(df["scene_datetime"]).dt.date.astype(str)
    return df.sort_values("sample_id").reset_index(drop=True)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _scenario_frame(df: pd.DataFrame, sc: dict) -> pd.DataFrame:
    keep = ~df["sample_id"].isin(sc["exclude_sample_ids"])
    keep &= ~df["scene_date"].isin(sc["exclude_scene_dates"])
    return df[keep].reset_index(drop=True)


def _run_scenario(df: pd.DataFrame, name: str, cfg: dict, published: dict,
                  rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    y = df[cfg["target"]].to_numpy(dtype=float)
    base = loo_mean(y)
    feats, skipped = compute_features(
        df, sorted(set(cfg["candidates"]) | set(cfg["published"])), {"dogliotti2015": published["dogliotti2015"]})
    summary, preds, screen = [], [], []

    def add(approach: str, pred: np.ndarray) -> None:
        summary.append({"scenario": name, "approach": approach,
                        **summarize(y, pred, baseline_pred=base)})
        preds.extend({"scenario": name, "approach": approach, "sample_id": int(s),
                      "obs": float(o), "pred": float(p)}
                     for s, o, p in zip(df["sample_id"], y, pred, strict=True))

    add("mean_baseline_loo", base)
    for m in cfg["published"]:
        if m in feats:
            add(f"published_raw:{m}", feats[m].to_numpy(dtype=float))
    for c in [c for c in cfg["candidates"] if c in feats]:
        x = feats[c].to_numpy(dtype=float)
        add(f"fixed_loo:{c}", loo_linear(x, y))
        rho, p = spearman_perm_p(x, y, cfg["n_perm"], rng)
        slope, intercept = fit_line(x, y)
        screen.append({"scenario": name, "feature": c, "n": len(y), "rho": rho, "p_perm": p,
                       "slope": slope, "intercept": intercept})
    selection = pd.DataFrame()
    cands = [c for c in cfg["candidates"] if c in feats]
    if len(cands) >= 2:
        pred, chosen = nested_loo(feats, y, cands)
        add("nested_selection_loo", pred)
        selection = pd.DataFrame({"scenario": name, "sample_id": df["sample_id"],
                                  "chosen": chosen})
    screen_df = pd.DataFrame(screen)
    if not screen_df.empty:
        screen_df["p_holm"] = holm_adjust(screen_df["p_perm"])
    return {"summary": pd.DataFrame(summary), "loo_predictions": pd.DataFrame(preds),
            "feature_screen": screen_df, "selection": selection,
            "skipped_features": pd.DataFrame(
                [{"scenario": name, "feature": k, "reason": v} for k, v in skipped.items()])}


def _detection(df: pd.DataFrame, cfg: dict, published: dict,
               rng: np.random.Generator) -> pd.DataFrame:
    """Chl-a detection analysis: can a reflectance feature separate detected samples from those
    at the lab floor? No regression is fitted, because 6 of 11 values are censored."""
    detect = ~df["chla_at_floor"].to_numpy(dtype=bool)
    feats, skipped = compute_features(df, cfg["detect_features"],
                                      {"dogliotti2015": published["dogliotti2015"]})
    rows = []
    for f in feats:
        auc, p = auc_perm_p(feats[f].to_numpy(dtype=float), detect, cfg["n_perm"], rng)
        rows.append({"feature": f, "n_detected": int(detect.sum()),
                     "n_at_floor": int((~detect).sum()), "auc": auc, "p_perm": p})
    rows += [{"feature": k, "note": v} for k, v in skipped.items()]
    det = pd.DataFrame(rows)
    if "p_perm" in det:
        det["p_holm"] = holm_adjust(det["p_perm"])
    return det


def run_benchmark(field: pd.DataFrame, matchups: pd.DataFrame, cfg: dict | None = None,
                  published: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    published = published or load_published()
    data = build_dataset(field, matchups)
    rng = np.random.default_rng(cfg["seed"])
    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in (
        "summary", "loo_predictions", "feature_screen", "selection", "skipped_features")}
    scen_rows = []
    for sc in cfg["scenarios"]:
        sub = _scenario_frame(data, sc)
        ran = len(sub) >= cfg["min_n"]
        scen_rows.append({"scenario": sc["name"], "n": len(sub), "ran": ran,
                          "excluded_ids": ",".join(map(str, sc["exclude_sample_ids"])),
                          "excluded_scene_dates": ",".join(sc["exclude_scene_dates"])})
        if not ran:
            continue
        for k, v in _run_scenario(sub, sc["name"], cfg, published, rng).items():
            parts[k].append(v)
    out = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame())
           for k, v in parts.items()}
    out["scenarios"] = pd.DataFrame(scen_rows)
    out["chla_detection"] = _detection(data, cfg, published, rng)
    bands = [c[:-7] for c in matchups.columns if c.endswith("_median") and c != "mndwi_median"]
    pairs = repeatability(matchups, bands)
    out["repeatability_pairs"] = pairs
    out["repeatability_summary"] = repeatability_summary(pairs, bands)
    out["dataset"] = data[["sample_id", "zone", "lon", "lat", "collection_date", "turbidity_ntu",
                           "chla_ugl", "chla_at_floor", "scene_id", "scene_date", "dt_days",
                           "red_median", "green_median", "nir_median"]]
    out["_meta"] = pd.DataFrame([{
        "package_version": __version__, "n_samples": len(data),
        "dataset_sha256": _sha(data.drop(columns=["qa_class_counts"], errors="ignore")
                               .to_csv(index=False)),
        "benchmark_config_sha256": _sha(CONFIG_PATH.read_text(encoding="utf-8")),
        "published_config_sha256": _sha(PUBLISHED_PATH.read_text(encoding="utf-8")),
        "published_coefficients_verified": bool(published["dogliotti2015"]["verified"]),
        "seed": cfg["seed"], "n_perm": cfg["n_perm"],
    }])
    return out


def write_outputs(results: dict[str, pd.DataFrame], outdir: Path) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in results.items():
        if name == "_meta":
            path = outdir / "provenance.json"
            path.write_text(json.dumps(table.iloc[0].to_dict(), indent=2, default=str))
        else:
            path = outdir / f"{name}.csv"
            table.to_csv(path, index=False)
        written.append(path)
    return written


def main() -> None:
    from ..ingest import OUT as FIELD_PARQUET

    ap = argparse.ArgumentParser(description="Run the turbidity benchmark with LOO validation")
    ap.add_argument("--matchups", default="data/processed/matchups_s2.parquet")
    ap.add_argument("--out", default="results/benchmark_s2")
    ap.add_argument("--figure", action="store_true", help="also write figures (needs matplotlib)")
    a = ap.parse_args()
    field = pd.read_parquet(FIELD_PARQUET)
    results = run_benchmark(field, pd.read_parquet(a.matchups))
    paths = write_outputs(results, Path(a.out))
    if a.figure:
        from .report import make_figures
        paths += make_figures(results, Path(a.out))
    summ = results["summary"]
    show = summ[summ["scenario"] == "all"][["approach", "n", "rmse", "bias", "r", "rho",
                                            "skill_vs_mean"]]
    pd.set_option("display.width", 200)
    print(show.round(3).to_string(index=False))
    print("\nscenarios:\n", results["scenarios"].to_string(index=False))
    print(f"\nwrote {len(paths)} files to {a.out}")
    if not results["_meta"].loc[0, "published_coefficients_verified"]:
        print("WARNING: published-model coefficients are NOT verified against the source papers.")


if __name__ == "__main__":
    main()
