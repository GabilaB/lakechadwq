"""Figures for the benchmark. matplotlib is imported lazily (pip install -e ".[report]")."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def make_figures(results: dict[str, pd.DataFrame], outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preds = results["loo_predictions"]
    data = results["dataset"]
    paths: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    sub = preds[preds["scenario"] == "all"]
    for approach, marker in (("nested_selection_loo", "o"), ("mean_baseline_loo", "x")):
        s = sub[sub["approach"] == approach]
        if not s.empty:
            ax.scatter(s["obs"], s["pred"], marker=marker, label=approach.replace("_", " "))
    lo, hi = float(sub["obs"].min()) - 2, float(sub["obs"].max()) + 2
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("Measured turbidity (NTU)")
    ax.set_ylabel("Leave-one-out predicted (NTU)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Leave-one-out validation")

    ax = axes[1]
    ax.scatter(data["red_median"], data["turbidity_ntu"])
    for r in data.itertuples():
        ax.annotate(str(r.sample_id), (r.red_median, r.turbidity_ntu), fontsize=8,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Sentinel-2 red reflectance (median 3x3)")
    ax.set_ylabel("Measured turbidity (NTU)")
    ax.set_title("Predictor versus measurement")
    fig.tight_layout()
    path = outdir / "fig_loo_and_predictor.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    paths.append(path)
    return paths
