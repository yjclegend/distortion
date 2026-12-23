"""Plot per-line NSE from the saved straightness comparison."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {
    "joint_rfm_2": "Proposed (laser, degree 2)",
    "joint_rfm_5": "Proposed (laser, degree 5)",
    "scene_rfm_5": "Proposed (scene, degree 5)",
    "claus_rfm_2": "Claus and Fitzgibbon",
    "wang_division_2": "Wang et al.",
    "zhang": "Zhang calibration",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?",
                        default=Path("outputs/results/straightness_comparison"))
    args = parser.parse_args()

    summary = json.loads((args.results / "summary.json").read_text())
    common = set(summary["common_folds"])
    if not common:
        parser.error("no common completed folds")
    rows = [json.loads(line) for line in (args.results / "folds.jsonl").read_text().splitlines() if line.strip()]
    models = [key for key in MODELS if key in summary["models"]]
    if not models:
        parser.error("no recognized models")

    fig, ax = plt.subplots(figsize=(6.2, 3.15), layout="constrained")
    for i, key in enumerate(models, start=1):
        scores = np.array([value for row in rows if row["model"] == key
                           and row["fold"] in common for value in row["nse"]])
        if not scores.size or not np.all(np.isfinite(scores) & (scores > 0)):
            parser.error(f"log-scale plot requires finite, positive NSE for {key}")
        color = "#176b87" if key.startswith(("joint", "scene")) else "#626b73"
        ax.boxplot(scores, positions=[i], vert=False, widths=0.52,
                   patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": color},
                   medianprops={"color": color, "linewidth": 1.5},
                   flierprops={"marker": ".", "markersize": 3, "markeredgecolor": color,
                               "alpha": 0.55})
        ax.scatter(scores.mean(), i, marker="D", s=22, color=color, zorder=3)

    ax.set_yticks(range(1, len(models) + 1), [MODELS[key] for key in models])
    ax.set_ylim(0.5, len(models) + 0.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Held-out laser-line NSE")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.scatter([], [], marker="D", s=20, color="black", label="Mean")
    ax.legend(frameon=False, loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(args.results / f"straightness_comparison.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()

# .venv/bin/python doc/journal/straightline/plots/plot_straightness.py
