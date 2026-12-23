"""Build publication PDFs from saved synthetic straightness sweeps."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RESULTS = ROOT / "outputs/results/straightness_correction/joint_1_beta_0.1"
STYLES = {"pm": ("#2563a6", "o"), "rfm": ("#ae492b", "s")}

# Panel ordering follows the existing Section IV captions.
ROBUSTNESS = (
    ("degree", "Model degree"), ("k", "Radial coefficient"),
    ("noise", "Noise amplitude (px)"), ("sparsity_p", "Points per line"),
    ("outlier", "Outlier ratio"), ("lambda", r"Endpoint weight $\lambda$"),
)
DISTRIBUTION = (
    ("sparsity_theta", "Number of directions"), ("sparsity_l", "Number of lines"),
    ("rho_position", "Radial band"), ("rho_bias", "Signed offset bias"),
)


def plot_group(results, output, panels, shape, size, *, square=False, dual=False):
    figure = Figure(figsize=size, layout="tight")
    FigureCanvasPdf(figure)
    axes = figure.subplots(*shape, squeeze=False).ravel()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    shared_y = not dual and len({(metric, label) for _, _, metric, label in panels}) == 1
    for i, (ax, (case, xlabel, metric, ylabel)) in enumerate(zip(axes, panels)):
        if square:
            ax.set_box_aspect(1)
        path = results / f"case_{case}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        x = data["x_values"]
        multiplier = 1e3 if metric == "rmse" else 1
        if metric == "rmse":
            ylabel += r" ($10^{-3}$)"
        for name, (color, marker) in STYLES.items():
            stats = data["models"][name]
            mean = [value * multiplier if value is not None else float("nan")
                    for value in stats[f"{metric}_mean"]]
            std = [value * multiplier if value is not None else float("nan")
                   for value in stats[f"{metric}_std"]]
            ax.errorbar(x, mean, yerr=std,
                        color=color, marker=marker, markersize=3, linewidth=1,
                        capsize=2, label=name.upper())
        if dual:
            right = ax.twinx()
            for name, (color, marker) in STYLES.items():
                stats = data["models"][name]
                mean = [v if v is not None else float("nan") for v in stats["grid_rmse_px_mean"]]
                std = [v if v is not None else float("nan") for v in stats["grid_rmse_px_std"]]
                right.errorbar(x, mean, yerr=std, color=color, linestyle="--", marker=marker,
                               markerfacecolor="white", markersize=3, linewidth=1, capsize=2)
            right.tick_params(axis="y", labelsize=7)
            if i % shape[1] == shape[1] - 1:
                right.set_ylabel("Aligned grid RMSE (px)", fontsize=7)
        if case == "lambda":
            ax.set_xscale("log")
        if case == "rho_position":
            ax.set_xticks(x, [chr(ord("A") + i) for i in range(len(x))])
        elif labels := data["meta"].get("x_tick_labels"):
            ax.set_xticks(x, labels, rotation=25, ha="right")
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 3))
        ax.yaxis.set_major_formatter(formatter)
        ax.set_xlabel(f"{xlabel}\n({chr(ord('a') + i)})", fontsize=8)
        if not shared_y and i % shape[1] == 0:
            ax.set_ylabel(ylabel, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.25)
    if shared_y:
        figure.supylabel(ylabel, fontsize=8)
    if dual:
        handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=name.upper())
                   for name, (color, marker) in STYLES.items()]
        handles.extend(Line2D([], [], color="0.25", linestyle=style, label=label)
                       for style, label in (("-", "NSE"), ("--", "RMSE")))
        figure.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7)
        figure.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    else:
        axes[0].legend(loc="best", frameon=False, fontsize=6, handlelength=1.2)
    figure.get_layout_engine().set(pad=0.55, w_pad=0.45, h_pad=0.55)
    figure.savefig(output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, cases, shape, size in (
        ("fig_model_estimation", ROBUSTNESS, (2, 3), (7.1, 4.2)),
        ("fig_line_distribution", DISTRIBUTION, (2, 2), (3.45, 3.55)),
    ):
        panels = [(case, label, "rmse", "Held-out NSE") for case, label in cases]
        plot_group(args.results_dir, args.out_dir / f"{name}.pdf", panels,
                   shape, size, dual=True)
        anchor_panels = []
        for case, label in cases:
            data = json.loads((args.results_dir / f"case_{case}.json").read_text(encoding="utf-8"))
            if all("endpoint_rms_px_mean" in row for row in data["models"].values()):
                anchor_panels.append((case, label, "endpoint_rms_px", "Anchor RMSE (px)"))
        if anchor_panels:
            plot_group(args.results_dir, args.out_dir / f"{name}_anchors.pdf",
                       anchor_panels, shape, size,
                       square=name == "fig_line_distribution")
    plot_group(args.results_dir, args.out_dir / "fig_endpoint_weight.pdf", [
        ("lambda", "Endpoint weight", "rmse", "Held-out NSE"),
        ("lambda", "Endpoint weight", "grid_rmse_px", "Aligned grid RMSE (px)"),
    ], (1, 2), (3.45, 2.05), square=True)
    plot_group(args.results_dir, args.out_dir / "fig_runtime.pdf", [
        ("degree", "Model degree", "estimate_time_s", "Fit time (s)"),
        ("sparsity_l", "Number of lines", "estimate_time_s", "Fit time (s)"),
    ], (1, 2), (3.45, 2.05), square=True)


if __name__ == "__main__":
    main()

# From the repository root:
# .venv/bin/python doc/journal/straightline/plots/plot_synthetic.py
