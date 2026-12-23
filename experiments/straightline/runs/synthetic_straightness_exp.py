"""Run the original synthetic sweeps with the endpoint-anchored estimators."""

import argparse
import time
from itertools import combinations

import numpy as np

from calibration.common.straightline import straightness
from experiments.straightline.runs.synthetic_exp import LineDCTest
from straightness_calibration.straightness_correction import JointStraightnessCorrection


CASES = (
    "degree", "k", "noise", "crop", "sparsity_p", "outlier",
    "sparsity_theta", "sparsity_l", "rho_position", "rho_bias", "lambda",
)


def plot_result(result, path, *, show=False):
    """Save accuracy and timing curves with trial standard deviations."""
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure

    metrics = (
        ("rmse", "Held-out NSE"),
        ("estimate_time_s", "Fit time (s)"),
        ("undistort_time_per_line_s", "Correction time per line (s)"),
    )
    sweep = result["experiment"] == "endpoint_weight"
    if sweep:
        metrics = (metrics[0], ("endpoint_rms_px", "Anchor RMSE (px)"), metrics[1])
    elif all("endpoint_rms_px_mean" in stats for stats in result["models"].values()):
        metrics = (metrics[0], ("endpoint_rms_px", "Anchor RMSE (px)"), *metrics[1:])
    if all("grid_rmse_px_mean" in stats for stats in result["models"].values()):
        metrics = (metrics[0], ("grid_rmse_px", "Aligned grid RMSE (px)"), *metrics[1:])
    if show:
        import matplotlib.pyplot as plt
        figure = plt.figure(figsize=(10, 3.6), layout="constrained")
    else:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        FigureCanvasPdf(figure)
    axes = figure.subplots(1, len(metrics), sharex=True)
    meta = result["meta"]
    x = result["x_values"]
    for ax, (key, label) in zip(axes, metrics):
        for name, stats in result["models"].items():
            means = np.asarray(stats[f"{key}_mean"], dtype=float)
            stds = np.asarray(stats[f"{key}_std"], dtype=float)
            ax.errorbar(x, means, yerr=stds,
                        marker="o", capsize=3, label=name.upper())
        ax.set(xlabel=meta["x_label"], ylabel=label)
        if sweep:
            ax.set_xscale("log")
        if "x_tick_labels" in meta:
            ax.set_xticks(x, meta["x_tick_labels"], rotation=30, ha="right")
        ax.grid(alpha=0.25)
    axes[0].legend()
    weight = meta.get("endpoint_weight")
    mode = "hard endpoints" if weight is None else f"endpoint weight = {weight:g}"
    figure.suptitle("Endpoint weight sensitivity" if sweep else
                    f"{result['experiment'].replace('_', ' ').capitalize()} ({mode})")
    figure.savefig(path)
    if show:
        plt.show(block=True)
        plt.close(figure)


def select_reference_lines(lines, scale):
    """Choose the pair maximizing the smallest of the four triangle areas."""
    candidates = [(i, line[[0, -1]] / scale) for i, line in enumerate(lines)
                  if len(line) >= 2]
    best_pair, best_score = None, 0.0
    for (i, a), (j, b) in combinations(candidates, 2):
        da, db = a[1] - a[0], b[1] - b[0]
        from_a, from_b = b - a[0], a - b[0]
        score = min(
            *abs(da[0] * from_a[:, 1] - da[1] * from_a[:, 0]),
            *abs(db[0] * from_b[:, 1] - db[1] * from_b[:, 0]),
        )
        if score > best_score:
            best_pair, best_score = (i, j), score
    if best_pair is None or best_score < 1e-12:
        raise ValueError("training lines do not provide a nondegenerate endpoint frame")
    return best_pair


def anchor_rmse_px(model, anchors):
    displacement = model.correct(anchors) - anchors
    return float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))


class StraightnessExperiment(LineDCTest):
    def __init__(self, out_dir, repeats, endpoint_weight=1.0, max_nfev=None, *,
                 show_plots=False, denominator_weight=None):
        super().__init__(out_dir=out_dir, repeats=repeats)
        self.endpoint_weight = endpoint_weight
        self.max_nfev = max_nfev
        self.show_plots = show_plots
        self._grid_cache = {}
        self._grid_k1 = self.DEFAULT_K1
        self.denominator_weight = (
            self.DEFAULT_REG_BETA if denominator_weight is None else denominator_weight
        )
        if not np.isfinite(self.denominator_weight) or self.denominator_weight < 0:
            raise ValueError("denominator_weight must be finite and nonnegative")

    def fit_model(self, model, lines, references, endpoint_weight):
        return model.fit(
            lines, reference_lines=references, endpoint_weight=endpoint_weight,
            max_nfev=self.max_nfev,
            denominator_weight=self.denominator_weight if model.model == "rfm" else 0.0,
        )

    @property
    def pixel_scale(self):
        """Half-extent of the square synthetic image in pixel coordinates."""
        return (self.camera.w - 1) / 2

    def create_model(self, name, deg=None, skip=None):
        return JointStraightnessCorrection(
            self.DEFAULT_DEGREE if deg is None else deg,
            model=name,
            center=(0, 0),
            scale=self.pixel_scale,
        )

    def run_experiment(self, exp_name, x_values, x_label, config_builder, filename,
                       y_label="NSE", meta=None):
        def with_grid_setting(x):
            self._grid_k1 = float(x) if exp_name == "distortion_level" else self.DEFAULT_K1
            return config_builder(x)

        try:
            return super().run_experiment(exp_name, x_values, x_label, with_grid_setting,
                                          filename, y_label=y_label, meta=meta)
        finally:
            self._grid_k1 = self.DEFAULT_K1

    def grid_metrics(self, model):
        from experiments.straightline.runs.diagnose.diagnose_grid_rmse import align_and_score, grid

        k1 = self._grid_k1
        if k1 not in self._grid_cache:
            radius = self.camera.range_i / 2
            self._grid_cache[k1] = self.distort_lines(
                [grid(0.83 * radius, 4), grid(radius, 81)], k1=k1, noise=0,
            )
        ideal, distorted = self._grid_cache[k1]
        try:
            _, _, errors = align_and_score(model.correct, distorted, ideal)
            if not np.isfinite(errors).all():
                raise ValueError("nonfinite aligned grid errors")
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"Grid scoring failed: {exc}", flush=True)
            return dict(grid_rmse_px=float("nan"), grid_alignment_failed=1.0)
        return dict(grid_rmse_px=float(np.sqrt(np.mean(errors**2))), grid_alignment_failed=0.0)

    def evaluate_model_once(self, model, train_lines, test_lines, reg_lambda=None):
        train_lines = [line for line in train_lines if len(line) >= 2]
        t0 = time.perf_counter()
        references = select_reference_lines(train_lines, model.scale)
        self.fit_model(model, train_lines, references, self.endpoint_weight)
        estimate_time = time.perf_counter() - t0
        anchors = np.vstack([train_lines[k][[0, -1]] for k in references])
        anchor_error = anchor_rmse_px(model, anchors)

        t0 = time.perf_counter()
        nse = [straightness(model.correct(line)) for line in test_lines]
        return {
            "rmse": float(np.mean(nse)),  # Keep the legacy JSON key for NSE.
            "endpoint_rms_px": anchor_error,
            "estimate_time_s": estimate_time,
            "undistort_time_per_line_s": (time.perf_counter() - t0) / max(len(nse), 1),
            **self.grid_metrics(model),
        }

    def case_lambda(self):
        weights = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
        result = dict(experiment="endpoint_weight", x_values=weights, models={},
                      meta=dict(x_label="Endpoint weight", repeats=self.repeats,
                                degree=self.DEFAULT_DEGREE, noise=self.DEFAULT_NOISE,
                                k1=self.DEFAULT_K1))
        for _ in range(self.repeats):
            train = [line for line in self.distort_lines(self.gen_uniform_lines())[1]
                     if len(line) >= 2]
            test = self.distort_lines(self.gen_random_lines())[1]
            refs = select_reference_lines(train, self.pixel_scale)
            anchors = np.vstack([train[k][[0, -1]] for k in refs])
            for name in self.model_factories:
                stats = result["models"].setdefault(name, {})
                for i, weight in enumerate(weights):
                    model = self.create_model(name)
                    start = time.perf_counter()
                    self.fit_model(model, train, refs, weight)
                    elapsed = time.perf_counter() - start
                    values = dict(estimate_time_s=elapsed,
                                  endpoint_rms_px=anchor_rmse_px(model, anchors),
                                  rmse=np.mean([straightness(model.correct(line)) for line in test]),
                                  **self.grid_metrics(model))
                    for key, value in values.items():
                        stats.setdefault(key + "_trials", [[] for _ in weights])[i].append(float(value))
        for stats in result["models"].values():
            for key, trials in list(stats.items()):
                metric = key.removesuffix("_trials")
                stats[metric + "_mean"] = np.mean(trials, axis=1).tolist()
                stats[metric + "_std"] = np.std(trials, axis=1).tolist()
        self.save_result(result, "case_lambda.json")
        return result

    def save_result(self, result, filename):
        # Aggregate successful grid scores and serialize failed scores as JSON null.
        for stats in result["models"].values():
            trials = stats.get("grid_rmse_px_trials")
            if trials is None:
                continue
            stats["grid_rmse_px_mean"], stats["grid_rmse_px_std"] = [], []
            for i, values in enumerate(trials):
                valid = [v for v in values if np.isfinite(v)]
                stats["grid_rmse_px_mean"].append(float(np.mean(valid)) if valid else None)
                stats["grid_rmse_px_std"].append(float(np.std(valid)) if valid else None)
                trials[i] = [v if np.isfinite(v) else None for v in values]
        result["meta"].update(
            estimator="JointStraightnessCorrection",
            endpoint_weight=self.endpoint_weight,
            denominator_weight=self.denominator_weight,
            reference_selection="max_min_endpoint_triangle_area",
            max_nfev=self.max_nfev,
            grid_alignment_points=16,
            grid_scoring_points=81**2,
            grid_noise_px=0,
        )
        if result["experiment"] == "endpoint_weight":
            del result["meta"]["endpoint_weight"]
        super().save_result(result, filename)
        figure_path = (self.out_dir / filename).with_suffix(".pdf")
        plot_result(result, figure_path, show=self.show_plots)
        print(f"Saved plot to: {figure_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", choices=(*CASES, "all"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--endpoint-weight", type=float, default=1.0)
    parser.add_argument("--max-nfev", type=int)
    parser.add_argument("--denominator-weight", type=float,
                        help="RFM denominator penalty (defaults to DEFAULT_REG_BETA)")
    parser.add_argument("--out-dir")
    parser.add_argument("--show-plots", action="store_true",
                        help="display each saved case plot before continuing")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not np.isfinite(args.endpoint_weight) or args.endpoint_weight <= 0:
        parser.error("--endpoint-weight must be finite and positive")
    beta = StraightnessExperiment.DEFAULT_REG_BETA if args.denominator_weight is None else args.denominator_weight
    if not np.isfinite(beta) or beta < 0:
        parser.error("--denominator-weight must be finite and nonnegative")
    mode = f"joint_{args.endpoint_weight:g}_beta_{beta:g}"
    experiment = StraightnessExperiment(
        args.out_dir or f"outputs/results/straightness_correction/{mode}",
        args.repeats, args.endpoint_weight, args.max_nfev, show_plots=args.show_plots,
        denominator_weight=beta,
    )
    cases = CASES if not args.cases or "all" in args.cases else args.cases
    for case in cases:
        getattr(experiment, f"case_{case}")()


if __name__ == "__main__":
    main()

# From the repository root:
# .venv/bin/python -m experiments.straightline.runs.synthetic_straightness_exp lambda --repeats 5
# .venv/bin/python -m experiments.straightline.runs.synthetic_straightness_exp noise --repeats 1
# .venv/bin/python -m experiments.straightline.runs.synthetic_straightness_exp all --endpoint-weight 10
