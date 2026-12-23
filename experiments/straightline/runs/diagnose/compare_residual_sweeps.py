"""Compare joint RFM residuals on paired data across the synthetic sweeps."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure

from calibration.common.straightline import straightness
from experiments.straightline.runs.synthetic_straightness_exp import (
    CASES, StraightnessExperiment, select_reference_lines,
)


class ResidualSweep(StraightnessExperiment):
    def evaluate_pair(self, train, test, degree, weight):
        train = [line for line in train if len(line) >= 2]
        row = dict(algebraic=None, geometric=None, errors={})
        try:
            refs = select_reference_lines(train, self.pixel_scale)
        except ValueError as exc:
            row["errors"]["reference_selection"] = str(exc)
            return row
        row["references"] = list(refs)
        for name in ("algebraic", "geometric"):
            model = self.create_model("rfm", deg=degree)
            try:
                model.fit(train, reference_lines=refs, endpoint_weight=weight,
                          denominator_weight=self.denominator_weight, max_nfev=self.max_nfev,
                          geometric=name == "geometric")
                score = float(np.mean([straightness(model.correct(line)) for line in test]))
                if not np.isfinite(score):
                    raise ValueError("nonfinite held-out NSE")
                row[name] = score
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row["errors"][name] = str(exc)
        return row

    def run_experiment(self, exp_name, x_values, x_label, config_builder, filename,
                       y_label="NSE", meta=None):
        levels = []
        for x in x_values:
            cfg = config_builder(x)
            trials = [self.evaluate_pair(cfg["train_builder"](i), cfg["test_builder"](i),
                                         cfg.get("degree", self.DEFAULT_DEGREE), self.endpoint_weight)
                      for i in range(cfg.get("repeats", self.repeats))]
            levels.append(self.summarize(x, trials))
            print(f"{exp_name}: {x:g}, {levels[-1]['completed_pairs']}/{len(trials)} pairs", flush=True)
        self.save_comparison(filename, exp_name, x_label, levels, meta)

    def case_lambda(self):
        weights = [0.01, 0.1, 1, 10, 100, 1000, 10000]
        trials = [[] for _ in weights]
        for _ in range(self.repeats):
            train = self.distort_lines(self.gen_uniform_lines())[1]
            test = self.distort_lines(self.gen_random_lines())[1]
            for weight, rows in zip(weights, trials):
                rows.append(self.evaluate_pair(train, test, self.DEFAULT_DEGREE, weight))
        levels = [self.summarize(weight, rows) for weight, rows in zip(weights, trials)]
        self.save_comparison("case_lambda.json", "endpoint_weight", "Endpoint weight", levels)

    @staticmethod
    def summarize(x, trials):
        paired = [r for r in trials if r["geometric"] is not None and r["algebraic"] is not None]
        result = dict(value=float(x), completed_pairs=len(paired), trials=trials)
        for name in ("algebraic", "geometric"):
            values = [r[name] for r in paired]
            result[name] = dict(mean=float(np.mean(values)) if values else None,
                                std=float(np.std(values)) if values else None,
                                failures=sum(r[name] is None for r in trials))
        result["mean_geometric_minus_algebraic_nse"] = (
            float(np.mean([r["geometric"] - r["algebraic"] for r in paired])) if paired else None)
        return result

    def save_comparison(self, filename, experiment, x_label, levels, meta=None):
        path = self.out_dir / filename
        config = dict(meta or {}, seed=self.seed, repeats=self.repeats, max_nfev=self.max_nfev,
                      default_degree=self.DEFAULT_DEGREE, denominator_weight=self.denominator_weight,
                      endpoint_weight=None if experiment == "endpoint_weight" else self.endpoint_weight)
        path.write_text(json.dumps(dict(experiment=experiment, config=config, levels=levels),
                                   indent=2) + "\n")
        fig = Figure(figsize=(5.2, 3.2), layout="constrained")
        FigureCanvasPdf(fig)
        ax = fig.subplots()
        x = [r["value"] for r in levels]
        for name, marker in (("algebraic", "o"), ("geometric", "s")):
            y = [r[name]["mean"] if r["completed_pairs"] else np.nan for r in levels]
            err = [r[name]["std"] if r["completed_pairs"] else np.nan for r in levels]
            ax.errorbar(x, y, yerr=err, marker=marker, capsize=2, label=name.capitalize())
        if experiment == "endpoint_weight":
            ax.set_xscale("log")
        if meta and "x_tick_labels" in meta:
            ax.set_xticks(x, meta["x_tick_labels"], rotation=30, ha="right")
        ax.set(xlabel=x_label, ylabel="Mean held-out NSE (completed pairs)")
        ax.legend(frameon=False)
        fig.savefig(path.with_suffix(".pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=f"Defaults to all: {', '.join(CASES)}")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results/residual_sweeps"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_nfev < 1:
        parser.error("--repeats and --max-nfev must be positive")
    if any(case not in (*CASES, "all") for case in args.cases):
        parser.error(f"unknown sweep; choose from {', '.join(CASES)} or all")
    exp = ResidualSweep(args.out_dir, args.repeats, max_nfev=args.max_nfev)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exp.seed = args.seed
    for case in CASES if not args.cases or "all" in args.cases else args.cases:
        np.random.seed(args.seed)
        getattr(exp, f"case_{case}")()


if __name__ == "__main__":
    main()

# .venv/bin/python -m experiments.straightline.runs.diagnose.compare_residual_sweeps all
