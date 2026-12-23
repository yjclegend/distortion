"""Evaluate a non-metric correction on a held-out synthetic grid."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import least_squares

def grid(radius, count):
    axis = np.linspace(-radius, radius, count)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def fit_radial(lines, scale):
    """Fit a centered radial polynomial to orthogonal line straightness."""
    def correct(points, coefficients):
        r2 = np.sum((points / scale)**2, axis=1)
        return points * (1 + coefficients[0]*r2 + coefficients[1]*r2**2)[:, None]

    def residual(coefficients):
        errors = []
        for line in lines:
            mapped = correct(line, coefficients)
            centered = mapped - mapped.mean(axis=0)
            _, _, axes = np.linalg.svd(centered, full_matrices=False)
            normal = axes[1]
            errors.append(centered @ (normal * np.sign(normal[np.argmax(np.abs(normal))])))
        return np.concatenate(errors) / scale

    result = least_squares(residual, np.zeros(2))
    if not result.success:
        raise RuntimeError(result.message)
    return lambda points: correct(points, result.x), result.x


def align_and_score(correct, distorted, ideal):
    h, _ = cv2.findHomography(correct(distorted[0]), ideal[0], method=0)
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
        raise ValueError("Could not estimate a nonsingular alignment homography")
    predicted = correct(distorted[1])
    homogeneous = np.column_stack((predicted, np.ones(len(predicted)))) @ h.T
    w = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or np.min(np.abs(w)) < 1e-12 or w.min() < 0 < w.max():
        raise ValueError("Alignment is singular on the scoring grid")
    aligned = homogeneous[:, :2] / w[:, None]
    errors = np.linalg.norm(aligned - ideal[1], axis=1)
    return h, aligned, errors


def run(out_dir, seed=42, model="rfm", degree=5):
    from experiments.straightline.runs.synthetic_straightness_exp import (
        StraightnessExperiment, select_reference_lines,
    )

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix=f"{model}_d{degree}_seed{seed}_", dir=root))
    experiment = StraightnessExperiment(path, 1, max_nfev=200)
    rng = np.random.default_rng(seed)
    train = experiment.distort_lines(experiment.gen_uniform_lines(), noise=0)[1]
    amplitude = experiment.DEFAULT_NOISE
    train = [line + rng.uniform(-amplitude, amplitude, line.shape) for line in train]
    refs = select_reference_lines(train, experiment.pixel_scale)
    fit = experiment.create_model(model, deg=degree)
    experiment.fit_model(fit, train, refs, experiment.endpoint_weight)

    radius = experiment.camera.range_i / 2
    count = 81
    # The interior alignment points do not coincide with the scoring grid.
    ideal, distorted = experiment.distort_lines(
        [grid(0.83 * radius, 4), grid(radius, count)], noise=0,
    )
    h, aligned, errors = align_and_score(fit.correct, distorted, ideal)
    rmse = float(np.sqrt(np.mean(errors**2)))
    radial, radial_coeffs = fit_radial(train, experiment.pixel_scale)
    radial_h, radial_aligned, radial_errors = align_and_score(radial, distorted, ideal)
    radial_rmse = float(np.sqrt(np.mean(radial_errors**2)))
    summary = dict(
        model=model, degree=degree, seed=seed, references=refs,
        k1=experiment.DEFAULT_K1, tangential=experiment.DEFAULT_TANGENTIAL,
        training_noise_amplitude_px=amplitude, grid_noise_px=0,
        endpoint_weight=experiment.endpoint_weight,
        denominator_weight=experiment.denominator_weight if model == "rfm" else 0,
        alignment_points=len(ideal[0]), evaluation_points=len(errors),
        grid_rmse_px=rmse, max_error_px=float(errors.max()),
        p95_error_px=float(np.percentile(errors, 95)), homography=h.tolist(),
        radial=dict(grid_rmse_px=radial_rmse, coefficients=radial_coeffs.tolist(),
                    homography=radial_h.tolist()),
    )
    (path / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(path / "grid.npz", ideal=ideal[1], distorted=distorted[1],
                        aligned=aligned, error_px=errors,
                        radial_aligned=radial_aligned, radial_error_px=radial_errors)
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    xy = ideal[1].reshape(count, count, 2)
    vmax = max(errors.max(), radial_errors.max())
    for ax, values, title in zip(axes, (errors, radial_errors),
                                 (f"{model.upper()} | RMSE {rmse:.3f} px",
                                  f"Radial | RMSE {radial_rmse:.3f} px")):
        mesh = ax.pcolormesh(xy[:, :, 0], xy[:, :, 1], values.reshape(count, count),
                             shading="nearest", cmap="viridis", vmin=0, vmax=vmax)
        ax.set(aspect="equal", xlabel="Ideal x (px)", title=title)
    axes[0].set_ylabel("Ideal y (px)")
    axes[0].invert_yaxis()
    figure.colorbar(mesh, ax=axes, label="Euclidean point error (px)")
    figure.savefig(path / "grid_error.png", dpi=180)
    print(f"Grid RMSE: {model}={rmse:.6f} px, radial={radial_rmse:.6f} px; results: {path}", flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/results/grid_rmse_diagnostics")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=("pm", "rfm"), default="rfm")
    parser.add_argument("--degree", type=int, default=5)
    run(**vars(parser.parse_args()))

# .venv/bin/python -m experiments.straightline.runs.diagnose.diagnose_grid_rmse
