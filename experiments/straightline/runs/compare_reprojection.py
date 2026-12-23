"""Compare corrected C1 grid alignment in checkerboard-square units."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from calibration.dc.base_model import DistortionCorrection
from calibration.dc.metric.regression_dc import U_RFM_DC  # Legacy __main__ pickle name.
from straightness_calibration.claus_plumbline import ClausPlumbline
from experiments.straightline.line_extract.laserline import extract_from_images
from experiments.straightline.runs.compare_straightness import thin, wang_division
from experiments.straightline.runs.synthetic_straightness_exp import select_reference_lines
from straightness_calibration.straightness_correction import JointStraightnessCorrection

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(records, out_dir):
    labels = {
        "zhang": "Conventional calibration",
        "metric_checkpoint": "Previous metric RFM",
        "laser_rfm_2": "Laser RFM (degree 2)",
        "laser_rfm_5": "Laser RFM (degree 5)",
    }
    values = {method: np.array([float(row["rmse_squares"]) for row in records
                                if row["method"] == method]) for method in labels}
    ordered = sorted(labels, key=lambda method: values[method].mean())
    fig, ax = plt.subplots(figsize=(4.8, 2.2), layout="constrained")
    rng = np.random.default_rng(42)
    for i, method in enumerate(ordered):
        scores = values[method]
        color = "#176b87" if method == "laser_rfm_5" else "#637080"
        ax.scatter(scores, i + rng.uniform(-0.18, 0.18, len(scores)), s=18,
                   color=color, alpha=0.45, linewidths=0, label="Individual view" if i == 0 else None)
        ax.scatter(scores.mean(), i, s=36, marker="D", color=color, edgecolor="white",
                   linewidth=0.7, zorder=3, label="Mean" if i == 0 else None)
    ax.set(xlabel="Checkerboard-plane RMSE (squares)", xlim=(0, None))
    ax.set_yticks(range(len(ordered)), [labels[method] for method in ordered])
    ax.set_ylim(len(ordered) - 0.55, -0.55)
    ax.tick_params(axis="both", labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"geometric_comparison.{ext}", dpi=240)
    plt.close(fig)


def detect_grids(folder, pattern):
    grids, rejected = {}, []
    size = None
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            rejected.append(path.name)
            continue
        found, corners = cv2.findChessboardCornersSB(image, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            rejected.append(path.name)
            continue
        if size is not None and size != image.shape[::-1]:
            raise ValueError("grid images must have the same resolution")
        size = image.shape[::-1]
        grids[path.name] = corners.reshape(-1, 2)
    if rejected:
        print(f"Grid detection failed: {', '.join(rejected)}", flush=True)
    return grids, size, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-dir", type=Path, default=Path("datasets/decoupled/laptop/8x11_2"))
    parser.add_argument("--pattern", nargs=2, type=int, default=(11, 8), metavar=("COLS", "ROWS"))
    parser.add_argument("--zhang-grid-dir", type=Path, help="Separate checkerboard images for Zhang calibration")
    parser.add_argument("--zhang-pattern", nargs=2, type=int, metavar=("COLS", "ROWS"),
                        help="Inner corner counts for the Zhang calibration images")
    parser.add_argument("--laser-dir", type=Path, default=Path("datasets/straightline/laser1"))
    parser.add_argument("--metric-model", default="de_laptop", help="Previous metric RFM checkpoint")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results/grid_homography_c1_six_methods"))
    args = parser.parse_args()
    pattern = tuple(args.pattern)
    if min(pattern) < 4:
        parser.error("at least four inner corners per axis are required")
    grids, size, rejected = detect_grids(args.grid_dir, pattern)
    test = sorted(grids)
    if len(test) < 3:
        parser.error("need at least three detected boards for conventional calibration")
    print(f"Evaluating all {len(test)} detected grids", flush=True)

    xy = np.indices(pattern[::-1])[::-1].reshape(2, -1).T
    zhang_pattern = tuple(args.zhang_pattern or pattern)
    if args.zhang_grid_dir is not None:
        zhang_grids, zhang_size, zhang_rejected = detect_grids(args.zhang_grid_dir, zhang_pattern)
        if zhang_size != size or len(zhang_grids) < 3:
            parser.error("Zhang needs at least three detected boards at the evaluation resolution")
    else:
        if zhang_pattern != pattern:
            parser.error("a different Zhang pattern requires --zhang-grid-dir")
        zhang_grids, zhang_rejected = grids, rejected
    zhang_xy = np.indices(zhang_pattern[::-1])[::-1].reshape(2, -1).T
    board = np.column_stack((zhang_xy, np.zeros(len(zhang_xy)))).astype(np.float32)
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    calibration_rms, intrinsic, distortion, _, _ = cv2.calibrateCamera(
        [board] * len(zhang_grids), list(zhang_grids.values()), size, None, None, flags=flags)

    def zhang_correct(points):
        return cv2.undistortPoints(points, intrinsic, distortion, P=intrinsic).reshape(-1, 2)

    methods = {"zhang": zhang_correct}
    center = (np.asarray(size) - 1) / 2
    scale = max(center)

    samples = [thin(line, 50) for line in extract_from_images(args.laser_dir) if len(line) >= 3]
    references = select_reference_lines(samples, scale)

    def add_laser_rfm(name, degree):
        model = JointStraightnessCorrection(degree, "rfm", center=center, scale=scale)
        model.fit(samples, reference_lines=references,
                  endpoint_weight=1, denominator_weight=0.1, max_nfev=200)
        methods[name] = model.correct

    add_laser_rfm("laser_rfm_2", 2)
    add_laser_rfm("laser_rfm_5", 5)
    methods["claus_rfm_2"] = ClausPlumbline(size).fit(samples, max_nfev=200).correct
    methods["wang_division_2"] = wang_division(samples, center, scale)
    metric = DistortionCorrection.load_model(args.metric_model)
    methods["metric_checkpoint"] = metric.undistort

    records = []
    for name in test:
        for method, correct in methods.items():
            observed = np.ascontiguousarray(correct(grids[name]), dtype=np.float64)
            if not np.isfinite(observed).all():
                raise ValueError(f"{method}: nonfinite test corners in {name}")
            homography, _ = cv2.findHomography(observed, xy.astype(float), method=0)
            if homography is None or np.linalg.matrix_rank(homography) < 3:
                raise RuntimeError(f"{method}: homography estimation failed for {name}")
            projected = np.column_stack((observed, np.ones(len(observed)))) @ homography.T
            if np.any(np.isclose(projected[:, 2], 0, atol=1e-12 * np.linalg.norm(homography[2]))):
                raise ValueError(f"{method}: grid projection at infinity in {name}")
            predicted = projected[:, :2] / projected[:, 2:]
            squared = np.sum((xy - predicted) ** 2, axis=-1)
            rmse = float(np.sqrt(squared.mean()))
            if not np.isfinite(rmse):
                raise ValueError(f"{method}: nonfinite reprojection error in {name}")
            records.append(dict(image=name, method=method, homography_corners=len(xy),
                                scored_corners=len(squared), rmse_squares=rmse))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    means = {method: float(np.mean([r["rmse_squares"] for r in records if r["method"] == method]))
             for method in methods}
    summary = dict(pattern=pattern, image_size=size, corner_protocol="fit_and_score_all_corners",
                   zhang_calibration_images=list(zhang_grids), test_images=test,
                   zhang_grid_dir=str(args.zhang_grid_dir or args.grid_dir),
                   zhang_pattern=zhang_pattern, zhang_failed_detection_images=zhang_rejected,
                   zhang_calibration_rms_px=calibration_rms, zhang_intrinsics=intrinsic.tolist(),
                   zhang_distortion=distortion.ravel().tolist(), laser_dir=str(args.laser_dir),
                   laser_lines=len(samples), laser_samples=sum(map(len, samples)),
                   failed_detection_images=rejected, metric_checkpoint=args.metric_model,
                   metric_degree=getattr(metric, "degree", None),
                   mean_image_rmse_squares=means)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_results(records, args.out_dir)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()

# .venv/bin/python -m experiments.straightline.runs.compare_reprojection
# .venv/bin/python -m experiments.straightline.runs.compare_reprojection --zhang-grid-dir datasets/decoupled/laptop/46x30 --zhang-pattern 46 30 --out-dir outputs/results/grid_homography_c1_zhang_c2
