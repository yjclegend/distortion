"""Recreate the C1 checkerboard-plane error comparison from the paper."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from calibration.common.chessboard import findchessboard
from calibration.dc.base_model import DistortionCorrection
from calibration.dc.metric.regression_dc import U_RFM_DC  # Legacy __main__ pickle name.

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2),
                                    matrix).reshape(-1, 2)


def rmse(points, target):
    return float(np.sqrt(np.mean(np.sum((points - target) ** 2, axis=1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("datasets/decoupled/laptop/8x11_2"))
    parser.add_argument("--metric-model", default="de_laptop")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results/fig12_reproduction"))
    args = parser.parse_args()

    pattern = (11, 8)
    xy = np.indices(pattern[::-1])[::-1].reshape(2, -1).T.astype(np.float32)
    board = np.column_stack((xy, np.zeros(len(xy), dtype=np.float32)))
    views, names = [], []
    size = None
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        corners = findchessboard(image=gray, size=pattern)
        if corners is None:
            raise ValueError(f"could not detect the C1 grid in {path}")
        if size is not None and size != gray.shape[::-1]:
            raise ValueError("mixed image resolutions")
        size = gray.shape[::-1]
        views.append(corners)
        names.append(path.name)
    if len(views) < 3:
        raise ValueError("at least three C1 views are required")

    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    _, k, distortion, rotations, translations = cv2.calibrateCamera(
        [board] * len(views), views, size, None, None, flags=flags)
    model = DistortionCorrection.load_model(args.metric_model)
    records = []
    for i, (name, corners, rvec, tvec) in enumerate(zip(names, views, rotations, translations)):
        rotation, _ = cv2.Rodrigues(rvec)
        grid_to_camera = np.column_stack((rotation[:, :2], tvec.ravel()))
        rays = cv2.undistortPoints(
            corners.reshape(-1, 1, 2).astype(np.float64), k, distortion).reshape(-1, 2)
        conventional = project(rays, np.linalg.inv(grid_to_camera))

        corrected = model.undistort(corners)
        if not np.isfinite(corrected).all():
            raise ValueError(f"nonfinite metric map for {name}")
        corrected_to_grid, _ = cv2.findHomography(corrected, xy, method=0)
        if corrected_to_grid is None:
            raise ValueError(f"could not fit the two-stage homography for {name}")
        two_stage = project(corrected, corrected_to_grid)
        records.append(dict(index=i, image=name, conventional_rmse=rmse(conventional, xy),
                            two_stage_rmse=rmse(two_stage, xy)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    indices = np.arange(len(records))
    conventional = np.array([r["conventional_rmse"] for r in records])
    two_stage = np.array([r["two_stage_rmse"] for r in records])
    floor = min(conventional.min(), two_stage.min()) / 1.5
    for shift, values, color, marker, label in (
        (-0.08, conventional, "#303481", "o", "Conventional"),
        (0.08, two_stage, "#e89b33", "^", "Two-stage metric RFM"),
    ):
        ax.vlines(indices + shift, floor, values, color=color, alpha=0.8)
        ax.scatter(indices + shift, values, color=color, marker=marker, label=label)
    ax.set(yscale="log", ylim=(floor, None), xlabel="Image index (filename order)",
           ylabel="Checkerboard-plane RMSE (squares)")
    ax.legend()
    fig.savefig(args.out_dir / "projection_error.png", dpi=240)
    plt.close(fig)
    print(f"Metric checkpoint: {args.metric_model}, degree {getattr(model, 'degree', 'unknown')}")
    for label, values in (("Conventional", conventional), ("Two-stage", two_stage)):
        print(f"{label}: mean {values.mean():.6g}, range {values.min():.6g} to {values.max():.6g} squares")
    print(f"Two-stage lower on {np.sum(two_stage < conventional)}/{len(records)} views")


if __name__ == "__main__":
    main()

# .venv/bin/python -m experiments.decoupled.reproduce_fig12
