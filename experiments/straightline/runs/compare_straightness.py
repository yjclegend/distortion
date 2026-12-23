"""Compare correction methods on common held-out laser-line folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.model_selection import KFold

from calibration.common.straightline import straightness
from calibration.zhangOpenCV import ZhangOpenCV
from straightness_calibration.claus_plumbline import ClausPlumbline
from experiments.straightline.line_extract.laserline import extract_from_images
from experiments.straightline.runs.synthetic_straightness_exp import select_reference_lines
from straightness_calibration.straightness_correction import JointStraightnessCorrection


def wang_division(lines, center, scale):
    """Reimplement the Wang et al. circle-to-division fit (quadratic denominator)."""
    circles = []
    for line in lines:
        x, y = ((line - center) / scale).T
        design = np.column_stack((x, y, np.ones(len(x))))
        coeff, _, rank, _ = np.linalg.lstsq(design, -(x*x + y*y), rcond=None)
        if rank == 3:
            circles.append(coeff)
    if len(circles) < 3:
        raise ValueError("need three nondegenerate circular arcs")
    circles = np.asarray(circles)
    design = np.column_stack((-circles[:, :2], np.ones(len(circles))))
    solution, _, rank, _ = np.linalg.lstsq(design, circles[:, 2], rcond=None)
    if rank < 3:
        raise ValueError("circular arcs do not identify a common center")
    offset = solution[:2]
    inverse_k = solution[2] + offset @ offset
    if abs(inverse_k) < 1e-12:
        raise ValueError("division coefficient is singular")

    def correct(points):
        q = (points - center) / scale - offset
        d = 1 + np.sum(q*q, axis=1) / inverse_k
        if np.any(d <= 1e-12):
            raise ValueError("nonpositive Wang division denominator at evaluated samples")
        return center + scale * (offset + q / d[:, None])

    return correct


def thin(line, limit):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    indices = np.searchsorted(arc, np.linspace(0, arc[-1], min(len(line), limit)))
    return line[np.unique(np.r_[0, indices, len(line)-1])]


def run(laser_dir, out_dir, zhang_model, scene_lines, samples, max_nfev, seed):
    images = sorted(Path(laser_dir).glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no laser JPGs in {laser_dir}")
    first = cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        raise OSError(f"cannot read {images[0]}")
    height, width = first.shape
    center = np.array([(width-1)/2, (height-1)/2])
    scale = max(center)
    lines = [line for line in extract_from_images(laser_dir) if len(line) >= 3]
    training = [thin(line, samples) for line in lines]
    zhang = ZhangOpenCV.load_model(zhang_model)

    def proposed(train, degree):
        refs = select_reference_lines(train, scale)
        model = JointStraightnessCorrection(degree, "rfm", center=center, scale=scale)
        return model.fit(train, reference_lines=refs, endpoint_weight=1,
                         denominator_weight=.1, max_nfev=max_nfev).correct

    scene = None
    if scene_lines is not None:
        with np.load(scene_lines) as data:
            scene = proposed([thin(data[key], samples) for key in data.files], 5)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(laser_dir=str(laser_dir), zhang_model=zhang_model,
                  scene_lines=str(scene_lines) if scene_lines else None, seed=seed,
                  samples_per_training_line=samples, max_nfev=max_nfev,
                  image_size=[width, height], laser_lines=len(lines),
                  endpoint_weight=1, denominator_weight=.1)
    records = []
    with (out_dir / "folds.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for fold, (train_idx, test_idx) in enumerate(
            KFold(5, shuffle=True, random_state=seed).split(lines), 1
        ):
            train = [training[i] for i in train_idx]
            methods = {
                "joint_rfm_2": lambda: proposed(train, 2),
                "joint_rfm_5": lambda: proposed(train, 5),
                "claus_rfm_2": lambda: ClausPlumbline((width, height)).fit(
                    train, max_nfev=max_nfev,
                ).correct,
                "wang_division_2": lambda: wang_division(train, center, scale),
                "zhang": lambda: lambda points: zhang.undistort(points, image_shape=None),
            }
            if scene is not None:
                methods["scene_rfm_5"] = lambda: scene
            for name, fit in methods.items():
                row = dict(fold=fold, model=name, test_indices=test_idx.tolist())
                try:
                    start = perf_counter()
                    correct = fit()
                    if name not in ("zhang", "scene_rfm_5"):
                        row["fit_time_s"] = perf_counter() - start
                    corrected = [correct(lines[i]) for i in test_idx]
                    if any(not np.isfinite(line).all() or np.ptp(line, axis=0).max() < 1e-8
                           for line in corrected):
                        raise ValueError("nonfinite or collapsed corrected samples")
                    scores = [straightness(line) for line in corrected]
                    if not np.isfinite(scores).all():
                        raise ValueError("nonfinite held-out NSE")
                    row.update(nse=scores, mean_nse=float(np.mean(scores)))
                except (RuntimeError, ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                    row["error"] = str(exc)
                records.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"Fold {fold} | {name}: {row.get('mean_nse', row.get('error'))}", flush=True)
    common_folds = [fold for fold in range(1, 6)
                    if all("nse" in row for row in records if row["fold"] == fold)]
    summary = {}
    for name in sorted({row["model"] for row in records}):
        rows = [row for row in records if row["model"] == name]
        scores = [score for row in rows if row["fold"] in common_folds for score in row["nse"]]
        summary[name] = dict(
            completed_folds=sum("nse" in row for row in rows),
            mean_nse=float(np.mean(scores)) if scores else None,
            std_nse=float(np.std(scores)) if scores else None,
        )
    (out_dir / "summary.json").write_text(json.dumps(
        dict(config=config, common_folds=common_folds, models=summary), indent=2,
    ), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laser-dir", type=Path, default=Path("datasets/straightline/laser1"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results/straightness_comparison"))
    parser.add_argument("--zhang-model", default="zc_laptop")
    parser.add_argument("--scene-lines", type=Path, help="optional NPZ of ordered scene-line samples")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 3 or args.max_nfev < 1:
        parser.error("require at least three samples and a positive evaluation cap")
    run(**vars(args))
