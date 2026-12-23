"""Compare subsampled and full-density laser fits on real-image metrics."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.model_selection import KFold

from calibration.common.straightline import straightness
from experiments.straightline.line_extract.laserline import extract_from_images
from experiments.straightline.runs.compare_reprojection import detect_grids
from experiments.straightline.runs.compare_straightness import thin
from experiments.straightline.runs.synthetic_straightness_exp import select_reference_lines
from straightness_calibration.straightness_correction import JointStraightnessCorrection


def main():
    lines = [line for line in extract_from_images(Path("datasets/straightline/laser1")) if len(line) >= 3]
    sampled = [thin(line, 50) for line in lines]
    pattern = (11, 8)
    grids, size, rejected = detect_grids(Path("datasets/decoupled/laptop/8x11_2"), pattern)
    if not grids:
        raise ValueError("no checkerboard views detected")
    xy = np.indices(pattern[::-1])[::-1].reshape(2, -1).T.astype(float)
    center = (np.array(size) - 1) / 2
    scale = max(center)
    out = Path("outputs/results/laser_density")
    out.mkdir(parents=True, exist_ok=True)

    def compare(indices, targets, grid_eval):
        refs = select_reference_lines([sampled[i] for i in indices], scale)
        rows = {}
        for name, pool in (("subsampled", sampled), ("dense", lines)):
            train = [pool[i] for i in indices]
            row = rows[name] = dict(training_points=sum(map(len, train)))
            start = perf_counter()
            try:
                fit = JointStraightnessCorrection(5, "rfm", center=center, scale=scale)
                fit.fit(train, reference_lines=refs, endpoint_weight=1,
                        denominator_weight=0.1, max_nfev=200)
                row["fit_seconds"] = perf_counter() - start
                scores = {}
                for key, points in targets.items():
                    corrected = fit.correct(points)
                    if grid_eval:
                        h, _ = cv2.findHomography(corrected, xy, method=0)
                        if h is None or np.linalg.matrix_rank(h) < 3:
                            raise ValueError(f"invalid alignment for {key}")
                        aligned = cv2.perspectiveTransform(corrected.reshape(-1, 1, 2), h).reshape(-1, 2)
                        score = np.sqrt(np.mean(np.sum((aligned - xy)**2, axis=1)))
                    else:
                        score = straightness(corrected)
                    if not np.isfinite(score):
                        raise ValueError(f"nonfinite score for {key}")
                    scores[key] = float(score)
                row.update(mean=float(np.mean(list(scores.values()))), scores=scores)
            except (ValueError, RuntimeError, cv2.error) as exc:
                row["error"] = str(exc)
            print(name, {k: v for k, v in row.items() if k != "scores"}, flush=True)
        return rows

    result = dict(grid=compare(range(len(lines)), grids, True), rejected_grids=rejected, folds=[])
    for train, test in KFold(5, shuffle=True, random_state=42).split(lines):
        result["folds"].append(compare(train, {str(i): lines[i] for i in test}, False))
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
