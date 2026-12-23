"""Fit on laser-line images and correct outdoor images from the same camera."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from experiments.straightline.line_extract.laserline import extract_from_images
from experiments.straightline.runs.correct_image import correct_image_full_fov_no_interp
from experiments.straightline.runs.synthetic_straightness_exp import select_reference_lines
from straightness_calibration.straightness_correction import (
    JointStraightnessCorrection, StraightnessCorrection,
)


class BoundedForwardMap:
    """Adapt the estimator to the existing forward renderer and bound its canvas."""

    def __init__(self, estimator, shape):
        self.estimator = estimator
        self.shape = shape

    def undistort(self, points):
        corrected = self.estimator.correct(points)
        if not np.isfinite(corrected).all():
            raise ValueError("correction produced nonfinite pixel coordinates")
        extent = np.ceil(corrected.max(axis=0)) - np.floor(corrected.min(axis=0)) + 1
        if (extent > 4 * np.array(self.shape[::-1])).any() or (
            np.abs(corrected).max() > np.iinfo(np.int32).max // 2
        ):
            raise ValueError("correction produced an excessive canvas; check the fitted map")
        return corrected


DEFAULT_DENOMINATOR_WEIGHT = 0.1


def run(laser_dir, outdoor_dir, out_dir, model="rfm", degree=5, endpoint_weight=None,
        *, renderer_factory=None, joint=True, line_samples=None):
    laser_dir, outdoor_dir, out_dir = map(Path, (laser_dir, outdoor_dir, out_dir))
    shape = None
    for path in sorted(laser_dir.glob("*.jpg")):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        if shape is not None and image.shape != shape:
            raise ValueError("all laser calibration images must have the same resolution")
        shape = image.shape
    if shape is None:
        raise FileNotFoundError(f"No readable laser JPG images in {laser_dir}")

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in sorted(outdoor_dir.glob("*"))
              if p.is_file() and p.suffix.lower() in supported]
    if not images:
        raise FileNotFoundError(f"No outdoor images in {outdoor_dir}")
    if out_dir.resolve() == outdoor_dir.resolve():
        raise ValueError("output directory must differ from the outdoor image directory")

    height, width = shape
    center = ((width - 1) / 2, (height - 1) / 2)
    scale = max(center)
    lines = extract_from_images(laser_dir) if line_samples is None else line_samples
    references = select_reference_lines(lines, scale)
    estimator_class = JointStraightnessCorrection if joint else StraightnessCorrection
    if joint and endpoint_weight is None:
        endpoint_weight = 1.0
    estimator = estimator_class(degree, model, center=center, scale=scale)
    options = {}
    if joint and model == "rfm":
        options["denominator_weight"] = DEFAULT_DENOMINATOR_WEIGHT
    estimator.fit(lines, reference_lines=references, endpoint_weight=endpoint_weight, **options)
    mapper = BoundedForwardMap(estimator, shape)
    if renderer_factory is None:
        def render(image):
            return correct_image_full_fov_no_interp(image, mapper)[0]
    else:
        render = renderer_factory(mapper, shape, lines)
    print(f"Fitted {model} degree {degree} on {len(lines)} laser lines; references: {references}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read {path}")
        if image.shape[:2] != shape:
            raise ValueError(f"{path} does not match calibration resolution {width}x{height}")
        corrected = render(image)
        output = out_dir / f"{path.name}.corrected.png"
        if not cv2.imwrite(str(output), corrected):
            raise OSError(f"Could not write {output}")
        print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pm", "rfm"), default="rfm")
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--laser-dir", default="datasets/straightline/laser1")
    parser.add_argument("--outdoor-dir", default="datasets/decoupled/laptop/outdoor")
    parser.add_argument("--out-dir")
    parser.add_argument("--endpoint-weight", type=float)
    parser.add_argument("--joint", action=argparse.BooleanOptionalAction, default=True,
                        help="jointly fit the correction and free lines")
    args = parser.parse_args()
    mode = "hard" if args.endpoint_weight is None else f"soft_{args.endpoint_weight:g}"
    if args.joint:
        mode = f"joint_{1.0 if args.endpoint_weight is None else args.endpoint_weight:g}"
    run(args.laser_dir, args.outdoor_dir,
        args.out_dir or f"outputs/results/outdoor_correction/{args.model}_{args.degree}_{mode}",
        args.model, args.degree, args.endpoint_weight, joint=args.joint)


if __name__ == "__main__":
    main()

# From the repository root:
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor --model pm --degree 5 --endpoint-weight 10
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor --model rfm --degree 3 --joint --endpoint-weight 10
