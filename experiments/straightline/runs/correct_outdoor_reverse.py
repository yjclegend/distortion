"""Fit a reverse pixel map from laser samples and rectify by interpolation."""

import argparse

import numpy as np

from metric_calibration.reverse_mapping import estimate_reverse_mapping, remap_from_reverse

from experiments.straightline.runs.correct_outdoor import run


def build_reverse_renderer(forward, shape, lines, degree, *, model="rfm", scale_factor=1.0):
    """Fit the reverse map from laser samples and render on the original grid."""
    if degree < 1:
        raise ValueError("inverse degree must be positive")
    height, width = shape
    if max(width, height) >= 32767:
        raise ValueError("image dimensions exceed the OpenCV remap limit")

    distorted = np.concatenate(lines)
    corrected = forward.undistort(distorted)
    reverse = estimate_reverse_mapping(
        distorted, corrected, model=model, degree=degree,
        scale_factor=scale_factor, scale_center=forward.estimator.center,
    )

    def render(image):
        remapped, _ = remap_from_reverse(image, reverse, output_size=(width, height))
        return remapped

    return render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pm", "rfm"), default="rfm")
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--inverse-model", choices=("pm", "rfm"), default="rfm")
    parser.add_argument("--inverse-degree", type=int, default=3)
    parser.add_argument("--scale-factor", type=float, default=1.0,
                        help="values below 1 zoom out the corrected image")
    parser.add_argument("--laser-dir", default="datasets/straightline/laser1")
    parser.add_argument("--outdoor-dir", default="datasets/decoupled/laptop/outdoor")
    parser.add_argument("--out-dir")
    parser.add_argument("--endpoint-weight", type=float)
    parser.add_argument("--joint", action=argparse.BooleanOptionalAction, default=True,
                        help="jointly fit the correction and free lines")
    args = parser.parse_args()
    if args.inverse_degree < 1:
        parser.error("--inverse-degree must be positive")
    mode = "hard" if args.endpoint_weight is None else f"soft_{args.endpoint_weight:g}"
    if args.joint:
        mode = f"joint_{1.0 if args.endpoint_weight is None else args.endpoint_weight:g}"
    out_dir = args.out_dir or (
        f"outputs/results/outdoor_reverse/{args.model}_{args.degree}"
        f"_inv{args.inverse_model}{args.inverse_degree}_scale{args.scale_factor:g}_{mode}"
    )
    run(args.laser_dir, args.outdoor_dir, out_dir, args.model, args.degree,
        args.endpoint_weight, joint=args.joint, renderer_factory=lambda forward, shape, lines:
        build_reverse_renderer(forward, shape, lines, args.inverse_degree,
                               model=args.inverse_model, scale_factor=args.scale_factor))


if __name__ == "__main__":
    main()

# From the repository root:
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor_reverse
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor_reverse --model pm --degree 5 --inverse-model rfm --inverse-degree 3 --scale-factor 0.9
# .venv/bin/python -m experiments.straightline.runs.correct_outdoor_reverse --model rfm --degree 3 --joint --endpoint-weight 10
