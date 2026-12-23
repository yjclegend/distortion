"""Render the four corrected variants used in the outdoor comparison."""

from pathlib import Path

import numpy as np
from PIL import Image

from calibration.dc.base_model import DistortionCorrection
from calibration.dc.metric.regression_dc import U_RFM_DC  # Legacy pickle class name.
from experiments.straightline.runs.correct_outdoor import run
from experiments.straightline.runs.correct_outdoor_reverse import build_reverse_renderer


def main():
    laser = Path("datasets/straightline/laser1")
    outdoor = Path("datasets/decoupled/laptop/outdoor")
    output = Path("outputs/results/outdoor_reproduction")

    def reverse(forward, shape, lines):
        return build_reverse_renderer(forward, shape, lines, 3)

    def both(forward, shape, lines):
        from experiments.straightline.runs.correct_image import correct_image_full_fov_no_interp

        forward_dir = output / "laser_forward"
        forward_dir.mkdir(parents=True, exist_ok=True)
        names = iter(sorted(outdoor.glob("*.jpg")))
        render = reverse(forward, shape, lines)

        def render_both(image):
            import cv2

            name = next(names)
            corrected, *_ = correct_image_full_fov_no_interp(image, forward)
            if not cv2.imwrite(str(forward_dir / f"{name.name}.corrected.png"), corrected):
                raise OSError(f"could not write forward correction for {name.name}")
            return render(image)

        return render_both

    run(laser, outdoor, output / "laser_reverse", renderer_factory=both)
    with np.load("datasets/features/scene_training_lines.npz") as archive:
        scene = [archive[key] for key in archive.files]
    run(laser, outdoor, output / "scene_reverse", renderer_factory=reverse, line_samples=scene)
    model = DistortionCorrection.load_model("de_laptop_reverse")
    metric_dir = output / "metric_reverse"
    metric_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(outdoor.glob("*.jpg")):
        with Image.open(path) as image:
            result = model.remap_inverse(np.asarray(image.convert("RGB")))
        Image.fromarray(result).save(metric_dir / f"{path.name}.corrected.png")


if __name__ == "__main__":
    main()
