# Lens distortion correction: reproducibility package

This repository contains the metric and straightness methods for camera lens distortion correction, along with their experiment scripts. Run the commands below from the repository root.

## Install

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The release was checked with Python 3.14, NumPy 2.5.3, OpenCV 5.0.0, SciPy 1.18.1, scikit-learn 1.9.1, and Matplotlib 3.11.2. Saved historical calibration checkpoints are Python pickles; load only the supplied trusted files. They may emit scikit-learn version warnings. Timing depends on hardware, solver and BLAS configuration.

- `packages/calibration/src/metric_calibration`: metric polynomial and rational maps, reverse-map fitting, and resampling.
- `packages/calibration/src/straightness`: endpoint-anchored joint fitting and the Claus--Fitzgibbon baseline.
- `packages/calibration/src/calibration`: historical checkpoint compatibility and shared simulation utilities.
- `experiments/straightline`: extraction, synthetic sweeps, real-image comparisons, rendering, and diagnostics. `experiments/plots` builds publication plots from experiment results.

## Straightness method

```sh
# Synthetic sensitivity, including held-out NSE and homography-aligned grid RMSE.
python -m experiments.straightline.runs.synthetic_straightness_exp all --repeats 5
python experiments/plots/plot_synthetic.py --out-dir outputs/figures/synthetic

# Held-out straightness: five matched laser folds, plus the saved scene traces.
python -m experiments.straightline.runs.compare_straightness --scene-lines datasets/features/scene_training_lines.npz
python experiments/plots/plot_straightness.py

# Real geometric accuracy and the four-method paper plot.
python -m experiments.straightline.runs.compare_reprojection

# Forward laser rendering and reverse laser, scene, and metric rendering.
python -m experiments.straightline.runs.render_comparison

# Complementary full-density accuracy and fit timing (several minutes).
python -m experiments.straightline.runs.diagnose.compare_laser_density

# Paired algebraic/geometric objective comparison across all synthetic sweeps.
python -m experiments.straightline.runs.diagnose.compare_residual_sweeps all
```

Synthetic trials regenerate observations, so reruns can differ numerically from the paper. They use the documented settings, not the original random draws. Use a single case such as `noise --repeats 1` to smoke-test the synthetic runner. The real geometry experiment scores all 88 corners after fitting the per-view homography to those same corners; the conventional baseline is calibrated on those same 18 views. See the manuscript for the distinction between fitting, scoring, and rendering.

### Correct images from laser traces

Supply a folder of laser-line JPG captures and a folder of images from the same camera, lens settings, and resolution. The command fits one correction map from the laser captures and applies it to every image in the second folder. Use cubic reverse sampling for rendered images:

```sh
python -m experiments.straightline.runs.correct_outdoor_reverse \
  --laser-dir datasets/straightline/laser1 \
  --outdoor-dir datasets/decoupled/laptop/outdoor \
  --out-dir outputs/straightness-corrected
```

For direct forward placement instead, use `experiments.straightline.runs.correct_outdoor` with the same folder arguments. Each result is named `<original filename>.corrected.png`. The default fit uses a degree-five RFM and the extracted laser samples at full density.

## Data

- `datasets/straightline/laser1`: raw laser captures used for fitting and cross-validation.
- `datasets/straightline/scenelines`: raw roof, stairs, furniture, and building captures; the excluded scene group is not bundled.
- `datasets/features/scene_training_lines.npz`: exact retained scene traces used by the comparisons, so rerunning feature selection is not required. The curved-edge extractor can be run separately with `python -m experiments.straightline.line_extract.curved_edges --help`.
- `datasets/decoupled/laptop`: raw checkerboards and outdoor views. `8x11_2` supplies the 18 geometric evaluation views; `46x30.jpg` is the metric reference capture.
- `datasets/models`: historical checkpoints for conventional straightness and the previous metric comparisons. The geometric Zhang baseline is refitted by the experiment script.

Generated results go to `outputs/` and are not required as inputs.

## Metric method

The previous paper estimates a rational function model (RFM) from known checkerboard point correspondences. Its original scripts use the historical `data/` and `saved_model/` directories; check the input paths and model names in those scripts before running them.

### Synthetic experiments

In `experiments/model_robustness.py`, enable the desired case in the `__main__` block, for example `tb.case_k()` for the radial-distortion sweep. Then run:

```sh
python -m experiments.model_robustness
```

### Estimate an RFM

Capture a checkerboard image that covers as much of the field of view as possible. Use `train_decoupled` in `distortion_correction/metric/regression_dc.py`, with the image path and the checkerboard's inner-corner dimensions. The script's `__main__` block contains examples. Models are written to `saved_model/`; pass `reverse=True` to fit an output-to-input map for reverse sampling. Use a model fitted for the same camera and intrinsics as the images being corrected.

### Correct images

To fit a fresh metric map and correct one image with the installed package, use a checkerboard capture and a target image taken with the same camera, lens settings, and resolution. `board_size` is the OpenCV inner-corner pattern size. This example uses forward placement and writes `metric-corrected.png`:

```python
import cv2
from metric_calibration import calibrate, remap_forward

calibration = calibrate("datasets/decoupled/laptop/46x30.jpg", board_size=(30, 46))
corrected, coverage = remap_forward(
    "datasets/decoupled/laptop/outdoor/20241104-120645-936.jpg", calibration
)
cv2.imwrite("metric-corrected.png", corrected)
```

The `coverage` mask distinguishes pixels filled by forward placement from gaps. For the previous paper's forward and interpolated reverse workflows, use the historical scripts below.

After selecting the input image and matching checkpoint in each script, run:

```sh
# Forward placement: writes image_output.png.
python -m experiments.correct_forward

# Reverse sampling with interpolation: writes image_output_inverse.png.
python -m experiments.correct_with_interp
```

### Citation

```bibtex
@article{yu2025HighprecisionCameraDistortion,
  author  = {Yu, Jiachuan and Sun, Han and Zhou, Yuankai and Jiang, Xiaowei},
  title   = {High-Precision Camera Distortion Correction: A Decoupled Approach with Rational Functions},
  journal = {IEEE Transactions on Image Processing},
  year    = {2025},
  doi     = {10.1109/TIP.2025.3641052}
}
```
