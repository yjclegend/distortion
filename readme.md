# Lens distortion correction: reproducibility package

This project reproduces the synthetic and real-image evaluations for the endpoint-anchored straightness estimator. Run the commands below from this repository's root. The older repository code is retained for historical reference; the commands below use the packaged implementations.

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

## Reproduce the current paper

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

## Data

- `datasets/straightline/laser1`: raw laser captures used for fitting and cross-validation.
- `datasets/straightline/scenelines`: raw roof, stairs, furniture, and building captures; the excluded scene group is not bundled.
- `datasets/features/scene_training_lines.npz`: exact retained scene traces used by the comparisons, so rerunning feature selection is not required. The curved-edge extractor can be run separately with `python -m experiments.straightline.line_extract.curved_edges --help`.
- `datasets/decoupled/laptop`: raw checkerboards and outdoor views. `8x11_2` supplies the 18 geometric evaluation views; `46x30.jpg` is the metric reference capture.
- `datasets/models`: historical checkpoints for conventional straightness and the previous metric comparisons. The geometric Zhang baseline is refitted by the experiment script.

Generated results go to `outputs/` and are not required as inputs.

## Previous metric paper

The original metric-paper scripts are preserved at their historical paths under `experiments/`. Some expect the original directory layout and saved models; the installation and reproduction commands above target the straightness paper.

```sh
python -m experiments.decoupled.reproduce_fig12
```

This standalone reconstruction compares conventional calibration and the saved metric RFM on the 18 C1 views. It reproduces the qualitative ranking, not the exact published Fig. 12 values. Outputs are saved under `outputs/results/fig12_reproduction/`.
