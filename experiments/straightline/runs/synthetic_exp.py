import json
import time
from pathlib import Path
from copy import deepcopy

import numpy as np

from calibration.common.straightline import straightness
from calibration.dc.straightline.line_dc_rfm import LineDCRFM
from calibration.dc.straightline.line_dc_base import LineDC
from calibration.dc.straightline.line_dc_poly import LineDCPoly
from calibration.simulation.camera_distortion import CameraDistortion
from calibration.simulation.gen_sample import gen_norm_line


class ResultRecord:
    def __init__(self, name: str):
        self.name = name
        self.x_values = []
        self.models = {}
        self.meta = {}

    def add_model(self, model_name: str):
        if model_name not in self.models:
            self.models[model_name] = {
                "rmse_mean": [],
                "rmse_std": [],
                "estimate_time_s_mean": [],
                "estimate_time_s_std": [],
                "undistort_time_per_line_s_mean": [],
                "undistort_time_per_line_s_std": [],
                "rmse_trials": [],
                "estimate_time_s_trials": [],
                "undistort_time_per_line_s_trials": [],
            }

    def to_dict(self):
        return {
            "experiment": self.name,
            "x_values": self.x_values,
            "models": self.models,
            "meta": self.meta,
        }


class LineDCTest:
    DEFAULT_DEGREE = 5
    SKIP = 2
    DEFAULT_NOISE = 1
    DEFAULT_K1 = 0.05
    DEFAULT_TANGENTIAL = (0.0002, -0.0001)
    DEFAULT_N = 50
    DEFAULT_TRAIN_N_THETA = 8
    DEFAULT_TRAIN_N_OFFSET = 16
    DEFAULT_TEST_NUM_LINES = 128
    DEFAULT_REG_LAMBDA = 0.1
    DEFAULT_REG_BETA = 0.1

    def __init__(self, out_dir="outputs/results/line_dc", repeats=5):
        self.model_factories = {
            "pm": lambda deg, skip: LineDCPoly(deg=deg, skip=skip),
            "rfm": lambda deg, skip: LineDCRFM(deg=deg, skip=skip),
        }
        self.camera = CameraDistortion(2000, 6, 0.01)
        self.repeats = repeats
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Utilities
    # -----------------------------
    def create_model(self, name: str, deg=None, skip=None) -> LineDC:
        if deg is None:
            deg = self.DEFAULT_DEGREE
        if skip is None:
            skip = self.SKIP
        return self.model_factories[name](deg, skip)

    def save_result(self, result: dict, filename: str):
        result["meta"]["tangential_p1_p2"] = list(self.DEFAULT_TANGENTIAL)
        path = self.out_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved result to: {path}")

    # -----------------------------
    # Line generation
    # -----------------------------
    def gen_uniform_lines(self, n_theta=None, n_offset=None, N=None):
        if n_theta is None:
            n_theta = self.DEFAULT_TRAIN_N_THETA
        if n_offset is None:
            n_offset = self.DEFAULT_TRAIN_N_OFFSET
        if N is None:
            N = self.DEFAULT_N

        R = self.camera.range_i / 2
        lines = []
        thetas = np.linspace(0, np.pi, n_theta, endpoint=False)

        for theta in thetas:
            c_max = R * (abs(np.cos(theta)) + abs(np.sin(theta)))
            offsets = np.linspace(-c_max, c_max, n_offset)

            for c in offsets:
                line = gen_norm_line(theta, c, R * 2, N)
                if len(line) > 0:
                    lines.append(line)

        return lines

    def gen_random_lines(self, num_lines=None, N=None):
        if num_lines is None:
            num_lines = self.DEFAULT_TEST_NUM_LINES
        if N is None:
            N = 200

        rng = np.random.default_rng()
        lines = []
        range_i = self.camera.range_i
        for _ in range(num_lines):
            theta = rng.uniform(0, np.pi)
            c = rng.uniform(-range_i / 2, range_i / 2)
            line = gen_norm_line(theta, c, range_i, N)
            lines.append(line)
        return lines

    # -----------------------------
    # Distortion / corruption
    # -----------------------------
    def distort_lines(self, lines, k1=None, pos_shift=True, noise=None, crop_frac=None):
        if k1 is None:
            k1 = self.DEFAULT_K1
        if noise is None:
            noise = self.DEFAULT_NOISE

        undist_lines = []
        dist_lines = []

        for line in lines:
            line_u = self.camera.distortion_free(line)
            p1, p2 = self.DEFAULT_TANGENTIAL
            line_d = self.camera.distort(line, k1, noise=noise, p1=p1, p2=p2)

            if crop_frac is not None:
                n_points = line_d.shape[0]
                crop_n = max(2, int(n_points * crop_frac))
                start_idx = (n_points - crop_n) // 2
                line_d = line_d[start_idx:start_idx + crop_n]

            undist_lines.append(line_u)
            dist_lines.append(line_d)

        if pos_shift:
            shift = np.array([0.0, 0.0], dtype=float)
            undist_lines = [line + shift for line in undist_lines]
            dist_lines = [line + shift for line in dist_lines]

        return undist_lines, dist_lines

    def add_nonstraight_outliers(self, lines, outlier_ratio=0.1, amplitude=10.0, *, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        out_lines = deepcopy(lines)
        n_lines = len(out_lines)
        n_out = int(round(n_lines * outlier_ratio))
        if n_out <= 0:
            return out_lines

        outlier_indices = rng.choice(n_lines, size=n_out, replace=False)

        for idx in outlier_indices:
            line = out_lines[idx]
            if len(line) < 3:
                continue

            p0 = line[0]
            p1 = line[-1]
            direction = p1 - p0
            norm = np.linalg.norm(direction)
            if norm < 1e-8:
                continue

            direction = direction / norm
            normal = np.array([-direction[1], direction[0]])
            t = np.linspace(-1.0, 1.0, len(line))
            curve = amplitude * (t ** 2 - 0.5)
            out_lines[idx] = line + curve[:, None] * normal[None, :]

        return out_lines

    # -----------------------------
    # Evaluation
    # -----------------------------
    def evaluate_model_once(self, model: LineDC, train_lines, test_lines, reg_lambda=None):
        if reg_lambda is None:
            reg_lambda = self.DEFAULT_REG_LAMBDA

        t0 = time.perf_counter()
        import matplotlib.pyplot as plt
        # for line in train_lines:
        #     plt.plot(line[:, 0], line[:, 1])
        # plt.show()
        model.estimate(train_lines, reg_lambda)
        t1 = time.perf_counter()
        estimate_time_s = t1 - t0

        nse_list = []
        t2 = time.perf_counter()
        for line_d in test_lines:
            line_dc = model.undistort(line_d)
            nse_list.append(straightness(line_dc))
        t3 = time.perf_counter()

        undistort_time_per_line_s = (t3 - t2) / max(len(test_lines), 1)
        avg_nse = float(np.mean(nse_list))

        return {
            "rmse": avg_nse,
            "estimate_time_s": estimate_time_s,
            "undistort_time_per_line_s": undistort_time_per_line_s,
        }

    def evaluate_model_repeated(
        self,
        model_name: str,
        train_builder,
        test_builder,
        degree=None,
        reg_lambda=None,
        repeats=None,
    ):
        if degree is None:
            degree = self.DEFAULT_DEGREE
        if reg_lambda is None:
            reg_lambda = self.DEFAULT_REG_LAMBDA
        if repeats is None:
            repeats = self.repeats

        trials = {}
        for trial_idx in range(repeats):
            train_lines = train_builder(trial_idx)
            test_lines = test_builder(trial_idx)
            model = self.create_model(model_name, deg=degree)
            out = self.evaluate_model_once(model, train_lines, test_lines, reg_lambda=reg_lambda)
            for metric, value in out.items():
                trials.setdefault(metric, []).append(float(value))

        result = {}
        for metric, values in trials.items():
            result[f"{metric}_mean"] = float(np.mean(values))
            result[f"{metric}_std"] = float(np.std(values))
            result[f"{metric}_trials"] = values
        return result

    def run_experiment(
        self,
        exp_name: str,
        x_values,
        x_label: str,
        config_builder,
        filename: str,
        y_label="NSE",
        meta=None,
    ):
        record = ResultRecord(exp_name)
        record.x_values = [float(x) if isinstance(x, (np.floating, float)) else int(x) for x in x_values]
        record.meta = meta or {}
        record.meta["x_label"] = x_label
        record.meta["y_label"] = y_label

        for model_name in self.model_factories:
            record.add_model(model_name)

        for x in x_values:
            print(f"\n=== [{exp_name}] x = {x} ===")
            cfg = config_builder(x)

            for model_name in self.model_factories:
                print(f"  model = {model_name}")
                result = self.evaluate_model_repeated(
                    model_name=model_name,
                    train_builder=cfg["train_builder"],
                    test_builder=cfg["test_builder"],
                    degree=cfg.get("degree", self.DEFAULT_DEGREE),
                    reg_lambda=cfg.get("reg_lambda", self.DEFAULT_REG_LAMBDA),
                    repeats=cfg.get("repeats", self.repeats),
                )

                for key, value in result.items():
                    record.models[model_name].setdefault(key, []).append(value)

        self.save_result(record.to_dict(), filename)
        return record.to_dict()

    def smoke(
        self,
        degree=None,
        k1=None,
        noise=None,
        n_theta=None,
        n_offset=None,
        N=None,
        num_test_lines=64,
        reg_lambda=1.0,
        crop_frac=None,
        use_train_as_test=False,
    ):
        """
        Quick visualization utility for inspecting normal / degenerate cases.
        """

        if degree is None:
            degree = self.DEFAULT_DEGREE
        if k1 is None:
            k1 = self.DEFAULT_K1
        if noise is None:
            noise = self.DEFAULT_NOISE
        if n_theta is None:
            n_theta = self.DEFAULT_TRAIN_N_THETA
        if n_offset is None:
            n_offset = self.DEFAULT_TRAIN_N_OFFSET
        if N is None:
            N = self.DEFAULT_N

        train_lines = self.gen_uniform_lines(n_theta=n_theta, n_offset=n_offset, N=N)
        # train_lines = self.gen_uniform_lines_rho_range(rho_min_frac=1, rho_max_frac=1.25)
        import matplotlib.pyplot as plt
        for line in train_lines:
            plt.plot(line[:, 0], line[:, 1])
        plt.show()
        _, train_dists = self.distort_lines(
            train_lines,
            k1=k1,
            pos_shift=True,
            noise=noise,
            crop_frac=crop_frac,
        )

        test_lines = self.gen_random_lines(num_test_lines, N=200)
        _, test_dists = self.distort_lines(
            test_lines,
            k1=k1,
            pos_shift=True,
            noise=noise,
        )

        if use_train_as_test:
            test_dists = train_dists

        print(
            f"[smoke] degree={degree}, k1={k1}, noise={noise}, "
            f"n_theta={n_theta}, n_offset={n_offset}, N={N}, crop_frac={crop_frac}"
        )

        for name in self.model_factories.keys():
            model = self.create_model(name, deg=degree)
            t1  = time.perf_counter()
            model.estimate(train_dists, reg_lambda)
            t2 = time.perf_counter()
            print(f"Model {name} estimation time: {t2 - t1:.3f} s")

            refs = getattr(model, "refline_idxs", [])
            corrected_lines = []
            nse_list = []

            for line_d in test_dists:
                line_dc = model.undistort(line_d)
                corrected_lines.append(line_dc)
                nse_list.append(straightness(line_dc))

            avg_nse = float(np.mean(nse_list))
            print(f"Model: {name}, RMSE/NSE: {avg_nse:.6e}")

            self.visualize(corrected_lines, refs=refs)

    
    def visualize(self, lines, refs=None):
        refs = refs or []
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 6))
        for i, line in enumerate(lines):
            if i in refs:
                plt.plot(line[:, 0], line[:, 1], color="red", linewidth=2)
            else:
                plt.plot(line[:, 0], line[:, 1], color="blue", linewidth=1)
        plt.axis("equal")
        plt.tight_layout()
        plt.show()
    # -----------------------------
    # Experiment cases
    # -----------------------------
    def case_degree(self):
        degrees = list(range(2, 11))

        base_train_lines = self.gen_uniform_lines()
        def config_builder(deg):
            return {
                "degree": int(deg),
                "train_builder": lambda trial_idx: self.distort_lines(base_train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="degree",
            x_values=degrees,
            x_label="Polynomial Degree",
            config_builder=config_builder,
            filename="case_degree.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_k(self):
        ks = np.linspace(0.0, 0.2, 20).tolist()
        base_train_lines = self.gen_uniform_lines()

        def config_builder(k):
            return {
                "train_builder": lambda trial_idx: self.distort_lines(base_train_lines, k1=float(k))[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines(), k1=float(k))[1],
            }

        return self.run_experiment(
            exp_name="distortion_level",
            x_values=ks,
            x_label="Radial distortion $k_1$",
            config_builder=config_builder,
            filename="case_k.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "N": self.DEFAULT_N,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_noise(self):
        noise_levels = np.linspace(0.0, 5.0, 10).tolist()
        base_train_lines = self.gen_uniform_lines()

        def config_builder(noise):
            return {
                "train_builder": lambda trial_idx: self.distort_lines(base_train_lines, noise=float(noise))[1],
                "test_builder": lambda trial_idx: self.distort_lines(
                    self.gen_random_lines(), noise=self.DEFAULT_NOISE,
                )[1],
            }

        return self.run_experiment(
            exp_name="noise",
            x_values=noise_levels,
            x_label="Training noise amplitude (pixels)",
            config_builder=config_builder,
            filename="case_noise.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_crop(self):
        crop_fracs = np.linspace(1.0, 0.2, 10).tolist()
        base_train_lines = self.gen_uniform_lines()

        def config_builder(crop):
            return {
                "train_builder": lambda trial_idx: self.distort_lines(base_train_lines, crop_frac=float(crop))[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="crop",
            x_values=crop_fracs,
            x_label="Crop fraction",
            config_builder=config_builder,
            filename="case_crop.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_sparsity_p(self):
        ns = [20, 50, 100, 200, 400, 800]

        def config_builder(n):
            train_lines = self.gen_uniform_lines(N=int(n))
            return {
                "train_builder": lambda trial_idx: self.distort_lines(train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="point_sparsity",
            x_values=ns,
            x_label="Points per line",
            config_builder=config_builder,
            filename="case_sparsity_p.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_outlier(self):
        outlier_ratios = np.linspace(0.0, 0.4, 9).tolist()
        base_train_lines = self.gen_uniform_lines()

        def config_builder(ratio):
            return {
                "train_builder": lambda trial_idx: self.add_nonstraight_outliers(
                    self.distort_lines(base_train_lines)[1],
                    outlier_ratio=float(ratio),
                    amplitude=10.0,
                ),
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="outlier_ratio",
            x_values=outlier_ratios,
            x_label="Outlier ratio",
            config_builder=config_builder,
            filename="case_outlier.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "n_offset": self.DEFAULT_TRAIN_N_OFFSET,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "outlier_type": "curved_line_replacement",
            },
        )

    def gen_direction_sparsity_lines(self, n_theta):
        total_lines = self.DEFAULT_TRAIN_N_THETA * self.DEFAULT_TRAIN_N_OFFSET
        n_offset = max(1, int(np.ceil(total_lines / n_theta)))
        return self.gen_uniform_lines(n_theta=n_theta, n_offset=n_offset)[:total_lines]

    def case_sparsity_theta(self):
        n_thetas = list(range(2, 9))
        total_lines = self.DEFAULT_TRAIN_N_THETA * self.DEFAULT_TRAIN_N_OFFSET

        def config_builder(n_theta):
            train_lines = self.gen_direction_sparsity_lines(int(n_theta))

            return {
                "train_builder": lambda trial_idx: self.distort_lines(train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="direction_sparsity",
            x_values=n_thetas,
            x_label="Number of line directions",
            config_builder=config_builder,
            filename="case_sparsity_theta.json",
            meta={
                "train_setup": {
                    "total_lines": total_lines,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def case_sparsity_l(self):
        n_offsets = list(range(2, 9))

        x_values = [
            len(self.gen_uniform_lines(n_theta=self.DEFAULT_TRAIN_N_THETA, n_offset=n_offset))
            for n_offset in n_offsets
        ]

        mapping = dict(zip(x_values, n_offsets))

        def config_builder(num_lines):
            n_offset = mapping[int(num_lines)]
            train_lines = self.gen_uniform_lines(n_theta=self.DEFAULT_TRAIN_N_THETA, n_offset=n_offset)
            return {
                "train_builder": lambda trial_idx: self.distort_lines(train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="line_count",
            x_values=x_values,
            x_label="Number of lines",
            config_builder=config_builder,
            filename="case_sparsity_l.json",
            meta={
                "train_setup": {
                    "n_theta": self.DEFAULT_TRAIN_N_THETA,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

    def gen_uniform_lines_rho_range(
        self,
        n_theta=None,
        n_offset=None,
        N=None,
        rho_min_frac=0.0,
        rho_max_frac=1.0,
        rho_bias=0.0,
    ):
        """
        Generate uniformly distributed lines with controlled rho range.

        Args:
            rho_min_frac: lower bound of |rho| / rho_max, in [0, 1]
            rho_max_frac: upper bound of |rho| / rho_max, in [0, 1]
            rho_bias: shift of normalized rho range toward positive side, in [-1, 1].
                    0 means symmetric distribution.
        """
        if n_theta is None:
            n_theta = self.DEFAULT_TRAIN_N_THETA
        if n_offset is None:
            n_offset = self.DEFAULT_TRAIN_N_OFFSET
        if N is None:
            N = self.DEFAULT_N

        R = self.camera.range_i / 2
        lines = []
        thetas = np.linspace(0, np.pi, n_theta, endpoint=False)

        rho_min_frac = float(rho_min_frac)
        rho_max_frac = float(rho_max_frac)
        rho_bias = float(rho_bias)

        for theta in thetas:
            c_max = R * (abs(np.cos(theta)) + abs(np.sin(theta)))

            # symmetric normalized interval first
            c_low = -rho_max_frac * c_max
            c_high = rho_max_frac * c_max

            # optionally exclude center region
            if rho_min_frac > 0:
                neg_offsets = np.linspace(c_low, -rho_min_frac * c_max, max(1, n_offset // 2))
                pos_offsets = np.linspace(rho_min_frac * c_max, c_high, n_offset - len(neg_offsets))
                offsets = np.concatenate([neg_offsets, pos_offsets])
            else:
                offsets = np.linspace(c_low, c_high, n_offset)

            # apply bias toward positive rho
            if rho_bias != 0:
                shift = rho_bias * c_max * (1.0 - rho_max_frac)
                offsets = offsets + shift
                offsets = np.clip(offsets, -c_max, c_max)

            for c in offsets:
                line = gen_norm_line(theta, c, R * 2, N)
                if len(line) > 0:
                    lines.append(line)

        return lines
    

    def case_rho_position(self):
        rho_bands = [
            (0.0, 0.01),
            (0.01, 0.2),
            (0.2, 0.40),
            (0.40, 0.6),
            (0.6, 0.8),
        ]
        x_values = list(range(len(rho_bands)))

        fixed_n_theta = self.DEFAULT_TRAIN_N_THETA
        fixed_n_offset = self.DEFAULT_TRAIN_N_OFFSET

        def config_builder(idx):
            rho_min_frac, rho_max_frac = rho_bands[int(idx)]

            train_lines = self.gen_uniform_lines_rho_range(
                n_theta=fixed_n_theta,
                n_offset=fixed_n_offset,
                N=self.DEFAULT_N,
                rho_min_frac=rho_min_frac,
                rho_max_frac=rho_max_frac,
                rho_bias=0.0,
            )

            return {
                "train_builder": lambda trial_idx: self.distort_lines(train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="rho_position",
            x_values=x_values,
            x_label="Radial line position",
            config_builder=config_builder,
            filename="case_rho_position.json",
            meta={
                "x_tick_labels": [
                    "near-center",
                    "inner",
                    "mid",
                    "outer",
                    "near-boundary",
                ],
                "train_setup": {
                    "n_theta": fixed_n_theta,
                    "n_offset": fixed_n_offset,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )
    
    def gen_biased_lines(self, n_theta=None, n_offset=None, N=None, rho_bias=0.0):
        if n_theta is None:
            n_theta = self.DEFAULT_TRAIN_N_THETA
        if n_offset is None:
            n_offset = self.DEFAULT_TRAIN_N_OFFSET
        if N is None:
            N = self.DEFAULT_N

        R = self.camera.range_i / 2
        lines = []
        thetas = np.linspace(0, np.pi, n_theta, endpoint=False)

        for theta in thetas:
            c_max = R * (abs(np.cos(theta)) + abs(np.sin(theta)))

            c_low = -(1.0 - rho_bias) * c_max
            c_high = c_max
            offsets = np.linspace(c_low, c_high, n_offset)

            for c in offsets:
                line = gen_norm_line(theta, c, R * 2, N)
                if len(line) > 0:
                    lines.append(line)

        return lines
    
    def case_rho_bias(self):
        bias_levels = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

        fixed_n_theta = self.DEFAULT_TRAIN_N_THETA
        fixed_n_offset = self.DEFAULT_TRAIN_N_OFFSET

        def config_builder(bias):
            train_lines = self.gen_biased_lines(
                n_theta=fixed_n_theta,
                n_offset=fixed_n_offset,
                N=self.DEFAULT_N,
                rho_bias=float(bias),
            )

            return {
                "train_builder": lambda trial_idx: self.distort_lines(train_lines)[1],
                "test_builder": lambda trial_idx: self.distort_lines(self.gen_random_lines())[1],
            }

        return self.run_experiment(
            exp_name="rho_bias",
            x_values=bias_levels,
            x_label="Positive spatial bias",
            config_builder=config_builder,
            filename="case_rho_bias.json",
            meta={
                "train_setup": {
                    "n_theta": fixed_n_theta,
                    "n_offset": fixed_n_offset,
                    "N": self.DEFAULT_N,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
                "test_setup": {
                    "num_lines": self.DEFAULT_TEST_NUM_LINES,
                    "N": 200,
                    "k1": self.DEFAULT_K1,
                    "noise": self.DEFAULT_NOISE,
                },
            },
        )

if __name__ == "__main__":
    test = LineDCTest(out_dir="outputs/results/line_dc", repeats=5)

    test.smoke(
        N=800,
        noise=0.6,
        reg_lambda=0.0
    )

    # test.case_degree()
    # test.case_k()
    # test.case_noise()
    # test.case_crop()
    # test.case_sparsity_p()
    # test.case_outlier()

    # test.case_sparsity_theta()
    # test.case_sparsity_l()
    # test.case_rho_position()
    # test.case_rho_bias()
