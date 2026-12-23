"""Direct polynomial and rational correction from straight-line samples."""

from itertools import combinations
from numbers import Integral

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from sklearn.preprocessing import StandardScaler


class StraightnessCorrection:
    """Fit a direct correction map with four fixed reference endpoints."""

    def __init__(self, degree, model="rfm", *, center=(0.0, 0.0), scale=1.0):
        if not isinstance(degree, Integral) or degree < 2:
            raise ValueError("degree must be an integer greater than or equal to 2")
        if model not in ("rfm", "pm"):
            raise ValueError("model must be 'rfm' or 'pm'")
        center = np.asarray(center, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("center must contain two finite coordinates")
        if scale.ndim != 0 or not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be a finite positive scalar")
        self.center = center.copy()
        self.scale = float(scale)
        self.degree = degree
        self.model = model
        self.powers = [(d - j, j) for d in range(degree + 1) for j in range(d + 1)]
        self.coefficients_ = None

    def _features(self, points):
        x, y = points.T
        return np.column_stack([x**i * y**j for i, j in self.powers])

    def _standardized_features(self, points, scaler):
        raw = self._features(points)
        return np.column_stack((raw[:, 0], scaler.transform(raw[:, 1:])))

    @staticmethod
    def _denominator_features(features, scaler):
        # Shift the standardized basis back to zero at the coordinate origin.
        return features[:, 1:] + scaler.mean_ / scaler.scale_

    def _evaluate(self, features, coefficients, scaler):
        m = len(self.powers)
        uv = features @ coefficients[:2 * m].reshape(2, m).T
        if self.model == "rfm":
            denominator = 1 + self._denominator_features(features, scaler) @ coefficients[2 * m:]
            if np.any(np.abs(denominator) < 1e-12):
                raise ValueError("RFM denominator is near zero at a queried point")
            uv /= denominator[:, None]
        return uv

    def fit(self, lines, reference_lines=(0, 1), *, max_nfev=None,
            endpoint_weight=None):
        """Fit ordered (N, 2) arrays with hard or soft endpoint anchors.

        By default the first and last samples of each reference are pinned.
        A positive endpoint_weight instead penalizes their squared motion.
        Input samples use original coordinates. The RFM denominator is
        normalized at the configured center.
        """
        return self._fit(lines, reference_lines, max_nfev=max_nfev,
                         endpoint_weight=endpoint_weight, joint=False)

    def _fit(self, lines, reference_lines, *, max_nfev, endpoint_weight, joint, observer=None,
             denominator_weight=0.0, reference_targets=None, geometric=False):
        if endpoint_weight is not None and (
            not np.isfinite(endpoint_weight) or endpoint_weight < 0
            or (not joint and endpoint_weight == 0)
        ):
            raise ValueError("endpoint_weight must be finite and nonnegative for joint fitting")
        lines = [(np.asarray(line, dtype=float) - self.center) / self.scale
                 for line in lines]

        first, second = reference_lines
        if first == second or not all(0 <= k < len(lines) for k in (first, second)):
            raise ValueError("reference_lines must select two distinct lines")
        endpoints = np.vstack([lines[k][[0, -1]] for k in (first, second)])
        targets = endpoints
        if reference_targets is not None:
            targets = (np.asarray(reference_targets, dtype=float) - self.center) / self.scale
            if targets.shape != (4, 2) or not np.isfinite(targets).all():
                raise ValueError("reference_targets must contain four finite pixel positions")
            if np.any(np.linalg.norm(targets[1::2] - targets[::2], axis=1) == 0):
                raise ValueError("each reference chord must have distinct targets")
        frame = np.column_stack([endpoints, np.ones(4)])


        scaler = StandardScaler().fit(self._features(np.concatenate(lines))[:, 1:])
        features = [self._standardized_features(line, scaler) for line in lines]
        anchors = self._standardized_features(endpoints, scaler)
        m = len(self.powers)
        size = 2 * m + (m - 1 if self.model == "rfm" else 0)
        identity = np.zeros(size)
        identity[0], identity[m] = scaler.mean_[:2]
        identity[1], identity[m + 2] = scaler.scale_[:2]
        if endpoint_weight is None:
            constraints = np.zeros((8, size))
            constraints[:4, :m] = anchors
            constraints[4:, m:2 * m] = anchors
            if self.model == "rfm":
                denominator_anchors = self._denominator_features(anchors, scaler)
                constraints[:4, 2 * m:] = -endpoints[:, :1] * denominator_anchors
                constraints[4:, 2 * m:] = -endpoints[:, 1:] * denominator_anchors
            basis = null_space(constraints)

            def unpack(z):
                return identity + basis @ z

            initial = np.zeros(basis.shape[1])
        else:
            def unpack(z):
                return z

            initial = identity
            endpoint_scale = np.sqrt(endpoint_weight)

        fixed = {}
        for i, k in enumerate((first, second)):
            a, b = targets[2*i:2*i+2]
            dx, dy = b - a
            normal = np.array([-dy, dx]) / np.hypot(dx, dy)
            fixed[k] = normal, normal @ a

        coefficient_count = initial.size
        free_indices = {k: i for i, k in enumerate(
            k for k in range(len(lines)) if k not in fixed
        )}
        if joint:
            line_initial = []
            for k in free_indices:
                centroid = lines[k].mean(axis=0)
                centered = lines[k] - centroid
                normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
                line_initial.extend((np.arctan2(normal[1], normal[0]), normal @ centroid))
            initial = np.concatenate((initial, line_initial))
            design = np.vstack([*features, anchors])
            psi = self._denominator_features(design, scaler) if self.model == "rfm" else None
            penalty_scale = np.sqrt(denominator_weight) / scaler.scale_
            line_ids = np.repeat(np.arange(len(lines)), [len(phi) for phi in features])
            free = np.asarray(list(free_indices), dtype=int)

        def residual(z):
            coefficients = unpack(z[:coefficient_count])
            line_params = z[coefficient_count:].reshape(-1, 2)
            if joint:
                pq = design @ coefficients[:2*m].reshape(2, m).T
                d = np.ones(len(design)) if psi is None else 1 + psi @ coefficients[2*m:]
                normals = np.empty((len(lines), 2))
                offsets = np.empty(len(lines))
                for k, (normal, offset) in fixed.items():
                    normals[k], offsets[k] = normal, offset
                theta, offsets_free = line_params.T
                normals[free] = np.column_stack((np.cos(theta), np.sin(theta)))
                offsets[free] = offsets_free
                # Homogeneous line incidence and endpoint matches; no division by D.
                incidence = np.einsum("ij,ij->i", pq[:-4], normals[line_ids])
                incidence -= offsets[line_ids] * d[:-4]
                motion = pq[-4:] - targets * d[-4:, None]
                if geometric:
                    if np.any(np.abs(d) < 1e-12):
                        raise ValueError("geometric residual encountered a near-zero denominator")
                    incidence /= d[:-4]
                    motion /= d[-4:, None]
                errors = [incidence, endpoint_scale * motion.ravel()]
                if denominator_weight:
                    errors.append(penalty_scale * coefficients[2*m:])
                return np.concatenate(errors)
            errors = []
            for k, phi in enumerate(features):
                uv = self._evaluate(phi, coefficients, scaler)
                if k in fixed:
                    normal, offset = fixed[k]
                    errors.append(uv @ normal - offset)
                else:
                    # Eliminate free line parameters by orthogonal line fitting.
                    centered = uv - uv.mean(axis=0)
                    normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
                    pivot = np.argmax(np.abs(normal))
                    errors.append(centered @ (normal * np.sign(normal[pivot])))
            if endpoint_weight is not None:
                motion = self._evaluate(anchors, coefficients, scaler) - endpoints
                errors.append(endpoint_scale * motion.ravel())
            return np.concatenate(errors)

        options = {}
        if observer is not None:
            def callback(intermediate_result):
                observer("iteration", intermediate_result, scaler)
            from scipy.optimize import OptimizeResult
            observer("initial", OptimizeResult(x=initial, fun=residual(initial), nfev=0), scaler)
            options.update(callback=callback, verbose=2)
        result = least_squares(residual, initial, max_nfev=max_nfev, **options)
        if observer is not None:
            observer("termination", result, scaler)
        if not result.success:
            raise RuntimeError(f"straightness fit failed: {result.message}")
        self.coefficients_ = unpack(result.x[:coefficient_count])
        self.feature_scaler_ = scaler
        if joint:
            self.line_params_ = np.empty((len(lines), 2))
            for k, (normal, offset) in fixed.items():
                self.line_params_[k] = np.arctan2(normal[1], normal[0]), offset
            for k, i in free_indices.items():
                self.line_params_[k] = result.x[coefficient_count + 2*i:
                                                coefficient_count + 2*i + 2]
        self.result_ = result
        return self

    def correct(self, points):
        """Map an (N, 2) array into the endpoint-anchored output frame."""
        if self.coefficients_ is None:
            raise RuntimeError("fit must be called before correct")
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("points must be a finite (N, 2) array")
        normalized = (points - self.center) / self.scale
        features = self._standardized_features(normalized, self.feature_scaler_)
        corrected = self._evaluate(features, self.coefficients_, self.feature_scaler_)
        return corrected * self.scale + self.center


class NullspaceStraightnessCorrection(StraightnessCorrection):
    """Straightness correction with exact endpoint constraints."""

    def fit(self, lines, reference_lines=(0, 1), *, max_nfev=None):
        """Fit using only coefficient directions that preserve the endpoints."""
        return super().fit(lines, reference_lines, max_nfev=max_nfev)


class JointStraightnessCorrection(StraightnessCorrection):
    """Fit model coefficients and free lines jointly with soft endpoint anchors."""

    def fit(self, lines, reference_lines=(0, 1), *, max_nfev=None, endpoint_weight=1.0,
            observer=None, denominator_weight=0.0, reference_targets=None, geometric=False):
        """Fit algebraic residuals by default, or geometric residuals if requested."""
        if not np.isfinite(denominator_weight) or denominator_weight < 0:
            raise ValueError("denominator_weight must be finite and nonnegative")
        if denominator_weight and self.model != "rfm":
            raise ValueError("denominator regularization requires an RFM")
        if endpoint_weight is None:
            raise ValueError("joint fitting requires a nonnegative endpoint_weight")
        return self._fit(lines, reference_lines, max_nfev=max_nfev,
                         endpoint_weight=endpoint_weight, joint=True, observer=observer,
                         denominator_weight=denominator_weight, reference_targets=reference_targets,
                         geometric=geometric)
