"""Two-dimensional polynomial and rational-function mappings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class PointMapping(Protocol):
    def fit(self, source: ArrayLike, target: ArrayLike) -> "PointMapping": ...
    def transform(self, points: ArrayLike) -> NDArray[np.float64]: ...


def _points(value: ArrayLike, name: str) -> NDArray[np.float64]:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2)")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains non-finite values")
    return points


def _powers(degree: int) -> tuple[tuple[int, int], ...]:
    if degree < 1:
        raise ValueError("degree must be at least 1")
    # 1, x, y, x^2, xy, y^2, ...
    return tuple(
        (x_power, total - x_power)
        for total in range(degree + 1)
        for x_power in range(total, -1, -1)
    )


def _features(
    normalized_points: NDArray[np.float64],
    powers: tuple[tuple[int, int], ...],
) -> NDArray[np.float64]:
    x = normalized_points[:, 0]
    y = normalized_points[:, 1]
    return np.column_stack([x**px * y**py for px, py in powers])


@dataclass
class _NormalizedMapping:
    degree: int = 3
    center_: NDArray[np.float64] | None = field(default=None, init=False, repr=False)
    scale_: NDArray[np.float64] | None = field(default=None, init=False, repr=False)
    powers_: tuple[tuple[int, int], ...] = field(default=(), init=False, repr=False)

    def _fit_features(self, source: NDArray[np.float64]) -> NDArray[np.float64]:
        self.powers_ = _powers(self.degree)
        self.center_ = source.mean(axis=0)
        self.scale_ = source.std(axis=0)
        self.scale_[self.scale_ < np.finfo(np.float64).eps] = 1.0
        return _features((source - self.center_) / self.scale_, self.powers_)

    def _transform_features(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.center_ is None or self.scale_ is None or not self.powers_:
            raise RuntimeError("mapping has not been fitted")
        return _features((points - self.center_) / self.scale_, self.powers_)


@dataclass
class PolynomialMapping(_NormalizedMapping):
    """General 2D polynomial map fitted by linear least squares."""

    coefficients_: NDArray[np.float64] | None = field(default=None, init=False)

    def fit(self, source: ArrayLike, target: ArrayLike) -> "PolynomialMapping":
        source_points = _points(source, "source")
        target_points = _points(target, "target")
        if source_points.shape != target_points.shape:
            raise ValueError("source and target must have the same shape")

        design = self._fit_features(source_points)
        if len(source_points) < design.shape[1]:
            raise ValueError(
                f"degree {self.degree} needs at least {design.shape[1]} correspondences"
            )
        self.coefficients_ = np.linalg.lstsq(design, target_points, rcond=None)[0]
        return self

    def transform(self, points: ArrayLike) -> NDArray[np.float64]:
        if self.coefficients_ is None:
            raise RuntimeError("mapping has not been fitted")
        return self._transform_features(_points(points, "points")) @ self.coefficients_


@dataclass
class RationalFunctionMapping(_NormalizedMapping):
    """Two polynomial numerators sharing one polynomial denominator.

    The denominator constant is fixed to one, removing the global scale
    ambiguity and allowing all remaining coefficients to be estimated by
    linear least squares.
    """

    numerator_x_: NDArray[np.float64] | None = field(default=None, init=False)
    numerator_y_: NDArray[np.float64] | None = field(default=None, init=False)
    denominator_: NDArray[np.float64] | None = field(default=None, init=False)
    denominator_epsilon: float = 1e-10

    def fit(self, source: ArrayLike, target: ArrayLike) -> "RationalFunctionMapping":
        source_points = _points(source, "source")
        target_points = _points(target, "target")
        if source_points.shape != target_points.shape:
            raise ValueError("source and target must have the same shape")

        phi = self._fit_features(source_points)
        phi_den = phi[:, 1:]
        feature_count = phi.shape[1]
        parameter_count = 2 * feature_count + phi_den.shape[1]
        if 2 * len(source_points) < parameter_count:
            minimum = (parameter_count + 1) // 2
            raise ValueError(
                f"degree {self.degree} RFM needs at least {minimum} correspondences"
            )

        zeros = np.zeros_like(phi)
        row_x = np.column_stack((phi, zeros, -target_points[:, :1] * phi_den))
        row_y = np.column_stack((zeros, phi, -target_points[:, 1:] * phi_den))
        design = np.vstack((row_x, row_y))
        values = np.concatenate((target_points[:, 0], target_points[:, 1]))
        coefficients = np.linalg.lstsq(design, values, rcond=None)[0]

        self.numerator_x_ = coefficients[:feature_count]
        self.numerator_y_ = coefficients[feature_count : 2 * feature_count]
        self.denominator_ = coefficients[2 * feature_count :]
        return self

    def transform(self, points: ArrayLike) -> NDArray[np.float64]:
        if (
            self.numerator_x_ is None
            or self.numerator_y_ is None
            or self.denominator_ is None
        ):
            raise RuntimeError("mapping has not been fitted")

        phi = self._transform_features(_points(points, "points"))
        denominator = 1.0 + phi[:, 1:] @ self.denominator_
        if np.any(np.abs(denominator) <= self.denominator_epsilon):
            raise FloatingPointError("RFM denominator is zero or numerically unstable")
        return np.column_stack(
            (phi @ self.numerator_x_ / denominator, phi @ self.numerator_y_ / denominator)
        )

