"""Independent reverse-map estimation and interpolation-based image remapping."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import PointMapping, PolynomialMapping, RationalFunctionMapping


def _points(value: ArrayLike, name: str) -> NDArray[np.float64]:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2)")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains non-finite values")
    return points


def estimate_reverse_mapping(
    distorted_pixels: ArrayLike,
    distortion_free_pixels: ArrayLike,
    *,
    model: Literal["pm", "rfm"] = "rfm",
    degree: int = 3,
    scale_factor: float = 1.0,
    scale_center: ArrayLike | None = None,
) -> PointMapping:
    """Estimate scaled ``distortion_free_pixels -> distorted_pixels``.

    The correspondence source is intentionally unrestricted: it may come from
    metric chessboard calibration, straight-line constraints, simulation, or
    another distortion estimator. Scaling is applied around ``scale_center``;
    when omitted, the centroid of the distortion-free correspondences is used.
    A factor below one zooms out the corrected image and retains more FoV,
    while ``1.0`` leaves the correspondence coordinates unchanged.
    """
    distorted = _points(distorted_pixels, "distorted_pixels")
    distortion_free = _points(distortion_free_pixels, "distortion_free_pixels")
    if distorted.shape != distortion_free.shape:
        raise ValueError("the two correspondence arrays must have the same shape")
    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("scale_factor must be a finite positive number")
    if scale_center is None:
        center = distortion_free.mean(axis=0)
    else:
        center = np.asarray(scale_center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("scale_center must contain two finite coordinates")
    scaled_distortion_free = center + scale_factor * (distortion_free - center)

    if model == "pm":
        reverse: PointMapping = PolynomialMapping(degree=degree)
    elif model == "rfm":
        reverse = RationalFunctionMapping(degree=degree)
    else:
        raise ValueError("model must be 'pm' or 'rfm'")
    reverse.fit(scaled_distortion_free, distorted)
    return reverse


def remap_from_reverse(
    image: NDArray[np.generic],
    reverse_model: PointMapping,
    *,
    output_size: tuple[int, int] | None = None,
    interpolation: int = cv2.INTER_CUBIC,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: int | float | tuple[int | float, ...] = 0,
) -> tuple[NDArray[np.generic], NDArray[np.bool_]]:
    """Sample each integer distortion-free pixel from the distorted image.

    ``output_size`` is ``(width, height)`` and defaults to the source size.
    """
    source = np.asarray(image)
    if source.ndim not in (2, 3):
        raise ValueError("image must have shape (H, W) or (H, W, C)")
    source_height, source_width = source.shape[:2]
    width, height = output_size or (source_width, source_height)
    if width < 1 or height < 1:
        raise ValueError("output_size must contain positive dimensions")

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
        indexing="xy",
    )
    corrected_pixels = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    source_points = reverse_model.transform(corrected_pixels)
    map_x = source_points[:, 0].reshape(height, width).astype(np.float32)
    map_y = source_points[:, 1].reshape(height, width).astype(np.float32)
    coverage = (
        np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= 0)
        & (map_x <= source_width - 1)
        & (map_y >= 0)
        & (map_y <= source_height - 1)
    )
    remapped = cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=border_mode,
        borderValue=border_value,
    )
    return remapped, coverage
