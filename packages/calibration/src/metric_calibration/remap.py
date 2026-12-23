"""End-to-end chessboard calibration and forward image remapping."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .chessboard import create_reference_coordinates, find_chessboard_corners
from .models import PointMapping, PolynomialMapping, RationalFunctionMapping, _powers


@dataclass(frozen=True)
class MetricCalibration:
    model: PointMapping
    homography_reference_to_image: NDArray[np.float64]
    image_corners: NDArray[np.float64]
    reference_corners: NDArray[np.float64]
    board_size: tuple[int, int]
    square_size: float
    model_name: str
    degree: int
    image_size: tuple[int, int]

    @property
    def corner_rmse(self) -> float:
        reference = self.model.transform(self.image_corners)
        error = reference - self.reference_corners
        return float(np.sqrt(np.mean(np.sum(error * error, axis=1))))

    def save(self, path: str | Path) -> None:
        """Persist this calibration as a compressed, pickle-free NPZ file."""
        save_calibration(self, path)


@dataclass(frozen=True)
class RemapResult:
    image: NDArray[np.generic]
    calibration: MetricCalibration
    coverage: NDArray[np.bool_]

    @property
    def corner_rmse(self) -> float:
        return self.calibration.corner_rmse


def _load_image(image: NDArray[np.generic] | str | Path) -> NDArray[np.generic]:
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if loaded is None:
            raise FileNotFoundError(f"could not read image: {image}")
        return loaded
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("image must have shape (H, W) or (H, W, C)")
    return array


def _make_model(name: str, degree: int) -> PointMapping:
    normalized_name = name.lower()
    if normalized_name == "pm":
        return PolynomialMapping(degree=degree)
    if normalized_name == "rfm":
        return RationalFunctionMapping(degree=degree)
    raise ValueError("model must be 'pm' or 'rfm'")


def calibrate(
    image: NDArray[np.generic] | str | Path,
    board_size: tuple[int, int],
    square_size: float = 1.0,
    model: Literal["pm", "rfm"] = "rfm",
    degree: int = 3,
) -> MetricCalibration:
    """Estimate image-to-grid PM/RFM and a rough grid-to-image homography."""
    image_array = _load_image(image)
    image_corners = find_chessboard_corners(image_array, board_size)
    reference_corners = create_reference_coordinates(board_size, square_size)

    mapping = _make_model(model, degree)
    mapping.fit(image_corners, reference_corners)

    homography, _ = cv2.findHomography(reference_corners, image_corners, method=0)
    if homography is None or not np.isfinite(homography).all():
        raise RuntimeError("could not estimate reference-to-image homography")
    homography = homography.astype(np.float64)
    homography /= homography[2, 2]

    return MetricCalibration(
        model=mapping,
        homography_reference_to_image=homography,
        image_corners=image_corners,
        reference_corners=reference_corners,
        board_size=board_size,
        square_size=square_size,
        model_name=model.lower(),
        degree=degree,
        image_size=(image_array.shape[1], image_array.shape[0]),
    )


def save_calibration(calibration: MetricCalibration, path: str | Path) -> None:
    """Save a PM/RFM calibration for later image remapping."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model = calibration.model
    if model.center_ is None or model.scale_ is None:
        raise RuntimeError("cannot save an unfitted mapping")
    metadata = {
        "format_version": 1,
        "model_name": calibration.model_name,
        "degree": calibration.degree,
        "board_size": list(calibration.board_size),
        "square_size": calibration.square_size,
        "image_size": list(calibration.image_size),
    }
    arrays: dict[str, NDArray[np.generic] | str] = {
        "metadata": json.dumps(metadata),
        "homography_reference_to_image": calibration.homography_reference_to_image,
        "image_corners": calibration.image_corners,
        "reference_corners": calibration.reference_corners,
        "center": model.center_,
        "scale": model.scale_,
    }
    if isinstance(model, PolynomialMapping):
        if model.coefficients_ is None:
            raise RuntimeError("cannot save an unfitted PM mapping")
        arrays["coefficients"] = model.coefficients_
    elif isinstance(model, RationalFunctionMapping):
        if (
            model.numerator_x_ is None
            or model.numerator_y_ is None
            or model.denominator_ is None
        ):
            raise RuntimeError("cannot save an unfitted RFM mapping")
        arrays["numerator_x"] = model.numerator_x_
        arrays["numerator_y"] = model.numerator_y_
        arrays["denominator"] = model.denominator_
        metadata["denominator_epsilon"] = model.denominator_epsilon
    else:
        raise TypeError(f"unsupported mapping type: {type(model).__name__}")
    arrays["metadata"] = json.dumps(metadata)

    with destination.open("wb") as file:
        np.savez_compressed(file, **arrays)


def load_calibration(path: str | Path) -> MetricCalibration:
    """Load a calibration previously written by :func:`save_calibration`."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("format_version") != 1:
            raise ValueError("unsupported calibration format version")

        model_name = str(metadata["model_name"])
        degree = int(metadata["degree"])
        model = _make_model(model_name, degree)
        model.center_ = np.asarray(archive["center"], dtype=np.float64)
        model.scale_ = np.asarray(archive["scale"], dtype=np.float64)
        model.powers_ = _powers(degree)
        if isinstance(model, PolynomialMapping):
            model.coefficients_ = np.asarray(archive["coefficients"], dtype=np.float64)
        elif isinstance(model, RationalFunctionMapping):
            model.numerator_x_ = np.asarray(archive["numerator_x"], dtype=np.float64)
            model.numerator_y_ = np.asarray(archive["numerator_y"], dtype=np.float64)
            model.denominator_ = np.asarray(archive["denominator"], dtype=np.float64)
            model.denominator_epsilon = float(
                metadata.get("denominator_epsilon", model.denominator_epsilon)
            )

        return MetricCalibration(
            model=model,
            homography_reference_to_image=np.asarray(
                archive["homography_reference_to_image"], dtype=np.float64
            ),
            image_corners=np.asarray(archive["image_corners"], dtype=np.float64),
            reference_corners=np.asarray(archive["reference_corners"], dtype=np.float64),
            board_size=tuple(int(value) for value in metadata["board_size"]),
            square_size=float(metadata["square_size"]),
            model_name=model_name,
            degree=degree,
            image_size=tuple(int(value) for value in metadata["image_size"]),
        )


def _project_homography(
    points: NDArray[np.float64], homography: NDArray[np.float64]
) -> NDArray[np.float64]:
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    projected = homogeneous @ homography.T
    denominator = projected[:, 2]
    valid = np.abs(denominator) > np.finfo(np.float64).eps
    output = np.full((len(points), 2), np.nan, dtype=np.float64)
    output[valid] = projected[valid, :2] / denominator[valid, None]
    return output


def map_distorted_to_corrected(
    source_points: NDArray[np.float64], calibration: MetricCalibration
) -> NDArray[np.float64]:
    """Map distorted image points to decimal coordinates in the rough image."""
    source_points = np.asarray(source_points, dtype=np.float64)
    if source_points.ndim != 2 or source_points.shape[1] != 2:
        raise ValueError("source_points must have shape (N, 2)")
    reference_points = calibration.model.transform(source_points)
    return _project_homography(
        reference_points, calibration.homography_reference_to_image
    )


def remap_forward(
    image: NDArray[np.generic] | str | Path,
    calibration: MetricCalibration,
    *,
    fill_value: int | float = 0,
    chunk_rows: int = 256,
) -> tuple[NDArray[np.generic], NDArray[np.bool_]]:
    """Forward-splat every source pixel into the rough undistorted image.

    Multiple source pixels landing at one output pixel are averaged. Pixels
    receiving no sample are set to ``fill_value``. The returned coverage mask
    identifies pixels that received at least one sample.
    """
    source = _load_image(image)
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    height, width = source.shape[:2]
    if (width, height) != calibration.image_size:
        raise ValueError(
            "image size does not match calibration: "
            f"expected {calibration.image_size}, received {(width, height)}"
        )
    channels = 1 if source.ndim == 2 else source.shape[2]
    sums = np.zeros((height * width, channels), dtype=np.float64)
    counts = np.zeros(height * width, dtype=np.int64)

    x = np.arange(width, dtype=np.float64)
    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        y = np.arange(row_start, row_stop, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
        source_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))

        rough_points = map_distorted_to_corrected(source_points, calibration)
        finite = np.isfinite(rough_points).all(axis=1)
        destination = np.zeros_like(rough_points, dtype=np.int64)
        destination[finite] = np.rint(rough_points[finite]).astype(np.int64)
        valid = (
            finite
            & (destination[:, 0] >= 0)
            & (destination[:, 0] < width)
            & (destination[:, 1] >= 0)
            & (destination[:, 1] < height)
        )
        destination_index = destination[valid, 1] * width + destination[valid, 0]
        values = source[row_start:row_stop].reshape(-1, channels)[valid]
        np.add.at(sums, destination_index, values)
        np.add.at(counts, destination_index, 1)

    covered = counts > 0
    output = np.full((height * width, channels), fill_value, dtype=np.float64)
    output[covered] = sums[covered] / counts[covered, None]

    if np.issubdtype(source.dtype, np.integer):
        limits = np.iinfo(source.dtype)
        output = np.clip(np.rint(output), limits.min, limits.max)
    output = output.astype(source.dtype).reshape((height, width, channels))
    if source.ndim == 2:
        output = output[..., 0]
    return output, covered.reshape(height, width)


def calibrate_and_remap(
    image: NDArray[np.generic] | str | Path,
    board_size: tuple[int, int],
    square_size: float = 1.0,
    model: Literal["pm", "rfm"] = "rfm",
    degree: int = 3,
    *,
    fill_value: int | float = 0,
    chunk_rows: int = 256,
) -> RemapResult:
    """Run chessboard detection, mapping estimation, and forward remapping."""
    image_array = _load_image(image)
    calibration = calibrate(
        image_array,
        board_size=board_size,
        square_size=square_size,
        model=model,
        degree=degree,
    )
    remapped, coverage = remap_forward(
        image_array,
        calibration,
        fill_value=fill_value,
        chunk_rows=chunk_rows,
    )
    return RemapResult(remapped, calibration, coverage)

