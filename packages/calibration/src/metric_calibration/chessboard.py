"""Chessboard detection and reference-coordinate construction."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


class ChessboardDetectionError(RuntimeError):
    """Raised when the requested chessboard cannot be detected."""


def _as_gray(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("image must be grayscale, BGR, or BGRA")

    if gray.dtype == np.uint8:
        return gray
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def find_chessboard_corners(
    image: NDArray[np.generic],
    board_size: tuple[int, int],
) -> NDArray[np.float64]:
    """Return subpixel inner-corner coordinates in OpenCV row-major order.

    ``board_size`` is ``(columns, rows)`` of inner corners.
    """
    columns, rows = board_size
    if columns < 2 or rows < 2:
        raise ValueError("board_size must contain at least 2 columns and 2 rows")

    gray = _as_gray(np.asarray(image))
    found = False
    corners = None

    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, board_size, flags=flags)

    if not found:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, board_size, flags=flags)
        if found:
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                50,
                1e-4,
            )
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    if not found or corners is None:
        raise ChessboardDetectionError(
            f"could not detect a {columns}x{rows} inner-corner chessboard"
        )
    return corners.reshape(-1, 2).astype(np.float64)


def create_reference_coordinates(
    board_size: tuple[int, int],
    square_size: float = 1.0,
) -> NDArray[np.float64]:
    """Create metric chessboard coordinates matching OpenCV corner order."""
    columns, rows = board_size
    if columns < 2 or rows < 2:
        raise ValueError("board_size must contain at least 2 columns and 2 rows")
    if not np.isfinite(square_size) or square_size <= 0:
        raise ValueError("square_size must be a finite positive number")

    x, y = np.meshgrid(np.arange(columns), np.arange(rows), indexing="xy")
    return np.column_stack((x.ravel(), y.ravel())).astype(np.float64) * square_size

