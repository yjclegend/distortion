"""OpenCV stereo-camera calibration and rectification.

The primary workflow calibrates each camera independently and then estimates the
relative stereo pose while keeping the monocular intrinsics fixed.  This makes it
possible to compare alternative monocular calibration methods without allowing a
joint stereo optimization to hide their differences.

Run ``python -m calibration.stereo --help`` for the command-line interface.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def checkerboard_object_points(
    pattern_size: tuple[int, int], square_size: float
) -> np.ndarray:
    """Return checkerboard inner corners in the target coordinate system.

    ``pattern_size`` is ``(columns, rows)`` and ``square_size`` determines the
    unit of the reconstructed translation and depth (for example millimetres).
    """
    columns, rows = pattern_size
    if columns < 2 or rows < 2:
        raise ValueError("pattern_size must contain at least 2 columns and 2 rows")
    if square_size <= 0:
        raise ValueError("square_size must be positive")

    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    points[:, :2] *= square_size
    return points


def detect_checkerboard(
    image: np.ndarray, pattern_size: tuple[int, int]
) -> np.ndarray | None:
    """Detect subpixel checkerboard corners, returned as ``(N, 1, 2)``."""
    if image is None:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # The sector-based detector is generally more accurate and robust.  Fall
    # back to the classic detector for older OpenCV builds or difficult images.
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
        if found:
            return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return None

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        50,
        1e-4,
    )
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)


def pair_image_paths(
    left_directory: str | Path, right_directory: str | Path
) -> list[tuple[Path, Path]]:
    """Pair images in two directories by identical filename."""
    left_directory = Path(left_directory)
    right_directory = Path(right_directory)
    if not left_directory.is_dir() or not right_directory.is_dir():
        raise FileNotFoundError("Both left and right image directories must exist")

    left = {
        path.name: path
        for path in left_directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    right = {
        path.name: path
        for path in right_directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    names = sorted(left.keys() & right.keys())
    if not names:
        raise ValueError(
            "No image pairs have identical filenames in the left and right directories"
        )
    return [(left[name], right[name]) for name in names]


@dataclass
class StereoObservations:
    """Matched checkerboard observations from synchronized image pairs."""

    object_points: list[np.ndarray]
    left_points: list[np.ndarray]
    right_points: list[np.ndarray]
    image_size: tuple[int, int]
    filenames: list[str]


def collect_checkerboard_observations(
    pairs: Sequence[tuple[Path, Path]],
    pattern_size: tuple[int, int],
    square_size: float,
) -> StereoObservations:
    """Detect a checkerboard in both images of every usable pair."""
    template = checkerboard_object_points(pattern_size, square_size)
    object_points: list[np.ndarray] = []
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    filenames: list[str] = []
    image_size: tuple[int, int] | None = None

    for left_path, right_path in pairs:
        left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
        if left is None or right is None:
            print(f"skip unreadable pair: {left_path.name}")
            continue
        if left.shape[:2] != right.shape[:2]:
            raise ValueError(f"Image-size mismatch in pair {left_path.name}")

        current_size = (left.shape[1], left.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError(
                f"All calibration images must have one resolution; "
                f"{left_path.name} has {current_size}, expected {image_size}"
            )

        left_corners = detect_checkerboard(left, pattern_size)
        right_corners = detect_checkerboard(right, pattern_size)
        if left_corners is None or right_corners is None:
            print(f"skip pair without two complete detections: {left_path.name}")
            continue

        object_points.append(template.copy())
        left_points.append(left_corners)
        right_points.append(right_corners)
        filenames.append(left_path.name)
        print(f"accepted pair: {left_path.name}")

    if image_size is None:
        raise ValueError("No readable stereo image pairs were found")

    return StereoObservations(
        object_points=object_points,
        left_points=left_points,
        right_points=right_points,
        image_size=image_size,
        filenames=filenames,
    )


def symmetric_epipolar_error(
    fundamental: np.ndarray,
    left_points: Sequence[np.ndarray],
    right_points: Sequence[np.ndarray],
) -> float:
    """Mean symmetric point-to-epipolar-line distance in pixels.

    Inputs must be expressed in undistorted pixel coordinates belonging to the
    camera matrices from which ``fundamental`` was calculated.
    """
    distances: list[np.ndarray] = []
    for left, right in zip(left_points, right_points):
        left_xy = np.asarray(left, dtype=np.float64).reshape(-1, 2)
        right_xy = np.asarray(right, dtype=np.float64).reshape(-1, 2)
        left_h = np.column_stack((left_xy, np.ones(len(left_xy))))
        right_h = np.column_stack((right_xy, np.ones(len(right_xy))))

        right_lines = (fundamental @ left_h.T).T
        left_lines = (fundamental.T @ right_h.T).T
        right_denominator = np.linalg.norm(right_lines[:, :2], axis=1)
        left_denominator = np.linalg.norm(left_lines[:, :2], axis=1)
        valid = (right_denominator > 0) & (left_denominator > 0)
        if not np.any(valid):
            continue

        right_distance = np.abs(np.sum(right_lines * right_h, axis=1))
        left_distance = np.abs(np.sum(left_lines * left_h, axis=1))
        pair_distance = 0.5 * (
            right_distance[valid] / right_denominator[valid]
            + left_distance[valid] / left_denominator[valid]
        )
        distances.append(pair_distance)

    if not distances:
        return float("nan")
    return float(np.mean(np.concatenate(distances)))


@dataclass
class StereoCalibration:
    """Calibrated pinhole cameras, relative pose, and rectification transforms."""

    image_size: tuple[int, int]
    left_camera_matrix: np.ndarray
    left_distortion: np.ndarray
    right_camera_matrix: np.ndarray
    right_distortion: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    essential: np.ndarray
    fundamental: np.ndarray
    left_rectification: np.ndarray
    right_rectification: np.ndarray
    left_projection: np.ndarray
    right_projection: np.ndarray
    disparity_to_depth: np.ndarray
    left_roi: tuple[int, int, int, int]
    right_roi: tuple[int, int, int, int]
    left_rms: float
    right_rms: float
    stereo_rms: float
    epipolar_error: float
    square_size: float
    pattern_size: tuple[int, int]
    filenames: tuple[str, ...] = ()

    @property
    def baseline(self) -> float:
        """Distance between optical centres, in checkerboard square units."""
        return float(np.linalg.norm(self.translation))

    def rectification_maps(
        self, map_type: int = cv2.CV_32FC1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create OpenCV remapping arrays for both cameras."""
        left_x, left_y = cv2.initUndistortRectifyMap(
            self.left_camera_matrix,
            self.left_distortion,
            self.left_rectification,
            self.left_projection,
            self.image_size,
            map_type,
        )
        right_x, right_y = cv2.initUndistortRectifyMap(
            self.right_camera_matrix,
            self.right_distortion,
            self.right_rectification,
            self.right_projection,
            self.image_size,
            map_type,
        )
        return left_x, left_y, right_x, right_y

    def rectify_pair(
        self,
        left: np.ndarray,
        right: np.ndarray,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Undistort and rectify one synchronized stereo image pair."""
        expected_shape = (self.image_size[1], self.image_size[0])
        if left.shape[:2] != expected_shape or right.shape[:2] != expected_shape:
            raise ValueError(
                f"Images must have shape {expected_shape}; got "
                f"{left.shape[:2]} and {right.shape[:2]}"
            )
        left_x, left_y, right_x, right_y = self.rectification_maps()
        left_rectified = cv2.remap(left, left_x, left_y, interpolation)
        right_rectified = cv2.remap(right, right_x, right_y, interpolation)
        return left_rectified, right_rectified

    def save(self, path: str | Path) -> None:
        """Save calibration parameters in a non-pickle NumPy archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema_version=np.array(1, dtype=np.int64),
            image_size=np.asarray(self.image_size, dtype=np.int64),
            left_camera_matrix=self.left_camera_matrix,
            left_distortion=self.left_distortion,
            right_camera_matrix=self.right_camera_matrix,
            right_distortion=self.right_distortion,
            rotation=self.rotation,
            translation=self.translation,
            essential=self.essential,
            fundamental=self.fundamental,
            left_rectification=self.left_rectification,
            right_rectification=self.right_rectification,
            left_projection=self.left_projection,
            right_projection=self.right_projection,
            disparity_to_depth=self.disparity_to_depth,
            left_roi=np.asarray(self.left_roi, dtype=np.int64),
            right_roi=np.asarray(self.right_roi, dtype=np.int64),
            left_rms=np.array(self.left_rms),
            right_rms=np.array(self.right_rms),
            stereo_rms=np.array(self.stereo_rms),
            epipolar_error=np.array(self.epipolar_error),
            square_size=np.array(self.square_size),
            pattern_size=np.asarray(self.pattern_size, dtype=np.int64),
            filenames=np.asarray(self.filenames, dtype=np.str_),
        )

    @classmethod
    def load(cls, path: str | Path) -> "StereoCalibration":
        """Load parameters created by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as values:
            version = int(values["schema_version"])
            if version != 1:
                raise ValueError(f"Unsupported stereo calibration schema: {version}")
            return cls(
                image_size=tuple(int(v) for v in values["image_size"]),
                left_camera_matrix=values["left_camera_matrix"],
                left_distortion=values["left_distortion"],
                right_camera_matrix=values["right_camera_matrix"],
                right_distortion=values["right_distortion"],
                rotation=values["rotation"],
                translation=values["translation"],
                essential=values["essential"],
                fundamental=values["fundamental"],
                left_rectification=values["left_rectification"],
                right_rectification=values["right_rectification"],
                left_projection=values["left_projection"],
                right_projection=values["right_projection"],
                disparity_to_depth=values["disparity_to_depth"],
                left_roi=tuple(int(v) for v in values["left_roi"]),
                right_roi=tuple(int(v) for v in values["right_roi"]),
                left_rms=float(values["left_rms"]),
                right_rms=float(values["right_rms"]),
                stereo_rms=float(values["stereo_rms"]),
                epipolar_error=float(values["epipolar_error"]),
                square_size=float(values["square_size"]),
                pattern_size=tuple(int(v) for v in values["pattern_size"]),
                filenames=tuple(str(v) for v in values["filenames"]),
            )


def calibrate_stereo(
    observations: StereoObservations,
    square_size: float,
    pattern_size: tuple[int, int],
    *,
    rational_model: bool = False,
    refine_intrinsics: bool = False,
    rectification_alpha: float = 0.0,
) -> StereoCalibration:
    """Calibrate two cameras and their relative pose from paired observations."""
    if len(observations.object_points) < 3:
        raise ValueError("At least three valid stereo checkerboard pairs are required")
    if not -1.0 <= rectification_alpha <= 1.0:
        raise ValueError("rectification_alpha must be between -1 and 1")

    camera_flags = cv2.CALIB_RATIONAL_MODEL if rational_model else 0
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-7,
    )
    left_rms, left_matrix, left_distortion, _, _ = cv2.calibrateCamera(
        observations.object_points,
        observations.left_points,
        observations.image_size,
        None,
        None,
        flags=camera_flags,
        criteria=criteria,
    )
    right_rms, right_matrix, right_distortion, _, _ = cv2.calibrateCamera(
        observations.object_points,
        observations.right_points,
        observations.image_size,
        None,
        None,
        flags=camera_flags,
        criteria=criteria,
    )

    stereo_flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if not refine_intrinsics:
        stereo_flags |= cv2.CALIB_FIX_INTRINSIC
    if rational_model:
        stereo_flags |= cv2.CALIB_RATIONAL_MODEL

    (
        stereo_rms,
        left_matrix,
        left_distortion,
        right_matrix,
        right_distortion,
        rotation,
        translation,
        essential,
        fundamental,
    ) = cv2.stereoCalibrate(
        observations.object_points,
        observations.left_points,
        observations.right_points,
        left_matrix,
        left_distortion,
        right_matrix,
        right_distortion,
        observations.image_size,
        criteria=criteria,
        flags=stereo_flags,
    )

    (
        left_rectification,
        right_rectification,
        left_projection,
        right_projection,
        disparity_to_depth,
        left_roi,
        right_roi,
    ) = cv2.stereoRectify(
        left_matrix,
        left_distortion,
        right_matrix,
        right_distortion,
        observations.image_size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=rectification_alpha,
    )

    left_undistorted = [
        cv2.undistortPoints(
            points, left_matrix, left_distortion, P=left_matrix
        )
        for points in observations.left_points
    ]
    right_undistorted = [
        cv2.undistortPoints(
            points, right_matrix, right_distortion, P=right_matrix
        )
        for points in observations.right_points
    ]

    return StereoCalibration(
        image_size=observations.image_size,
        left_camera_matrix=left_matrix,
        left_distortion=left_distortion,
        right_camera_matrix=right_matrix,
        right_distortion=right_distortion,
        rotation=rotation,
        translation=translation,
        essential=essential,
        fundamental=fundamental,
        left_rectification=left_rectification,
        right_rectification=right_rectification,
        left_projection=left_projection,
        right_projection=right_projection,
        disparity_to_depth=disparity_to_depth,
        left_roi=tuple(int(v) for v in left_roi),
        right_roi=tuple(int(v) for v in right_roi),
        left_rms=float(left_rms),
        right_rms=float(right_rms),
        stereo_rms=float(stereo_rms),
        epipolar_error=symmetric_epipolar_error(
            fundamental, left_undistorted, right_undistorted
        ),
        square_size=square_size,
        pattern_size=pattern_size,
        filenames=tuple(observations.filenames),
    )


def _calibrate_command(arguments: argparse.Namespace) -> None:
    pattern_size = (arguments.pattern_columns, arguments.pattern_rows)
    pairs = pair_image_paths(arguments.left_directory, arguments.right_directory)
    observations = collect_checkerboard_observations(
        pairs, pattern_size, arguments.square_size
    )
    if len(observations.filenames) < arguments.minimum_pairs:
        raise ValueError(
            f"Only {len(observations.filenames)} complete detections were found; "
            f"at least {arguments.minimum_pairs} were requested"
        )

    calibration = calibrate_stereo(
        observations,
        arguments.square_size,
        pattern_size,
        rational_model=arguments.rational_model,
        refine_intrinsics=arguments.refine_intrinsics,
        rectification_alpha=arguments.alpha,
    )
    calibration.save(arguments.output)
    print(f"saved calibration: {arguments.output}")
    print(f"accepted pairs: {len(calibration.filenames)}")
    print(f"left RMS reprojection error: {calibration.left_rms:.6f} px")
    print(f"right RMS reprojection error: {calibration.right_rms:.6f} px")
    print(f"stereo RMS reprojection error: {calibration.stereo_rms:.6f} px")
    print(f"mean symmetric epipolar error: {calibration.epipolar_error:.6f} px")
    print(f"baseline: {calibration.baseline:.6f} square-size units")


def _rectify_command(arguments: argparse.Namespace) -> None:
    calibration = StereoCalibration.load(arguments.calibration)
    pairs = pair_image_paths(arguments.left_directory, arguments.right_directory)
    output = Path(arguments.output_directory)
    left_output = output / "left"
    right_output = output / "right"
    left_output.mkdir(parents=True, exist_ok=True)
    right_output.mkdir(parents=True, exist_ok=True)

    for left_path, right_path in pairs:
        left = cv2.imread(str(left_path), cv2.IMREAD_UNCHANGED)
        right = cv2.imread(str(right_path), cv2.IMREAD_UNCHANGED)
        if left is None or right is None:
            print(f"skip unreadable pair: {left_path.name}")
            continue
        left_rectified, right_rectified = calibration.rectify_pair(left, right)
        if not cv2.imwrite(str(left_output / left_path.name), left_rectified):
            raise OSError(f"Could not write {left_output / left_path.name}")
        if not cv2.imwrite(str(right_output / right_path.name), right_rectified):
            raise OSError(f"Could not write {right_output / right_path.name}")
        print(f"rectified pair: {left_path.name}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser(
        "calibrate", help="calibrate a stereo pair from checkerboard images"
    )
    calibrate.add_argument("--left-dir", dest="left_directory", required=True)
    calibrate.add_argument("--right-dir", dest="right_directory", required=True)
    calibrate.add_argument("--pattern-cols", dest="pattern_columns", type=int, required=True)
    calibrate.add_argument("--pattern-rows", dest="pattern_rows", type=int, required=True)
    calibrate.add_argument(
        "--square-size",
        type=float,
        required=True,
        help="physical checkerboard spacing; determines translation/depth units",
    )
    calibrate.add_argument(
        "--output", default="outputs/stereo/calibration.npz"
    )
    calibrate.add_argument("--minimum-pairs", type=int, default=8)
    calibrate.add_argument(
        "--rational-model",
        action="store_true",
        help="use OpenCV's higher-order rational distortion model",
    )
    calibrate.add_argument(
        "--refine-intrinsics",
        action="store_true",
        help="jointly refine intrinsics during stereo calibration (off by default)",
    )
    calibrate.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="stereoRectify free-scaling value from -1 to 1",
    )
    calibrate.set_defaults(handler=_calibrate_command)

    rectify = commands.add_parser(
        "rectify", help="rectify all identically named image pairs in two directories"
    )
    rectify.add_argument("--calibration", required=True)
    rectify.add_argument("--left-dir", dest="left_directory", required=True)
    rectify.add_argument("--right-dir", dest="right_directory", required=True)
    rectify.add_argument(
        "--output-dir",
        dest="output_directory",
        default="outputs/stereo/rectified",
    )
    rectify.set_defaults(handler=_rectify_command)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_argument_parser().parse_args(argv)
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
