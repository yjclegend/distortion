"""Claus and Fitzgibbon (BMVC 2005), Sections 3.1 and 4.1."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


class ClausPlumbline:
    """Fit a quadratic rational correction using distorted-domain Sampson error.

    The reduced stage assumes square pixels and fixes the conic radius.
    Full refinement fixes the constant and linear block to the identity
    as an output homography convention, not as point correspondences.
    """

    def __init__(self, image_size, *, omega=0.5, conic_radius=2e7):
        width, height = image_size
        if min(width, height) < 2 or not 0 <= omega <= 1 or conic_radius <= 0:
            raise ValueError("invalid image dimensions or reduced model parameters")
        self.center = (np.array(image_size, dtype=float) - 1) / 2
        self.scale = max(self.center)
        self.radius_sq = (width**2 + height**2) / (4 * self.scale**2)
        self.omega = omega
        self.curvature = -self.scale / (2 * conic_radius)
        self.matrix_ = None

    @staticmethod
    def _basis(points):
        x, y = points.T
        return np.column_stack((x*x, x*y, y*y, x, y, np.ones(len(x))))

    def fit(self, lines, *, max_nfev=200):
        lines = [np.asarray(line, dtype=float) for line in lines]
        if len(lines) < 3 or any(
            line.ndim != 2 or line.shape[1] != 2 or len(line) < 3
            or not np.isfinite(line).all() or np.all(line == line[0]) for line in lines
        ):
            raise ValueError("need at least three lines with distinct, finite samples")
        points = (np.vstack(lines) - self.center) / self.scale
        x, y = points.T
        basis = self._basis(points)
        sizes = [len(line) for line in lines]
        ids = np.repeat(np.arange(len(lines)), sizes)
        identity = np.column_stack((np.zeros((3, 3)), np.eye(3)))

        def reduced_matrix(k):
            matrix = identity.copy()
            matrix[:2, [0, 2]] = self.curvature
            matrix[2, [0, 2]] = -k
            return matrix

        def line_start(matrix):
            rays = basis @ matrix.T
            params = []
            for samples in np.split(rays, np.cumsum(sizes)[:-1]):
                uv = samples[:, :2] / samples[:, 2:3]
                centroid = uv.mean(axis=0)
                centered = uv - centroid
                normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
                params.extend((np.arctan2(normal[1], normal[0]), normal @ centroid))
            return params

        def solve(initial, n_map, make_matrix, bounds=(-np.inf, np.inf)):
            def residual(z):
                theta, rho = z[n_map:].reshape(-1, 2).T
                conics = np.column_stack((np.cos(theta), np.sin(theta), -rho)) @ make_matrix(z)
                a, b, c, d, e, _ = conics[ids].T
                incidence = np.einsum("ij,ij->i", conics[ids], basis)
                gradient = np.hypot(2*a*x + b*y + d, b*x + 2*c*y + e)
                return incidence / np.maximum(gradient, 1e-12)

            pattern = lil_matrix((len(points), len(initial)), dtype=bool)
            pattern[:, :n_map] = True
            start = 0
            for i, size in enumerate(sizes):
                col = n_map + 2*i
                pattern[start:start+size, col:col+2] = True
                start += size
            result = least_squares(
                residual, initial, bounds=bounds, jac_sparsity=pattern.tocsr(),
                max_nfev=max_nfev, x_scale="jac",
            )
            if not result.success:
                raise RuntimeError(f"Claus plumb-line fit failed: {result.message}")
            return result

        k = self.omega**2 / self.radius_sq
        initial = np.r_[k, line_start(reduced_matrix(k))]
        lower = np.r_[0, np.full(len(initial)-1, -np.inf)]
        upper = np.r_[1 / self.radius_sq, np.full(len(initial)-1, np.inf)]
        reduced = solve(initial, 1, lambda z: reduced_matrix(z[0]), (lower, upper))

        def full_matrix(z):
            return np.column_stack((z[:9].reshape(3, 3), np.eye(3)))

        initial = np.r_[reduced_matrix(reduced.x[0])[:, :3].ravel(), reduced.x[1:]]
        result = solve(initial, 9, full_matrix)
        self.matrix_ = full_matrix(result.x)
        self.reduced_result_ = reduced
        self.result_ = result
        return self

    def correct(self, points):
        if self.matrix_ is None:
            raise RuntimeError("fit must be called before correct")
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("points must be a finite (N, 2) array")
        rays = self._basis((points - self.center) / self.scale) @ self.matrix_.T
        if np.any(np.abs(rays[:, 2]) < 1e-12):
            raise ValueError("correction denominator is near zero")
        return self.center + self.scale * rays[:, :2] / rays[:, 2:3]
