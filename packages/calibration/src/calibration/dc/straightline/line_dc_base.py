import numpy as np

from calibration.dc.base_model import DistortionCorrection
np.seterr(divide='ignore', over='ignore', invalid='ignore')

from sklearn.preprocessing import StandardScaler, PolynomialFeatures

class LineDC(DistortionCorrection):
    def __init__(self, deg=5, skip=0):
        super().__init__(name='line_dc')
        self.set_degree(deg)
        self.scaler = StandardScaler()
        self.skip = skip

    def set_degree(self, deg):
        self.degree = deg
        self.poly = PolynomialFeatures(self.degree, include_bias=False)

    def normalize_points(self, pts):
        """Normalize pixel coordinates to [-1, 1]."""
        return (pts - np.array([self.cx, self.cy])) / self.s

    def denormalize_points(self, pts_norm):
        """Convert normalized coordinates back to pixel units."""
        return pts_norm * self.s + np.array([self.cx, self.cy])
    
    def transform_points(self, points, train=True):

        if train:
            Phi = self.poly.fit_transform(points)
            Phi_std = self.scaler.fit_transform(Phi)
        else:
            Phi = self.poly.transform(points)
            Phi_std = self.scaler.transform(Phi)
        return Phi_std
    
    def build_global_arrays(self, lines_points):
        # Flatten points and record line index per point
        counts = [pts.shape[0] for pts in lines_points]
        line_idx = np.repeat(np.arange(len(counts)), counts)
        all_pts = np.vstack(lines_points)
        line_idx = np.array(line_idx, dtype=int)

        Phi_std = self.transform_points(all_pts, True)
        return Phi_std, line_idx, all_pts

    def init_line_params(self, lines_points):
        L = len(lines_points)       # number of lines
        # --- init theta,rho by PCA fit per line ---
        thetas0 = np.zeros(L)
        rhos0 = np.zeros(L)
        for l, pts in enumerate(lines_points):
            pts = np.asarray(pts)
            if pts.size == 0:
                continue
            mean = pts.mean(axis=0)
            centered = pts - mean
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            direction = vh[0]
            normal = np.array([-direction[1], direction[0]])
            normal = normal / np.linalg.norm(normal)
            # Current θ and ρ
            theta = np.arctan2(normal[1], normal[0])
            rho = - (normal @ mean)
            if rho < 0:
                rho = -rho
                theta = theta + np.pi
            if theta > 2 * np.pi:
                theta = theta - 2 * np.pi
            if theta < 0:
                theta = theta + 2 * np.pi
            # wrap theta into (-π/2, π/2]
            # theta = (theta + np.pi/2) % np.pi - np.pi/2
            thetas0[l] = theta
            rhos0[l] = rho
        # print(thetas0)
        # print(rhos0)
        # exit()
        # --- first reference: largest |rho| ---
        ref0_idx = 0#int(np.argmax(rhos0))
        theta_ref0 = thetas0[ref0_idx]
        # thetas0 = np.zeros_like(thea)

        # --- second reference: largest angular separation ---
        angle_scores = np.abs(np.sin(thetas0 - theta_ref0))
        angle_scores[ref0_idx] = -1.0  # exclude ref0 itself
        ref1_idx = int(np.argmax(angle_scores))
        self.refline_idxs = [ref0_idx, ref1_idx]
        # --- build new ordering ---
        order = [ref0_idx, ref1_idx] + [
            i for i in range(L) if i not in (ref0_idx, ref1_idx) 
        ]

        lines_re = [lines_points[i] for i in order]
        thetas_re = thetas0[order]
        rhos_re = rhos0[order]
        return thetas_re, rhos_re, lines_re

    def prepare_estimate(self, lines):
        thetas0, rhos0, lines_re = self.init_line_params(lines)
        Phi, line_idx, p_d = self.build_global_arrays(lines_re)
        N = Phi.shape[0]
        M = Phi.shape[1]
        L = thetas0.shape[0] - self.skip     # number of lines minus skip count (usually 2)
        return Phi, line_idx, p_d, thetas0, rhos0, N, M, L
    
    def estimate(self, lines:list, reg_lambda, center=(0, 0), scale=750):
        self.cx, self.cy = center
        self.s = scale
        """Normalize input lines, then call subclass estimation."""
        lines_norm = [self.normalize_points(line) for line in lines]
        self._estimate(lines_norm, reg_lambda)
    
    def _estimate(self, line_pts_list:list, reg_lambda):
        raise NotImplementedError()
    

    def undistort(self, points):
        points_norm = self.normalize_points(points) 
        points_ud_norm = self._undistort(points_norm)
        points_ud = self.denormalize_points(points_ud_norm)
        return points_ud
    
    def _undistort(self, points):
        raise NotImplementedError()
    