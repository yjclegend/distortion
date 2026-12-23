import numpy as np
np.seterr(divide='ignore', over='ignore', invalid='ignore')

from sklearn.preprocessing import StandardScaler, PolynomialFeatures, MinMaxScaler
from scipy.optimize import least_squares

class LineDC:
    def __init__(self, deg=5):
        self.set_degree(deg)
        self.scaler = StandardScaler()

    def set_degree(self, deg):
        self.degree = deg
        self.poly = PolynomialFeatures(self.degree, include_bias=False)
    
    def transform_points(self, points, train=True):

        if train:
            Phi = self.poly.fit_transform(points)
            Phi_std = self.scaler.fit_transform(Phi)
        else:
            Phi = self.poly.transform(points)
            Phi_std = self.scaler.transform(Phi)
        return Phi_std
    
    def build_global_arrays(self, lines_points, train=True):
        # Flatten points and record line index per point
        counts = [pts.shape[0] for pts in lines_points]
        line_idx = np.repeat(np.arange(len(counts)), counts)
        all_pts = np.vstack(lines_points)
        line_idx = np.array(line_idx, dtype=int)

        Phi_std = self.transform_points(all_pts, train)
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
            # wrap theta into (-π/2, π/2]
            theta = (theta + np.pi/2) % np.pi - np.pi/2
            thetas0[l] = theta
            rhos0[l] = rho
        # print(thetas0)
        # print(rhos0)
        # exit()
        # --- first reference: largest |rho| ---
        ref0_idx = int(np.argmax(rhos0))
        theta_ref0 = thetas0[ref0_idx]

        # --- second reference: largest angular separation ---
        angle_scores = np.abs(np.sin(thetas0 - theta_ref0))
        angle_scores[ref0_idx] = -1.0  # exclude ref0 itself
        ref1_idx = int(np.argmax(angle_scores))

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
        Phi, line_idx, p_d = self.build_global_arrays(lines_re, train=True)
        N = Phi.shape[0]
        M = Phi.shape[1]
        L = thetas0.shape[0] - 2     # number of lines minus 1 (the first line uses theta0,rho0)
        return Phi, line_idx, p_d, thetas0, rhos0, N, M, L
    
    def estimate(self, lines):
        raise NotImplementedError()
    
    def undistort(self, points):
        raise NotImplementedError()
    
class LineDCPoly(LineDC):
    def __init__(self, deg=5):
        super().__init__(deg)
    
    def estimate(self, lines, reg_lambda=1, max_nfev=200, verbose=0):
        Phi, line_idx, p_d, thetas0, rhos0, N, M, L = super().prepare_estimate(lines)

        a0 = np.zeros(M, dtype=float)   # init a,b coeffs to zero
        b0 = np.zeros(M, dtype=float)

        def pack_vars(a, b, thetas, rhos):
            return np.concatenate([a, b, thetas, rhos])
        
        def unpack_vars(x):
            a = x[0:M]
            b = x[M:2*M]
            thetas = x[2*M:2*M+L]
            rhos = x[2*M+L:2*M+2*L]
            return a, b, thetas, rhos
        
        def precompute_vars(x, p_d, Phi, line_idx):
            a, b, thetas, rhos = unpack_vars(x)

            # Precompute u^a and u^b for every point
            ua = p_d[:, 0] + Phi @ a
            ub = p_d[:, 1] + Phi @ b
            # Get per-point line parameters
            theta_per = np.empty_like(line_idx, dtype=float)
            rho_per   = np.empty_like(line_idx, dtype=float)

            # line 0 (fully fixed)
            mask0 = (line_idx == 0)
            theta_per[mask0] = thetas0[0]
            rho_per[mask0]   = rhos0[0]

            # line 1 (fully fixed)
            mask1 = (line_idx == 1)
            theta_per[mask1] = thetas0[1]
            rho_per[mask1]   = rhos0[1]

            # lines >= 2 (optimized)
            mask2 = (line_idx >= 2)
            theta_per[mask2] = thetas[line_idx[mask2] - 2]
            rho_per[mask2]   = rhos[line_idx[mask2] - 2]

            cth = np.cos(theta_per)
            sth = np.sin(theta_per)
            return a, b, cth, sth, ua, ub, rho_per

        # residual method for least_squares
        def fun(x):
            a, b, cth, sth, ua, ub, rho_per = precompute_vars(x, p_d, Phi, line_idx)

            # Vectorized residuals
            r = cth * ua + sth * ub + rho_per

            # add regularization residuals (sqrt(lambda)*a and sqrt(lambda)*b)
            if reg_lambda and reg_lambda > 0:
                reg = np.sqrt(reg_lambda) * np.concatenate([a, b])
                return np.concatenate([r, reg])
            return r

        def jac(x):
            _, _, cth, sth, ua, ub, _ = precompute_vars(x, p_d, Phi, line_idx)

            nvars = 2*M + 2*L
            J = np.zeros((N, nvars), dtype=float)

            # Derivatives w.r.t a and b
            J[:, 0:M] = Phi * cth[:, None]    # broadcast cosine across features
            J[:, M:2*M] = Phi * sth[:, None]  # broadcast sine across features

            # Derivatives w.r.t theta (skip first line)
            mask_lines = line_idx >= 2
            row_idx = np.where(mask_lines)[0]
            col_idx_theta = 2*M + (line_idx[mask_lines] - 2)
            J[row_idx, col_idx_theta] = -sth[mask_lines] * ua[mask_lines] + cth[mask_lines] * ub[mask_lines]

            # Derivatives w.r.t rho (skip first line)
            col_idx_rho = 2*M + L + (line_idx[mask_lines] - 2)
            J[row_idx, col_idx_rho] = 1.0
            if reg_lambda and reg_lambda > 0:
                # add rows for regularization (derivatives of sqrt(lambda)*a etc.)
                reg_rows = np.zeros((2*M, J.shape[1]))
                # derivative of reg residuals w.r.t a is sqrt(lambda)*I in first M rows
                reg_rows[0:M, 0:M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[M:2*M, M:2*M] = np.sqrt(reg_lambda) * np.eye(M)
                return np.vstack([J, reg_rows])
            return J
        
        x0 = pack_vars(a0, b0, thetas0[2:], rhos0[2:])   # 2*M + 2*(L-1) unknowns
        # --- Nonlinear least squares solve ---
        res = least_squares(fun, x0, jac=jac, max_nfev=max_nfev, verbose=verbose)

        # --- Unpack final solution ---
        a, b, _, _ = unpack_vars(res.x)
        self.a_, self.b_ = a, b
        # self.thetas_, self.rhos_ = thetas, rhos
        # self.res_ = res

        return res

    def undistort(self, points):
        Phi_std = self.transform_points(points, train=False)
        # x_u = points[:, 0] + self.a_[0] * Phi_std[:, 1] + Phi_std[:, 2:] @ self.a_[1:]
        # y_u = points[:, 1] + self.b_[0] * Phi_std[:, 0] + Phi_std[:, 2:] @ self.b_[1:]

        x_u = points[:, 0] + Phi_std @ self.a_
        y_u = points[:, 1] + Phi_std @ self.b_
        return np.vstack([x_u, y_u]).T

class LineDCRFM(LineDC):
    def __init__(self, deg=5):
        super().__init__(deg)
    
    def estimate(self, lines, reg_lambda=1, max_nfev=200, verbose=0):
        Phi, line_idx, p_d, thetas0, rhos0, N, M, L = self.prepare_estimate(lines)

        a0 = np.zeros(M, dtype=float)   # init a,b,c coeffs to zero
        b0 = np.zeros(M, dtype=float)
        c0 = np.zeros(M, dtype=float)
        def pack_vars(a, b, c, thetas, rhos):
            return np.concatenate([a, b, c, thetas, rhos])
        
        def unpack_vars(x, L):
            a = x[0:M]
            b = x[M:2*M]
            c = x[2*M:3*M]
            thetas = x[3*M:3*M+L]
            rhos = x[3*M+L:3*M+2*L]
            return a, b, c, thetas, rhos
        
        def precompute_vars(x, p_d, Phi, line_idx):
            a, b, c, thetas, rhos = unpack_vars(x, L)
            # Precompute polynomial projections and denominator
            nx = Phi @ a            # (N,)
            ny = Phi @ b            # (N,)
            s  = Phi @ c            # (N,)
            d  = 1.0 + s            # (N,)

            # Get per-point line parameters
            theta_per = np.empty_like(line_idx, dtype=float)
            rho_per   = np.empty_like(line_idx, dtype=float)

            # line 0 (fully fixed)
            mask0 = (line_idx == 0)
            theta_per[mask0] = thetas0[0]
            rho_per[mask0]   = rhos0[0]

            # line 1 (fully fixed)
            mask1 = (line_idx == 1)
            theta_per[mask1] = thetas0[1]
            rho_per[mask1]   = rhos0[1]

            # lines >= 2 (optimized)
            mask2 = (line_idx >= 2)
            theta_per[mask2] = thetas[line_idx[mask2] - 2]
            rho_per[mask2]   = rhos[line_idx[mask2] - 2]

            cth = np.cos(theta_per)        # (N,)
            sth = np.sin(theta_per)        # (N,)
    
            # compute quantities used in R
            xdf = p_d[:, 0] * d            # (N,)
            ydf = p_d[:, 1] * d            # (N,)

            # Multiplied undistorted coords parts: (x_d * d + nx), (y_d * d + ny)
            Xpart = xdf + nx         # (N,)
            Ypart = ydf + ny         # (N,)
            return a, b, c, cth, sth, Xpart, Ypart, rho_per, d


        # residual method for least_squares
        def fun(x):
            a, b, c, cth, sth, Xpart, Ypart, rho_per, d = precompute_vars(x, p_d, Phi, line_idx)
            # Multiplied residual
            r = cth * Xpart + sth * Ypart + rho_per * d   # (N,)

            # add regularization residuals (sqrt(lambda)*a and sqrt(lambda)*b)
            if reg_lambda and reg_lambda > 0:
                reg = np.sqrt(reg_lambda) * np.concatenate([a, b, c])
                return np.concatenate([r, reg])
            return r

        def jac(x):
            _, _, _,  cth, sth, Xpart, Ypart, rho_per, d = precompute_vars(x, p_d, Phi, line_idx)

            nvars = 3*M + 2*L
            J = np.zeros((N, nvars), dtype=float)

            # derivatives w.r.t a_j
            J[:, 0:M] = cth[:,None] * Phi

            # derivatives w.r.t b_j
            J[:, M:2*M] = sth[:,None] * Phi

            # derivatives w.r.t c_j
            coeff_c = p_d[:, 0] * cth + p_d[:, 1] * sth + rho_per
            J[:, 2*M:3*M] = coeff_c[:,None] * Phi

            # Only for lines with index > 0
            mask = line_idx >= 2
            rows = np.where(mask)[0]

            # derivatives w.r.t theta_l
            theta_vals = -sth * Xpart + cth * Ypart
            J[rows, 3*M + (line_idx[mask] - 2)] = theta_vals[mask]

            # derivatives w.r.t rho_l
            J[rows, 3*M + L + (line_idx[mask] - 2)] = d[mask]


            if reg_lambda and reg_lambda > 0:
                # add rows for regularization (derivatives of sqrt(lambda)*a etc.)
                reg_rows = np.zeros((3*M, J.shape[1]))
                # derivative of reg residuals w.r.t a is sqrt(lambda)*I in first M rows
                reg_rows[0:M, 0:M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[M:2*M, M:2*M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[2*M:3*M, 2*M:3*M] = np.sqrt(reg_lambda) * np.eye(M)
                return np.vstack([J, reg_rows])
            return J

        x0 = pack_vars(a0, b0, c0, thetas0[2:], rhos0[2:])   # 3*M + 2*L unknowns
        # --- Nonlinear least squares solve ---
        res = least_squares(fun, x0, jac=jac, max_nfev=max_nfev, verbose=verbose)

        # --- Unpack final solution ---
        a, b, c, _, _ = unpack_vars(res.x, L)
        self.a_, self.b_, self.c_ = a, b, c

        return res

    def undistort(self, points):
        Phi_std = self.transform_points(points, train=False)

        x_u = points[:, 0] + Phi_std @ self.a_ / (1.0 + Phi_std @ self.c_)
        y_u = points[:, 1] + Phi_std @ self.b_ / (1.0 + Phi_std @ self.c_)
        return np.vstack([x_u, y_u]).T

if __name__ == '__main__':
    dc = LineDCPoly(deg=2)
    line1 = np.array([[-2,2],[-1, 2],[0,2], [1,2], [2,2], [3,2], [4,2], [5,2]])
    line2 = np.array([[0, 0], [1, 1, ], [2, 2], [3, 3],[4, 4]])
    line3 = np.array([[0,1], [1,2], [2,3], [3,4], [4, 5]])
    lines = [line3, line1, line2]
    dc.estimate(lines)