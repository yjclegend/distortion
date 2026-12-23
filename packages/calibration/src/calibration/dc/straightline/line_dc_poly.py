import numpy as np

from calibration.dc.straightline.line_dc_base import LineDC


np.seterr(divide='ignore', over='ignore', invalid='ignore')

from scipy.optimize import least_squares

class LineDCPoly(LineDC):
    def __init__(self, deg=5, skip=0):
        super().__init__(deg, skip=skip)
    
    def _estimate(self, lines, reg_lambda=1, max_nfev=200, verbose=0):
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

            for i in range(self.skip):
                mask_skip = (line_idx == i)
                theta_per[mask_skip] = thetas0[i]
                rho_per[mask_skip]   = rhos0[i]

            # lines >= skip (optimized)
            mask2 = (line_idx >= self.skip)
            theta_per[mask2] = thetas[line_idx[mask2] - self.skip]
            rho_per[mask2]   = rhos[line_idx[mask2] - self.skip]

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
                # r = np.concatenate([r, reg])
                # print(r.shape)
                # exit()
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
            mask_lines = line_idx >= self.skip
            row_idx = np.where(mask_lines)[0]
            col_idx_theta = 2*M + (line_idx[mask_lines] - self.skip)
            J[row_idx, col_idx_theta] = -sth[mask_lines] * ua[mask_lines] + cth[mask_lines] * ub[mask_lines]

            # Derivatives w.r.t rho (skip first line)
            col_idx_rho = 2*M + L + (line_idx[mask_lines] - self.skip)
            J[row_idx, col_idx_rho] = 1.0
            if reg_lambda and reg_lambda > 0:
                # add rows for regularization (derivatives of sqrt(lambda)*a etc.)
                reg_rows = np.zeros((2*M, J.shape[1]))
                # derivative of reg residuals w.r.t a is sqrt(lambda)*I in first M rows
                reg_rows[0:M, 0:M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[M:2*M, M:2*M] = np.sqrt(reg_lambda) * np.eye(M)
                return np.vstack([J, reg_rows])
            return J
        
        x0 = pack_vars(a0, b0, thetas0[self.skip:], rhos0[self.skip:])   # 2*M + 2*(L-skip) unknowns

        # n_a = len(a0)
        # n_b = len(b0)
        # n_thetas = len(thetas0[self.skip:])
        # n_rhos = len(rhos0[self.skip:])

        # # Total parameters
        # n_params = n_a + n_b + n_thetas + n_rhos

        # # Set bounds: all rhos >= 0
        # lower_bounds = [-np.inf] * n_params
        # upper_bounds = [np.inf] * n_params
        # # Bounds for thetas (θ ∈ [0, 2π))
        # theta_start_idx = n_a + n_b
        # theta_end_idx = theta_start_idx + n_thetas
        # for i in range(theta_start_idx, theta_end_idx):
        #     lower_bounds[i] = 0.0
        #     upper_bounds[i] = 2 * np.pi  # Slightly less than 2π to avoid wrap-around issues

        # # Bounds for rhos (ρ ≥ 0)
        # rho_start_idx = theta_end_idx
        # for i in range(rho_start_idx, n_params):
        #     lower_bounds[i] = 0.0
        # --- Nonlinear least squares solve ---
        res = least_squares(fun, x0, jac=jac, max_nfev=max_nfev, verbose=verbose)

        # --- Unpack final solution ---
        a, b, _, _ = unpack_vars(res.x)
        self.a_, self.b_ = a, b
        # self.thetas_, self.rhos_ = thetas, rhos
        # self.res_ = res

        return res

    def _undistort(self, points):
        Phi_std = self.transform_points(points, train=False)
        # x_u = points[:, 0] + self.a_[0] * Phi_std[:, 1] + Phi_std[:, 2:] @ self.a_[1:]
        # y_u = points[:, 1] + self.b_[0] * Phi_std[:, 0] + Phi_std[:, 2:] @ self.b_[1:]

        x_u = points[:, 0] + Phi_std @ self.a_
        y_u = points[:, 1] + Phi_std @ self.b_
        return np.vstack([x_u, y_u]).T