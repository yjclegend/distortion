import numpy as np

from calibration.dc.straightline.line_dc_base import LineDC
np.seterr(divide='ignore', over='ignore', invalid='ignore')

from scipy.optimize import least_squares

class LineDCRFM(LineDC):
    def __init__(self, deg=5, skip=0):
        super().__init__(deg, skip=skip)
    
    def _estimate(self, lines, reg_lambda=1, max_nfev=200, verbose=0):
        Phi, line_idx, p_d, thetas0, rhos0, N, M, L = self.prepare_estimate(lines)

        a0 = np.zeros(M, dtype=float)   # init a,b,c coeffs to zero
        b0 = np.zeros(M, dtype=float)
        c0 = np.zeros(M, dtype=float)
        def pack_vars(a, b, c, thetas, rhos):
            return np.concatenate([a, b, c, thetas, rhos])
        
        def unpack_vars(x):
            a = x[0:M]
            b = x[M:2*M]
            c = x[2*M:3*M]
            thetas = x[3*M:3*M+L]
            rhos = x[3*M+L:3*M+2*L]
            return a, b, c, thetas, rhos
        
        def precompute_vars(x, p_d, Phi, line_idx):
            a, b, c, thetas, rhos = unpack_vars(x)
            # Precompute polynomial projections and denominator
            nx = Phi @ a            # (N,)
            ny = Phi @ b            # (N,)
            s  = Phi @ c            # (N,)
            d  = 1.0 + s            # (N,)

            # Get per-point line parameters
            theta_per = np.empty_like(line_idx, dtype=float)
            rho_per   = np.empty_like(line_idx, dtype=float)

            for i in range(self.skip):
                mask_skip = (line_idx == i)
                theta_per[mask_skip] = thetas0[i]
                rho_per[mask_skip]   = rhos0[i]

            # lines >= 2 (optimized)
            mask2 = (line_idx >= self.skip)
            theta_per[mask2] = thetas[line_idx[mask2] - self.skip]
            rho_per[mask2]   = rhos[line_idx[mask2] - self.skip]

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
            mask = line_idx >= self.skip
            rows = np.where(mask)[0]

            # derivatives w.r.t theta_l
            theta_vals = -sth * Xpart + cth * Ypart
            J[rows, 3*M + (line_idx[mask] - self.skip)] = theta_vals[mask]

            # derivatives w.r.t rho_l
            J[rows, 3*M + L + (line_idx[mask] - self.skip)] = d[mask]


            if reg_lambda and reg_lambda > 0:
                # add rows for regularization (derivatives of sqrt(lambda)*a etc.)
                reg_rows = np.zeros((3*M, J.shape[1]))
                # derivative of reg residuals w.r.t a is sqrt(lambda)*I in first M rows
                reg_rows[0:M, 0:M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[M:2*M, M:2*M] = np.sqrt(reg_lambda) * np.eye(M)
                reg_rows[2*M:3*M, 2*M:3*M] = np.sqrt(reg_lambda) * np.eye(M)
                return np.vstack([J, reg_rows])
            return J

        x0 = pack_vars(a0, b0, c0, thetas0[self.skip:], rhos0[self.skip:])   # 3*M + 2*L unknowns
        # --- Nonlinear least squares solve ---
        res = least_squares(fun, x0, jac=jac, max_nfev=max_nfev, verbose=verbose)

        # --- Unpack final solution ---
        a, b, c, _, _ = unpack_vars(res.x)
        self.a_, self.b_, self.c_ = a, b, c

        return res

    def _undistort(self, points):
        Phi_std = self.transform_points(points, train=False)

        x_u = points[:, 0] + Phi_std @ self.a_ / (1.0 + Phi_std @ self.c_)
        y_u = points[:, 1] + Phi_std @ self.b_ / (1.0 + Phi_std @ self.c_)
        return np.vstack([x_u, y_u]).T
