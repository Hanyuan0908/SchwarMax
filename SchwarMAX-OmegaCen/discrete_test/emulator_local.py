#!/usr/bin/env python3
"""A local emulator of the AIC near its minimum, for posteriors at a small temperature (ADDED 2026-11-22; the second
emulator of SchwarMAX-OmegaCen, after emulator_hm.py; devlog 2026-11-22 has the diagnosis behind it).

Why: the global emulator of emulator_hm.py, trained on every model with capped targets, took its scales from the
large-scale walls of the AIC surface (hundreds) and called the structure near the minimum "noise" (31): its
cross-validation error was 64 within 10 S^2 of the minimum, against 2 S^2 = 16. Trained only near the minimum, a GP's
noise dropped to the measured evaluation noise (~5-7) but it fitted roughness on 0.03-0.11 of the box, shorter than the
posterior's own widths, which ~100 models in 5-D cannot interpolate. The approach of the GP-surrogate literature for
expensive, noisy log-likelihoods (Acerbi 2018, 2020, VBMC; El Gammal et al. 2022, GPry; Jarvenpaa et al. 2021;
Kandasamy et al. 2017, BAPE):

  - train only near the minimum: the models with AIC - AIC_min < t_train S^2 (the far box is left to the
    plausible-region cut of the history matching);
  - mean function = a positive-definite quadratic bowl, m(u) = c + (u - u0)^T A (u - u0) (A = L L^T): away from the
    models the emulator rises, so it cannot put posterior mass in unexplored corners;
  - GP coordinates z = the bowl's principal axes scaled by the posterior widths at temperature S^2
    (z = R^T (u - u0) / w, w_i = sqrt(S^2 / lambda_i)), so a unit in z is one posterior sigma in every direction;
  - the GP on the residual d - m(u): Matern 5/2, one length per z axis, bounded below by ls_min (in posterior sigmas:
    roughness on shorter scales is treated as noise), plus white noise with sd in noise_bounds (AIC units);
    hyperparameters by maximum marginal likelihood (several restarts);
  - the bowl's centre is kept inside the box and its widths capped at half the box (degenerate directions would
    otherwise let it run away: the first fit to hm2 put the centre at u = 28.9);
  - the posterior by quasi-random importance sampling over the box (or a Student-t on the bowl), with weights
    exp(-mu / 2 S^2) x prior / proposal;
  - mean function 'spread' (default): centre and axes from the models within `good` S^2 of the minimum, only an
    offset and a non-negative curvature fitted (the fitted positive-definite bowl, 'pd_bowl', followed the large-scale
    trend and put the centre on the box edges);
  - a trust region: no posterior mass farther than `trust` (in the spread of the good models) from every model;
  - new evaluations where the posterior is most uncertain: the interquantile range of the unnormalised posterior,
    exp(f) sinh(0.6745 s) x prior with f = -mu / 2 S^2 and s = the latent sd / 2 S^2 (Jarvenpaa et al. 2021; VBMC's
    imiqr), in batches by the "kriging believer" (each chosen point is added at its predicted value, the variance
    updated, the next chosen).
Cross-validation reports the error both for held-out models selected by their actual AIC (biased by the winner's curse
of noisy evaluations) and by the emulator's prediction (the fair test of calibration).
"""
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree
from scipy.stats import qmc, t as student_t

from emulator_hm import quad_features, quad_hessian


def _matern52(Z1, Z2, ls, amp2):
    d = np.sqrt(np.maximum(((Z1[:, None, :] - Z2[None, :, :]) / ls) ** 2, 0.0).sum(-1))
    s5 = np.sqrt(5.0) * d
    return amp2 * (1.0 + s5 + s5 ** 2 / 3.0) * np.exp(-s5)


class LocalEmulator:
    """The emulator of the module docstring. U (n, d) unit-cube points, y (n,) AIC values, S2 the temperature.
    t_train: the training window in units of S2; ls_min, ls_max: length-scale bounds in posterior sigmas;
    noise_bounds: the white-noise sd bounds (AIC units). hyper / bowl given = reuse them (cross-validation folds)."""

    def __init__(self, U, y, S2, t_train=20.0, ls_min=0.5, ls_max=20.0, noise_bounds=(5.0, 30.0), n_restarts=6,
                 seed=0, y_ref=None, hyper=None, bowl=None, mean='spread', good=10.0, hyper_init=None):
        U, y = np.asarray(U, float), np.asarray(y, float)
        self.S2, self.d = float(S2), U.shape[1]
        self.y_min = float(y.min()) if y_ref is None else float(y_ref)
        dA = y - self.y_min
        sel = dA < t_train * self.S2
        self.U, self.t = U[sel], dA[sel]
        self.n_train, self.t_train = int(sel.sum()), t_train
        self.ls_bounds, self.noise_bounds, self.mean_kind, self.good = (ls_min, ls_max), noise_bounds, mean, good
        if bowl is None:
            self._fit_spread() if mean == 'spread' else self._fit_bowl()
        else:
            self.c, self.u0, self.Lc = bowl
        self._frame()
        r = self.t - self.mean_fn(self.U)
        Z = self._z(self.U)
        if hyper is None:
            hyper = self._fit_gp(Z, r, n_restarts, seed, hyper_init)
        self.amp, self.ls, self.noise = hyper
        K = _matern52(Z, Z, self.ls, self.amp ** 2) + self.noise ** 2 * np.eye(len(Z))
        self._cf = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._cf, r)
        self._Z = Z

    # ---- the bowl -------------------------------------------------------------------------------------------------
    def _unpack(self, p):
        d = self.d
        c, u0 = p[0], p[1:1 + d]
        L = np.zeros((d, d))
        L[np.tril_indices(d)] = p[1 + d:]
        L[np.diag_indices(d)] = np.exp(L[np.diag_indices(d)])
        return c, u0, L

    def _bowl(self, U, c, u0, L):
        return c + (((np.asarray(U, float) - u0) @ L) ** 2).sum(1)

    def _fit_spread(self):
        """The 'spread' mean (the default): centre and axes from the models within `good` S2 of the minimum (their
        mean and covariance), m(u) = c + a |(u - centre) R / s|^2 with s their spread along each axis; only c and a >= 0
        are fitted (robust least squares on the training window), so the bowl cannot run away."""
        g = self.t < self.good * self.S2
        if g.sum() < self.d + 2:
            g = np.argsort(self.t)[:max(self.d + 2, 10)]
        Ug = self.U[g]
        u0 = Ug.mean(0)
        C = np.cov(Ug.T) + 1e-6 * np.eye(self.d)
        ev, R = np.linalg.eigh(C)
        sd = np.sqrt(np.maximum(ev, 0.01 ** 2))     # floor (2026-11-23): 1% of the box (al_v1's smallest was 1.6%)
        z2 = ((((self.U - u0) @ R) / sd) ** 2).sum(1)
        # log a bounded (2026-11-23): with a handful of training models the fit could run a to overflow (inf, NaN)
        res = least_squares(lambda p: p[0] + np.exp(p[1]) * z2 - self.t, [np.percentile(self.t, 5), 0.0],
                            loss='soft_l1', f_scale=2 * self.S2, bounds=([-np.inf, -40.0], [np.inf, 40.0]))
        c, a = res.x[0], np.exp(res.x[1])
        self.c, self.u0 = float(c), u0
        self.Lc = (R / sd) * np.sqrt(a)                         # m = c + |(u - u0) Lc|^2

    def _fit_bowl(self):
        d = self.d
        F = quad_features(self.U - 0.5)
        beta = np.linalg.lstsq(F, self.t, rcond=None)[0]
        H = quad_hessian(beta, d)                                   # unconstrained start: the LS quadratic
        ev, R = np.linalg.eigh(H)
        A0 = (R * np.maximum(ev, 0.05 * np.abs(ev).max() + 1e-6)) @ R.T / 2.0
        b = beta[1:1 + d]
        u0 = np.clip(0.5 + np.linalg.solve(2 * A0, -b), 0.0, 1.0)
        L0 = np.linalg.cholesky(A0)
        p0 = np.r_[0.0, u0, 0.0 * L0[np.tril_indices(d)]]
        tri = np.tril_indices(d)
        p0[1 + d:] = L0[tri]
        dg = [k for k, (i, j) in enumerate(zip(*tri)) if i == j]
        p0[1 + d + np.array(dg)] = np.log(np.maximum(L0[np.diag_indices(d)], 1e-6))
        p0[0] = float(np.percentile(self.t, 5))
        lo_b = np.full(len(p0), -np.inf)
        hi_b = np.full(len(p0), np.inf)
        lo_b[1:1 + d], hi_b[1:1 + d] = 0.0, 1.0                     # the bowl's centre stays inside the box
        p0[1:1 + d] = np.clip(p0[1:1 + d], 1e-6, 1 - 1e-6)
        res = least_squares(lambda p: self._bowl(self.U, *self._unpack(p)) - self.t, p0, loss='soft_l1',
                            f_scale=2 * self.S2, max_nfev=4000, bounds=(lo_b, hi_b))
        self.c, self.u0, self.Lc = self._unpack(res.x)

    def _frame(self):
        A = self.Lc @ self.Lc.T
        lam, R = np.linalg.eigh(A)
        self.A, self.R = A, R
        # posterior sigma along each principal axis, capped at half the box (flat, degenerate directions)
        self.w = np.minimum(np.sqrt(self.S2 / np.maximum(lam, 1e-12)), 0.5)

    def _z(self, U):
        return ((np.asarray(U, float) - self.u0) @ self.R) / self.w

    def mean_fn(self, U):
        return self._bowl(U, self.c, self.u0, self.Lc)

    # ---- the GP -----------------------------------------------------------------------------------------------------
    def _fit_gp(self, Z, r, n_restarts, seed, hyper_init=None):
        d, n = self.d, len(r)
        lo = np.r_[np.log(1e-2), np.full(d, np.log(self.ls_bounds[0])), np.log(self.noise_bounds[0])]
        hi = np.r_[np.log(max(10 * r.std(), 1.0)), np.full(d, np.log(self.ls_bounds[1])), np.log(self.noise_bounds[1])]

        def nll(p):
            amp, ls, nz = np.exp(p[0]), np.exp(p[1:1 + d]), np.exp(p[-1])
            K = _matern52(Z, Z, ls, amp ** 2) + nz ** 2 * np.eye(n)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e30
            a = solve_triangular(L, r, lower=True)
            return 0.5 * a @ a + np.log(np.diag(L)).sum()
        rng = np.random.default_rng(seed)
        best = None
        starts = [np.r_[np.log(max(r.std(), 1.0)), np.full(d, np.log(2.0)), np.log(np.mean(self.noise_bounds))]]
        if hyper_init is not None:                                  # a warm start (e.g. the previous fit)
            starts.insert(0, np.r_[np.log(hyper_init[0]), np.log(hyper_init[1]), np.log(hyper_init[2])])
        starts += [rng.uniform(lo, hi) for _ in range(n_restarts)]
        for p0 in starts:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                o = minimize(nll, np.clip(p0, lo, hi), method='L-BFGS-B', bounds=list(zip(lo, hi)))
            if best is None or o.fun < best.fun:
                best = o
        p = best.x
        return float(np.exp(p[0])), np.exp(p[1:1 + d]), float(np.exp(p[-1]))

    def predict(self, U, chunk=4096, with_sd=True):
        """(mu, sd_latent): the predicted AIC - y_min and the emulator's own sd of it (without the noise)."""
        U = np.atleast_2d(np.asarray(U, float))
        mu = np.empty(len(U))
        sd = np.empty(len(U)) if with_sd else None
        for a in range(0, len(U), chunk):
            u = U[a:a + chunk]
            Ks = _matern52(self._z(u), self._Z, self.ls, self.amp ** 2)
            mu[a:a + chunk] = self.mean_fn(u) + Ks @ self._alpha
            if with_sd:
                v = cho_solve(self._cf, Ks.T)
                sd[a:a + chunk] = np.sqrt(np.maximum(self.amp ** 2 - np.einsum('ij,ji->i', Ks, v), 0.0))
        return mu, sd

    def predict_mean(self, U):
        return self.predict(U, with_sd=False)[0]

    def describe(self):
        return ('%d models within %g S2; bowl centre %s, posterior sigmas along its axes %s; GP amplitude %.1f, '
                'length scales (posterior sigmas) %s, noise sd %.1f'
                % (self.n_train, self.t_train, np.round(self.u0, 3).tolist(), np.round(self.w, 3).tolist(), self.amp,
                   np.round(self.ls, 2).tolist(), self.noise))

    def state(self):
        return dict(U=self.U, t=self.t, S2=self.S2, y_min=self.y_min, t_train=self.t_train, ls_bounds=self.ls_bounds,
                    noise_bounds=self.noise_bounds, bowl=(self.c, self.u0, self.Lc),
                    hyper=(self.amp, self.ls, self.noise))

    @classmethod
    def from_state(cls, s):
        return cls(s['U'], s['t'] + s['y_min'], s['S2'], t_train=np.inf, ls_min=s['ls_bounds'][0],
                   ls_max=s['ls_bounds'][1], noise_bounds=s['noise_bounds'], y_ref=s['y_min'], hyper=s['hyper'],
                   bowl=s['bowl'])

    # ---- the posterior -----------------------------------------------------------------------------------------------
    def proposal(self, n, seed=0, scale=2.0, df=5):
        """n quasi-random draws of a Student-t (df) on the bowl, its sigmas x scale, and their log density."""
        u = qmc.Sobol(d=self.d, scramble=True, seed=seed).random(n)
        x = student_t.ppf(np.clip(u, 1e-12, 1 - 1e-12), df)            # independent t per axis (product density)
        U = self.u0 + (x * (scale * self.w)) @ self.R.T
        logq = student_t.logpdf(x, df).sum(1) - np.log(scale * self.w).sum()
        return U, logq

    def near_data(self, U, trust):
        """True where the nearest training model is within `trust` (in the GP's z units: the spread of the good
        models along each axis)."""
        if not np.isfinite(trust):
            return np.ones(len(np.atleast_2d(U)), bool)
        return cKDTree(self._Z).query(self._z(U))[0] < trust

    def posterior(self, n=2 ** 17, log_prior=None, inside=None, seed=0, scale=2.0, proposal='box', trust=1.0):
        """Importance-sampled posterior: (U, normalised weights, mu, sd) with weights exp(-mu/2S2) x prior / proposal;
        inside(U) -> bool restricts to the allowed box. proposal 'box': quasi-random points of the whole box (robust,
        the default); 't': the Student-t on the bowl (efficient when the bowl describes the posterior well)."""
        if proposal == 'box':
            U, logq = qmc.Sobol(d=self.d, scramble=True, seed=seed).random(n), np.zeros(n)
        else:
            U, logq = self.proposal(n, seed, scale)
        ok = np.all((U >= 0) & (U <= 1), axis=1)
        if inside is not None:
            ok[ok] &= inside(U[ok])
        near = self.near_data(U[ok], trust)              # the trust region: no posterior mass far from every model
        if not near.any():                               # (2026-11-23) nothing within it (a degenerate early fit):
            dist = cKDTree(self._Z).query(self._z(U[ok]))[0]           # keep the 1% of points nearest the models
            fin = np.isfinite(dist)
            near = (dist <= np.percentile(dist[fin], 1)) if fin.any() else np.ones(len(dist), bool)
            warnings.warn('no posterior point within trust %g of the models: the 1%% nearest kept' % trust)
        ok[ok] &= near
        U, logq = U[ok], logq[ok]
        mu, sd = self.predict(U)
        lw = -mu / (2 * self.S2) - logq + (0.0 if log_prior is None else log_prior(U))
        w = np.exp(lw - lw.max())
        return U, w / w.sum(), mu, sd

    # ---- where to evaluate next --------------------------------------------------------------------------------------
    def acquire(self, n_new, n_cand=2 ** 16, log_prior=None, inside=None, seed=1, rule='iqr', trust=1.5):
        """n_new points chosen one by one with the kriging believer (the latent variance updated as if each chosen
        point had been evaluated at its mean), maximising rule 'iqr' (default): the interquantile range of the
        unnormalised posterior, exp(f) sinh(0.6745 s) x prior (the pointwise loss of Jarvenpaa et al. 2021 and VBMC's
        imiqr; far less extreme than 'bape', the variance exp(2f + s^2)(exp(s^2) - 1) x prior^2, which over-explores
        where s is large). Candidates: quasi-random points of the box within `trust` of the models (z units) where the
        predicted AIC - AIC_min < 30 S2."""
        C = qmc.Sobol(d=self.d, scramble=True, seed=seed).random(n_cand)          # candidates: the whole box ...
        ok = np.ones(len(C), bool) if inside is None else inside(C)
        near = self.near_data(C[ok], trust)
        if not near.any():                               # (2026-11-23) no candidate within trust: the 1% nearest
            dist = cKDTree(self._Z).query(self._z(C[ok]))[0]
            fin = np.isfinite(dist)
            near = (dist <= np.percentile(dist[fin], 1)) if fin.any() else np.ones(len(dist), bool)
            warnings.warn('no candidate within trust %g of the models: the 1%% nearest kept' % trust)
        ok[ok] &= near
        C = C[ok]
        mu, _ = self.predict(C, with_sd=False)
        keep = mu < 30 * self.S2                                                     # ... where a fit is plausible
        if keep.sum() < 4 * n_new:
            keep = np.argsort(mu)[:max(4 * n_new, 64)]
        C, mu = C[keep], mu[keep]
        lp = np.zeros(len(C)) if log_prior is None else log_prior(C)
        Zc = self._z(C)
        Zt = self._Z.copy()
        L = np.linalg.cholesky(_matern52(Zt, Zt, self.ls, self.amp ** 2) + self.noise ** 2 * np.eye(len(Zt)))
        chosen = []
        f = -mu / (2 * self.S2)
        for _ in range(n_new):
            Ks = _matern52(Zc, Zt, self.ls, self.amp ** 2)
            v = solve_triangular(L, Ks.T, lower=True)
            var = np.maximum(self.amp ** 2 - (v ** 2).sum(0), 1e-12)
            s2 = var / (2 * self.S2) ** 2
            if rule == 'bape':
                la = 2 * f + s2 + np.log(np.expm1(np.minimum(s2, 50.0))) + 2 * lp
            else:
                la = f + np.log(np.sinh(np.minimum(0.6745 * np.sqrt(s2), 50.0)) + 1e-300) + lp
            la[chosen] = -np.inf
            j = int(np.argmax(la))
            chosen.append(j)
            # add the point (kriging believer: the mean does not change, the variance does): extend the Cholesky
            k = _matern52(Zc[j:j + 1], Zt, self.ls, self.amp ** 2)[0]
            l12 = solve_triangular(L, k, lower=True)
            l22 = np.sqrt(max(self.amp ** 2 + self.noise ** 2 - l12 @ l12, 1e-12))
            L = np.block([[L, np.zeros((len(L), 1))], [l12[None, :], np.array([[l22]])]])
            Zt = np.vstack([Zt, Zc[j:j + 1]])
        return C[chosen]


def cross_validate(em, U, y, k=10, seed=1, refit_bowl=True):
    """K-fold CV of a LocalEmulator with its hyperparameters fixed (each fold refits the bowl unless refit_bowl is
    False, and the GP weights). Returns (held-out prediction of AIC - y_min for every training model, its sd with the
    noise, actual AIC - y_min)."""
    from sklearn.model_selection import KFold
    U, y = np.asarray(U, float), np.asarray(y, float)
    sel = (y - em.y_min) < em.t_train * em.S2
    Us, ys = U[sel], y[sel]
    pred, sdv = np.empty(len(ys)), np.empty(len(ys))
    for tr, te in KFold(min(k, len(ys)), shuffle=True, random_state=seed).split(Us):
        e = LocalEmulator(Us[tr], ys[tr], em.S2, t_train=np.inf, ls_min=em.ls_bounds[0], ls_max=em.ls_bounds[1],
                          noise_bounds=em.noise_bounds, y_ref=em.y_min, hyper=(em.amp, em.ls, em.noise),
                          bowl=None if refit_bowl else (em.c, em.u0, em.Lc), mean=em.mean_kind, good=em.good)
        m, s = e.predict(Us[te])
        pred[te], sdv[te] = m, np.sqrt(s ** 2 + em.noise ** 2)
    return pred, sdv, ys - em.y_min


def cv_report(pred, sdv, actual, S2):
    """Errors within 10 S2, selected by the actual value (winner's curse included) and by the prediction (fair)."""
    out = {}
    for name, m in (('by actual', actual < 10 * S2), ('by prediction', pred < 10 * S2)):
        e = (pred - actual)[m]
        z = e / sdv[m]
        out[name] = dict(n=int(m.sum()), rms=float(np.sqrt(np.mean(e ** 2))) if m.any() else np.nan,
                         bias=float(e.mean()) if m.any() else np.nan, z_rms=float(np.sqrt(np.mean(z ** 2))) if m.any() else np.nan)
    return out
