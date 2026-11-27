#!/usr/bin/env python3
"""History matching of the hybrid model's AIC surface with a Gaussian-process emulator (ADDED 2026-11-20 for
SchwarMAX_OmegaCen_hybrid_hm.ipynb, whose builder embeds this file's source in a cell, so Drive needs no copy of it;
the synthetic test is test_emulator_hm.py).

The posterior is p(theta) ~ exp(-AIC(theta) / (2 S2)) on the design box, uniform in the unit cube u (log10 for M_bh,
M_rem, a_rem; linear for M/L and the inclination). One AIC costs ~35 s on the L4, so the models are placed in waves:
  wave 0: the first n0 points of the box's scrambled Sobol sequence (seed 20261105: the sobol_v1 run's design);
  wave k >= 1: an emulator E is trained on every model so far. The box is cut to the region where E cannot rule out
    a plausible fit, I(u) = (mu(u) - T) / sqrt(sd(u)^2 + sd_noise^2) < I_cut, with mu = the predicted AIC minus the
    lowest AIC so far, T the plausibility threshold (AIC units) and sd the emulator's own uncertainty. The wave's new
    models are the first n_in points of a fresh Sobol sequence that fall in the region, plus n_out further points
    of the box's sequence anywhere in the box (a guard against a wrongly cut region).
Only the latest emulator decides the region, so a region cut by an earlier, poorer emulator can come back.

The emulator (the fixes listed in SESSION_RECORD_2026-11-04_to_11-20.md, sec. 3):
  - target t = min(AIC - AIC_min, cap): every model is used, those far above the minimum at the cap, so they hold the
    emulator up where a GP would otherwise relax to its mean;
  - mean function m(u) = min(quadratic in u, cap), weighted least squares (weights 1 / (1 + t/T)) on the models below
    the cap, so away from the models the emulator follows the bowl, not a constant (the box-edge minima of
    emulator_sobol.py);
  - GP coordinates rotated to the eigenvectors of the quadratic's Hessian (the M_rem-a_rem valley along one axis);
  - GP on the residual t - m: constant x Matern(5/2, one length per rotated axis, >= ls_min) + white noise with a
    floor (sd_noise >= noise_floor AIC units; one AIC evaluation scatters by ~5, the rebuild check of 2026-11-06);
  - calibration by K-fold cross-validation with the fitted kernel: the emulator sd is scaled up by the rms of the
    standardised held-out errors of the plausible models when that exceeds 1, and I_cut is raised until no held-out
    plausible model would have been cut.
Posterior, three ways: the emulator mean on a large Sobol set of the box (quasi-Monte Carlo importance weights, which
cannot get stuck in a local minimum), emcee on the emulator mean (walkers started from the quasi-Monte Carlo
posterior), and the evaluated models weighted by exp(-dAIC/2S2) / (design density), without the emulator.
"""
import warnings

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

HM_PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')


def box_sobol(n, seed=20261105, d=5):
    """The first n points of the box's scrambled Sobol sequence (the first N of a longer one with the same seed are
    the N-point design, so this extends the sobol_v1 design)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return qmc.Sobol(d=d, scramble=True, seed=seed).random(n)


def unit_to_theta(U, ranges, log, params=HM_PARAMS):
    """Unit-cube points -> parameter dicts in the model's units (the grid notebook's formulas, bit for bit)."""
    out = []
    for row in np.atleast_2d(U):
        p = {}
        for k, x in zip(params, row):
            lo, hi = ranges[k]
            p[k] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if log.get(k) else float(lo + x * (hi - lo))
        out.append(p)
    return out


def theta_to_unit(thetas, ranges, log, params=HM_PARAMS):
    """Parameter dicts -> unit-cube points (inverse of unit_to_theta)."""
    U = np.empty((len(thetas), len(params)))
    for i, th in enumerate(thetas):
        for j, k in enumerate(params):
            lo, hi = ranges[k]
            v = th[k]
            U[i, j] = (np.log(v / lo) / np.log(hi / lo)) if log.get(k) else (v - lo) / (hi - lo)
    return U


def unit_to_plot(U, ranges, log, params=HM_PARAMS):
    """Unit-cube points -> plot coordinates (log10 for the log parameters)."""
    U = np.atleast_2d(U)
    Z = np.empty_like(U)
    for j, k in enumerate(params):
        lo, hi = ranges[k]
        Z[:, j] = (np.log10(lo) + U[:, j] * np.log10(hi / lo)) if log.get(k) else lo + U[:, j] * (hi - lo)
    return Z


def quad_features(V):
    """(n, d) -> (n, 1 + d + d(d+1)/2): 1, v_i, v_i v_j (i <= j)."""
    n, d = V.shape
    iu = np.triu_indices(d)
    return np.hstack([np.ones((n, 1)), V, (V[:, :, None] * V[:, None, :])[:, iu[0], iu[1]]])


def quad_hessian(beta, d):
    """The Hessian of the quadratic with coefficients beta (quad_features order)."""
    iu = np.triu_indices(d)
    H = np.zeros((d, d))
    H[iu] = beta[1 + d:]
    return H + H.T                                 # diagonal: 2 q_ii; off-diagonal: q_ij


class Emulator:
    """The emulator of the module docstring. U (n, d) unit-cube points, y (n,) AIC values, T the plausibility
    threshold and cap the target cap (AIC units). kernel/rot/scale given = reuse them (cross-validation folds)."""

    def __init__(self, U, y, T, cap, noise_floor=5.0, ls_min=0.05, rotate=True, n_restarts=3, seed=0, y_ref=None,
                 kernel=None, rot=None, scale=None):
        U, y = np.asarray(U, float), np.asarray(y, float)
        d = U.shape[1]
        self.T, self.cap, self.d, self.rotate = float(T), float(cap), d, rotate
        self.y_min = float(y.min()) if y_ref is None else float(y_ref)
        t = np.minimum(y - self.y_min, self.cap)
        below = t < self.cap
        F = quad_features(U - 0.5)
        nq = F.shape[1]
        self.quadratic = bool(below.sum() >= 2 * nq)
        if self.quadratic:
            sw = np.sqrt(1.0 / (1.0 + np.maximum(t[below], 0.0) / self.T))
            A, b = F[below] * sw[:, None], t[below] * sw
            G = A.T @ A
            self.beta = np.linalg.solve(G + 1e-8 * np.trace(G) / nq * np.eye(nq), A.T @ b)
        else:                                       # too few models below the cap for a quadratic: a constant mean
            self.beta = np.zeros(nq)
            self.beta[0] = float(np.mean(t[below])) if below.any() else self.cap
        if rot is not None:
            self.rot = np.asarray(rot, float)
        elif rotate and self.quadratic:
            self.rot = np.linalg.eigh(quad_hessian(self.beta, d))[1]
        else:
            self.rot = np.eye(d)
        r = t - self.mean_fn(U)
        self.scale = float(scale) if scale is not None else max(float(np.std(r)), 1.0)
        if kernel is None:
            nf = (noise_floor / self.scale) ** 2
            k = (ConstantKernel(1.0, (1e-3, 1e3))
                 * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(ls_min, 10.0), nu=2.5)
                 + WhiteKernel(2 * nf, (nf, max(100 * nf, (50.0 / self.scale) ** 2))))
            self.gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=n_restarts, random_state=seed)
        else:
            self.gp = GaussianProcessRegressor(kernel, optimizer=None, normalize_y=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.gp.fit(self._z(U), r / self.scale)
        self.noise_var = float(self.gp.kernel_.k2.noise_level) * self.scale ** 2      # AIC^2
        self.calib = 1.0
        self.n_train = len(y)
        self._U, self._y = U, y

    def state(self):
        """Plain data (NumPy arrays, floats, the fitted sklearn kernel) from which from_state rebuilds this emulator
        exactly (the fit with a fixed kernel is deterministic); pickle this, not the object."""
        return dict(U=self._U, y=self._y, T=self.T, cap=self.cap, y_min=self.y_min, kernel=self.gp.kernel_,
                    rot=self.rot, scale=self.scale, calib=self.calib, rotate=self.rotate)

    @classmethod
    def from_state(cls, s):
        em = cls(s['U'], s['y'], s['T'], s['cap'], y_ref=s['y_min'], kernel=s['kernel'], rot=s['rot'], scale=s['scale'],
                 rotate=s['rotate'])
        em.calib = s['calib']
        return em

    def _z(self, U):
        return (np.asarray(U, float) - 0.5) @ self.rot

    def mean_fn(self, U):
        return np.minimum(quad_features(np.asarray(U, float) - 0.5) @ self.beta, self.cap)

    def predict_mean(self, U):
        """The emulator's AIC - y_min at U (n, d)."""
        return self.mean_fn(U) + self.scale * self.gp.predict(self._z(U))

    def predict(self, U, chunk=4096):
        """(mu, sd): the predicted AIC - y_min and the emulator's own (calibrated) sd of it, without the noise."""
        U = np.atleast_2d(np.asarray(U, float))
        mu, sd = np.empty(len(U)), np.empty(len(U))
        nl = self.noise_var / self.scale ** 2
        for a in range(0, len(U), chunk):
            u = U[a:a + chunk]
            m, s = self.gp.predict(self._z(u), return_std=True)
            mu[a:a + chunk] = self.mean_fn(u) + self.scale * m
            sd[a:a + chunk] = self.calib * self.scale * np.sqrt(np.maximum(s ** 2 - nl, 0.0))
        return mu, sd

    def implausibility(self, U, chunk=4096):
        """(I, mu, sd) at U: I = (mu - T) / sqrt(sd^2 + noise variance)."""
        mu, sd = self.predict(U, chunk)
        return (mu - self.T) / np.sqrt(sd ** 2 + self.noise_var), mu, sd

    def describe(self):
        return ('%d models; mean %s; noise sd %.1f; kernel %s; sd calibration x%.2f'
                % (self.n_train, 'quadratic' if self.quadratic else 'constant', np.sqrt(self.noise_var),
                   self.gp.kernel_, self.calib))


def calibrate(em, U, y, k=10, I_cut=3.0, post_cut=None, seed=1):
    """K-fold cross-validation of em with its fitted kernel, rotation and scale (each fold refits its quadratic and
    the GP weights). Sets em.calib and returns (stats, held-out predictions of AIC - y_min)."""
    U, y = np.asarray(U, float), np.asarray(y, float)
    dA = y - em.y_min
    t = np.minimum(dA, em.cap)
    pred, sdf = np.empty(len(y)), np.empty(len(y))
    k = int(min(k, len(y)))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(U):
        e = Emulator(U[tr], y[tr], em.T, em.cap, y_ref=em.y_min, kernel=em.gp.kernel_, rot=em.rot, scale=em.scale)
        pred[te], sdf[te] = e.predict(U[te])
    sdn = np.sqrt(em.noise_var)
    err = pred - t
    z = err / np.sqrt(sdf ** 2 + sdn ** 2)
    near = dA < em.T
    ref = near if near.sum() >= 5 else (dA < em.cap)
    c = max(1.0, float(np.sqrt(np.mean(z[ref] ** 2)))) if ref.any() else 1.0
    em.calib = c
    I_ho = (pred - em.T) / np.sqrt((c * sdf) ** 2 + sdn ** 2)
    missed = near & (I_ho >= I_cut)
    I_eff = float(max(I_cut, I_ho[near].max() + 0.5)) if missed.any() else float(I_cut)

    def rms(m):
        return float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float('nan')
    post_cut = em.T if post_cut is None else post_cut
    stats = dict(n=int(len(y)), n_near=int(near.sum()), cv_rms_100=rms(dA < 100), cv_rms_post=rms(dA < post_cut),
                 cv_rms_T=rms(near), cv_bias_T=float(err[near].mean()) if near.any() else float('nan'),
                 z_rms_T=float(np.sqrt(np.mean(z[near] ** 2))) if near.any() else float('nan'), calib=c,
                 n_missed=int(missed.sum()), I_cut=I_eff, noise_sd=float(sdn), kernel=str(em.gp.kernel_),
                 quadratic=em.quadratic)
    return stats, pred


def select_region(em, n_in, seed, I_cut, physical=None, chunk=16384, max_points=2 ** 22):
    """The first n_in points of a fresh scrambled Sobol sequence (seed) with I < I_cut (and physical(u)); returns them
    and the fraction of the examined points that passed."""
    s = qmc.Sobol(d=em.d, scramble=True, seed=seed)
    keep, seen, passed = [], 0, 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        while len(keep) < n_in and seen < max_points:
            u = s.random(chunk)
            seen += chunk
            ok = np.ones(len(u), bool) if physical is None else physical(u)
            ok[ok] &= em.implausibility(u[ok])[0] < I_cut
            passed += int(ok.sum())
            keep.extend(u[ok])
    return np.array(keep[:n_in]).reshape(-1, em.d), passed / max(seen, 1)


def in_region(em, U, I_cut, physical=None):
    ok = np.ones(len(U), bool) if physical is None else physical(U)
    ok[ok] &= em.implausibility(U[ok])[0] < I_cut
    return ok


def design_density(U, n_box, regions):
    """The density of the design at U relative to the uniform box: (n_box + sum_k n_in_k 1[U in R_k] / V_k) / N.
    regions: [(n_in_k, V_k, member_k (n,) bool)]."""
    q = np.full(len(U), float(n_box))
    for n_in, V, member in regions:
        q += n_in * member / max(V, 1e-12)
    return q / (n_box + sum(r[0] for r in regions))


def wquantile(v, w, qs):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(qs, c, v[o])


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def summarize(Z, w=None, params=HM_PARAMS):
    w = np.ones(len(Z)) if w is None else w
    return {k: [float(x) for x in wquantile(Z[:, j], w, [0.16, 0.5, 0.84])] for j, k in enumerate(params)}


def qmc_posterior(em, Q, S2, physical=None, chunk=4096):
    """The emulator posterior on the Sobol set Q of the box: normalised weights exp(-mu/2S2) (and the version averaged
    over the emulator's uncertainty, exp(-mu/2S2 + sd^2/8S2^2)), with mu, sd."""
    mu, sd = em.predict(Q, chunk)
    ok = np.ones(len(Q), bool) if physical is None else physical(Q)
    lw = np.where(ok, -mu / (2 * S2), -np.inf)
    lm = np.where(ok, lw + sd ** 2 / (8 * S2 ** 2), -np.inf)
    w, wm = np.exp(lw - lw.max()), np.exp(lm - lm.max())
    return dict(w=w / w.sum(), w_marg=wm / wm.sum(), mu=mu, sd=sd)


def emcee_posterior(em, S2, start, physical=None, block=2000, max_steps=20000, tau_factor=50, seed=3, log_prior=None,
                    progress=False):
    """emcee on the emulator mean, walkers at `start` (n_walkers, d), in blocks until the chain is tau_factor x the
    longest autocorrelation time or max_steps. log_prior (ADDED 2026-11-21): None (uniform in the unit cube) or a
    function of u (n, d) -> (n,); progress: emcee's progress bar per block. Returns (flat chain, tau, steps,
    acceptance)."""
    import emcee
    nw, d = start.shape

    def logp(u):
        u = np.atleast_2d(u)
        ok = np.all((u >= 0) & (u <= 1), axis=1)
        if physical is not None:
            ok[ok] &= physical(u[ok])
        lp = np.full(len(u), -np.inf)
        if ok.any():
            lp[ok] = -em.predict_mean(u[ok]) / (2.0 * S2) + (0.0 if log_prior is None else log_prior(u[ok]))
        return lp
    sampler = emcee.EnsembleSampler(nw, d, logp, vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()
    state, steps = start, 0
    while steps < max_steps:
        state = sampler.run_mcmc(state, block, progress=progress)
        steps += block
        tau = sampler.get_autocorr_time(tol=0)
        if steps >= tau_factor * np.max(tau):
            break
    tau = np.where(np.isfinite(tau), tau, float(steps))      # (2026-11-23) a stuck chain gives NaN: the chain length
    burn = int(min(steps // 2, 5 * np.max(tau)))
    thin = max(1, int(0.5 * np.min(tau)))
    return (sampler.get_chain(discard=burn, thin=thin, flat=True), tau, steps,
            float(np.mean(sampler.acceptance_fraction)))
