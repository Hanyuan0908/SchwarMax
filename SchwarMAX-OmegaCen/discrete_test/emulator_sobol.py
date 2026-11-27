#!/usr/bin/env python3
"""Gaussian-process emulator of the AIC surface of the Sobol run (SchwarMAX_OmegaCen_hybrid_grid.ipynb), and the
posterior p(theta) ~ exp(-AIC(theta) / (2 S2)) with the temperature S2 = sigma_dAIC
(SchwarMAX_OmegaCen_sigma_daic.ipynb; Thomas & Lipka 2022).

Emulator: inputs on the design's unit cube (log10 for M_bh, M_rem, a_rem; linear for M/L and the inclination);
kernel = constant x Matern(5/2, one length per parameter) + white noise (the AIC jitter between libraries);
AIC_best = the AIC at each model's best lambda. Two targets (mode):
  'raw' (default; best in cross-validation, 2026-11-06): the AIC of the models within `cut` of the minimum. Far from
     them the GP relaxes to the mean of its training targets (hundreds above the minimum), which is negligible
     posterior weight at any temperature of tens;
  'log': t = ln(AIC_best - min + C) over ALL models.
Also the emulator-free posterior: the design points weighted by exp(-dAIC / (2 S2)) (each Sobol point is a draw from
the uniform prior), as a check of the emulator's.
Validation: K-fold cross-validation, the predicted against the actual AIC of held-out models.
Posterior: a uniform prior on the design box (log-uniform in M_bh, M_rem, a_rem, as sampled), emcee on the GP mean.

Usage (astro312):
  python emulator_sobol.py results=<.../results.jsonl> [cv=10] [mode=raw] [cut=2000] [C=20]   # fit + CV only
  python emulator_sobol.py results=<...> S2=<value or sigma_daic.json> [out=<dir>] [steps=4000]  # + posterior, corner
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
LABELS = (r'$\log_{10} M_\bullet$', r'$M/L$', r'$\log_{10} M_{\rm rem}$', r'$\log_{10} a_{\rm rem}$ [kpc]', r'$i$ [deg]')


def load(path):
    res = [json.loads(l) for l in open(path) if l.strip()]
    g = json.load(open(os.path.join(os.path.dirname(path), 'grid.json')))
    log = g.get('log', {})
    ranges = g['ranges']
    X = np.array([[r['theta'][k] for k in PARAMS] for r in res], float)
    lo = np.array([ranges[k][0] for k in PARAMS], float)
    hi = np.array([ranges[k][1] for k in PARAMS], float)
    islog = np.array([bool(log.get(k)) for k in PARAMS])
    y = np.array([r['AIC_best'] for r in res], float)
    return res, X, y, lo, hi, islog


def to_unit(X, lo, hi, islog):
    Z = np.where(islog, np.log10(np.maximum(X, 1e-300)), X)
    a, b = np.where(islog, np.log10(lo), lo), np.where(islog, np.log10(hi), hi)
    return (Z - a) / (b - a)


def from_unit(U, lo, hi, islog):
    a, b = np.where(islog, np.log10(lo), lo), np.where(islog, np.log10(hi), hi)
    Z = a + U * (b - a)
    return Z                                    # the posterior's coordinates: log10 for the log parameters


def make_gp(n_restarts=3):
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.full(5, 0.3), length_scale_bounds=(1e-3, 10.0),
                                                  nu=2.5) + WhiteKernel(1e-3, (1e-8, 1.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=0)


class Emulator:
    """AIC(theta) - min(training AIC) from a GP; mode 'raw' (models within `cut`) or 'log' (all models)."""

    def __init__(self, U, y, mode='raw', cut=2000.0, C=20.0):
        self.mode, self.C, self.ymin = mode, C, y.min()
        if mode == 'raw':
            m = y - y.min() < cut
            self.gp = make_gp().fit(U[m], y[m] - y.min())
        else:
            self.gp = make_gp().fit(U, np.log(y - y.min() + C))

    def daic(self, U):
        p = self.gp.predict(U)
        return p if self.mode == 'raw' else np.exp(p) - self.C


def cross_validate(U, y, mode, cut, C, k=10):
    """Each model's AIC predicted by an emulator trained without it (held-out folds over all models)."""
    pred = np.empty_like(y)
    for tr, te in KFold(k, shuffle=True, random_state=1).split(U):
        em = Emulator(U[tr], y[tr], mode, cut, C)
        pred[te] = em.daic(U[te]) + em.ymin
    return pred


def main(results, cv=10, mode='raw', cut=2000.0, C=20.0, S2=None, out=None, steps=4000):
    cv, cut, C, steps = int(cv), float(cut), float(C), int(steps)
    res, X, y, lo, hi, islog = load(results)
    U = to_unit(X, lo, hi, islog)
    dA = y - y.min()
    print(f"{len(y)} models; AIC min {y.min():.1f}; within 30 / 100 / 500 of the min: {(dA < 30).sum()} / "
          f"{(dA < 100).sum()} / {(dA < 500).sum()}", flush=True)
    t0 = time.time()
    pred = cross_validate(U, y, mode, cut, C, cv)
    err = pred - y
    for cut in (100, 500, 2000):
        m = dA < cut
        print(f"{cv}-fold CV, models with dAIC < {cut:4d} ({m.sum():3d}): rms error {np.sqrt(np.mean(err[m]**2)):6.1f}, "
              f"median |error| {np.median(np.abs(err[m])):5.1f}, mean error {err[m].mean():+6.1f}", flush=True)
    print(f"   ({time.time() - t0:.0f} s)", flush=True)
    em = Emulator(U, y, mode, cut, C)
    gp = em.gp
    print(f"emulator mode {mode!r}" + (f", trained on the {(dA < cut).sum()} models with dAIC < {cut:g}" if mode == 'raw' else '')
          + "; fitted kernel:", gp.kernel_, flush=True)
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(dict(cv=cv, mode=mode, cut=cut, C=C, kernel=str(gp.kernel_), aic=y.tolist(), cv_pred=pred.tolist()),
                  open(os.path.join(out, 'emulator_cv.json'), 'w'))
    if S2 is None:
        return
    if isinstance(S2, str) and S2.endswith('.json'):
        S2 = json.load(open(S2))['S2']
    S2 = float(S2)
    import emcee
    import corner
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def logp(u):
        u = np.atleast_2d(u)
        ok = np.all((u >= 0) & (u <= 1), axis=1)
        lp = np.full(len(u), -np.inf)
        if ok.any():
            lp[ok] = -em.daic(u[ok]) / (2.0 * S2)
        return lp
    nw = 64
    rng = np.random.default_rng(3)
    start = U[np.argsort(y)[:nw]] + 1e-3 * rng.standard_normal((nw, 5))
    start = np.clip(start, 1e-4, 1 - 1e-4)
    sampler = emcee.EnsembleSampler(nw, 5, logp, vectorize=True)
    t0 = time.time()
    sampler.run_mcmc(start, steps, progress=False)
    try:
        tau = sampler.get_autocorr_time(tol=0)
    except Exception:
        tau = np.full(5, np.nan)
    burn = int(min(steps // 2, 5 * np.nanmax(tau))) if np.all(np.isfinite(tau)) else steps // 2
    chain = sampler.get_chain(discard=burn, flat=True)
    Z = from_unit(chain, lo, hi, islog)
    truth = json.load(open(os.path.join(os.path.dirname(results), 'grid.json')))
    print(f"emcee {nw} walkers x {steps} steps ({time.time() - t0:.0f} s); autocorrelation times {np.round(tau, 0)}; "
          f"acceptance {sampler.acceptance_fraction.mean():.2f}; burn-in {burn}", flush=True)
    q = np.percentile(Z, [16, 50, 84], axis=0)
    # the emulator-free check: the design points weighted by the likelihood (uniform-prior draws)
    wd = np.exp(-(y - y.min()) / (2.0 * S2))
    ess = wd.sum()**2 / (wd**2).sum()
    Zd = from_unit(U, lo, hi, islog)

    def wq(v, w, qs):
        o = np.argsort(v)
        c = np.cumsum(w[o]) / w.sum()
        return np.interp(qs, c, v[o])
    print(f"posterior medians and 16-84% ranges (emulator | design points weighted by exp(-dAIC/2S2), ESS {ess:.0f}):")
    summary = {}
    for j, k in enumerate(PARAMS):
        d16, d50, d84 = wq(Zd[:, j], wd, [0.16, 0.5, 0.84])
        summary[k] = dict(p16=q[0, j], p50=q[1, j], p84=q[2, j], log10=bool(islog[j]),
                          design_p16=d16, design_p50=d50, design_p84=d84)
        print(f"   {k:7s} {'log10 ' if islog[j] else '      '}{q[1, j]:8.4g} [{q[0, j]:.4g}, {q[2, j]:.4g}]   |   "
              f"{d50:8.4g} [{d16:.4g}, {d84:.4g}]")
    if out:
        meta_truth = TRUTH
        tv = [np.log10(meta_truth[k]) if islog[j] else meta_truth[k] for j, k in enumerate(PARAMS)]
        rng_box = [(np.log10(lo[j]), np.log10(hi[j])) if islog[j] else (lo[j], hi[j]) for j in range(5)]
        fig = corner.corner(Z, labels=LABELS, truths=tv, truth_color='C3', range=rng_box, bins=30, smooth=1.0,
                            quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3g',
                            levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False, fill_contours=True)
        best = from_unit(U[np.argsort(y)[:10]], lo, hi, islog)
        axes = np.array(fig.axes).reshape(5, 5)
        for j in range(5):                       # the emulator-free check on the diagonal, scaled to the chain's counts
            edges = np.linspace(*rng_box[j], 31)
            hc, _ = np.histogram(Z[:, j], edges)
            hd, _ = np.histogram(Zd[:, j], edges, weights=wd)
            axes[j, j].stairs(hd * hc.sum() / max(hd.sum(), 1e-300), edges, color='C1', lw=1.2)
        for i in range(5):
            for j in range(i):
                axes[i, j].plot(best[:, j], best[:, i], 'x', color='k', ms=4, alpha=0.7)
        fig.suptitle(f"Sobol run: GP emulator posterior, S$^2$ = $\\sigma_{{\\Delta AIC}}$ = {S2:.1f} "
                     f"(red: the mock's truth; crosses: the 10 best models; orange: design points weighted by "
                     f"exp(-dAIC/2S$^2$))", fontsize=11)
        fig.savefig(os.path.join(out, 'corner_emulator.png'), dpi=110)
        # the emulator-free posterior: the design points themselves, weighted by exp(-dAIC / (2 S2))
        fig2 = corner.corner(Zd, weights=wd, labels=LABELS, truths=tv, truth_color='C3', range=rng_box, bins=12,
                             smooth=1.0, quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3g',
                             levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False, fill_contours=True,
                             color='C1')
        axes2 = np.array(fig2.axes).reshape(5, 5)
        for i in range(5):
            for j in range(i):
                axes2[i, j].scatter(Zd[:, j], Zd[:, i], s=40 * wd / wd.max(), color='k', alpha=0.5, lw=0)
        fig2.suptitle(f"Sobol run, no emulator: the 1024 models weighted by exp(-dAIC / 2S$^2$), S$^2$ = {S2:.1f} "
                      f"(effective sample size {ess:.0f}; dots: models, size = weight; red: the mock's truth)", fontsize=11)
        fig2.savefig(os.path.join(out, 'corner_design_weighted.png'), dpi=110)
        np.save(os.path.join(out, 'posterior_samples.npy'), Z)
        json.dump(dict(S2=S2, mode=mode, cut=cut, design_ess=ess, summary=summary, tau=np.asarray(tau).tolist(),
                       burn=burn, walkers=nw, steps=steps),
                  open(os.path.join(out, 'posterior_summary.json'), 'w'), indent=1)
        print('saved', os.path.join(out, 'corner_emulator.png'), flush=True)


TRUTH = dict(M_bh=2e4, ML=9.322394957959165, M_rem=409961.76948113757, a_rem=0.0033414328677183387, inc_deg=132.0)

if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
