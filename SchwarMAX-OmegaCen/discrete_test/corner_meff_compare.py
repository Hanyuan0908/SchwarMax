#!/usr/bin/env python3
"""Corner plots of the Sobol run with and without the m_eff correction, at the same temperature S2 = sigma_dAIC
(m_eff is fixed per model, so sigma of the AIC difference and of the -2 ln L difference over data realisations are the
same number): score 'AIC_best' (chi2_kin - 2 ln L_star + 2 m_eff, at each model's best lambda) against 'm2lnL_best'
(chi2_kin - 2 ln L_star, at its own best lambda, which is always the smallest).
Two figures: the GP emulator posteriors (emulator_sobol.Emulator, mode 'raw', emcee), and the emulator-free version
(the design points weighted by exp(-d score / 2 S2)).
Usage (astro312): python corner_meff_compare.py results=<.../results.jsonl> S2=<value or json> out=<dir> [steps=4000]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

from emulator_sobol import PARAMS, LABELS, TRUTH, to_unit, from_unit, make_gp

warnings.filterwarnings("ignore")


def load(path, score):
    res = [json.loads(l) for l in open(path) if l.strip()]
    g = json.load(open(os.path.join(os.path.dirname(path), 'grid.json')))
    lo = np.array([g['ranges'][k][0] for k in PARAMS], float)
    hi = np.array([g['ranges'][k][1] for k in PARAMS], float)
    islog = np.array([bool(g.get('log', {}).get(k)) for k in PARAMS])
    X = np.array([[r['theta'][k] for k in PARAMS] for r in res], float)
    return X, np.array([r[score] for r in res], float), lo, hi, islog


def chain(U, y, S2, steps, cut=2000.0):
    import emcee
    m = y - y.min() < cut
    gp = make_gp().fit(U[m], y[m] - y.min())

    def logp(u):
        u = np.atleast_2d(u)
        ok = np.all((u >= 0) & (u <= 1), axis=1)
        lp = np.full(len(u), -np.inf)
        if ok.any():
            lp[ok] = -gp.predict(u[ok]) / (2.0 * S2)
        return lp
    nw = 64
    start = np.clip(U[np.argsort(y)[:nw]] + 1e-3 * np.random.default_rng(3).standard_normal((nw, 5)), 1e-4, 1 - 1e-4)
    s = emcee.EnsembleSampler(nw, 5, logp, vectorize=True)
    s.run_mcmc(start, steps, progress=False)
    tau = s.get_autocorr_time(tol=0)
    burn = int(min(steps // 2, 5 * np.max(tau)))
    return s.get_chain(discard=burn, flat=True), tau, gp.kernel_


def main(results, S2, out, steps=4000):
    import corner
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = int(steps)
    if str(S2).endswith('.json'):
        S2 = json.load(open(S2))['S2']
    S2 = float(S2)
    os.makedirs(out, exist_ok=True)
    runs = {}
    for score, name, col in (('AIC_best', 'AIC (with m_eff)', 'C0'), ('m2lnL_best', r'$-2\ln L$ (no m_eff)', 'C3')):
        X, y, lo, hi, islog = load(results, score)
        U = to_unit(X, lo, hi, islog)
        t0 = time.time()
        ch, tau, kern = chain(U, y, S2, steps)
        Z = from_unit(ch, lo, hi, islog)
        wd = np.exp(-(y - y.min()) / (2.0 * S2))
        runs[score] = dict(name=name, col=col, Z=Z, Zd=from_unit(U, lo, hi, islog), wd=wd, ess=wd.sum()**2 / (wd**2).sum())
        print(f"{score}: emulator kernel {kern}; chain tau {np.round(tau, 0)} ({time.time() - t0:.0f} s); design ESS "
              f"{runs[score]['ess']:.0f}", flush=True)
    rng_box = [(np.log10(lo[j]), np.log10(hi[j])) if islog[j] else (lo[j], hi[j]) for j in range(5)]
    tv = [np.log10(TRUTH[k]) if islog[j] else TRUTH[k] for j, k in enumerate(PARAMS)]

    def wq(v, w, qs):
        o = np.argsort(v)
        c = np.cumsum(w[o]) / w.sum()
        return np.interp(qs, c, v[o])
    summary = {}
    for kind in ('emulator', 'design'):
        fig = None
        for score, r in runs.items():
            Z, w = (r['Z'], None) if kind == 'emulator' else (r['Zd'], r['wd'])
            fig = corner.corner(Z, weights=w, fig=fig, labels=LABELS, range=rng_box, bins=30 if kind == 'emulator' else 12,
                                smooth=1.0, color=r['col'], levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)),
                                plot_datapoints=False, plot_density=False, fill_contours=False,
                                hist_kwargs=dict(density=True), contour_kwargs=dict(linewidths=1.4))
            for j, k in enumerate(PARAMS):
                q = np.percentile(Z[:, j], [16, 50, 84]) if w is None else wq(Z[:, j], w, [0.16, 0.5, 0.84])
                summary.setdefault(kind, {}).setdefault(score, {})[k] = [float(v) for v in q]
        corner.overplot_lines(fig, tv, color='k', lw=1, ls='--')
        handles = [plt.Line2D([], [], color=r['col'], lw=2, label=r['name']) for r in runs.values()]
        handles.append(plt.Line2D([], [], color='k', ls='--', label="the mock's truth"))
        fig.legend(handles=handles, loc='upper right', fontsize=13, frameon=False, bbox_to_anchor=(0.97, 0.97))
        what = ('GP emulator, emcee' if kind == 'emulator' else
                'no emulator: the 1024 models weighted by exp(-d/2S$^2$), ESS %.0f / %.0f'
                % (runs['AIC_best']['ess'], runs['m2lnL_best']['ess']))
        fig.suptitle(f"Sobol run (1024 models), S$^2$ = $\\sigma_{{\\Delta AIC}}$ = {S2:.1f}; {what}; 1 and 2 sigma contours",
                     fontsize=12)
        fig.savefig(os.path.join(out, f'corner_meff_compare_{kind}.png'), dpi=110)
        plt.close(fig)
    for kind in summary:
        print(f"\n{kind}: median [16%, 84%]   AIC (with m_eff)  |  -2 ln L (no m_eff)")
        for j, k in enumerate(PARAMS):
            a, b = summary[kind]['AIC_best'][k], summary[kind]['m2lnL_best'][k]
            print(f"   {('log10 ' if islog[j] else '') + k:13s} {a[1]:8.4g} [{a[0]:.4g}, {a[2]:.4g}]  |  "
                  f"{b[1]:8.4g} [{b[0]:.4g}, {b[2]:.4g}]   (truth {tv[j]:.4g})")
    json.dump(dict(S2=S2, summary=summary), open(os.path.join(out, 'corner_meff_compare.json'), 'w'), indent=1)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
