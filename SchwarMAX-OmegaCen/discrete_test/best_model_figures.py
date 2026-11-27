#!/usr/bin/env python3
"""Data against model for the best model of the Sobol run (and, in the PM histograms, the best model with effectively
no black hole, M_bh < 1e3 Msun), with the orbit weights the L4 run saved (weights_<first index>.npz):

1. GH maps outside 10": the library's GH design rebuilt on the CPU (make_cluster_hybrid_aic stages, one star, the
   grid's settings; XLA path) times the saved weights. LOS: V, sigma, h3, h4; PM radial and tangential: sigma, h3, h4
   (the PM mean is not fitted). Model V = v0 + sqrt(2) s h1, sigma = s (1 + sqrt(2) h2) (first order in h1, h2, about
   the data's v0 and s); residual = (data - model) / error of the fitted GH coefficient. Also chi2_kin of this
   combination, against the grid's value (the CPU rebuild of a chaotic orbit differs from the GPU's, as before).
2. PM histograms inside 10" in sky annuli 0-2", 2-5", 5-10": every orbit re-integrated on the CPU (the cluster DOPRI5
   with dense output, the grid's settings, the same initial conditions), each sample and its 3 exact images (z-mirror,
   (v_R, v_z) flip, both) and the counter-rotating twin projected on the sky; per orbit the time fraction in each
   annulus and velocity bin; weighted by the saved weights; convolved with the annulus' median PM error; normalised.
   Data: the corrected PMs of the 2431 stars (radial and tangential on the sky), normalised, Poisson errors.

Usage (astro312): python best_model_figures.py results=<.../sobol_v1/results.jsonl> out=<dir> [n_batch=500]
"""
import glob
import json
import os
import sys
import time

import numpy as np

from common import DATA, WS
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from constants import KPCGYR_TO_KMS
from utils import makeRotationMatrix
from model_cluster import (sample_cluster_ic_tail, cluster_initial_velocities, cluster_tail_velocities,
                           make_cluster_potential)
from model_cluster_hybrid import make_cluster_hybrid_aic, deproject_cluster_mge_jax
from nnls_star import cv_folds, meff_draws

sys.path.insert(0, str(WS))
from cluster_integrator import integrate_dopri5_dense_traj  # noqa: E402

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
ANNULI = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
VB = np.arange(-90.0, 91.0, 3.0)                       # velocity bin edges [km/s]
FAST = dict(n_orb_batch=1100, chunk_size=250, star_kernel='xla', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, pass1_N_max=500)


def weights_of(folder, index):
    for f in glob.glob(os.path.join(folder, 'weights_*.npz')):
        z = np.load(f)
        if index in z['index']:
            k = int(np.where(z['index'] == index)[0][0])
            return z['weights'][k].astype(np.float64), float(z['log10_lambda'][k])
    raise KeyError(index)


def setup():
    z = np.load(DATA/DICT)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    return d, meta, mge_obs


def gh_maps(d, meta, mge_obs, th, w, grid_row, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    tail = sample_cluster_ic_tail(500, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(len(eps), 10)
    noise = meff_draws(meta["nLOS"] + 2*meta["nPM"], len(eps), 10, 0)[0]
    _, stg = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                     return_stages=True, **FAST)
    tj = {k: jnp.float32(v) for k, v in th.items()}
    tj['log10_lambda'] = jnp.float32(2.0)
    t0 = time.time()
    v0 = stg['pass1'](tj)
    lib = stg['pass2_one_star'](tj, v0)
    A = [np.asarray(lib[f"A_h{k}"], np.float64) for k in (1, 2, 3, 4)]
    g = np.asarray(lib["gamma_kin"], np.float64)
    g = np.where(np.abs(g) > 1e-8, g, 1.0)
    f = np.stack([a @ w for a in A]) / g                   # (4, n_kin) model GH
    y, e = np.asarray(lib["y_h"], np.float64), np.asarray(lib["e_h"], np.float64)
    ok = e < 1e9
    chi2 = float(np.sum(np.where(ok, ((f - y) / np.where(ok, e, 1.0))**2, 0.0)))
    print(f"GH design rebuilt on the CPU ({time.time() - t0:.0f} s); chi2_kin with the saved weights {chi2:.1f} "
          f"(grid, L4 library: {grid_row:.1f}) over {ok.sum()} rows", flush=True)
    nL, nP = meta["nLOS"], meta["nPM"]
    as_kpc = meta["distance_kpc"] / 206264.806
    (x0, x1), (y0, y1) = np.asarray(d["XY_minmax"]) / as_kpc
    nX, nY = (int(v) for v in d["nX_nY"])

    def paint(vals, mapping):
        img = np.full(nX * nY, np.nan)
        b = np.asarray(mapping)[:nX * nY].astype(int)
        m = b >= 0
        img[m] = vals[b[m]]
        return img.reshape(nY, nX)
    res = (y - f) / np.where(ok, e, np.inf)
    rows = []
    s_los, v_los = np.asarray(d["s_los"]), np.asarray(d["v0_los"])
    rows.append(('LOS V [km/s]', v_los, v_los + np.sqrt(2) * s_los * f[0, :nL], res[0, :nL], d['los_bin_mapping']))
    rows.append(('LOS $\\sigma$ [km/s]', s_los, s_los * (1 + np.sqrt(2) * f[1, :nL]), res[1, :nL], d['los_bin_mapping']))
    rows.append(('LOS $h_3$', y[2, :nL], f[2, :nL], res[2, :nL], d['los_bin_mapping']))
    rows.append(('LOS $h_4$', y[3, :nL], f[3, :nL], res[3, :nL], d['los_bin_mapping']))
    s_pm = np.asarray(d["s_pm"])
    for c, name in ((0, 'PM radial'), (1, 'PM tangential')):
        sl = slice(nL + c * nP, nL + (c + 1) * nP)
        rows.append((f'{name} $\\sigma$ [km/s]', s_pm[c], s_pm[c] * (1 + np.sqrt(2) * f[1, sl]), res[1, sl], d['pm_bin_mapping']))
        rows.append((f'{name} $h_3$', y[2, sl], f[2, sl], res[2, sl], d['pm_bin_mapping']))
        rows.append((f'{name} $h_4$', y[3, sl], f[3, sl], res[3, sl], d['pm_bin_mapping']))
    for tag, sel in (('los', rows[:4]), ('pm', rows[4:])):
        fig, axs = plt.subplots(len(sel), 3, figsize=(12.5, 3.6 * len(sel)), squeeze=False)
        for r, (name, dv, mv, rv, mp) in enumerate(sel):
            lo_, hi_ = np.nanpercentile(np.concatenate([dv, mv]), [2, 98])
            for c, (vals, lab, cm, lim) in enumerate(((dv, 'data', 'RdYlBu_r', (lo_, hi_)), (mv, 'model', 'RdYlBu_r', (lo_, hi_)),
                                                     (rv, '(data - model) / error', 'coolwarm', (-3, 3)))):
                ax = axs[r, c]
                im = ax.imshow(paint(np.asarray(vals, float), mp), origin='lower', extent=(x0, x1, y0, y1), cmap=cm,
                               vmin=lim[0], vmax=lim[1], aspect='equal', interpolation='nearest')
                ax.add_patch(plt.Circle((0, 0), 10.0, fill=False, color='k', lw=0.8))
                ax.set_title(f'{name}: {lab}', fontsize=10)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                if r == len(sel) - 1:
                    ax.set_xlabel('X [arcsec]')
                if c == 0:
                    ax.set_ylabel('Y [arcsec]')
            chi_r = float(np.nansum(rv[np.isfinite(rv)]**2))
            axs[r, 2].text(0.02, 0.02, f'$\\chi^2$ = {chi_r:.0f} / {np.isfinite(rv).sum()} bins', transform=axs[r, 2].transAxes,
                           fontsize=9, bbox=dict(fc='w', ec='none', alpha=0.7))
        fig.suptitle('Best model of the Sobol run against the data: GH maps outside 10"\n('
                     + ', '.join(f'{k} {th[k]:.4g}' for k in PARAMS) + f'; $\\chi^2_{{kin}}$ = {chi2:.0f} for {ok.sum()} rows)',
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(out, f'best_model_gh_maps_{tag}.png'), dpi=95)
        plt.close(fig)
    return chi2


def pm_histograms(d, meta, mge_obs, models, out, n_batch=500):
    """models: list of (label, theta, weights). Returns {label: (n_ann, 2, n_v) normalised model densities}."""
    as_kpc = meta["distance_kpc"] / 206264.806
    tail = sample_cluster_ic_tail(500, n_real=d["ic_normal"].shape[1], seed=20261028)
    hists = {}
    for label, th, w in models:
        t0 = time.time()
        L, Sg, P, Q, _ = deproject_cluster_mge_jax(jnp.asarray(mge_obs['L'], jnp.float32),
                                                   jnp.asarray(mge_obs['sigma_arcsec'], jnp.float32),
                                                   jnp.asarray(mge_obs['q_obs'], jnp.float32), th['inc_deg'],
                                                   mge_obs['distance_kpc'])
        dens, pot, acc = make_cluster_potential(L, Sg, P, Q)
        params = {k: jnp.float32(th[k]) for k in ('ML', 'M_bh', 'M_rem', 'a_rem')}
        rot = np.asarray(makeRotationMatrix(0.0, th['inc_deg'], 0.0), np.float64)
        w0, Tc = cluster_initial_velocities(jnp.asarray(d['w0_pos'], jnp.float32), jnp.asarray(d['ic_normal'], jnp.float32),
                                            pot, acc, dens, {}, params)
        wt, Tt = cluster_tail_velocities(*(jnp.asarray(a, jnp.float32) for a in tail), pot, acc, dens, {}, params)
        W0 = jnp.concatenate([w0[:, 0], wt[:, 0]])
        T0 = jnp.concatenate([Tc[:, 0], Tt[:, 0]])
        n_int = W0.shape[0]
        acc_fn = lambda x, y, z: acc(x, y, z, {}, params)                      # noqa: E731
        integ = jax.jit(jax.vmap(lambda w, t: integrate_dopri5_dense_traj(
            w, acc_fn, 4000, t / 100.0, jnp.full(6, 1e-14, jnp.float32), 1e-6, 1e-14, 3e-3, n_sub=4)[1:3]))
        H = np.zeros((2 * n_int, len(ANNULI), 2, len(VB) - 1))                # per column: annulus x (R, T) x v
        for b0 in range(0, n_int, n_batch):
            dts, dense = (np.asarray(a, np.float64) for a in integ(W0[b0:b0 + n_batch], T0[b0:b0 + n_batch]))
            nb = dts.shape[0]
            wt_s = np.repeat(dts / 4.0, 4, axis=1)                             # (nb, 16000) sample weights
            ttot = wt_s.sum(1)
            s = dense.reshape(nb, -1, 6)
            for twin in (0, 1):
                y6 = s * (np.array([1, -1, 1, 1, -1, 1]) if twin else 1.0)
                x, yy, zz, vx, vy, vz = (y6[..., i] for i in range(6))
                R = np.hypot(x, yy) + 1e-30
                cp, sp = x / R, yy / R
                vR = vx * cp + vy * sp
                vP = -vx * sp + vy * cp
                for mz, fl in ((1, 1), (-1, 1), (1, -1), (-1, -1)):          # I, M, TP, MTP
                    Z = mz * zz
                    vRi, vZi = fl * vR, mz * fl * vz
                    vxi, vyi = vRi * cp - vP * sp, vRi * sp + vP * cp
                    X = (rot[0, 0] * x + rot[0, 1] * yy + rot[0, 2] * Z) / as_kpc
                    Y = (rot[1, 0] * x + rot[1, 1] * yy + rot[1, 2] * Z) / as_kpc
                    VX = (rot[0, 0] * vxi + rot[0, 1] * vyi + rot[0, 2] * vZi) * KPCGYR_TO_KMS
                    VY = (rot[1, 0] * vxi + rot[1, 1] * vyi + rot[1, 2] * vZi) * KPCGYR_TO_KMS
                    Rs = np.hypot(X, Y)
                    m = Rs < ANNULI[-1][1]
                    if not m.any():
                        continue
                    io, ii = np.nonzero(m)
                    Xs, Ys, Rss = X[m], Y[m], Rs[m] + 1e-30
                    pr = (Xs * VX[m] + Ys * VY[m]) / Rss
                    pt = (Xs * VY[m] - Ys * VX[m]) / Rss
                    ww = wt_s[io, ii] / (4.0 * ttot[io])
                    ann = np.searchsorted([a[1] for a in ANNULI], Rss, side='right')
                    col = io + b0 + twin * n_int
                    for comp, v in ((0, pr), (1, pt)):
                        kv = np.searchsorted(VB, v) - 1
                        ok = (kv >= 0) & (kv < len(VB) - 1) & (ann < len(ANNULI))
                        np.add.at(H, (col[ok], ann[ok], comp, kv[ok]), ww[ok])
        Hm = np.tensordot(w, H, axes=(0, 0))                                   # (n_ann, 2, n_v)
        hists[label] = Hm
        print(f"{label}: {n_int} orbits integrated and projected ({time.time() - t0:.0f} s); light fraction per annulus "
              f"{np.round(Hm[:, 0].sum(1) / w.sum(), 5)}", flush=True)
    return hists


def plot_histograms(hists, out, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = star_data.load()
    X, Y = st['X_as'], st['Y_as']
    R = np.hypot(X, Y)
    vX, vY = st['v'][:, 0], st['v'][:, 1]
    pr = (X * vX + Y * vY) / R
    pt = (X * vY - Y * vX) / R
    er = np.hypot(X * st['e'][:, 0], Y * st['e'][:, 1]) / R
    et = np.hypot(X * st['e'][:, 1], Y * st['e'][:, 0]) / R
    vc = 0.5 * (VB[1:] + VB[:-1])
    dv = np.diff(VB)
    fig, axs = plt.subplots(2, len(ANNULI), figsize=(15, 8.5), sharex=True)
    styles = (('C0', '-'), ('C3', '--'), ('C2', ':'))
    for a, (r0, r1) in enumerate(ANNULI):
        m = (R >= r0) & (R < r1)
        for comp, (v, e, name) in enumerate(((pr, er, 'radial'), (pt, et, 'tangential'))):
            ax = axs[comp, a]
            h, _ = np.histogram(v[m], VB)
            n = m.sum()
            dens = h / (n * dv)
            ax.errorbar(vc[h > 0], dens[h > 0], yerr=np.sqrt(h[h > 0]) / (n * dv[h > 0]), fmt='o', ms=3.5, color='k',
                        label=f'data ({n} stars)', zorder=5)
            sig_e = float(np.median(e[m]))
            kern = np.exp(-0.5 * ((vc - vc.mean()) / sig_e)**2)
            kern /= kern.sum()
            for (label, Hm), (col, ls) in zip(hists.items(), styles):
                mod = np.convolve(Hm[a, comp], kern, mode='same')
                mod = mod / (mod.sum() * dv)
                ax.plot(vc, mod, color=col, ls=ls, lw=1.6, label=label)
            ax.set_yscale('log')
            ax.set_ylim(3e-5, 0.1)
            ax.set_title(f'{r0:g}-{r1:g}": PM {name} (median error {sig_e:.1f} km/s)', fontsize=10)
            if a == 0:
                ax.set_ylabel('probability density [1/(km/s)]')
            if comp == 1:
                ax.set_xlabel('velocity [km/s]')
            if a == 0 and comp == 0:
                ax.legend(fontsize=8.5, loc='upper left')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, 'best_model_pm_histograms.png'), dpi=100)
    plt.close(fig)


def main(results, out, n_batch=500):
    n_batch = int(n_batch)
    folder = os.path.dirname(results)
    res = [json.loads(l) for l in open(results) if l.strip()]
    best = min(res, key=lambda r: r['AIC_best'])
    nobh = min((r for r in res if r['theta']['M_bh'] < 1e3), key=lambda r: r['AIC_best'])
    d, meta, mge_obs = setup()
    os.makedirs(out, exist_ok=True)
    wb, lb = weights_of(folder, best['index'])
    wn, ln = weights_of(folder, nobh['index'])
    k = best['log10_lambdas'].index(lb)
    print(f"best: #{best['index']} AIC {best['AIC_best']:.1f} (log10 lambda {lb:g}); no-BH: #{nobh['index']} AIC "
          f"{nobh['AIC_best']:.1f} (+{nobh['AIC_best'] - best['AIC_best']:.1f}, M_bh {nobh['theta']['M_bh']:.0f})", flush=True)
    chi2 = gh_maps(d, meta, mge_obs, best['theta'], wb, best['chi2_kin'][k], out)
    hists = pm_histograms(d, meta, mge_obs, [
        (f"best model (M_bh {best['theta']['M_bh']:.2g})", best['theta'], wb),
        (f"best with M_bh < 1e3 ({nobh['theta']['M_bh']:.0f}; dAIC +{nobh['AIC_best'] - best['AIC_best']:.0f})",
         nobh['theta'], wn)], out, n_batch)
    plot_histograms(hists, out, 'Proper motions of the 2431 stars inside 10" against the models (orbits re-integrated on '
                    'the CPU with the saved weights; model convolved with the median PM error)')
    np.savez(os.path.join(out, 'best_model_pm_histograms.npz'), v_edges=VB, annuli=np.array(ANNULI),
             **{f"model_{i}": h for i, h in enumerate(hists.values())})
    json.dump(dict(best=best['index'], nobh=nobh['index'], chi2_kin_cpu=chi2), open(os.path.join(out, 'best_model_figures.json'), 'w'))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
