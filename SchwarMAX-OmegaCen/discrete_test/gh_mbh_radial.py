#!/usr/bin/env python3
"""Where in the GH maps (outside 10") does M_bh act? (2026-11-21; the follow-up of SchwarMAX_OmegaCen_split_aic.ipynb,
part A: the GH-only fit costs +26 to +31 in chi2_kin without a BH at the truth's other parameters, +99 to +105 at the
best hm_v1 model's, against 2-5 for a near-twin.)

For two sets of models, M_bh varied alone at fixed other parameters (the truth's, log10 lambda 2; the best hm_v1 model's,
log10 lambda 1.5): the reference M_bh, a near-twin (M_bh x 1.001) and M_bh = 1e2. Each library is rebuilt on the CPU
with the hm_v1 settings (make_cluster_hybrid_aic stages, XLA path; pass 2 with one star, which leaves the GH design
unchanged) and the GH maps are fitted alone (nnls_star.solve_logsplit_realisations with every star's multiplicity 0,
as the notebook's gh_only). Per GH bin and channel: chi2 of h1..h4; the model's sigma to first order,
s (1 + sqrt(2) h2). Outputs, per set: the bins' chi2 difference (no BH - reference, twin - reference) against the bin's
mean radius, summed in annuli and per channel and GH order, and the model sigma difference per annulus.
Usage (astro312): python gh_mbh_radial.py [out=../results/discrete_test]
"""
import json
import os
import sys
import time

import numpy as np

from common import DATA, RESULTS
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws, solve_logsplit_realisations

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
FAST = dict(n_orb_batch=1100, chunk_size=250, star_kernel='xla', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, pass1_N_max=500)
ANN = (10, 20, 30, 50, 100, 200, 400)                                     # annuli edges [arcsec]
HM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'grid', 'hm_v1', 'results.jsonl')


def bin_radii(d, mapping, n_bin, as_kpc):
    """Mean sky radius [arcsec] of each bin's pixels (the dict's grid)."""
    (x0, x1), _ = np.asarray(d["XY_minmax"]) / as_kpc
    nX, nY = (int(v) for v in d["nX_nY"])
    xe = np.linspace(x0, x1, nX + 1)
    xc = 0.5 * (xe[1:] + xe[:-1])
    X, Y = np.meshgrid(xc, xc, indexing='ij')
    R = np.hypot(X, Y).ravel()
    b = np.asarray(mapping)[:nX * nY].astype(int)
    m = b >= 0
    s = np.bincount(b[m], weights=R[m], minlength=n_bin)
    n = np.bincount(b[m], minlength=n_bin)
    return s / np.maximum(n, 1)


def main(out=str(RESULTS)):
    z = np.load(DATA/DICT)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    tail = sample_cluster_ic_tail(500, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(len(eps), 10)
    noise = meff_draws(meta["nLOS"] + 2 * meta["nPM"], len(eps), 10, 0)[0]
    _, stg = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                     return_stages=True, meff_star='boot_centred', aic_precision='highest', **FAST)
    nL, nP = meta["nLOS"], meta["nPM"]
    n_kin = nL + 2 * nP
    eps1 = jnp.asarray(eps[:1], jnp.float32)

    @jax.jit
    def gh_fit(lib, log10_lam):
        A_st, M_st = lib['aF'].T, lib['mF'].T                                        # one star
        e_h, y_h = lib['e_h'], lib['y_h']
        r = solve_logsplit_realisations(
            lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + eps1[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3],
            jnp.zeros((1, 4, n_kin), jnp.float32), jnp.zeros((1, 1), jnp.float32), lib['weights'][0],
            lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
            precision=FAST['solve_precision'])
        return r['w'][0], r['chi2_kin'][0]

    hm = [json.loads(l) for l in open(HM) if l.strip()]
    best = min(hm, key=lambda r: r['AIC_best'])
    tp = dict(meta['truth_params'], inc_deg=meta['inclination_deg'])
    SETS = (('truth', {k: tp[k] for k in PARAMS}, 2.0), ('best', dict(best['theta']), best['log10_lambda_best']))
    as_kpc = meta["distance_kpc"] / 206264.806
    R_los = bin_radii(d, d['los_bin_mapping'], nL, as_kpc)
    R_pm = bin_radii(d, d['pm_bin_mapping'], nP, as_kpc)
    R_row = np.concatenate([R_los, R_pm, R_pm])                                     # (n_kin,)
    chan = np.array(['LOS'] * nL + ['PM_R'] * nP + ['PM_T'] * nP)
    s_row = np.concatenate([np.asarray(d['s_los']), np.asarray(d['s_pm'])[0], np.asarray(d['s_pm'])[1]])
    out_all = {}
    for name, base, lam in SETS:
        res = {}
        for lab, mbh in (('ref', base['M_bh']), ('twin', base['M_bh'] * 1.001), ('noBH', 1e2)):
            t0 = time.time()
            th = {k: jnp.float32(v) for k, v in dict(base, M_bh=mbh).items()}
            th['log10_lambda'] = jnp.float32(2.0)
            lib = stg['pass2_one_star'](th, stg['pass1'](th))
            w, c2 = gh_fit(lib, jnp.float32(lam))
            A = [np.asarray(lib[f"A_h{k}"], np.float64) for k in (1, 2, 3, 4)]
            g = np.asarray(lib["gamma_kin"], np.float64)
            g = np.where(np.abs(g) > 1e-8, g, 1.0)
            f = np.stack([a @ np.asarray(w, np.float64) for a in A]) / g             # (4, n_kin)
            y, e = np.asarray(lib["y_h"], np.float64), np.asarray(lib["e_h"], np.float64)
            ok = e < 1e9
            chi = np.where(ok, ((f - y) / np.where(ok, e, 1.0)) ** 2, 0.0)           # (4, n_kin)
            res[lab] = dict(chi=chi, sig=s_row * (1 + np.sqrt(2) * f[1]), c2=float(c2), ok=ok)
            print('%-5s %-4s M_bh %.4g: GH-only chi2_kin %.1f (sum of the bins %.1f) (%.0f s)'
                  % (name, lab, mbh, float(c2), chi.sum(), time.time() - t0), flush=True)
            del lib
        ok = res['ref']['ok']
        rep = dict(chi2={k: v['c2'] for k, v in res.items()})
        print('\n==== %s: chi2_kin per annulus and channel (difference against the reference; per bin: h1..h4 summed)' % name)
        hdr = '   %-11s' % 'annulus' + ''.join('%9s' % c for c in ('bins', 'noBH', 'twin', 'noBH LOS', 'PM_R', 'PM_T',
                                                                   'twin LOS', 'PM_R', 'PM_T', 'dsig noBH'))
        print(hdr)
        rows = []
        for a0, a1 in zip(ANN[:-1], ANN[1:]):
            m = (R_row >= a0) & (R_row < a1)
            dn = (res['noBH']['chi'] - res['ref']['chi'])[:, m].sum(0)               # per bin
            dt = (res['twin']['chi'] - res['ref']['chi'])[:, m].sum(0)
            ds = (res['noBH']['sig'] - res['ref']['sig'])[m]
            per = lambda dd, c: float(dd[chan[m] == c].sum())                        # noqa: E731
            row = dict(a0=a0, a1=a1, n=int(m.sum()), noBH=float(dn.sum()), twin=float(dt.sum()),
                       **{'noBH_' + c: per(dn, c) for c in ('LOS', 'PM_R', 'PM_T')},
                       **{'twin_' + c: per(dt, c) for c in ('LOS', 'PM_R', 'PM_T')},
                       dsig_mean=float(np.mean(ds)), dsig_frac=float(np.mean(ds / s_row[m])))
            rows.append(row)
            print('   %4g-%-6g' % (a0, a1) + '%9d' % row['n'] + ''.join('%+9.1f' % row[k] for k in (
                'noBH', 'twin', 'noBH_LOS', 'noBH_PM_R', 'noBH_PM_T', 'twin_LOS', 'twin_PM_R', 'twin_PM_T'))
                  + '%+8.2f%%' % (100 * row['dsig_frac']))
        dk = (res['noBH']['chi'] - res['ref']['chi']).sum(1)
        tk = (res['twin']['chi'] - res['ref']['chi']).sum(1)
        print('   by GH order h1..h4: noBH %s | twin %s' % (np.round(dk, 1).tolist(), np.round(tk, 1).tolist()))
        dbin = (res['noBH']['chi'] - res['ref']['chi']).sum(0)
        tbin = (res['twin']['chi'] - res['ref']['chi']).sum(0)
        order = np.argsort(R_row)
        cum_n, cum_t = np.cumsum(dbin[order]), np.cumsum(tbin[order])
        for frac in (0.25, 0.5, 0.75):
            k = int(np.searchsorted(cum_n / max(cum_n[-1], 1e-9), frac)) if cum_n[-1] > 0 else 0
            print('   %.0f%% of the no-BH chi2 increase is inside R = %.0f"' % (100 * frac, R_row[order][min(k, len(order) - 1)]))
        rep.update(annuli=rows, by_order_noBH=dk.tolist(), by_order_twin=tk.tolist(),
                   R=R_row[order].tolist(), cum_noBH=cum_n.tolist(), cum_twin=cum_t.tolist(),
                   dbin=dbin.tolist(), tbin=tbin.tolist())
        out_all[name] = rep
    json.dump(dict(annuli_edges=ANN, sets=out_all), open(os.path.join(out, 'gh_mbh_radial.json'), 'w'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    for col, name in enumerate(out_all):
        r = out_all[name]
        R = np.array(R_row)
        ax = axs[0, col]
        ax.scatter(R, r['dbin'], s=7, color='C3', alpha=0.6, label='no BH - reference')
        ax.scatter(R, r['tbin'], s=7, color='0.5', alpha=0.6, label='twin (M_bh x 1.001) - reference')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xscale('log')
        ax.set_ylabel(r'$\Delta\chi^2$ per bin (h1..h4, one channel)')
        ax.set_title('%s other parameters: GH-only fits; total no BH %+.1f, twin %+.1f'
                     % (name, r['chi2']['noBH'] - r['chi2']['ref'], r['chi2']['twin'] - r['chi2']['ref']), fontsize=10)
        ax.legend(fontsize=8)
        ax = axs[1, col]
        ax.plot(r['R'], r['cum_noBH'], color='C3', label='no BH - reference')
        ax.plot(r['R'], r['cum_twin'], color='0.5', label='twin - reference')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xscale('log')
        ax.set_xlabel('bin radius [arcsec]')
        ax.set_ylabel(r'cumulative $\Delta\chi^2$ (inside R)')
        ax.legend(fontsize=8)
    fig.suptitle('Where the GH maps feel M_bh: GH-only fits of libraries that differ only in M_bh (CPU rebuilds, hm_v1 '
                 'settings)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, 'gh_mbh_radial.png'), dpi=100)
    print('saved', os.path.join(out, 'gh_mbh_radial.png'))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
