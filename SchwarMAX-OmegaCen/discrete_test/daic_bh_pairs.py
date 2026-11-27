#!/usr/bin/env python3
"""The significance of BH against no-BH with the other parameters free (2026-11-21): the 3 best hm_v1 models with
M_bh > 1e4 and the 3 best with M_bh < 1e3, each rebuilt on the CPU (hm_v1 settings, XLA star kernel) at its best lambda
and refitted to the 32 paired data realisations of SchwarMAX_OmegaCen_sigma_daic.ipynb (GH maps + errors x normals,
Poisson(1) star bootstrap, seed 20261106). AIC of a realisation = chi2_kin - 2 sum mu_k ln P_k + 2 (m_eff_kin +
m_eff_star) with hm_v1's m_eff (fixed per model). Per pair: dAIC (hm_v1; and the CPU data fit), sigma_dAIC over the
realisations (total, GH, stars per ring), z = dAIC / sigma, and the significance the tempered posterior gives it for a
temperature S2 (-2 dlnL = dAIC / S2).
Usage (astro312): python daic_bh_pairs.py [out=../results/discrete_test] [n_each=3]
"""
import itertools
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
from nnls_star import cv_folds, meff_draws, solve_logsplit_realisations, ln_p_star

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
FAST = dict(n_orb_batch=1100, chunk_size=250, star_kernel='xla', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, pass1_N_max=500)
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
HM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'grid', 'hm_v1', 'results.jsonl')
TEMPS = (26.9, 8.5)


def main(out=str(RESULTS), n_each=3):
    n_each = int(n_each)
    z = np.load(DATA/DICT)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    n_star, n_kin = len(eps), meta["nLOS"] + 2 * meta["nPM"]
    tail = sample_cluster_ic_tail(500, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(n_star, 10)
    noise = meff_draws(n_kin, n_star, 10, 0)[0]
    _, stg = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                     return_stages=True, meff_star='boot_centred', aic_precision='highest', **FAST)
    R_as = np.hypot(S['XY'][:, 0], S['XY'][:, 1]) / (meta['distance_kpc'] / 206264.80624709636)
    ring = np.clip(np.searchsorted([r[1] for r in RINGS], R_as, side='right'), 0, len(RINGS) - 1)
    RMASK = jnp.asarray(np.stack([ring == j for j in range(len(RINGS))]).astype(np.float32))
    rng = np.random.default_rng(20261106)
    NH = jnp.asarray(np.concatenate([np.zeros((1, 4, n_kin)), rng.standard_normal((32, 4, n_kin))]), jnp.float32)
    MU = jnp.asarray(np.concatenate([np.ones((1, n_star)), rng.poisson(1.0, (32, n_star))]), jnp.float32)
    EPS = jnp.asarray(eps, jnp.float32)

    @jax.jit
    def refit(lib, log10_lam):
        A_st, M_st = lib['aF'].T, lib['mF'].T
        e_h, y_h = lib['e_h'], lib['y_h']
        r = solve_logsplit_realisations(
            lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3], NH, MU, lib['weights'][0],
            lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
            precision=FAST['solve_precision'])
        with jax.default_matmul_precision('highest'):
            lp = ln_p_star(r['w'], A_st, M_st, EPS)
        return r['chi2_kin'], (MU * lp) @ RMASK.T

    hm = [json.loads(l) for l in open(HM) if l.strip()]
    srt = sorted(hm, key=lambda r: r['AIC_best'])
    bh = [r for r in srt if r['theta']['M_bh'] > 1e4][:n_each]
    nb = [r for r in srt if r['theta']['M_bh'] < 1e3][:n_each]
    aic_min = srt[0]['AIC_best']
    rows = []
    fo = os.path.join(out, 'daic_bh_pairs_models.jsonl')
    done = {json.loads(l)['index']: json.loads(l) for l in open(fo) if l.strip()} if os.path.isfile(fo) else {}
    for grp, r in [('BH', x) for x in bh] + [('noBH', x) for x in nb]:
        if r['index'] in done:
            rows.append(done[r['index']])
            continue
        t0 = time.time()
        th = {k: jnp.float32(v) for k, v in r['theta'].items()}
        th['log10_lambda'] = jnp.float32(2.0)
        lib = stg['pass2'](th, stg['pass1'](th))
        t1 = time.time()
        c2, lr = (np.asarray(a, float) for a in refit(lib, jnp.float32(r['log10_lambda_best'])))
        k = r['log10_lambdas'].index(r['log10_lambda_best'])
        me = r['m_eff_kin'][k] + r['m_eff_star'][k]
        row = dict(index=r['index'], group=grp, theta=r['theta'], lam=r['log10_lambda_best'], m_eff=me,
                   hm_AIC=r['AIC_best'], hm_chi2=r['chi2_kin'][k], hm_lnL=r['lnL_star'][k], chi2=c2.tolist(),
                   lnL_ring=lr.tolist(), sec_lib=t1 - t0, sec_refit=time.time() - t1)
        with open(fo, 'a') as f:
            f.write(json.dumps(row) + '\n')
        rows.append(row)
        print('%-4s #%-5d M_bh %8.4g dAIC(hm_v1) %+6.1f | CPU data fit: chi2 %+.1f, -2lnL %+.1f against hm_v1 '
              '| library %.0f s, refits %.0f s' % (grp, r['index'], r['theta']['M_bh'], r['AIC_best'] - aic_min,
                                                   c2[0] - row['hm_chi2'], -2 * (lr[0].sum() - row['hm_lnL']), t1 - t0,
                                                   time.time() - t1), flush=True)
        del lib

    def comps(row):
        c2 = np.asarray(row['chi2'])
        lr = -2 * np.asarray(row['lnL_ring'])
        base = c2[0] + lr[0].sum() + 2 * row['m_eff']                                    # the CPU data fit
        real = np.column_stack([c2[1:], lr[1:], c2[1:] + lr[1:].sum(1)])                  # GH, rings, total
        return base, real
    print('\nper pair: dAIC (hm_v1 L4; CPU data fit) | sigma_dAIC over 32 realisations [GH, 0-2", 2-5", 5-10", total]'
          ' | z = dAIC/sigma | tempered: -2 dlnL = dAIC / S2 for S2 = %s' % (TEMPS,))
    pairs = []
    for a, b in itertools.combinations(rows, 2):
        ba, ra = comps(a)
        bb, rb = comps(b)
        sg = (ra - rb).std(axis=0, ddof=1)
        d_hm = a['hm_AIC'] - b['hm_AIC']
        d_cpu = ba - bb
        kind = a['group'] + '-' + b['group']
        pairs.append(dict(a=a['index'], b=b['index'], kind=kind, d_hm=d_hm, d_cpu=float(d_cpu), sigma=sg.tolist(),
                          z=float(d_hm / sg[-1]), rho=float(np.corrcoef(ra[:, -1], rb[:, -1])[0, 1])))
        print('   %-9s #%-5d - #%-5d dAIC %+7.1f (CPU %+7.1f) | sigma [%5.1f %5.1f %5.1f %5.1f | %5.1f] | z %+5.2f | %s'
              % (kind, a['index'], b['index'], d_hm, d_cpu, *sg, d_hm / sg[-1],
                 '  '.join('S2 %.1f: %+.2f' % (s2, d_hm / s2) for s2 in TEMPS)), flush=True)
    for kind in ('BH-noBH', 'BH-BH', 'noBH-noBH'):
        sel = [p for p in pairs if p['kind'] == kind]
        if sel:
            s = np.array([p['sigma'] for p in sel])
            print('   %-9s %d pairs: mean sigma [GH %.1f, 0-2" %.1f, 2-5" %.1f, 5-10" %.1f | total %.1f]; mean |dAIC| %.1f; '
                  'mean |z| %.2f' % (kind, len(sel), *s.mean(0), np.mean([abs(p['d_hm']) for p in sel]),
                                     np.mean([abs(p['z']) for p in sel])))
    json.dump(dict(models=[{k: v for k, v in r.items() if k not in ('chi2', 'lnL_ring')} for r in rows], pairs=pairs,
                   temps=TEMPS), open(os.path.join(out, 'daic_bh_pairs.json'), 'w'), indent=1)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
