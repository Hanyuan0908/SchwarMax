#!/usr/bin/env python3
"""Benchmark of nnls_star.solve_logsplit_aic_boot_lambdas (ADDED 2026-11-24: the ridge in the z-update, one factor
for every lambda) against the per-lambda solver nnls_star.solve_logsplit_aic_boot, on one library of the pipeline
(make_cluster_hybrid_aic stages, the new IC generator, the truth's parameters; CPU):
  1. both at the pipeline's iteration counts (6 x 100, 6 x 100) and at long ones (LONG): the stage-A objective F
     reached (lower = closer to the minimiser; both solvers minimise the same F) and the AIC terms per lambda;
  2. the long runs of the two solvers against each other (the same problem: they must agree);
  3. solve_logsplit_realisations_shared against solve_logsplit_realisations at one lambda (32 realisations);
  4. the times.
Usage (astro312): python test_shared_lambda_solver.py [n_main=500] [n_tail=50] [long_inner=1000]
    [budgets=150,200]  (then only the new solver at these inner counts, against the saved reference)
"""
import json
import os
import sys
import time

import numpy as np

from common import DATA
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from model_cluster import sample_cluster_ic_tail
from nnls_star import (cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_aic_boot_lambdas,
                       solve_logsplit_realisations, solve_logsplit_realisations_shared,
                       solve_logsplit_aic_boot_lambdas_ysplit, solve_logsplit_aic_boot_lambdas_eig,
                       solve_logsplit_aic_boot_lambdas_prox)
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density

DICT, TAG = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz", "v2_cz1.2_k0.85_j70"
G = (0.0, 1.0, 1.5, 2.0)
IT = dict(n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100)
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
IC = dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=dict(gamma_in=1.5, rb_factor=0.5))
FAST = dict(linsolve='inv', solve_precision='highest', star_sort=True, pass1_N_max=500)


def main(n_main=500, n_tail=50, long_inner=1000, budgets='', kappas='0', scales='1', refs='1', lib_cache='',
         ysplit='', eig='', prox=''):
    n_main, n_tail, long_inner = int(n_main), int(n_tail), int(long_inner)
    budgets = [int(b) for b in budgets.split(',') if b]
    kappas = [float(k) for k in kappas.split(',') if k]
    scales = [float(k) for k in scales.split(',') if k]
    refs = [float(k) for k in refs.split(',') if k]
    ysplit = [tuple(float(v) for v in k.split(':')) for k in ysplit.split(',') if k]     # (log10 lambda ref, scale)
    REF_FILE = '../results/discrete_test/test_shared_lambda_solver_%d_%d.json' % (n_main, n_tail)
    LONG = dict(n_outer=20, n_inner=long_inner, n_outer_b=20, n_inner_b=long_inner)
    z = np.load(DATA / DICT)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    d["w0_pos"], d["ic_normal"] = d["w0_pos"][:n_main], d["ic_normal"][:n_main]
    mge = json.loads((DATA / f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    tail = sample_cluster_ic_tail(n_tail, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(len(eps), 10)
    n_kin = meta["nLOS"] + 2 * meta["nPM"]
    noise = meff_draws(n_kin, len(eps), 10, 0)[0]
    p = meta["truth_params"]
    th = {k: jnp.float32(v) for k, v in dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"],
                                             inc_deg=meta["inclination_deg"], log10_lambda=2.0).items()}
    _, stg = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                     return_stages=True, meff_star='boot_centred', star_rings=RINGS,
                                     aic_precision='highest', **IC, **FAST)
    t0 = time.time()
    if lib_cache and os.path.isfile(lib_cache):                 # the same library, built before (np.savez of pass 2)
        lib = {k: jnp.asarray(v) for k, v in np.load(lib_cache).items()}
    else:
        lib = jax.block_until_ready(stg["pass2"](th, stg["pass1"](th)))
        if lib_cache:
            np.savez(lib_cache, **{k: np.asarray(v) for k, v in lib.items()})
    print("library: %d columns, %.0f s" % (lib["aF"].shape[0], time.time() - t0), flush=True)

    XY = np.asarray(S["XY"])
    has_los = np.asarray(S["ivar"])[0, :, 2] > 0
    pr, ce, ro = _ring_density(XY / (meta["distance_kpc"] / 206264.80624709636), np.asarray(S["v"]), has_los, RINGS)
    P_RING, CENTRE, RING_OF = jnp.asarray(pr, jnp.float32), jnp.asarray(ce), jnp.asarray(ro, jnp.int32)
    KEY = jax.random.PRNGKey(20261120)
    EPS, NOISE = jnp.asarray(eps, jnp.float32), jnp.asarray(noise, jnp.float32)
    A_st, M_st = lib["aF"].T, lib["mF"].T
    e_h, y_h = lib["e_h"], lib["y_h"]
    common = (lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
              lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3],
              A_st + EPS[:, None] * M_st, M_st, lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3], NOISE,
              lib["weights"][0], A_st, P_RING, CENTRE, RING_OF, KEY)
    A_h = [lib["A_h%d" % k] for k in (1, 2, 3, 4)]

    def terms(out):
        t = aic_terms_boot(out, NOISE, A_h, lib["gamma_kin"], e_h, y_h, A_st, M_st, EPS)
        return {k: float(t[k]) for k in ("AIC_TL", "chi2_kin", "lnL", "m_eff_kin", "m_eff_star")}

    def old(it):
        res, t0 = [], time.time()
        for l in G:
            out = jax.block_until_ready(solve_logsplit_aic_boot(*common, lambda_reg=10.0 ** l, linsolve='inv',
                                                                precision='highest', n_draw=20, **it))
            res.append(dict(F_A=float(out["F_hist_A"][0, -1]), **terms(out)))
        return res, time.time() - t0

    def new(it, kappa=0.0, scale=1.0, ref=1.0):
        t0 = time.time()
        out = jax.block_until_ready(solve_logsplit_aic_boot_lambdas(*common, log10_lambdas=jnp.asarray(G, jnp.float32),
                                                                    linsolve='inv', precision='highest', n_draw=20,
                                                                    pen_kappa=kappa, pen_scale=scale, pen_ref=ref,
                                                                    **it))
        el = time.time() - t0
        res = []
        for j in range(len(G)):
            o = {k: out[k][j] for k in ("w_fit", "w_control", "w_mocks", "w_star_base", "w_star_draws", "omega",
                                       "mu_draws")}
            res.append(dict(F_A=float(out["F_hist_A"][j, -1]), **terms(o)))
        return res, el

    def new_y(it, lref, scale):
        t0 = time.time()
        out = jax.block_until_ready(solve_logsplit_aic_boot_lambdas_ysplit(
            *common, log10_lambdas=jnp.asarray(G, jnp.float32), linsolve='inv', precision='highest', n_draw=20,
            pen_log10_lambda=lref, pen_y_scale=scale, **it))
        el = time.time() - t0
        res = []
        for j in range(len(G)):
            o = {k: out[k][j] for k in ("w_fit", "w_control", "w_mocks", "w_star_base", "w_star_draws", "omega",
                                       "mu_draws")}
            res.append(dict(F_A=float(out["F_hist_A"][j, -1]), **terms(o)))
        return res, el

    def new_eig(it):
        t0 = time.time()
        out = jax.block_until_ready(solve_logsplit_aic_boot_lambdas_eig(
            *common, log10_lambdas=jnp.asarray(G, jnp.float32), precision='highest', n_draw=20, **it))
        el = time.time() - t0
        res = []
        for j in range(len(G)):
            o = {k: out[k][j] for k in ("w_fit", "w_control", "w_mocks", "w_star_base", "w_star_draws", "omega",
                                       "mu_draws")}
            res.append(dict(F_A=float(out["F_hist_A"][j, -1]), **terms(o)))
        return res, el, np.asarray(out['rho_lambda'])

    def new_prox(it, mult):
        t0 = time.time()
        out = jax.block_until_ready(solve_logsplit_aic_boot_lambdas_prox(
            *common, log10_lambdas=jnp.asarray(G, jnp.float32), linsolve='inv', precision='highest', n_draw=20,
            pen_mult=mult, **it))
        el = time.time() - t0
        res = []
        for j in range(len(G)):
            o = {k: out[k][j] for k in ("w_fit", "w_control", "w_mocks", "w_star_base", "w_star_draws", "omega",
                                       "mu_draws")}
            res.append(dict(F_A=float(out["F_hist_A"][j, -1]), **terms(o)))
        return res, el, np.asarray(out['rho_lambda'])

    R = {}
    if budgets and prox:                            # the proximal shared-factor solver against the saved reference
        ref = json.load(open(REF_FILE))
        for mult in [float(k) for k in prox.split(':')]:
            for ni in budgets:
                it = dict(IT, n_inner=ni, n_inner_b=ni)
                new_prox(it, mult)
                res, el, rho = new_prox(it, mult)
                print('prox x %g (rho per lambda %s), %d x %d per stage: %.1f s for %d lambdas | distance to the long '
                      'old run: %s' % (mult, np.round(rho, 3).tolist(), IT['n_outer'], ni, el, len(G),
                                       ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
                                                                                r['AIC_TL'] - q['AIC_TL'])
                                                  for l, r, q in zip(G, res, ref['old_long']))), flush=True)
        print('old at the pipeline budget (saved): ' + ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
              r['AIC_TL'] - q['AIC_TL']) for l, r, q in zip(G, ref['old'], ref['old_long'])))
        return
    if budgets and eig:                             # the per-lambda-penalty solver against the saved reference
        ref = json.load(open(REF_FILE))
        for ni in budgets:
            it = dict(IT, n_inner=ni, n_inner_b=ni)
            new_eig(it)
            res, el, rho = new_eig(it)
            print('eig (rho per lambda %s), %d x %d per stage: %.1f s for %d lambdas | distance to the long old run: %s'
                  % (np.round(rho, 3).tolist(), IT['n_outer'], ni, el, len(G),
                     ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'], r['AIC_TL'] - q['AIC_TL'])
                                for l, r, q in zip(G, res, ref['old_long']))), flush=True)
        print('old at the pipeline budget (saved): ' + ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
              r['AIC_TL'] - q['AIC_TL']) for l, r, q in zip(G, ref['old'], ref['old_long'])))
        return
    if budgets and ysplit:                          # the ridge-split solver against the saved reference
        ref = json.load(open(REF_FILE))
        for lref, scale in ysplit:
            for ni in budgets:
                it = dict(IT, n_inner=ni, n_inner_b=ni)
                new_y(it, lref, scale)
                res, el = new_y(it, lref, scale)
                print('ysplit rho_y at log10 lambda %g x %g, %d x %d per stage: %.1f s for %d lambdas | distance to the '
                      'long old run: %s' % (lref, scale, IT['n_outer'], ni, el, len(G),
                                            ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
                                                                                     r['AIC_TL'] - q['AIC_TL'])
                                                       for l, r, q in zip(G, res, ref['old_long']))), flush=True)
        print('old at the pipeline budget (saved): ' + ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
              r['AIC_TL'] - q['AIC_TL']) for l, r, q in zip(G, ref['old'], ref['old_long'])))
        return
    if budgets:                                     # only the new solver at these inner counts, against a saved reference
        ref = json.load(open(REF_FILE))
        for kappa, scale, pref in [(k, c, r) for k in kappas for c in scales for r in refs]:
            for ni in budgets:
                it = dict(IT, n_inner=ni, n_inner_b=ni)
                new(it, kappa, scale, pref)
                res, el = new(it, kappa, scale, pref)
                print('new kappa %g scale %g ref %g, %d x %d per stage: %.1f s for %d lambdas | distance to the long old '
                      'run per lambda: %s' % (kappa, scale, pref, IT['n_outer'], ni, el, len(G),
                              ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'], r['AIC_TL'] - q['AIC_TL'])
                                         for l, r, q in zip(G, res, ref['old_long']))), flush=True)
        print('old at the pipeline budget (saved): ' + ' | '.join('%g: F_A %+.2f AIC %+.2f' % (l, r['F_A'] - q['F_A'],
              r['AIC_TL'] - q['AIC_TL']) for l, r, q in zip(G, ref['old'], ref['old_long'])))
        return
    for name, fn, it in (("old", old, IT), ("new", new, IT), ("old_long", old, LONG), ("new_long", new, LONG)):
        fn(it)                                                     # compile
        R[name], el = fn(it)
        R[name + "_sec"] = el
        print("%-9s %.1f s for %d lambdas" % (name, el, len(G)), flush=True)
    json.dump(R, open(REF_FILE, 'w'), indent=1)
    keys = ("F_A", "AIC_TL", "chi2_kin", "lnL", "m_eff_kin", "m_eff_star")
    for j, l in enumerate(G):
        print("log10 lambda %g:" % l)
        for name in ("old", "new", "old_long", "new_long"):
            print("   %-9s " % name + " | ".join("%s %.3f" % (k, R[name][j][k]) for k in keys))
        ref = R["old_long"][j]
        print("   distance to the long old run: old %s | new %s" % (
            ", ".join("%s %+.2f" % (k, R["old"][j][k] - ref[k]) for k in ("F_A", "AIC_TL")),
            ", ".join("%s %+.2f" % (k, R["new"][j][k] - ref[k]) for k in ("F_A", "AIC_TL"))))
        print("   the two long runs: " + ", ".join("%s %+.3f" % (k, R["new_long"][j][k] - ref[k]) for k in keys))

    # 3. the realisation refits at log10 lambda 2
    rng = np.random.default_rng(20261106)
    NH = jnp.asarray(np.concatenate([np.zeros((1, 4, n_kin)), rng.standard_normal((32, 4, n_kin))]), jnp.float32)
    MU = jnp.asarray(np.concatenate([np.ones((1, len(eps))), rng.poisson(1.0, (32, len(eps)))]), jnp.float32)
    args = common[:21] + (NH, MU, lib["weights"][0])
    ro_, rs_ = (jax.block_until_ready(f(*args, lambda_reg=100.0, n_outer=6, n_inner=100))
                for f in (solve_logsplit_realisations, solve_logsplit_realisations_shared))
    a_o = np.asarray(ro_["chi2_kin"]) - 2 * np.asarray(ro_["lnL_star"])
    a_s = np.asarray(rs_["chi2_kin"]) - 2 * np.asarray(rs_["lnL_star"])
    print("realisations (33, log10 lambda 2): chi2 - 2 lnL shared - old: mean %+.2f, sd %.2f, max |.| %.2f; the scatter "
          "over the realisations: old %.2f, shared %.2f" % ((a_s - a_o).mean(), (a_s - a_o).std(), np.abs(a_s - a_o).max(),
                                                           a_o[1:].std(), a_s[1:].std()))


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
