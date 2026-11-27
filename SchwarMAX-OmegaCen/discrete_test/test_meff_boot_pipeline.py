#!/usr/bin/env python3
"""CPU test of make_cluster_hybrid_aic(meff_star='boot_centred') (nnls_star.solve_logsplit_aic_boot, aic_terms_boot)
on a tiny library (n_main + n_tail orbits), at log10 lambda 2 with the grid's solver settings:
  1. meff_star='cv' (the default) reproduces the earlier numbers of test_hybrid_lambdas.py (unchanged path);
  2. the pipeline's centring weights equal the test notebook's (SchwarMAX_OmegaCen_meff_bootstrap.ipynb: ring KDE
     in NumPy, P_k from the fit);
  3. the pipeline's m_eff_star (replicas started from the fit, stage-B iterations) against the test notebook's way
     (solve_logsplit_realisations from the start weights with stage-A iterations) on the SAME Poisson draws;
  4. the whole model and model_batch run with meff_star='boot_centred'.
Usage (astro312): python test_meff_boot_pipeline.py [n_main=50] [n_tail=5]
"""
import json
import sys

import numpy as np

from common import DATA
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from model_cluster import sample_cluster_ic_tail
from nnls_star import (cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_realisations,
                       ln_p_star)
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
FAST = dict(linsolve="inv", solve_precision="highest", n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100)


def main(n_main=50, n_tail=5):
    n_main, n_tail = int(n_main), int(n_tail)
    z = np.load(DATA/DICT)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    d["w0_pos"], d["ic_normal"] = d["w0_pos"][:n_main], d["ic_normal"][:n_main]
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    tail = sample_cluster_ic_tail(n_tail, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(len(eps), 10)
    n_kin = meta["nLOS"] + 2*meta["nPM"]
    noise = meff_draws(n_kin, len(eps), 10, 0)[0]
    p = meta["truth_params"]
    th = {k: jnp.float32(v) for k, v in dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"],
                                             inc_deg=meta["inclination_deg"], log10_lambda=2.0).items()}
    args = (d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"])
    m_cv, s_cv = make_cluster_hybrid_aic(*args, return_stages=True, **FAST)
    m_bt, s_bt = make_cluster_hybrid_aic(*args, return_stages=True, meff_star='boot_centred', **FAST)
    lib = s_cv["pass2"](th, s_cv["pass1"](th))
    r = s_cv["solve"](th, lib)
    print("1. cv path at log10 lambda 2: " + ", ".join(f"{k} {float(r[k]):.2f}" for k in ("AIC", "chi2_kin", "lnL_star", "m_eff_kin", "m_eff_star"))
          + "  (test_hybrid_lambdas.py: 50698.87, 6039.81, -22273.44, 31.12, 24.97)", flush=True)
    rb = s_bt["solve"](th, lib)
    print("   boot path, same library: " + ", ".join(f"{k} {float(rb[k]):.2f}" for k in ("AIC", "chi2_kin", "lnL_star", "m_eff_kin", "m_eff_star"))
          + f", max omega {float(rb['omega_max']):.2f}", flush=True)

    # the pipeline's solver, called directly (to see omega and the draws)
    A_st, M_st = lib["aF"].T, lib["mF"].T
    E = jnp.asarray(eps, jnp.float32)
    B = A_st + E[:, None] * M_st
    e_h, y_h = lib["e_h"], lib["y_h"]
    common = (lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
              lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3], B, M_st,
              lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3])
    as_kpc = meta["distance_kpc"] / 206264.80624709636
    has_los = np.asarray(S["ivar"])[0, :, 2] > 0
    pr, cen, rof = _ring_density(np.asarray(S["XY"]) / as_kpc, np.asarray(S["v"]), has_los, ((0., 2.), (2., 5.), (5., 10.)))
    out = solve_logsplit_aic_boot(*common, jnp.asarray(noise, jnp.float32), lib["weights"][0], A_st, jnp.asarray(pr, jnp.float32),
                                  jnp.asarray(cen), jnp.asarray(rof, jnp.int32), jax.random.PRNGKey(20261120),
                                  lambda_reg=100.0, n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, linsolve="inv",
                                  precision="highest", n_rings=3, n_draw=20)
    t = aic_terms_boot(out, jnp.asarray(noise, jnp.float32), [lib[f"A_h{k}"] for k in (1, 2, 3, 4)], lib["gamma_kin"], e_h, y_h,
                       A_st, M_st, E)
    # 2. the test notebook's centring weights (its ring_density / centring_weights, rewritten from the same formulas)
    X, Y = st["X_as"], st["Y_as"]
    R = np.hypot(X, Y)
    vR = (X * st["v"][:, 0] + Y * st["v"][:, 1]) / R
    vT = (X * st["v"][:, 1] - Y * st["v"][:, 0]) / R
    p_nb = np.full(len(R), np.nan)
    for r0, r1 in ((0., 2.), (2., 5.), (5., 10.)):
        ring = (R >= r0) & (R < r1)
        V = np.column_stack([vR[ring], vT[ring]])
        C = np.cov(V.T) * len(V) ** (-2.0 / 6.0)
        at = np.where(ring & ~has_los)[0]
        dv = np.column_stack([vR[at], vT[at]])[:, None, :] - V[None, :, :]
        p_nb[at] = np.mean(np.exp(-0.5 * np.einsum('ijk,kl,ijl->ij', dv, np.linalg.inv(C), dv)), axis=1) / (2 * np.pi * np.sqrt(np.linalg.det(C)))
    w_fit = np.asarray(out["w_fit"], float)
    Pm = (np.asarray(A_st, float) @ w_fit) / (np.asarray(M_st, float) @ w_fit)
    om_nb = np.ones(len(R))
    om_nb[~has_los] = Pm[~has_los] / p_nb[~has_los]
    ring_nb = np.searchsorted([2., 5., 10.], R, side='right')
    for r in range(3):
        s_ = ~has_los & (ring_nb == r)
        om_nb[s_] *= s_.sum() / om_nb[s_].sum()
    om = np.asarray(out["omega"], float)
    print(f"2. centring weights: pipeline vs notebook formulas max |d omega| {np.max(np.abs(om - om_nb)):.2e} (omega range "
          f"{om.min():.2f}-{om.max():.2f}, mean {om.mean():.3f}); ring densities max rel. diff "
          f"{np.nanmax(np.abs(np.asarray(pr)[~has_los] / p_nb[~has_los] - 1)):.1e}", flush=True)
    # 3. the test notebook's way on the same draws: base + replicas from the start weights, stage-A iterations
    mu = np.asarray(out["mu_draws"])
    MU = jnp.asarray(np.concatenate([om[None], mu]), jnp.float32)
    rr = solve_logsplit_realisations(*common, jnp.zeros((MU.shape[0], 4, n_kin), jnp.float32), MU, lib["weights"][0],
                                     lambda_reg=100.0, n_outer=6, n_inner=100, linsolve="inv", precision="highest")
    lp = np.asarray(ln_p_star(rr["w"], A_st, M_st, E), float)
    m_nb = np.mean(np.sum((mu - om[None]) * (lp[1:] - lp[0][None]), axis=1))
    sd = np.asarray(t["m_eff_star_draws"])
    print(f"3. m_eff_star: pipeline {float(t['m_eff_star']):.2f} (replica scatter {sd.std(ddof=1):.1f}, so +-{sd.std(ddof=1)/np.sqrt(len(sd)):.1f}) | "
          f"test-notebook way on the same draws {m_nb:.2f}", flush=True)
    # 4. whole model + model_batch
    o = m_bt(th)
    thv = {k: jnp.stack([v, v * (1.02 if k == 'M_bh' else 1.0)]) for k, v in th.items()}
    ob = s_bt["model_batch"](thv)
    print(f"4. whole model (boot): AIC {float(o['AIC']):.2f}, m_eff_star {float(o['m_eff_star']):.2f}; model_batch AIC "
          f"{np.round(np.asarray(ob['AIC']), 2)}, m_eff_star {np.round(np.asarray(ob['m_eff_star']), 2)}", flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
