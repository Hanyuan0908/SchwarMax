#!/usr/bin/env python3
"""CPU test of nnls_star.solve_logsplit_realisations (refits to data realisations, for sigma_dAIC): on a tiny library
(n_main + n_tail orbits), realisation 0 (no GH noise, every star once) must equal the data fit of
solve_logsplit_aic_lin (same settings), and its chi2_kin / lnL_star must equal aic_terms' values; then the scatter of
chi2_kin and -2 lnL_star over n_r realisations (GH noise + Poisson star bootstrap).
Usage (astro312): python test_realisations.py [n_main=50] [n_tail=5] [n_r=8]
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
from nnls_star import cv_folds, meff_draws, solve_logsplit_aic_lin, solve_logsplit_realisations, aic_terms
from model_cluster_hybrid import make_cluster_hybrid_aic

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"


def main(n_main=50, n_tail=5, n_r=8):
    n_main, n_tail, n_r = int(n_main), int(n_tail), int(n_r)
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
    _, stg = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                     return_stages=True)
    lib = stg["pass2"](th, stg["pass1"](th))
    A_st, M_st = lib["aF"].T, lib["mF"].T
    B = A_st + jnp.asarray(eps, jnp.float32)[:, None] * M_st
    e_h, y_h = lib["e_h"], lib["y_h"]
    common = (lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
              lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3], B, M_st,
              lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3])
    it = dict(n_outer=6, n_inner=100)
    out = solve_logsplit_aic_lin(*common, jnp.asarray(fold_mu, jnp.float32), jnp.asarray(noise, jnp.float32),
                                 lib["weights"][0], lambda_reg=100.0, n_outer_b=3, n_inner_b=100, linsolve='inv',
                                 precision='highest', **it)
    t = aic_terms(out, jnp.asarray(fold), jnp.asarray(noise, jnp.float32), [lib[f"A_h{k}"] for k in (1, 2, 3, 4)],
                  lib["gamma_kin"], e_h, y_h, A_st, M_st, jnp.asarray(eps, jnp.float32))
    rng = np.random.default_rng(20261106)
    nh = np.concatenate([np.zeros((1, 4, n_kin)), rng.standard_normal((n_r, 4, n_kin))]).astype(np.float32)
    mu = np.concatenate([np.ones((1, len(eps))), rng.poisson(1.0, (n_r, len(eps)))]).astype(np.float32)
    r = solve_logsplit_realisations(*common, jnp.asarray(nh), jnp.asarray(mu), lib["weights"][0], lambda_reg=100.0, **it)
    dw = float(jnp.max(jnp.abs(r["w"][0] - out["w_fit"])) / jnp.max(jnp.abs(out["w_fit"])))
    print(f"realisation 0 vs the data fit: max |dw| / max w {dw:.1e}; chi2_kin {float(r['chi2_kin'][0]):.3f} vs "
          f"{float(t['chi2_kin']):.3f}; lnL_star {float(r['lnL_star'][0]):.3f} vs {float(t['lnL']):.3f}", flush=True)
    c2, m2 = np.asarray(r["chi2_kin"][1:]), -2*np.asarray(r["lnL_star"][1:])
    print(f"{n_r} realisations: chi2_kin mean {c2.mean():.1f} std {c2.std(ddof=1):.1f} (sqrt(2 N_kin) = "
          f"{np.sqrt(2*int((np.asarray(e_h) < 1e9).sum())):.1f}); -2 lnL_star mean {m2.mean():.1f} std {m2.std(ddof=1):.1f}",
          flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
