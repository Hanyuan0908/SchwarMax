#!/usr/bin/env python3
"""CPU test of make_cluster_hybrid_aic(lambdas=...): the solve at several log10 lambda on ONE library (pass 1 and the
pass-2 start weights at the reference theta['log10_lambda']) against separate solves at each lambda on that library;
then the whole model and model_batch with lambdas. Tiny library (n_main + n_tail orbits), XLA star kernel.
Usage (astro312): python test_hybrid_lambdas.py [n_main=50] [n_tail=5] [lambdas=0,1,2,3]
"""
import json
import sys
import time

import numpy as np

from common import DATA
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from model_cluster import sample_cluster_ic_tail
from nnls_star import cv_folds, meff_draws
from model_cluster_hybrid import make_cluster_hybrid_aic

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
KEYS = ("AIC", "chi2_kin", "lnL_star", "m_eff_kin", "m_eff_star", "chi2_3d", "chi2_2d")


def main(n_main=50, n_tail=5, lambdas="0,1,2,3"):
    n_main, n_tail = int(n_main), int(n_tail)
    lams = tuple(float(x) for x in str(lambdas).split(","))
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
    noise = meff_draws(meta["nLOS"] + 2*meta["nPM"], len(eps), 10, 0)[0]
    p = meta["truth_params"]
    th = {k: jnp.float32(v) for k, v in dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"],
                                             inc_deg=meta["inclination_deg"], log10_lambda=2.0).items()}
    args = (d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"])
    fast = dict(linsolve="inv", solve_precision="highest", n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100)
    m_ref, s_ref = make_cluster_hybrid_aic(*args, return_stages=True, **fast)
    m_lam, s_lam = make_cluster_hybrid_aic(*args, return_stages=True, lambdas=lams, **fast)

    # 1. the solve at every lambda of the list = separate solves on the same library
    v0 = s_ref["pass1"](th)
    lib = s_ref["pass2"](th, v0)
    t0 = time.time()
    rl = jax.block_until_ready(s_lam["solve"](th, lib))
    t_l = time.time() - t0
    worst = 0.0
    for k, l in enumerate(lams):
        t0 = time.time()
        r = jax.block_until_ready(s_ref["solve"](dict(th, log10_lambda=jnp.float32(l)), lib))
        dt = time.time() - t0
        diff = {key: float(rl[key][k]) - float(r[key]) for key in KEYS}
        worst = max(worst, max(abs(v) for v in diff.values()))
        print(f"1. log10 lambda {l:g}: list " + ", ".join(f"{key} {float(rl[key][k]):.2f}" for key in KEYS[:5])
              + f" | separate solve minus list: max |diff| {max(abs(v) for v in diff.values()):.2e} ({dt:.1f} s)", flush=True)
    print(f"   all {len(lams)} lambdas in one call: {t_l:.1f} s incl. compile; best log10 lambda "
          f"{float(rl['log10_lambda_best']):g} (AIC {float(rl['AIC_best']):.2f}); worst |diff| {worst:.2e}", flush=True)

    # 2. the whole model with lambdas, and model_batch over two thetas
    o = m_lam(th)
    print(f"2. whole model with lambdas: AIC per lambda {np.round(np.asarray(o['AIC']), 2)}, best {float(o['log10_lambda_best']):g}; "
          f"shapes AIC {o['AIC'].shape}, weights {o['weights'].shape}", flush=True)
    thv = {k: jnp.stack([v, v * (1.02 if k == 'M_bh' else 1.0)]) for k, v in th.items()}
    ob = s_lam["model_batch"](thv)
    print(f"   model_batch over 2 thetas: AIC shape {ob['AIC'].shape}, best log10 lambda {np.asarray(ob['log10_lambda_best'])}",
          flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
