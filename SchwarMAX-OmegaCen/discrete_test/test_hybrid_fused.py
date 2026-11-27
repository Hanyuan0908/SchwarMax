#!/usr/bin/env python3
"""CPU end-to-end check of make_cluster_hybrid_aic(star_kernel='fused') (the Pallas kernel through the interpreter)
against star_kernel='xla' on a tiny library (n_main dict orbits + n_tail tail orbits), all 2431 stars:
  1. pass 2 (library + star terms) from the same pass-1 v0_pm: the star columns aF, mF and the GH/density design
     agree to float32 round-off;
  2. the solve on each library: the AIC pieces agree;
  3. jax.vmap of the fused model over two inclinations = the two single calls (the GPU notebook vmaps models).
Usage (astro312): python test_hybrid_fused.py [n_main=10] [n_tail=2]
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


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-30))


def main(n_main=10, n_tail=2):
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
    n_star, n_kin = len(eps), meta["nLOS"] + 2*meta["nPM"]
    tail = sample_cluster_ic_tail(n_tail, n_real=d["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(n_star, 10)
    noise = meff_draws(n_kin, n_star, 10, 0)[0]
    p = dict(meta["truth_params"])
    th = dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"], inc_deg=meta["inclination_deg"],
              log10_lambda=2.0)
    th = {k: jnp.float32(v) for k, v in th.items()}
    args = (d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"])

    m_x, st_x = make_cluster_hybrid_aic(*args, star_kernel="xla", return_stages=True)
    m_f, st_f = make_cluster_hybrid_aic(*args, star_kernel="fused", star_interpret=True, return_stages=True)

    # 1. pass 2 from the same v0_pm
    v0 = st_x["pass1"](th)
    t0 = time.time()
    lx = jax.block_until_ready(st_x["pass2"](th, v0))
    tx = time.time() - t0
    t0 = time.time()
    lf = jax.block_until_ready(st_f["pass2"](th, v0))
    tf = time.time() - t0
    design = max(float(np.max(np.abs(np.asarray(lx[k]) - np.asarray(lf[k]))))
                 for k in ("A_Rzphi", "A_xy", "A_h1", "A_h2", "A_h3", "A_h4"))
    print(f"1. pass 2 ({n_main}+{n_tail} orbits, {n_star} stars; XLA {tx:.0f} s, fused/interpret {tf:.0f} s incl. "
          f"compile): aF rel. L1 {rel(lf['aF'], lx['aF']):.1e}, mF {rel(lf['mF'], lx['mF']):.1e}; "
          f"GH/density design max |diff| {design:.1e}", flush=True)

    # 2. the solve on each library
    ox, of = st_x["solve"](th, lx), st_f["solve"](th, lf)
    print("2. solve: " + ", ".join(f"{k} {float(ox[k]):.2f} / {float(of[k]):.2f}" for k in KEYS) + "  (XLA / fused)",
          flush=True)

    # 3. vmap of the fused model over two inclinations
    incs = jnp.array([th["inc_deg"], 120.0], jnp.float32)
    thv = {k: (incs if k == "inc_deg" else jnp.full(2, v)) for k, v in th.items()}
    t0 = time.time()
    ov = jax.block_until_ready(jax.vmap(m_f)(thv))
    tv = time.time() - t0
    single = [m_f(dict(th, inc_deg=incs[i])) for i in range(2)]
    for i in range(2):
        print(f"3. vmap, i = {float(incs[i]):g}: " + ", ".join(
            f"{k} {float(ov[k][i]):.2f} / {float(single[i][k]):.2f}" for k in KEYS) + f"  (vmap / single; vmap {tv:.0f} s)",
            flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
