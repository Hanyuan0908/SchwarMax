#!/usr/bin/env python3
"""Does the choice of the FIXED initial positions bias the inclination? test_hybrid_model.py's reduced library
(first n_main of the dict's 5000 positions + n_tail tail orbits) with the light-weighted half of the positions drawn
from the MGE deprojected at INC_IC (same seed and normals, only the deprojection changes; the log-uniform half
is spherical either way), evaluated with the jitted hybrid model at INC_MODEL.
Runs (INC_IC -> INC_MODEL): 145 -> 145, 90 -> 132, 90 -> 145 (90 = the roundest deprojection, q_intr = q_obs).
Compare with test_hybrid_model.json (ICs at 132 -> 132, 120, 145).
Usage (astro312): python test_hybrid_ics.py [n_main=1000] [n_tail=100] [batch=128] [runs="145:145;90:132,145"]
"""
import json
import sys
import time

import numpy as np

from common import DATA, RESULTS, parse_batch
import star_data
from analyse_star_test import floor_eps
import jax.numpy as jnp
from model_cluster import deproject_cluster_mge, sample_cluster_ic_positions, sample_cluster_ic_tail
from nnls_star import cv_folds, meff_draws
from model_cluster_hybrid import make_cluster_hybrid_aic

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
KEYS = ("AIC", "chi2_kin", "lnL_star", "m_eff_kin", "m_eff_star", "chi2_3d", "chi2_2d")


def main(n_main=1000, n_tail=100, batch="128", runs="145:145;90:132,145"):
    n_main, n_tail, batch = int(n_main), int(n_tail), parse_batch(batch)
    z = np.load(DATA/DICT)
    meta = json.loads(str(z["meta"]))
    d0 = {k: z[k] for k in z.files if k != "meta"}
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    mge_obs = dict(L=mge["L"], sigma_arcsec=mge["sigma_arcsec"], q_obs=mge["q_obs"], distance_kpc=meta["distance_kpc"])
    st = star_data.load()
    eps = floor_eps(st)
    S = star_data.kernel_inputs(st, (0.0,))
    n_star, n_kin = len(eps), meta["nLOS"] + 2*meta["nPM"]
    tail = sample_cluster_ic_tail(n_tail, n_real=d0["ic_normal"].shape[1], seed=20261028)
    fold, fold_mu = cv_folds(n_star, 10)
    noise = meff_draws(n_kin, n_star, 10, 0)[0]
    p = dict(meta["truth_params"])
    th = {k: jnp.float32(v) for k, v in dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"],
                                             log10_lambda=2.0).items()}
    out = {}
    plan = [(float(a.split(':')[0]), tuple(float(x) for x in a.split(':')[1].split(',')))
            for a in str(runs).split(';')]
    for inc_ic, incs in plan:
        Lq, Sq, Pq, Qq = deproject_cluster_mge(mge["L"], mge["sigma_arcsec"], mge["q_obs"], inc_ic, meta["distance_kpc"])
        pos = sample_cluster_ic_positions(Lq, Sq, Pq, Qq, meta["n_orb"], seed=meta["seed"])[:n_main]
        d = dict(d0, w0_pos=pos, ic_normal=d0["ic_normal"][:n_main])
        model = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, meta["nLOS"], meta["nPM"],
                                        n_orb_batch=batch)
        for inc in incs:
            t0 = time.time()
            o = {k: np.asarray(v) for k, v in model(dict(th, inc_deg=jnp.float32(inc))).items()}
            r = {k: float(o[k]) for k in KEYS}
            out[f"ic{inc_ic:g}_model{inc:g}"] = r
            print(f"ICs from i = {inc_ic:g} (q_intr min {Qq.min():.3f}), model at i = {inc:g} ({time.time()-t0:.0f} s): " +
                  ", ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
    path = RESULTS/"test_hybrid_ics.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(dict(old, **out), indent=1))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
