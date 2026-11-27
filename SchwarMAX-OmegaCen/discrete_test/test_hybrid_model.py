#!/usr/bin/env python3
"""CPU test of model_cluster_hybrid.make_cluster_hybrid_aic on a reduced library (n_main dict orbits + n_tail tail
orbits; the full model uses 5000 + 500):
  1. deproject_cluster_mge_jax at the dict's inclination = model_cluster.deproject_cluster_mge = the dict's MGE;
     an inclination below the deprojection limit gives physical = False;
  2. the jitted model at i = 132 = the same chain run step by step outside the jit (NumPy deprojection, eager
     builders, solve_logsplit_aic, aic_terms);
  3. i = 120 and 145: no recompilation (the jit cache size stays 1), the AIC pieces change, and the fixed 2-D
     surface density stays fitted (chi2 of the 2-D rows) at every inclination.
Usage (astro312): python test_hybrid_model.py [n_main=1000] [n_tail=100] [batch=128] [incs=120,145]
Writes results/discrete_test/test_hybrid_model.json.
"""
import json
import sys
import time

import numpy as np

from common import DATA, WS, RESULTS, parse_batch
import star_data
from analyse_star_test import floor_eps
import jax
import jax.numpy as jnp
from utils import makeRotationMatrix
from model_cluster import (deproject_cluster_mge, make_cluster_potential, build_model_cluster_pm,
                           build_model_cluster_pm_star_sym_rcut, sample_cluster_ic_tail)
from nnls_star import solve_logsplit_aic, aic_terms, cv_folds, meff_draws
from model_cluster_hybrid import make_cluster_hybrid_aic, deproject_cluster_mge_jax

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
TAG = "v2_cz1.2_k0.85_j70"
KEYS = ("AIC", "chi2_kin", "lnL_star", "m_eff_kin", "m_eff_star", "chi2_3d", "chi2_2d")


def main(n_main=1000, n_tail=100, batch="128", incs="120,145"):
    n_main, n_tail, batch = int(n_main), int(n_tail), parse_batch(batch)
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
    nL, nP, inc0 = meta["nLOS"], meta["nPM"], meta["inclination_deg"]
    res = dict(n_main=n_main, n_tail=n_tail)

    # 1. deprojection
    Ln, Sn, Pn, Qn = deproject_cluster_mge(mge["L"], mge["sigma_arcsec"], mge["q_obs"], inc0, meta["distance_kpc"])
    Lj, Sj, Pj, Qj, ph = deproject_cluster_mge_jax(jnp.asarray(mge["L"]), jnp.asarray(mge["sigma_arcsec"]),
                                                   jnp.asarray(mge["q_obs"]), inc0, meta["distance_kpc"])
    dq = float(np.max(np.abs(np.asarray(Qj) - Qn)))
    dqd = float(np.max(np.abs(Qn - d["mge_Q"])))
    ph20 = bool(deproject_cluster_mge_jax(jnp.asarray(mge["L"]), jnp.asarray(mge["sigma_arcsec"]),
                                          jnp.asarray(mge["q_obs"]), 20.0, meta["distance_kpc"])[4])
    print(f"1. deprojection at {inc0:g}: |q_jax - q_numpy| {dq:.1e}, |q_numpy - dict| {dqd:.1e}, physical {bool(ph)}; "
          f"at 20 deg physical = {ph20} (limit {mge['min_inclination_from_axis_deg']:.1f} deg)", flush=True)
    res["deprojection"] = dict(dq_jax=dq, dq_dict=dqd, physical_20=ph20)

    # 2. reference: the same chain, eager
    t0 = time.time()
    dens, pot, acc = make_cluster_potential(Ln, Sn, Pn, Qn)
    R = makeRotationMatrix(0., inc0, 0.).astype(jnp.float32)
    f32 = lambda a: jnp.asarray(a, jnp.float32)                    # noqa: E731
    dj = {k: (jnp.asarray(v, jnp.int32) if np.issubdtype(np.asarray(v).dtype, np.integer) else f32(v))
          for k, v in d.items() if not k.startswith("mge_") and k not in ("Sigma_pm_mge", "Sigma_los_mge")}
    dj.update(Sigma_pm=f32(d["Sigma_pm_mge"]), Sigma_pm_err=f32(0.01*d["Sigma_pm_mge"]), Sigma_los=f32(d["Sigma_los_mge"]),
              boot_xy=dj["boot_xy"][:1], boot_h=dj["boot_h"][:1], tail_pos=f32(tail[0]), tail_normal=f32(tail[1]),
              tail_u=f32(tail[2]))
    params = {k: jnp.float32(p[k]) for k in ("ML", "M_bh", "M_rem", "a_rem")}
    lam = 100.0
    r1 = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=500,
                                regularization=lam)
    V = r1["V"][0]
    dj2 = dict(dj, v0_pm=jnp.stack([V[nL:nL+nP], V[nL+nP:]]))
    rr = build_model_cluster_pm_star_sym_rcut(dens, pot, acc, params, dj2, R, nL, nP, n_orb_batch=batch,
                                              nnls_maxiter=500, regularization=lam,
                                              star_data={k: f32(v) for k, v in S.items()}, star_fh=(0.1,),
                                              star_block=50, return_design=True)
    aF, mF = rr["star_a"].sum((1, 2))[:, 0, 0, :], rr["star_m"].sum(1)[:, 0, :]
    B = aF.T + f32(eps)[:, None]*mF.T
    out = solve_logsplit_aic(rr["A_Rzphi"], rr["A_xy"], rr["A_h1"], rr["A_h2"], rr["A_h3"], rr["A_h4"], rr["y_Rzphi_n"],
                             rr["gamma_kin"], rr["sig_Rzphi_n"], rr["sig_xy_n"], *[rr["e_h"][k] for k in range(4)],
                             B, mF.T, rr["y_xy_n"], *[rr["y_h"][k] for k in range(4)], f32(fold_mu), f32(noise),
                             rr["weights"][0], lambda_reg=lam)
    t = aic_terms(out, jnp.asarray(fold), f32(noise), [rr[f"A_h{k}"] for k in (1, 2, 3, 4)], rr["gamma_kin"], rr["e_h"],
                  rr["y_h"], aF.T, mF.T, f32(eps))
    w = out["w_fit"]
    ref = dict(AIC=float(t["AIC_TL"]), chi2_kin=float(t["chi2_kin"]), lnL_star=float(t["lnL"]),
               m_eff_kin=float(t["m_eff_kin"]), m_eff_star=float(t["m_eff_star"]),
               chi2_3d=float(jnp.sum(((rr["A_Rzphi"] @ w - rr["y_Rzphi_n"])/rr["sig_Rzphi_n"])**2)),
               chi2_2d=float(jnp.sum(((rr["A_xy"] @ w - rr["y_xy_n"])/rr["sig_xy_n"])**2)))
    print(f"2. eager reference at {inc0:g} ({time.time()-t0:.0f} s): " + ", ".join(f"{k} {v:.2f}" for k, v in ref.items()),
          flush=True)
    res["reference"] = ref
    del rr, r1, out

    # the jitted model
    model = make_cluster_hybrid_aic(d, mge_obs, S, tail, fold, fold_mu, noise, eps, nL, nP, n_orb_batch=batch)
    th = dict(ML=p["ML"], M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"], inc_deg=inc0, log10_lambda=2.0)
    th = {k: jnp.float32(v) for k, v in th.items()}
    runs = {}
    for inc in [inc0] + [float(x) for x in str(incs).split(",")]:
        t0 = time.time()
        o = model(dict(th, inc_deg=jnp.float32(inc)))
        o = {k: np.asarray(v) for k, v in o.items()}
        dt = time.time() - t0
        try:
            ncache = model._cache_size()
        except Exception:
            ncache = -1
        runs[f"{inc:g}"] = dict({k: float(o[k]) for k in KEYS}, physical=bool(o["physical"]), q_intr_min=float(o["q_intr"].min()),
                                wall_s=dt, jit_cache=ncache, valid=float(o["valid_fraction"]))
        print(f"   jitted model, i = {inc:g} ({dt:.0f} s incl. compile on the first call; jit cache size {ncache}): " +
              ", ".join(f"{k} {float(o[k]):.2f}" for k in KEYS) + f"; q_intr min {float(o['q_intr'].min()):.3f}", flush=True)
    j0 = runs[f"{inc0:g}"]
    print("2. jitted vs eager at the dict's inclination: " +
          ", ".join(f"{k} {j0[k]-ref[k]:+.3g}" for k in KEYS))
    res["jitted"] = runs
    (RESULTS/"test_hybrid_model.json").write_text(json.dumps(res, indent=1))
    print("wrote", RESULTS/"test_hybrid_model.json")


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
