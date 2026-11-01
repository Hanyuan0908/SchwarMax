#!/usr/bin/env python3
"""Is the NNLS converged? The design of one model (build_model_cluster_pm, return_design) solved by
  (a) nnls.solve_nnls_admm_bootstrap_scaled (the builder's default solver) at ITERS iterations, timed, and
  (b) scipy.optimize.lsq_linear(bounds=(0, inf), method='bvls') in float64: the exact optimum,
on the same stacked, error-normalised system as solve_nnls_admm_bootstrap builds (bootstrap 0).
Saves the design to results/flat_mock/design_<name>.npz for further solver tests (solver_compare.py).
Run on the GPU for timings that mean anything (the bvls step runs on the CPU in any case).
Usage (astro312): python solver_check.py DICT_NPZ [batch=..|all]
"""
import json
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent)); sys.path.insert(0, str(HERE))
from model_cluster import build_model_cluster_pm, make_cluster_potential  # noqa: E402
from utils import makeRotationMatrix  # noqa: E402
from make_dict_data import load  # noqa: E402
from run_model import parse_batch, to_jax  # noqa: E402

ITERS = (250, 500, 1000, 2000)


def stacked(r):
    """U, y exactly as nnls.solve_nnls_admm_bootstrap (eps = 1e-8, gamma fallback 1.0), bootstrap 0."""
    eps = 1e-8
    g = np.where(np.abs(r["gamma_kin"]) > eps, r["gamma_kin"], 1.0)
    U = [r["A_Rzphi"]/(r["sig_Rzphi_n"][:, None]+eps), r["A_xy"]/(r["sig_xy_n"][:, None]+eps)]
    y = [r["y_Rzphi_n"]/(r["sig_Rzphi_n"]+eps), r["y_xy_n"]/(r["sig_xy_n"]+eps)]
    for k in range(4):
        U.append(r[f"A_h{k+1}"]/(g[:, None]*(r["e_h"][k][:, None]+eps)))
        y.append(r["y_h"][k]/(r["e_h"][k]+eps))
    return np.vstack(U).astype(np.float64), np.concatenate(y).astype(np.float64)


def main(path, batch=None):
    d, meta = load(path)
    dens, pot, acc = make_cluster_potential(d["mge_L"], d["mge_S"], d["mge_P"], d["mge_Q"])
    p = {k: jnp.float32(v) for k, v in meta["truth_params"].items()}
    R = makeRotationMatrix(0., meta["inclination_deg"], 0.).astype(jnp.float32)
    res = build_model_cluster_pm(dens, pot, acc, p, to_jax(d), R, meta["nLOS"], meta["nPM"],
                                 n_orb_batch=batch, nnls_maxiter=10, return_design=True)
    r = {k: np.asarray(v) for k, v in res.items() if k not in ("chi2",)}
    U, y = stacked(r)
    n_orb = U.shape[1]
    lam = 1.0/n_orb
    nrow = dict(rzphi=len(r["y_Rzphi_n"]), xy=len(r["y_xy_n"]))
    np.savez(WS/"results"/"flat_mock"/f"design_{Path(path).stem}.npz", U=U, y=y, n_3d=nrow["rzphi"], n_xy=nrow["xy"],
             nLOS=meta["nLOS"], nPM=meta["nPM"])

    def report(w, label, t):
        res_ = U@w-y
        n3, n2 = nrow["rzphi"], nrow["xy"]
        print(f"{label:28s} chi2 total {np.sum(res_**2):10.1f}  3-D {np.sum(res_[:n3]**2):9.1f}  2-D {np.sum(res_[n3:n3+n2]**2):8.1f}"
              f"  kin {np.sum(res_[n3+n2:]**2):8.1f}  sum(w) {w.sum():8.1f}  ({t:.1f} s)", flush=True)

    t = time.time()
    # augment for the ridge term lambda/n |w|^2, as the ADMM objective
    Ua = np.vstack([U, np.sqrt(lam)*np.eye(n_orb)])
    ya = np.concatenate([y, np.zeros(n_orb)])
    sol = lsq_linear(Ua, ya, bounds=(0, np.inf), method="bvls", lsmr_tol="auto", max_iter=None)
    report(sol.x, "scipy bvls (exact, float64)", time.time()-t)
    from nnls import solve_nnls_admm_bootstrap_scaled
    one = [res["y_xy_n"][None, :]] + [res["y_h"][k][None, :] for k in range(4)]     # bootstrap 0 only

    def solve(it):
        return solve_nnls_admm_bootstrap_scaled(
            res["A_Rzphi"], res["A_xy"], res["A_h1"], res["A_h2"], res["A_h3"], res["A_h4"],
            res["y_Rzphi_n"], res["y_xy_n"], res["gamma_kin"], *one,
            res["sig_Rzphi_n"], res["sig_xy_n"], *res["e_h"], lambda_reg=1.0, maxiter=it)[0].block_until_ready()
    for it in ITERS:
        solve(it)                                     # compile
        t = time.time()
        w = np.asarray(solve(it), np.float64)
        report(w, f"scaled ADMM, {it} iter", time.time()-t)
    np.save(WS/"results"/"flat_mock"/f"bvls_{Path(path).stem}.npy", sol.x)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], parse_batch(kw.get("batch")))
