#!/usr/bin/env python3
"""CPU accuracy test of nnls_star.solve_logsplit_aic_lin (the two-stage AIC solve with a choice of linear solve) on
one full symmetry library (11000 columns, configuration 'all'), against solve_logsplit_aic at its default
iterations (10 x 200 + 5 x 200):
  1. linsolve='chol' at the default iterations: must equal solve_logsplit_aic (same code path);
  2. linsolve='inv' (K^-1 formed once, a matrix product per ADMM iteration) at the default iterations;
  3. linsolve='inv' at fewer iterations (outer x inner, stage A + stage B).
For each: the AIC pieces against the reference, the stage-A objective F of the fit, |w - w_ref| / |w_ref|.
CPU times are printed but say nothing about the GPU (the notebook times that).
Usage (astro312): python solver_speed_test.py [tag=sym_truth_s0] [lam=100]
Writes results/discrete_test/solver_speed_test_<tag>_lam<lam>.json.
"""
import json
import sys
import time

import numpy as np

import analyse_sym as AS
from analyse_star_test import floor_eps
from common import RESULTS
import star_data
import jax
import jax.numpy as jnp
from nnls_star import solve_logsplit_aic, solve_logsplit_aic_lin, aic_terms, cv_folds, meff_draws

KEYS = ("AIC_TL", "chi2_kin", "lnL", "m_eff_kin", "m_eff_star")
ITERS = {"default": (10, 200, 5, 200), "fast": (6, 100, 3, 100), "600": (4, 100, 2, 100), "300": (4, 50, 2, 50),
         "150": (3, 30, 2, 30)}


def main(tag="sym_truth_s0", lam=100):
    lam = float(lam)
    AS.LAM = lam
    st = star_data.load()
    eps = floor_eps(st)
    L = AS.load(tag)
    cols = AS.columns(L, "all")
    D = AS.design(L, cols)
    a, m = AS.kernels(L, "all", cols, 0)
    del L
    aF, mF = a.sum(1), m.sum(1)
    A_st, M_st = aF.T, mF.T
    B = A_st + eps[:, None]*M_st
    n_star, n_kin = B.shape[0], D["y_h"].shape[1]
    fold, fold_mu = cv_folds(n_star, 10)
    noise = meff_draws(n_kin, n_star, 10, 0)[0]
    w_start = AS.solve(D)
    f32 = lambda q: jnp.asarray(q, jnp.float32)                    # noqa: E731
    args = (f32(D["A_Rzphi"]), f32(D["A_xy"]), *[f32(D[f"A_h{k}"]) for k in (1, 2, 3, 4)], f32(D["y_Rzphi_n"]),
            f32(D["gamma_kin"]), f32(D["sig_Rzphi_n"]), f32(D["sig_xy_n"]), *[f32(D["e_h"][k]) for k in range(4)],
            f32(B), f32(M_st), f32(D["y_xy_n"]), *[f32(D["y_h"][k]) for k in range(4)], f32(fold_mu), f32(noise),
            f32(w_start))
    A_h = [D[f"A_h{k}"].astype(np.float64) for k in (1, 2, 3, 4)]
    print(f"{tag}, lambda {lam:g}: {B.shape[1]} columns, {n_star} stars, {n_kin} kinematic rows", flush=True)

    def run(fn, it, **kw):
        t0 = time.time()
        out = fn(*args, lambda_reg=lam, n_outer=it[0], n_inner=it[1], n_outer_b=it[2], n_inner_b=it[3], **kw)
        out = {k: np.asarray(v, np.float64) for k, v in jax.block_until_ready(out).items()}
        dt = time.time() - t0
        r = aic_terms(out, fold, noise, A_h, D["gamma_kin"].astype(np.float64), D["e_h"].astype(np.float64),
                      D["y_h"].astype(np.float64), A_st, M_st, eps)
        return out, {k: float(r[k]) for k in KEYS}, dt

    ref_out, ref, t_ref = run(solve_logsplit_aic, ITERS["default"])
    F_ref = ref_out["F_hist_A"][0, -1]
    res = dict(tag=tag, lam=lam, reference=dict(ref, F_fit=float(F_ref), cpu_s=t_ref))
    print(f"reference solve_logsplit_aic, default iterations ({t_ref:.0f} s CPU incl. compile): "
          + ", ".join(f"{k} {v:.2f}" for k, v in ref.items()), flush=True)
    runs = [("chol", "default")] + [("inv", k) for k in ITERS]
    for lin, itk in runs:
        it = ITERS[itk]
        out, r, dt = run(solve_logsplit_aic_lin, it, linsolve=lin)
        dw = float(np.linalg.norm(out["w_fit"] - ref_out["w_fit"]) / np.linalg.norm(ref_out["w_fit"]))
        dF = float(out["F_hist_A"][0, -1] - F_ref)
        n_it = it[0]*it[1] + it[2]*it[3]
        res[f"{lin}_{itk}"] = dict(r, iterations=n_it, F_fit_minus_ref=dF, w_rel_diff=dw, cpu_s=dt,
                                   **{f"d_{k}": r[k] - ref[k] for k in KEYS})
        print(f"{lin:4s} {itk:7s} ({n_it:4d} iterations, {dt:4.0f} s CPU): " + ", ".join(
            f"d{k} {r[k] - ref[k]:+.2f}" for k in KEYS) + f"; F_fit - F_ref {dF:+.3f}; |dw|/|w| {dw:.1e}", flush=True)
    (RESULTS/f"solver_speed_test_{tag}_lam{lam:g}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
