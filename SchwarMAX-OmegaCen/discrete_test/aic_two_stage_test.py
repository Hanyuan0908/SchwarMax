#!/usr/bin/env python3
"""CPU test of nnls_star.solve_logsplit_aic + aic_terms (the two-stage AIC: stage A = data fit + K CV folds,
stage B = Thomas & Lipka bootstrap data around the fit + a zero-noise control) on one symmetry library
(configuration 'all'), against the single-stage numbers of analyse_aic.py / meff_cv_check.py.
Usage (astro312): python aic_two_stage_test.py [tag=sym_truth_s0] [lam=100] [xi=0] [K=10] [n_gh=10]
                  [outer=10] [inner=200] [outer_b=5] [inner_b=200]
Writes results/discrete_test/aic_two_stage_<tag>_lam<lam>.json.
"""
import json
import sys
import time

import numpy as np

import analyse_sym as AS
from analyse_star_test import floor_eps
from common import RESULTS
import star_data
import jax.numpy as jnp
from nnls_star import solve_logsplit_aic, aic_terms, cv_folds, meff_draws


def main(tag="sym_truth_s0", lam=100, xi=0, K=10, n_gh=10, outer=10, inner=200, outer_b=5, inner_b=200):
    lam, xj, K, n_gh = float(lam), int(xi), int(K), int(n_gh)
    AS.LAM = lam
    st = star_data.load()
    eps = floor_eps(st)
    L = AS.load(tag)
    cols = AS.columns(L, "all")
    D = AS.design(L, cols)
    a, m = AS.kernels(L, "all", cols, xj)
    aF, mF = a.sum(1), m.sum(1)
    A_st, M_st = aF.T, mF.T                                         # (n_star, N)
    B = A_st + eps[:, None]*M_st
    n_star, n_kin = B.shape[0], D["y_h"].shape[1]
    fold, fold_mu = cv_folds(n_star, K)
    noise = meff_draws(n_kin, n_star, n_gh, 0)[0]                  # the normals analyse_aic.py used
    t0 = time.time()
    w_start = AS.solve(D)
    t_gh = time.time() - t0
    f32 = lambda q: jnp.asarray(q, jnp.float32)                    # noqa: E731
    t0 = time.time()
    out = solve_logsplit_aic(
        f32(D["A_Rzphi"]), f32(D["A_xy"]), *[f32(D[f"A_h{k}"]) for k in (1, 2, 3, 4)], f32(D["y_Rzphi_n"]),
        f32(D["gamma_kin"]), f32(D["sig_Rzphi_n"]), f32(D["sig_xy_n"]), *[f32(D["e_h"][k]) for k in range(4)],
        f32(B), f32(M_st), f32(D["y_xy_n"]), *[f32(D["y_h"][k]) for k in range(4)], f32(fold_mu), f32(noise),
        f32(w_start), lambda_reg=lam, n_outer=int(outer), n_inner=int(inner), n_outer_b=int(outer_b),
        n_inner_b=int(inner_b))
    out = {k: np.asarray(v, np.float64) for k, v in out.items()}
    t_solve = time.time() - t0
    A_h = [D[f"A_h{k}"].astype(np.float64) for k in (1, 2, 3, 4)]
    r = {k: np.asarray(v) for k, v in aic_terms(out, fold, noise, A_h, D["gamma_kin"].astype(np.float64),
                                                 D["e_h"].astype(np.float64), D["y_h"].astype(np.float64),
                                                 A_st, M_st, eps).items()}
    shift = np.linalg.norm(out["w_control"] - out["w_fit"]) / np.linalg.norm(out["w_fit"])
    prev = json.loads((RESULTS/"aic_sym.json").read_text()).get(tag, {}).get(f"lam{lam:g}_xi{xj}", {})
    res = dict(tag=tag, lam=lam, xi=xj, K=K, n_gh=n_gh, t_gh_start=t_gh, t_solve=t_solve,
               chi2_kin=float(r["chi2_kin"]), lnL=float(r["lnL"]), m_eff_star_cv=float(r["m_eff_star"]),
               m_eff_kin_TL=float(r["m_eff_kin"]), m_eff_kin_TL_err=float(r["m_eff_kin_draws"].std()/np.sqrt(n_gh)),
               m_eff_kin_control=float(r["m_eff_kin_control"]),
               m_eff_kin_control_err=float(r["m_eff_kin_control_draws"].std()/np.sqrt(n_gh)),
               AIC=float(r["AIC"]), AIC_TL=float(r["AIC_TL"]), control_shift=float(shift),
               F_hist_A=(out["F_hist_A"][0] - out["F_hist_A"][0, -1]).tolist(),
               F_hist_B=(out["F_hist_B"][0] - out["F_hist_B"][0, -1]).tolist(),
               res_A=out["res_A"][0].tolist(), res_B=out["res_B"][0].tolist(),
               single_stage=dict(chi2_kin=prev.get("chi2_kin"), lnL=prev.get("lnL"),
                                 m_eff_kin_around_data=prev.get("m_eff_kin"), m_eff_star_bootstrap=prev.get("m_eff_star")))
    print(f"{tag}, lambda {lam:g}, xi {[0, 3][xj]}: GH-only start {t_gh:.0f} s, two-stage solve {t_solve:.0f} s "
          f"(1+{K} and 1+{n_gh} right-hand sides)")
    print(f"  chi2_kin {res['chi2_kin']:.1f}, ln L {res['lnL']:.1f}  (single-stage fit: {prev.get('chi2_kin', np.nan):.1f}, "
          f"{prev.get('lnL', np.nan):.1f})")
    print(f"  m_eff_star (CV, K={K}) {res['m_eff_star_cv']:.1f}  (earlier: 10-fold CV 120.9 at lambda 100 / 155.2 at 1; "
          f"bootstrap {prev.get('m_eff_star', np.nan):.1f})")
    print(f"  m_eff_kin Thomas & Lipka, base w: {res['m_eff_kin_TL']:.1f} +- {res['m_eff_kin_TL_err']:.1f}; base w_0 (control): "
          f"{res['m_eff_kin_control']:.1f} +- {res['m_eff_kin_control_err']:.1f}  (around the data, single stage: "
          f"{prev.get('m_eff_kin', np.nan):.1f}); |w_0 - w|/|w| = {shift:.3f}")
    print(f"  AIC (control base) {res['AIC']:.1f}; AIC (base w) {res['AIC_TL']:.1f}")
    print(f"  F per outer pass, stage A {np.round(res['F_hist_A'], 2)}; stage B {np.round(res['F_hist_B'], 2)}")
    (RESULTS/f"aic_two_stage_{tag}_lam{lam:g}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
