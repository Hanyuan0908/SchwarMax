#!/usr/bin/env python3
"""Cross-check of m_eff_star (nnls_star.meff_terms: Poisson-bootstrap self-influence of the stars) against K-fold
cross-validation over the stars. The optimism of the star term is ln L_in - E[ln L on new stars]; K-fold CV
estimates it as sum_k [ln P_k(w_all) - ln P_k(w_without the fold of k)], with each fit on (K-1)/K of the stars
(so slightly larger than the optimism of the fit on all of them). Same joint fit as analyse_aic.py (configuration
'all', GH data unperturbed, one batched solve: the data fit + K folds).
Usage (astro312): python meff_cv_check.py [tag=sym_truth_s0] [lam=1,100] [xi=0] [K=5]
"""
import json
import sys

import numpy as np

import analyse_sym as AS
from analyse_star_test import floor_eps, lnP
from common import RESULTS
import star_data
import jax.numpy as jnp
from nnls_star import solve_nnls_admm_logsplit


def main(tag="sym_truth_s0", lam="1,100", xi=0, K=5):
    st = star_data.load()
    eps = floor_eps(st)
    K, xj = int(K), int(xi)
    aic = json.loads((RESULTS/"aic_sym.json").read_text()).get(tag, {})
    for lm in (float(x) for x in str(lam).split(",")):
        AS.LAM = lm
        L = AS.load(tag)
        cols = AS.columns(L, "all")
        D = AS.design(L, cols)
        a, m = AS.kernels(L, "all", cols, xj)
        aF, mF = a.sum(1), m.sum(1)
        B, M = (aF + eps[None]*mF).T, mF.T
        n_star = B.shape[0]
        fold = np.random.default_rng(5).permutation(n_star) % K
        MU = np.concatenate([np.ones((1, n_star)), np.stack([(fold != f).astype(float) for f in range(K)])])
        nb = len(MU)
        f32 = lambda q: jnp.asarray(q, jnp.float32)               # noqa: E731
        W, _, _ = solve_nnls_admm_logsplit(
            f32(D["A_Rzphi"]), f32(D["A_xy"]), *[f32(D[f"A_h{k}"]) for k in (1, 2, 3, 4)], f32(D["y_Rzphi_n"]),
            f32(D["gamma_kin"]), f32(D["sig_Rzphi_n"]), f32(D["sig_xy_n"]), *[f32(D["e_h"][k]) for k in range(4)],
            f32(B), f32(M), f32(np.repeat(D["y_xy_n"][None], nb, 0)),
            *[f32(np.repeat(D["y_h"][k][None], nb, 0)) for k in range(4)], f32(MU), f32(AS.solve(D)),
            lambda_reg=lm)
        W = np.asarray(W, np.float64)
        l_all = lnP(W[0], aF, mF, eps)
        l_cv = np.empty(n_star)
        for f in range(K):
            s = fold == f
            l_cv[s] = lnP(W[1+f], aF, mF, eps)[s]
        opt = float((l_all - l_cv).sum())
        me = aic.get(f"lam{lm:g}_xi{[0, 3][xj]:g}", {})
        print(f"{tag} lambda {lm:g}: {K}-fold CV optimism of the star term {opt:.1f} (per star {opt/n_star:.4f}); "
              f"bootstrap m_eff_star {me.get('m_eff_star', float('nan')):.1f} +- {me.get('m_eff_star_err', float('nan')):.1f}",
              flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
