#!/usr/bin/env python3
"""Validation of nnls_star.solve_nnls_admm_logsplit on one symmetry library (configuration 'all', f_h 0.1):
  1. mu = 0: the GH-only problem; F against nnls.solve_nnls_admm_bootstrap_scaled's solution;
  2. stars (half A kernels, as the IRLS test): F against the IRLS of analyse_sym.nnls_with_stars, run to the end
     here (PLAN.md sec. 3: both must reach the same optimum);
  3. KKT at the ADMM solution: dF/dw ~ 0 where w > 0, >= 0 where w = 0;
  4. convergence: F per outer pass, residuals, and a run with twice the iterations.
Usage (astro312): python admm_test.py [tag=sym_truth_s0] [lam=100] [xi=0] [outer=10] [inner=200]
"""
import sys
import time

import numpy as np

import analyse_sym as AS
from analyse_star_test import floor_eps, lnP, chi2_kin
from followup_bias_nnls import chi2_dens
import star_data
import jax.numpy as jnp
from nnls_star import solve_nnls_admm_logsplit


def F_np(D, w, B, M, mu, lam):
    """F(w) of nnls_star (natural units, with the constant -sum mu ln(...) normalisation dropped)."""
    c2 = chi2_kin(D, w) + chi2_dens(D, w)
    return 0.5*c2 + 0.5*lam/len(w)*np.sum(w**2) - np.sum(mu*(np.log(np.maximum(B@w, 1e-300))
                                                             - np.log(np.maximum(M@w, 1e-300))))


def grad_np(D, w, B, M, mu, lam):
    """dF/dw in natural units."""
    g = lam/len(w)*w
    for A, y, s in (("A_Rzphi", "y_Rzphi_n", "sig_Rzphi_n"), ("A_xy", "y_xy_n", "sig_xy_n")):
        Am = D[A].astype(np.float64)
        g += Am.T@((Am@w - D[y])/D[s]**2)
    gk = np.where(np.abs(D["gamma_kin"]) > 1e-8, D["gamma_kin"], 1.0)
    for k in range(4):
        e = D["e_h"][k].astype(np.float64)
        ok = e < 1e9
        Am = D[f"A_h{k+1}"].astype(np.float64)/gk[:, None]
        r = np.where(ok, (Am@w - D["y_h"][k])/e**2, 0.0)
        g += Am.T@r
    g -= (mu/np.maximum(B@w, 1e-300))@B - (mu/np.maximum(M@w, 1e-300))@M
    return g


def admm(D, B, M, mu, w_start, lam, outer, inner):
    f32 = lambda a: jnp.asarray(a, jnp.float32)                                  # noqa: E731
    w, hist, res = solve_nnls_admm_logsplit(
        f32(D["A_Rzphi"]), f32(D["A_xy"]), *[f32(D[f"A_h{k}"]) for k in (1, 2, 3, 4)], f32(D["y_Rzphi_n"]),
        f32(D["gamma_kin"]), f32(D["sig_Rzphi_n"]), f32(D["sig_xy_n"]), *[f32(D["e_h"][k]) for k in range(4)],
        f32(B), f32(M), f32(D["y_xy_n"][None]), *[f32(D["y_h"][k][None]) for k in range(4)], f32(mu[None]),
        f32(w_start), lambda_reg=lam, n_outer=outer, n_inner=inner)
    return np.asarray(w[0], np.float64), np.asarray(hist[0]), np.asarray(res[0])


def main(tag="sym_truth_s0", lam=100, xi=0, outer=10, inner=200):
    lam, xj, outer, inner = float(lam), int(xi), int(outer), int(inner)
    AS.LAM = lam
    st = star_data.load()
    eps = floor_eps(st)
    L = AS.load(tag)
    cols = AS.columns(L, "all")
    D = AS.design(L, cols)
    a, m = AS.kernels(L, "all", cols, xj)                    # (N, 2 halves, n_star)
    aA, mA, aB, mB = a[:, 0], m[:, 0], a[:, 1], m[:, 1]
    BA, MA = (aA + eps[None]*mA).T, mA.T                     # (n_star, N)
    n_star = BA.shape[0]
    t0 = time.time()
    w_gh = AS.solve(D)
    print(f"{tag}, all ({cols.sum()} columns), lambda {lam:g}, xi {[0, 3][xj]}: GH-only scaled solver {time.time()-t0:.0f} s")

    # 1. mu = 0
    t0 = time.time()
    w1, h1, r1 = admm(D, BA, MA, np.zeros(n_star), w_gh, lam, outer, inner)
    z = np.zeros(n_star)
    print(f"1. mu = 0 ({time.time()-t0:.0f} s): F ADMM-logsplit {F_np(D, w1, BA, MA, z, lam):.2f} vs scaled solver "
          f"{F_np(D, w_gh, BA, MA, z, lam):.2f}; |dw|/|w| {np.linalg.norm(w1-w_gh)/np.linalg.norm(w_gh):.3f}; "
          f"residuals {r1}")

    # 2. stars, half A
    mu = np.ones(n_star)
    t0 = time.time()
    w2, h2, r2 = admm(D, BA, MA, mu, w_gh, lam, outer, inner)
    t_admm = time.time()-t0
    t0 = time.time()
    w_irls, hist = irls(D, w_gh, aA, mA, eps)
    t_irls = time.time()-t0
    for name, w, tt in (("ADMM", w2, t_admm), ("IRLS", w_irls, t_irls)):
        print(f"2. {name} ({tt:.0f} s): F {F_np(D, w, BA, MA, mu, lam):.2f}; chi2_kin {chi2_kin(D, w):.1f}, "
              f"chi2_dens {chi2_dens(D, w):.1f}, ln L_A {lnP(w, aA, mA, eps).sum():.1f}, ln L_B (held out) "
              f"{lnP(w, aB, mB, eps).sum():.1f}")
    print(f"   GH-only start: F {F_np(D, w_gh, BA, MA, mu, lam):.2f}, ln L_A {lnP(w_gh, aA, mA, eps).sum():.1f}, "
          f"ln L_B {lnP(w_gh, aB, mB, eps).sum():.1f}; IRLS passes {len(hist)-1}")
    print(f"   ADMM F per outer pass (+const): {np.round(h2 - h2[-1], 2)}; residuals {r2}")

    # 3. KKT
    for name, w in (("ADMM", w2), ("IRLS", w_irls)):
        g = grad_np(D, w, BA, MA, mu, lam)
        act = w > 1e-4*w.mean()
        scale = np.median(np.abs(grad_np(D, w_gh, BA, MA, mu, lam)))
        print(f"3. KKT {name}: {act.sum()} active; median |dF/dw| active {np.median(np.abs(g[act]))/scale:.3f}, "
              f"inactive with dF/dw < 0: {np.mean(g[~act] < -0.01*scale):.3f} "
              f"(in units of the median |dF/dw| at the GH-only start)")

    # 4. twice the iterations
    t0 = time.time()
    w4, h4, r4 = admm(D, BA, MA, mu, w_gh, lam, 2*outer, 2*inner)
    print(f"4. 2x iterations ({time.time()-t0:.0f} s): F {F_np(D, w4, BA, MA, mu, lam):.2f} (vs {F_np(D, w2, BA, MA, mu, lam):.2f}); "
          f"|dw|/|w| {np.linalg.norm(w4-w2)/np.linalg.norm(w2):.4f}; ln L_A {lnP(w4, aA, mA, eps).sum():.1f}, "
          f"ln L_B {lnP(w4, aB, mB, eps).sum():.1f}; residuals {r4}")


def irls(D, w, aA, mA, eps, n_pass=12):
    """The iteration of analyse_sym.nnls_with_stars (backtracking), returning the weights."""
    rec = []
    for it in range(n_pass):
        A0, M0 = w@aA, np.maximum(w@mA, 1e-300)
        r0 = A0/M0
        s0 = r0+eps
        G = ((aA-r0[None]*mA)/(M0*s0)[None]).T
        wn = AS.solve(D, (G, np.ones(len(s0)), np.ones(len(s0))))
        obj = lambda q: chi2_kin(D, q) + chi2_dens(D, q) - 2*lnP(q, aA, mA, eps).sum()   # noqa: E731
        o0 = obj(w)
        for frac in 0.5**np.arange(1, 6):
            wt = (1-frac)*w + frac*wn
            if obj(wt) < o0:
                w = wt
                rec.append(frac)
                break
        else:
            break
    return w, [None] + rec


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
