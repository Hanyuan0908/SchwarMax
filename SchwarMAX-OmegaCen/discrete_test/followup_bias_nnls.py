#!/usr/bin/env python3
"""Follow-up of analyse_star_test.py: (a) the orbit-sampling bias of ln L in every library, (b) the NNLS test with
the full linearisation of ln P_k.

(a) ln of a noisy estimate is biased low, E[ln P^] ~ ln P - Var(P^)/(2 P^2). Var comes from a bootstrap over orbits
    (the terms w_j a_jk, w_j m_jk resampled together, weights not refitted), b = sum_k Var_boot(ln P_k)/2, and
    ln L_c = ln L + b. Also n_eff per library, so the M_bh libraries can be compared with the truth.
(b) ln P_k = ln(A_k/M_k + eps_k), A = w @ a, M = w @ m. About w0: grad ln P_k = (a_k - r_k m_k)/(M_k s_k), r = A/M,
    s = r + eps; grad . w0 = eps-free 0, so the row g_k . w with target 1 (sigma 1) reproduces -2 ln P to first
    order (Gauss-Newton curvature). analyse_star_test.nnls_test kept M_k fixed (gradient a_k/(M_k s_k) only), whose
    fixed point maximises sum ln A_k, i.e. it also fits the stars' positions. Same damping (0.5), halves A/B.
Usage (astro312): python followup_bias_nnls.py TRUTH_TAG OTHER_TAG,.. [boot=100] [passes=8]
Writes results/discrete_test/followup_<TRUTH_TAG>.json.
"""
import json
import sys

import numpy as np

from common import RESULTS
import star_data
from analyse_star_test import RBINS, floor_eps, load_lib, lnP, neff, by_radius, chi2_kin


def boot_bias(w, a, m, eps, n_boot, rng):
    u, v = w[:, None]*a, w[:, None]*m
    C = rng.multinomial(len(w), np.full(len(w), 1/len(w)), size=n_boot).astype(np.float64)
    lp = np.log(np.maximum(C@u, 0)/np.maximum(C@v, 1e-300)+eps)          # (n_boot, n_star)
    return lp.var(0)/2


def chi2_dens(z, w):
    out = 0.
    for A, y, s in (("A_Rzphi", "y_Rzphi_n", "sig_Rzphi_n"), ("A_xy", "y_xy_n", "sig_xy_n")):
        out += np.sum(((z[A].astype(np.float64)@w-z[y])/z[s])**2)
    return float(out)


def nnls_full(L, fi, xi, eps, n_pass=8, maxiter=500):
    import jax.numpy as jnp
    from nnls import solve_nnls_admm_bootstrap_scaled
    z = L["z"]
    a = L["a"][:, :, fi, xi, :].astype(np.float64)
    m = L["m"][:, :, fi, :].astype(np.float64)
    aA, mA, aB, mB = a[:, 0], m[:, 0], a[:, 1], m[:, 1]
    y_h, e_h = z["y_h"], z["e_h"]
    w = L["w"].copy()

    def rec(it):
        lA, c2k, c2d = float(lnP(w, aA, mA, eps).sum()), float(chi2_kin(z, w)), chi2_dens(z, w)
        return dict(it=it, lnL_A=lA, lnL_B=float(lnP(w, aB, mB, eps).sum()), chi2_kin=c2k, chi2_dens=c2d,
                    objective_A=c2k+c2d-2*lA)
    hist = [rec(-1)]
    for it in range(n_pass):
        A0, M0 = w@aA, np.maximum(w@mA, 1e-300)
        r0 = A0/M0
        s0 = r0+eps
        G = ((aA-r0[None]*mA)/(M0*s0)[None]).T                     # (n_star, N): row k . w ~ 1
        A_xy = np.vstack([z["A_xy"], G])
        y_xy = np.concatenate([z["y_xy_n"], np.ones(len(s0))])
        sig_xy = np.concatenate([z["sig_xy_n"], np.ones(len(s0))])
        wn = solve_nnls_admm_bootstrap_scaled(
            jnp.asarray(z["A_Rzphi"]), jnp.asarray(A_xy, jnp.float32), jnp.asarray(z["A_h1"]),
            jnp.asarray(z["A_h2"]), jnp.asarray(z["A_h3"]), jnp.asarray(z["A_h4"]),
            jnp.asarray(z["y_Rzphi_n"]), jnp.asarray(y_xy, jnp.float32), jnp.asarray(z["gamma_kin"]),
            jnp.asarray(y_xy[None], jnp.float32), *[jnp.asarray(y_h[k][None]) for k in range(4)],
            jnp.asarray(z["sig_Rzphi_n"]), jnp.asarray(sig_xy, jnp.float32), *[jnp.asarray(e_h[k]) for k in range(4)],
            lambda_reg=1.0, maxiter=maxiter)
        w = 0.5*w+0.5*np.asarray(wn[0], np.float64)
        hist.append(rec(it))
        h = hist[-1]
        print(f"   pass {it}: ln L A (fitted) {h['lnL_A']:.1f}, B (held out) {h['lnL_B']:.1f}, chi2_kin "
              f"{h['chi2_kin']:.1f}, chi2_dens {h['chi2_dens']:.1f}, objective_A {h['objective_A']:.1f}", flush=True)
    return hist


def main(truth_tag, others, boot=100, passes=8):
    st = star_data.load()
    R = st["R_as"]
    eps = floor_eps(st)
    rng = np.random.default_rng(1)
    tags = [truth_tag]+others.split(",")
    res = dict(truth=truth_tag, libs={})
    T = None
    for tag in tags:
        L = load_lib(tag)
        lib = dict(M_bh=L["params"]["M_bh"], settings={})
        for fi, fh in enumerate(L["fh"]):
            m = L["m"][:, :, fi, :].astype(np.float64).sum(1)
            for xj, xi in enumerate(L["xi"]):
                a = L["a"][:, :, fi, xj, :].astype(np.float64).sum(1)
                lp = lnP(L["w"], a, m, eps)
                b = boot_bias(L["w"], a, m, eps, int(boot), rng)
                ne = neff(L["w"][:, None]*a)
                lib["settings"][f"fh{fh:g}_xi{xi:g}"] = dict(
                    lnL=float(lp.sum()), bias=float(b.sum()), lnL_c=float((lp+b).sum()),
                    bias_by_R={f"{lo}-{hi}": float(b[(R >= lo) & (R < hi)].sum()) for lo, hi in RBINS},
                    n_eff_by_R=by_radius(ne, R), n_eff_p10=float(np.percentile(ne, 10)))
        res["libs"][tag] = lib
        if tag == truth_tag:
            T = L
            fi = int(np.argmin(np.abs(L["fh"]-0.1)))
            for xj, xi in enumerate(L["xi"]):
                key = f"fh{L['fh'][fi]:g}_xi{xi:g}"
                print(f"NNLS (full linearisation), {key}:", flush=True)
                lib["settings"][key]["nnls_full"] = nnls_full(L, fi, xj, eps, int(passes))
        else:
            del L
    t = res["libs"][truth_tag]["settings"]
    for tag in tags:
        s = res["libs"][tag]["settings"]
        for key in s:
            line = (f"{tag} {key}: bias {s[key]['bias']:.1f}, n_eff by R "
                    f"{ {k: round(v, 1) for k, v in s[key]['n_eff_by_R'].items()} }, p10 {s[key]['n_eff_p10']:.1f}")
            if tag != truth_tag:
                s[key]["dlnL"] = s[key]["lnL"]-t[key]["lnL"]
                s[key]["dlnL_c"] = s[key]["lnL_c"]-t[key]["lnL_c"]
                line += f"; dlnL {s[key]['dlnL']:+.1f}, bias-corrected {s[key]['dlnL_c']:+.1f}"
            print(line)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/f"followup_{truth_tag}.json").write_text(json.dumps(res, indent=1))
    print("wrote", RESULTS/f"followup_{truth_tag}.json")


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **kw)
