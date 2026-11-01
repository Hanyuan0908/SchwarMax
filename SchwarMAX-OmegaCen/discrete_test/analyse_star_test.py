#!/usr/bin/env python3
"""Smoothness of the discrete-star term: how many orbits make each star's P(v|x), how noisy ln L is, and whether
it survives an NNLS that is free to use it. Reads the libraries written by run_star_test.py.

For orbit weights w and one kernel setting (f_h, xi): P_k = (w @ a_k) / (w @ m_k), ln L = sum_k ln(P_k + eps_k),
eps_k = 1.4e-3 x a uniform density over |v| < 100 km/s in the star's measured components (the outlier floor of
PLAN.md). Per setting, at the GH-fit weights of each library:
  - orbits per star: n_eff = (sum_j u_jk)^2 / sum_j u_jk^2 with u_jk = w_j a_jk (fitted weights), and the same
    with equal weights (what the library offers before any fit);
  - time-sampling noise: halves A/B (even/odd steps) give two independent estimates from the same orbits;
    sigma(ln P_k) = |ln P_A - ln P_B| / 2 per star, sigma(ln L) = sqrt(sum_k (ln P_A - ln P_B)^2) / 2;
  - library noise: ln P_k of two libraries with different initial conditions (same model), each at its own
    weights;
  - signal: ln L of libraries at other M_bh minus the truth's, same initial conditions.
NNLS test (nnls_test): the star rows added to the GH/density NNLS by iterated least squares (-2 ln s ~
(s/s0 - 2)^2 about the previous solution, denominator m_k @ w fixed per pass), fitted with half A only and scored
on half B, so the gain on B measures what the fit learnt about the orbits rather than the sampling noise.
Usage (astro312): python analyse_star_test.py TRUTH_TAG [seed=TAG] [mbh=TAG,TAG,..] [nnls=1]
Writes results/discrete_test/analysis_<TRUTH_TAG>.json and figures/discrete_<TRUTH_TAG>_*.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from common import RESULTS, SCRATCH  # noqa: E402  (also starts the memory guard)
import star_data  # noqa: E402

RBINS = [(0, 1), (1, 3), (3, 5), (5, 10)]
F_OUT, V_OUT = 1.4e-3, 100.0


def floor_eps(st):
    nd = st["mask"].sum(1)
    return F_OUT*np.where(nd == 3, 1/(4/3*np.pi*V_OUT**3), 1/(np.pi*V_OUT**2))


def load_lib(tag):
    z = np.load(SCRATCH/f"{tag}.npz")
    return dict(w=z["weights"][0].astype(np.float64), a=z["star_a"], m=z["star_m"], fh=z["fh"], xi=z["xi"],
                params=json.loads(str(z["params"])), z=z)


def lnP(w, a, m, eps):
    return np.log(np.maximum(w@a, 0)/np.maximum(w@m, 1e-300)+eps)


def neff(u):
    s = u.sum(0)
    return s**2/np.maximum((u**2).sum(0), 1e-300)


def by_radius(x, R, fn=np.median):
    return {f"{lo}-{hi}": float(fn(x[(R >= lo) & (R < hi)])) for lo, hi in RBINS}


def setting_stats(L, fi, xi, eps, R):
    a = L["a"][:, :, fi, xi, :].astype(np.float64)                 # (N, 2, n_star)
    m = L["m"][:, :, fi, :].astype(np.float64)
    w = L["w"]
    aF, mF = a.sum(1), m.sum(1)
    lp = lnP(w, aF, mF, eps)
    lA, lB = lnP(w, a[:, 0], m[:, 0], eps), lnP(w, a[:, 1], m[:, 1], eps)
    d = lA-lB
    ne_fit = neff(w[:, None]*aF)
    ne_eq = neff(aF)
    return dict(lnL=float(lp.sum()), lnL_by_R={k: float(lp[(R >= lo) & (R < hi)].sum()) for lo, hi in RBINS
                                                 for k in [f"{lo}-{hi}"]},
                sigma_lnL_time=float(np.sqrt((d**2).sum())/2), dlnL_halves=float(d.sum()),
                sigma_lnP_star_median=float(np.median(np.abs(d))/2),
                sigma_lnP_by_R=by_radius(np.abs(d)/2, R),
                n_eff_fit_by_R=by_radius(ne_fit, R), n_eff_fit_p10=float(np.percentile(ne_fit, 10)),
                n_eff_equal_by_R=by_radius(ne_eq, R),
                n_star_lnP_below_floor=int(np.sum(lp < np.log(2*eps)))), lp


def density_check(L, fi, st):
    """The model's surface density at each star from the kernels, (w @ m_k) x mean mass per orbit / (M/L),
    against the same model's PM-bin density (A_xy @ w, what the NNLS fits) averaged over the stars of each bin,
    and against the MGE at the star [L/pc^2]."""
    from common import load, DATA, pm_bin_of, mge_sigma_at
    z = L["z"]
    d, meta = load(DATA/str(z["dict_name"]))
    conv = float(z["mean_mass_per_orb"])/L["params"]["ML"]
    m = L["m"][:, :, fi, :].astype(np.float64).sum(1)
    sig_k = (L["w"]@m)*conv
    sig_bin = (z["A_xy"].astype(np.float64)@L["w"])*conv
    X, Y = st["XY_kpc"][:, 0], st["XY_kpc"][:, 1]
    b = pm_bin_of(d, X, Y)
    mge = mge_sigma_at(d, meta, X, Y)
    rows = []
    for bb in np.unique(b[b >= 0]):
        s = b == bb
        rows.append(dict(bin=int(bb), n=int(s.sum()), R_median=float(np.median(st["R_as"][s])),
                         kernel_over_bin=float(np.mean(sig_k[s])/sig_bin[bb]),
                         kernel_over_mge=float(np.mean(sig_k[s]/mge[s]))))
    return dict(per_bin=rows, kernel_over_mge_by_R=by_radius(sig_k/mge, st["R_as"]))


def nnls_test(L, fi, xi, eps, n_pass=8, maxiter=500):
    """Star rows from half A added to the GH/density NNLS (see the module docstring); ln L on halves A and B."""
    import jax.numpy as jnp
    from nnls import solve_nnls_admm_bootstrap_scaled
    z = L["z"]
    a = L["a"][:, :, fi, xi, :].astype(np.float64)
    m = L["m"][:, :, fi, :].astype(np.float64)
    aA, mA, aB, mB = a[:, 0], m[:, 0], a[:, 1], m[:, 1]
    y_h, e_h = z["y_h"], z["e_h"]
    w = L["w"].copy()
    out = dict(start=dict(lnL_A=float(lnP(w, aA, mA, eps).sum()), lnL_B=float(lnP(w, aB, mB, eps).sum())))
    hist = []
    for it in range(n_pass):
        D = np.maximum(w@mA, 1e-300)
        s0 = (w@aA)/D+eps
        S = (aA/(D*s0)).T                                           # (n_star, N): row k . w ~ 2 - eps/s0
        tgt = 2.0-eps/s0
        A_xy = np.vstack([z["A_xy"], S])
        y_xy = np.concatenate([z["y_xy_n"], tgt])
        sig_xy = np.concatenate([z["sig_xy_n"], np.ones(len(tgt))])
        wn = solve_nnls_admm_bootstrap_scaled(
            jnp.asarray(z["A_Rzphi"]), jnp.asarray(A_xy, jnp.float32), jnp.asarray(z["A_h1"]),
            jnp.asarray(z["A_h2"]), jnp.asarray(z["A_h3"]), jnp.asarray(z["A_h4"]),
            jnp.asarray(z["y_Rzphi_n"]), jnp.asarray(y_xy, jnp.float32), jnp.asarray(z["gamma_kin"]),
            jnp.asarray(y_xy[None], jnp.float32), *[jnp.asarray(y_h[k][None]) for k in range(4)],
            jnp.asarray(z["sig_Rzphi_n"]), jnp.asarray(sig_xy, jnp.float32), *[jnp.asarray(e_h[k]) for k in range(4)],
            lambda_reg=1.0, maxiter=maxiter)
        w = 0.5*w+0.5*np.asarray(wn[0], np.float64)                  # damped
        rec = dict(it=it, lnL_A=float(lnP(w, aA, mA, eps).sum()), lnL_B=float(lnP(w, aB, mB, eps).sum()),
                   chi2_kin=float(chi2_kin(z, w)))
        hist.append(rec)
        print(f"   NNLS+stars pass {it}: ln L half A (fitted) {rec['lnL_A']:.1f}, half B (held out) "
              f"{rec['lnL_B']:.1f}, chi2_kin {rec['chi2_kin']:.1f}", flush=True)
    out.update(passes=hist, chi2_kin_start=float(chi2_kin(z, L["w"])))
    return out


def chi2_kin(z, w):
    """Kinematic chi2 (GH h1..h4 rows with finite errors) of weights w, as model_cluster computes it."""
    g = z["gamma_kin"].astype(np.float64)
    tot = 0.
    for k in range(4):
        e = z["e_h"][k].astype(np.float64)
        mod = (z[f"A_h{k+1}"].astype(np.float64)@w)/np.where(np.abs(g) > 1e-8, g, 1.)
        ok = e < 1e9
        tot += np.sum(((mod-z["y_h"][k])[ok]/e[ok])**2)
    return tot


def main(truth_tag, seed=None, mbh=None, nnls=0):
    st = star_data.load()
    R = st["R_as"]
    eps = floor_eps(st)
    T = load_lib(truth_tag)
    res = dict(truth=truth_tag, params=T["params"], n_star=int(len(R)), settings={})
    S = load_lib(seed) if seed else None
    others = [load_lib(t) for t in (mbh.split(",") if mbh else [])]
    res["density"] = {}
    for fi, fh in enumerate(T["fh"]):
        dc = density_check(T, fi, st)
        res["density"][f"fh{fh:g}"] = dc
        print(f"fh {fh:g}: kernel density / model PM-bin density per bin "
              f"{[(r['bin'], r['n'], round(r['kernel_over_bin'], 3)) for r in dc['per_bin']]}; "
              f"kernel / MGE by R {dc['kernel_over_mge_by_R']}", flush=True)
    for fi, fh in enumerate(T["fh"]):
        for xj, xi in enumerate(T["xi"]):
            key = f"fh{fh:g}_xi{xi:g}"
            s, lp = setting_stats(T, fi, xj, eps, R)
            if S is not None:
                ls = setting_stats(S, fi, xj, eps, R)[1]
                dd = lp-ls
                s["seed"] = dict(dlnL=float(dd.sum()), rms_dlnP_star=float(np.sqrt(np.mean(dd**2))),
                                 sigma_lnL_indep=float(np.sqrt((dd**2).sum()/2)),
                                 dlnL_by_R={k: float(dd[(R >= lo) & (R < hi)].sum()) for lo, hi in RBINS
                                            for k in [f"{lo}-{hi}"]})
            s["mbh"] = {}
            for O in others:
                lo_ = setting_stats(O, fi, xj, eps, R)[1]
                s["mbh"][f"{O['params']['M_bh']:g}"] = dict(
                    dlnL=float((lo_-lp).sum()),
                    dlnL_by_R={k: float((lo_-lp)[(R >= a) & (R < b)].sum()) for a, b in RBINS for k in [f"{a}-{b}"]})
            res["settings"][key] = s
            print(f"{key}: ln L {s['lnL']:.1f}; time noise sigma(ln L) {s['sigma_lnL_time']:.2f}, median per star "
                  f"{s['sigma_lnP_star_median']:.3f}; n_eff (fitted w) by R {s['n_eff_fit_by_R']}; equal w "
                  f"{s['n_eff_equal_by_R']}"
                  + (f"; seed dlnL {s['seed']['dlnL']:+.1f} (rms per star {s['seed']['rms_dlnP_star']:.3f})"
                     if S is not None else "")
                  + "".join(f"; M_bh {k}: dlnL {v['dlnL']:+.1f}" for k, v in s["mbh"].items()), flush=True)
    if int(nnls):
        fi = int(np.argmin(np.abs(T["fh"]-0.1)))
        for xj in range(len(T["xi"])):
            key = f"fh{T['fh'][fi]:g}_xi{T['xi'][xj]:g}"
            print(f"NNLS test, {key}:", flush=True)
            res["settings"][key]["nnls"] = nnls_test(T, fi, xj, eps)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/f"analysis_{truth_tag}.json").write_text(json.dumps(res, indent=1))
    print("wrote", RESULTS/f"analysis_{truth_tag}.json")


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:])
    main(sys.argv[1], **kw)
