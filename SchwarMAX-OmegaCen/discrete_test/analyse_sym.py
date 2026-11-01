#!/usr/bin/env python3
"""Smoothness of the discrete-star term with the symmetry copies and the tail orbits (libraries of
run_sym_test.py; the method of analyse_star_test.py and followup_bias_nnls.py).

One set of libraries gives five configurations (columns used, images per sample):
  base    the dict's orbits, images I and M            (= the 2026-10-27 libraries, refitted here: sanity check)
  +flip   the dict's orbits, 4 images (I, M, TP, MTP)
  +twin   the dict's orbits and their counter-rotating twins, 4 images
  +tail   the dict's and the tail orbits, 4 images
  all     the dict's and the tail orbits and all twins, 4 images
Each configuration gets its own GH-only NNLS (the builder's solver and settings, normalised to its column
count), then per velocity smoothing xi:
  ln L; n_eff per star (fitted weights) by radius, by speed class and for the tail stars (rms speed per measured
  component > 30 km/s); time noise (halves A/B); orbit-bootstrap bias b = sum_k Var(ln P_k)/2, resampling the
  integrated orbits (a twin goes with its orbit; dict and tail orbits as separate strata), ln L_c = ln L + b;
  seed and M_bh differences of ln L_c; for the truth, the share of the tail stars' P from tail and twin columns.
nnls=1: the NNLS with the stars (followup_bias_nnls.nnls_full: full linearisation, fitted on half A, scored on
half B) for base and all.
Usage (astro312): python analyse_sym.py TRUTH_TAG [seed=TAG] [mbh=TAG,TAG,..] [nnls=0] [boot=100] [lam=1]
                  [configs=base,all]
lam: the NNLS regularisation (lambda_reg; the builders' default 1). In a SchwarMAX fit log10 lambda is a free
parameter chosen by AIC_p = chi2_kin + 2 m_eff; here it is set by hand.
Writes results/discrete_test/analysis_sym_<TRUTH_TAG>[_lam<lam>].json.
"""
import json
import sys

import numpy as np

from common import RESULTS, SCRATCH
import star_data
from analyse_star_test import RBINS, floor_eps, lnP, neff, by_radius
from followup_bias_nnls import chi2_dens
from analyse_star_test import chi2_kin

CONFIGS = ("base", "+flip", "+twin", "+tail", "all")
LAM = 1.0                                        # NNLS regularisation (builder default 1); main(lam=...) sets it
SPEED = [(0, 15), (15, 30), (30, 45), (45, 1e3)]
FLOOR_3D = 0.05                                  # build_model_cluster_pm_star_sym floor_3d_orb


def load(tag):
    z = np.load(SCRATCH/f"{tag}.npz")
    tw, tl = z["col_twin"].astype(bool), z["col_tail"].astype(bool)
    n_int = len(tw)//2
    return dict(z=z, tag=tag, twin=tw, tail=tl, unit=np.tile(np.arange(n_int), 2), xi=z["xi"],
                params=json.loads(str(z["params"])), a=z["star_a"], m=z["star_m"])


def columns(L, cfg):
    tw, tl = L["twin"], L["tail"]
    return {"base": ~tw & ~tl, "+flip": ~tw & ~tl, "+twin": ~tl, "+tail": ~tw, "all": np.ones_like(tw)}[cfg]


def design(L, cols):
    """The builder's NNLS inputs for a subset of columns: the targets in units of the mean orbit mass of the
    subset (the builder normalises by its own column count)."""
    z = L["z"]
    f = cols.sum()/len(cols)
    raw = np.sqrt(np.maximum(z["sig_Rzphi_n"].astype(np.float64)**2 - FLOOR_3D**2, 0.0))
    D = {k: z[k][:, cols] for k in ("A_Rzphi", "A_xy", "A_h1", "A_h2", "A_h3", "A_h4")}
    D.update(y_Rzphi_n=z["y_Rzphi_n"]*f, sig_Rzphi_n=np.sqrt((raw*f)**2 + FLOOR_3D**2).astype(np.float32),
             y_xy_n=z["y_xy_n"]*f, sig_xy_n=z["sig_xy_n"]*f, gamma_kin=z["gamma_kin"]*f, y_h=z["y_h"], e_h=z["e_h"])
    return D


def solve(D, extra=None, maxiter=500):
    """GH (+ optional extra rows (S, target, sigma) appended to the 2-D block) NNLS, unperturbed data."""
    import jax.numpy as jnp
    from nnls import solve_nnls_admm_bootstrap_scaled
    A_xy, y_xy, s_xy = D["A_xy"], D["y_xy_n"], D["sig_xy_n"]
    if extra is not None:
        S, t, s = extra
        A_xy, y_xy, s_xy = np.vstack([A_xy, S]), np.concatenate([y_xy, t]), np.concatenate([s_xy, s])
    f32 = lambda a: jnp.asarray(a, jnp.float32)                            # noqa: E731
    w = solve_nnls_admm_bootstrap_scaled(
        f32(D["A_Rzphi"]), f32(A_xy), f32(D["A_h1"]), f32(D["A_h2"]), f32(D["A_h3"]), f32(D["A_h4"]),
        f32(D["y_Rzphi_n"]), f32(y_xy), f32(D["gamma_kin"]), f32(y_xy[None]),
        *[f32(D["y_h"][k][None]) for k in range(4)],
        f32(D["sig_Rzphi_n"]), f32(s_xy), *[f32(D["e_h"][k]) for k in range(4)], lambda_reg=LAM, maxiter=maxiter)
    return np.asarray(w[0], np.float64)


def kernels(L, cfg, cols, xj):
    """(a halves (N, 2, n_star), m halves (N, 2, n_star)) of a configuration, f_h index 0."""
    a = L["a"][:, :, :, 0, xj, :][cols].astype(np.float64)                  # (N, half, flip, n_star)
    a = 2.0*a[:, :, 0] if cfg == "base" else a.sum(2)
    return a, L["m"][:, :, 0, :][cols].astype(np.float64)


def boot_bias(w, aF, mF, unit, stratum, eps, n_boot, rng):
    """Var over a bootstrap of the integrated orbits (each with its twin), stratified, of ln P_k; / 2."""
    uu, inv = np.unique(unit + stratum*10**7, return_inverse=True)
    st_u = np.zeros(len(uu), int)
    st_u[inv] = stratum
    C = np.zeros((n_boot, len(uu)))
    for s in np.unique(st_u):
        idx = np.flatnonzero(st_u == s)
        C[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), size=n_boot)
    Cc = C[:, inv]*w[None]
    lp = np.log(np.maximum(Cc@aF, 0)/np.maximum(Cc@mF, 1e-300)+eps)
    return lp.var(0)/2


def nnls_with_stars(D, w, a, m, eps, n_pass=8):
    """followup_bias_nnls.nnls_full on a design dict D (see there), with backtracking: the step towards the new
    NNLS solution starts at 0.5 (nnls_full's fixed damping) and is halved, down to 1/32, until the objective on
    half A decreases; the iteration stops when none does (the fixed step diverged on 11000 columns)."""
    aA, mA, aB, mB = a[:, 0], m[:, 0], a[:, 1], m[:, 1]

    def rec(it):
        lA, c2k, c2d = float(lnP(w, aA, mA, eps).sum()), float(chi2_kin(D, w)), chi2_dens(D, w)
        return dict(it=it, lnL_A=lA, lnL_B=float(lnP(w, aB, mB, eps).sum()), chi2_kin=c2k, chi2_dens=c2d,
                    objective_A=c2k + c2d - 2*lA)
    hist = [rec(-1)]
    for it in range(n_pass):
        A0, M0 = w@aA, np.maximum(w@mA, 1e-300)
        r0 = A0/M0
        s0 = r0+eps
        G = ((aA-r0[None]*mA)/(M0*s0)[None]).T
        wn = solve(D, (G, np.ones(len(s0)), np.ones(len(s0))))
        obj0 = hist[-1]["objective_A"]
        for frac in 0.5**np.arange(1, 6):
            w_try = (1-frac)*w + frac*wn
            w_old, w = w, w_try
            r = rec(it)
            if r["objective_A"] < obj0:
                r["step"] = float(frac)
                break
            w = w_old
        else:
            break
        hist.append(r)
    return hist


def main(truth_tag, seed=None, mbh=None, nnls=0, boot=100, lam=1.0, configs=None):
    global LAM, CONFIGS
    LAM = float(lam)
    if configs:
        CONFIGS = tuple(configs.split(","))
    st = star_data.load()
    R = st["R_as"]
    eps = floor_eps(st)
    msk = st["mask"].astype(bool)
    speed = np.sqrt((np.where(msk, st["v"], 0.0)**2).sum(1)/msk.sum(1))
    fast = speed > 30
    rng = np.random.default_rng(1)
    tags = [truth_tag] + ([seed] if seed else []) + (mbh.split(",") if mbh else [])
    res = dict(truth=truth_tag, seed=seed, n_fast=int(fast.sum()), lam=LAM, libs={})
    lps = {}
    for tag in tags:
        L = load(tag)
        lib = dict(M_bh=L["params"]["M_bh"], n_col=int(len(L["twin"])), configs={})
        for cfg in CONFIGS:
            cols = columns(L, cfg)
            D = design(L, cols)
            w = solve(D)
            stratum = L["tail"][cols].astype(int)
            out = dict(n_col=int(cols.sum()), chi2_kin=float(chi2_kin(D, w)), chi2_dens=chi2_dens(D, w),
                       n_eff_weights=float(w.sum()**2/(w**2).sum()))
            for xj, xi in enumerate(L["xi"]):
                a, m = kernels(L, cfg, cols, xj)
                aF, mF = a.sum(1), m.sum(1)
                lp = lnP(w, aF, mF, eps)
                d = lnP(w, a[:, 0], m[:, 0], eps) - lnP(w, a[:, 1], m[:, 1], eps)
                b = boot_bias(w, aF, mF, L["unit"][cols], stratum, eps, int(boot), rng)
                ne = neff(w[:, None]*aF)
                s = dict(lnL=float(lp.sum()), bias=float(b.sum()), lnL_c=float((lp+b).sum()),
                         sigma_lnL_time=float(np.sqrt((d**2).sum())/2),
                         n_eff_by_R=by_radius(ne, R), n_eff_p10=float(np.percentile(ne, 10)),
                         n_eff_by_speed={f"{lo}-{hi:g}": float(np.median(ne[(speed >= lo) & (speed < hi)]))
                                         for lo, hi in SPEED},
                         n_eff_fast_median=float(np.median(ne[fast])), n_eff_fast_p10=float(np.percentile(ne[fast], 10)),
                         lnL_fast=float(lp[fast].sum()), bias_fast=float(b[fast].sum()))
                if tag == truth_tag:
                    u = w[:, None]*aF[:, fast]
                    tot = u.sum(0)
                    s["fast_share_tail"] = float(np.median(u[stratum == 1].sum(0)/tot)) if stratum.any() else 0.0
                    tw = L["twin"][cols]
                    s["fast_share_twin"] = float(np.median(u[tw].sum(0)/tot)) if tw.any() else 0.0
                    s["weight_share_tail"] = float(w[stratum == 1].sum()/w.sum())
                    s["weight_share_twin"] = float(w[tw].sum()/w.sum())
                    if int(nnls) and cfg in ("base", "all"):
                        s["nnls"] = nnls_with_stars(D, w, a, m, eps)
                out[f"xi{xi:g}"] = s
                lps[(tag, cfg, xj)] = lp + b
            lib["configs"][cfg] = out
            print(f"{tag} {cfg}: {out['n_col']} cols, chi2_kin {out['chi2_kin']:.1f}, chi2_dens {out['chi2_dens']:.1f}, "
                  f"weights' n_eff {out['n_eff_weights']:.0f}; " + "; ".join(
                f"xi {k[2:]}: lnL {v['lnL']:.1f} bias {v['bias']:.1f} time {v['sigma_lnL_time']:.2f} n_eff med "
                f"{np.median(list(v['n_eff_by_R'].values())):.1f} p10 {v['n_eff_p10']:.1f} fast {v['n_eff_fast_median']:.1f}"
                f"/{v['n_eff_fast_p10']:.1f}" for k, v in out.items() if k.startswith("xi")), flush=True)
        res["libs"][tag] = lib
        res.setdefault("xi", [float(x) for x in L["xi"]])
        del L
    for tag in tags[1:]:
        for cfg in CONFIGS:
            for xj, xi in enumerate(res["xi"]):
                key = f"xi{xi:g}"
                dd = lps[(tag, cfg, xj)] - lps[(truth_tag, cfg, xj)]
                c = res["libs"][tag]["configs"][cfg][key]
                c["dlnL_c"] = float(dd.sum())
                c["dlnL_c_fast"] = float(dd[fast].sum())
                c["rms_dlnP_star"] = float(np.sqrt(np.mean(dd**2)))
    old = RESULTS/"analysis_truth_s0.json"
    if old.exists() and LAM == 1.0 and "base" in CONFIGS:
        o = json.loads(old.read_text())["settings"]
        b = res["libs"][truth_tag]["configs"]["base"]
        print("sanity, base vs the 2026-10-27 library at f_h 0.1: ln L "
              + ", ".join(f"xi {x:g}: {b[f'xi{x:g}']['lnL']:.1f} vs {o[f'fh0.1_xi{x:g}']['lnL']:.1f}" for x in res["xi"]))
    print("\nbias-corrected ln L differences against the truth (seed: same model, other ICs):")
    for cfg in CONFIGS:
        for key in [f"xi{x:g}" for x in res["xi"]]:
            parts = [f"{t}: {res['libs'][t]['configs'][cfg][key]['dlnL_c']:+.1f}" for t in tags[1:]
                     if key in res["libs"][t]["configs"][cfg]]
            print(f"  {cfg:6s} {key}: " + ", ".join(parts))
    if int(nnls):
        print("\nNNLS with the stars (truth; fitted on half A, scored on half B):")
        for cfg in [c for c in ("base", "all") if c in CONFIGS]:
            for key in [f"xi{x:g}" for x in res["xi"]]:
                h = res["libs"][truth_tag]["configs"][cfg][key]["nnls"]
                print(f"  {cfg:4s} {key}: ln L_B {h[0]['lnL_B']:.1f} -> {h[-1]['lnL_B']:.1f} (gain "
                      f"{h[-1]['lnL_B']-h[0]['lnL_B']:+.1f}); A - B {h[-1]['lnL_A']-h[-1]['lnL_B']:.1f}; chi2_kin "
                      f"{h[0]['chi2_kin']:.1f} -> {h[-1]['chi2_kin']:.1f}; objective "
                      + " ".join(f"{x['objective_A']:.0f}" for x in h))
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_name = f"analysis_sym_{truth_tag}" + ("" if LAM == 1.0 else f"_lam{LAM:g}") + ".json"
    (RESULTS/out_name).write_text(json.dumps(res, indent=1))
    print("wrote", RESULTS/out_name)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:])
    main(sys.argv[1], **kw)
