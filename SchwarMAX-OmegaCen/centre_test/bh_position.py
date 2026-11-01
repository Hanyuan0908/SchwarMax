#!/usr/bin/env python3
"""How much do the stars inside ~1" depend on where the black hole is?

1. Model-free minimum BH mass versus the assumed BH position: the smallest point mass that binds every
   robust fast star, M_min(x_bh) = max_i (v_2D,i^2 - v_esc,cl^2) |x_i - x_bh| / 2G (Häberle+24, Methods),
   on a grid of positions around the AvdM10 centre. Robust fast star: clean, R < 3", v_2D - 3 err >
   v_esc,cl. v_esc,cl = 62 km/s (Häberle+24) and 68 km/s (ocen_dm no-BH model). D = 5.43 kpc.
2. The individual-star term of the 2e4 Msun library (library_test, exact reference) versus the assumed
   centre: ln L(dx, dy) = sum ln P(mu_i | R_i) for the clean stars within 3" of the AvdM10 centre, with
   R, mu_R, mu_T recomputed about each trial centre. The model is spherical about its BH, so moving the
   centre moves the BH and the cluster together.

Usage: python bh_position.py [LIBRARY ...]   (data/library_test/<LIBRARY>.npz; several are summed, e.g. two
image seeds). Writes results/bh_position[_<libs>].json and results/bh_position_maps[_<libs>].npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS/"library_test"))
from common import DATA, OD  # noqa: E402
from compare import star_lnP  # noqa: E402
sys.path.insert(0, str(OD/"fast_stars"/"scripts"))
from catalogue import clean, load  # noqa: E402

G = 4.30092e-3
D = 5.43
PC = D*1e3/206264.806
RA0, DE0 = 201.696833, -47.479569
H24 = {"min-mass (Häberle+24)": (201.6966908, -47.4795066), "acceleration fit (Häberle+24)": (201.6970988, -47.4794533)}


def offsets(ra, de):
    return (ra-RA0)*np.cos(np.radians(DE0))*3600, (de-DE0)*3600


def main(libs=("ref_rtol1e-06_N4000",)):
    c = load(D)
    cl = clean(c)
    R = np.hypot(c["x"], c["y"])
    out = {}
    g = np.linspace(-1.5, 1.5, 61)
    GX, GY = np.meshgrid(g, g)
    maps = {}
    for vcl in (62., 68.):
        fast = cl & (R < 3) & (c["v2d"]-3*c["ev2d"] > vcl)
        xs, ys, v = c["x"][fast], c["y"][fast], c["v2d"][fast]
        d = np.hypot(GX[..., None]-xs, GY[..., None]-ys)*PC
        M = np.max((v**2-vcl**2)*d/(2*G), axis=-1)
        maps[vcl] = M
        k = np.unravel_index(np.argmin(M), M.shape)
        res = dict(n_fast=int(fast.sum()), fast_R=np.round(R[fast], 2).tolist(), fast_v2d=np.round(v, 1).tolist(),
                   M_min_at_AvdM10=float(M[30, 30]), M_min_best=float(M[k]), best_offset_arcsec=[float(GX[k]), float(GY[k])],
                   area_arcsec2_M_below_2e4=float(np.sum(M < 2e4)*0.05**2), area_arcsec2_M_below_4e4=float(np.sum(M < 4e4)*0.05**2))
        for name, (ra, de) in H24.items():
            dx, dy = offsets(ra, de)
            dd = np.hypot(dx-xs, dy-ys)*PC
            res[f"M_min_at_{name}"] = float(np.max((v**2-vcl**2)*dd/(2*G)))
        out[f"vesc_cl_{vcl:.0f}"] = res
        print(f"v_esc,cl = {vcl:.0f} km/s: {fast.sum()} robust fast stars at R = {res['fast_R']}\"; M_min at AvdM10 {res['M_min_at_AvdM10']:.0f}, "
              f"best {res['M_min_best']:.0f} Msun at offset {res['best_offset_arcsec']}\"; "
              + "; ".join(f"at {n} {res[f'M_min_at_{n}']:.0f}" for n in H24)
              + f"; area with M_min < 2e4: {res['area_arcsec2_M_below_2e4']:.2f} arcsec^2, < 4e4: {res['area_arcsec2_M_below_4e4']:.2f}")
    # star term of the 2e4 library versus the centre
    H = sum(np.load(DATA/f"{lib}.npz")["star"].sum(0) for lib in libs)
    tag = "+".join(libs)
    sel = cl & (R < 3.)
    x, y, pa, pd, ea, ed = (np.asarray(c[k][sel], float) for k in ("x", "y", "pmra", "pmdec", "epmra", "epmdec"))
    gs = np.linspace(-1.5, 1.5, 21)
    lnL = np.zeros((len(gs), len(gs)))
    lnL_fast = np.zeros_like(lnL)
    vfast = np.asarray(c["v2d"][sel]) > 62.
    for i, cy in enumerate(gs):
        for j, cx in enumerate(gs):
            X, Y = x-cx, y-cy
            Rr = np.hypot(X, Y)
            muR, muT = (X*pa+Y*pd)/Rr, (X*pd-Y*pa)/Rr
            eR = np.sqrt((X*X*ea*ea+Y*Y*ed*ed)/Rr**2)
            eT = np.sqrt((Y*Y*ea*ea+X*X*ed*ed)/Rr**2)
            lp = star_lnP(H, (Rr, muR, muT, eR, eT))
            lnL[i, j], lnL_fast[i, j] = lp.sum(), lp[vfast].sum()
    k = np.unravel_index(np.argmax(lnL), lnL.shape)
    i0 = len(gs)//2
    out["star_term_2e4"] = dict(n_stars=int(sel.sum()), grid_arcsec=gs.tolist(), lnL=lnL.tolist(), lnL_fast=lnL_fast.tolist(),
                                best_offset_arcsec=[float(gs[k[1]]), float(gs[k[0]])], dlnL_AvdM10=float(lnL[i0, i0]-lnL[k]))
    print(f"[{tag}] star term (2e4 library, {sel.sum()} clean stars within 3\"): best centre offset {out['star_term_2e4']['best_offset_arcsec']}\"; "
          f"ln L(AvdM10) - ln L(best) = {lnL[i0, i0]-lnL[k]:.1f}; fast stars alone: ln L(AvdM10) - max = {lnL_fast[i0, i0]-lnL_fast.max():.1f}")
    for name, (ra, de) in H24.items():
        dx, dy = offsets(ra, de)
        jj, ii = np.argmin(np.abs(gs-dx)), np.argmin(np.abs(gs-dy))
        print(f"   at {name} ({dx:+.2f}, {dy:+.2f})\": ln L - max = {lnL[ii, jj]-lnL[k]:.1f}")
        out["star_term_2e4"][f"dlnL_{name}"] = float(lnL[ii, jj]-lnL[k])
    suffix = "" if libs == ("ref_rtol1e-06_N4000",) else "_"+tag
    (WS/"results"/f"bh_position{suffix}.json").write_text(json.dumps(out, indent=1))
    np.savez(WS/"results"/f"bh_position_maps{suffix}.npz", M62=maps[62.], M68=maps[68.], grid=g, lnL=lnL, lnL_fast=lnL_fast, grid_lnL=gs)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("ref_rtol1e-06_N4000",))
