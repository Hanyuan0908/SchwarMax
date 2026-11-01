#!/usr/bin/env python3
"""Check the on-the-fly star kernels (integrates_star) against quantities the same model gets another way.

Probe "stars" at a few sky positions, each a grid of proper motions (v_X, v_Y in -66..66 km/s, step 4, error
1 km/s, no v_los), in a model at the truth (2000-orbit gauss dict, two passes). For weights w of the GH fit:
  1. surface density: (w @ m_k) x mean mass per orbit / (M/L) against the MGE projected at the probe [L/pc^2];
  2. normalisation: P(v | x) = (w @ a_k) / (w @ m_k) summed over the velocity grid x 16 (km/s)^2 -> ~1;
  3. velocity distribution: mean and dispersion of P(v | x) in the radial and tangential directions (the 1 km/s
     error removed in quadrature) against the model's own GH V and sigma of the PM bin holding the probe.
Usage (astro312): python validate_kernel.py [DICT] [batch=128]
"""
import json
import sys
import time

import numpy as np

from common import (RESULTS, setup, fit_star, mge_sigma_at, pm_bin_of, watchdog, parse_batch)
import star_data

POS = [(6.0, 0.0), (0.0, 6.0), (2.5, 2.5), (0.0, 1.5)]          # arcsec (X major axis, Y minor axis)
GRID = np.arange(-66., 66.1, 4.)


def main(dict_name="dict_v2_cz1.2_k0.85_j70_gauss_N2000_i132.npz", batch=None):
    d, meta, dens, pot, acc, R, dj, p = setup(dict_name)
    kpc_as = meta["distance_kpc"]/206264.806
    gx, gy = np.meshgrid(GRID, GRID, indexing="ij")
    n_g = gx.size
    XY = np.concatenate([np.tile(np.array(xy)*kpc_as, (n_g, 1)) for xy in POS])
    v = np.concatenate([np.column_stack([gx.ravel(), gy.ravel(), np.zeros(n_g)])]*len(POS))
    st = dict(XY_kpc=XY, v=v, e=np.ones_like(v), mask=np.tile([True, True, False], (len(v), 1)))
    t0 = time.time()
    res = fit_star(dens, pot, acc, dj, R, meta, p, star_data.kernel_inputs(st), star_fh=(0.1,), batch=batch)
    print(f"{len(POS)} probe positions x {n_g} velocities, {meta['n_orb']} orbits: {time.time()-t0:.0f} s, "
          f"peak RSS {watchdog.peak:.2f} GB", flush=True)
    w = res["weights"][0]
    A = res["star_a"].sum(1)[:, 0, 0, :]
    Mk = res["star_m"].sum(1)[:, 0, :]
    num, den = w@A, w@Mk
    nL, nP = meta["nLOS"], meta["nPM"]
    out = []
    for i, (xa, ya) in enumerate(POS):
        sl = slice(i*n_g, (i+1)*n_g)
        sig_model = float(den[sl][0])*float(res["mean_mass_per_orb"])/p["ML"]
        sig_mge = float(mge_sigma_at(d, meta, xa*kpc_as, ya*kpc_as))
        P = (num[sl]/den[sl]).reshape(gx.shape)
        norm = P.sum()*16.
        Pn = P/P.sum()
        mx, my = (Pn*gx).sum(), (Pn*gy).sum()
        Rr = np.hypot(xa, ya)
        eR, eT = np.array([xa, ya])/Rr, np.array([-ya, xa])/Rr
        C = np.array([[(Pn*(gx-mx)**2).sum(), (Pn*(gx-mx)*(gy-my)).sum()],
                      [(Pn*(gx-mx)*(gy-my)).sum(), (Pn*(gy-my)**2).sum()]])
        b = int(pm_bin_of(d, np.array([xa*kpc_as]), np.array([ya*kpc_as]))[0])
        row = dict(pos_arcsec=[xa, ya], pm_bin=b, Sigma_kernel=sig_model, Sigma_mge=sig_mge,
                   ratio=sig_model/sig_mge, P_norm=float(norm),
                   V_R=float(eR@[mx, my]), V_T=float(eT@[mx, my]),
                   sig_R=float(np.sqrt(eR@C@eR-1.)), sig_T=float(np.sqrt(eT@C@eT-1.)),
                   GH_V_R=float(res["V"][0][nL+b]), GH_V_T=float(res["V"][0][nL+nP+b]),
                   GH_sig_R=float(res["sigma"][0][nL+b]), GH_sig_T=float(res["sigma"][0][nL+nP+b]))
        out.append(row)
        print(f'probe ({xa:+.1f}", {ya:+.1f}") PM bin {b}: Sigma kernel {sig_model:.1f} vs MGE {sig_mge:.1f} L/pc^2 '
              f'(ratio {row["ratio"]:.3f}); sum P dv = {norm:.4f}; '
              f'V_R {row["V_R"]:+.2f} (GH {row["GH_V_R"]:+.2f}), V_T {row["V_T"]:+.2f} (GH {row["GH_V_T"]:+.2f}), '
              f'sigma_R {row["sig_R"]:.2f} (GH {row["GH_sig_R"]:.2f}), sigma_T {row["sig_T"]:.2f} '
              f'(GH {row["GH_sig_T"]:.2f}) km/s', flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/"validate_kernel.json").write_text(json.dumps(dict(dict=dict_name, probes=out), indent=1))


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    pos = [x for x in sys.argv[1:] if "=" not in x]
    main(*(pos[:1] or []), batch=parse_batch(a.get("batch")))
