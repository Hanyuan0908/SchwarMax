#!/usr/bin/env python3
"""Noise-free MGE of the omega Cen DF models' stellar light, for testing the cluster-scale MGE potential.

The true projected stellar density Sigma(R) of a DF model (ocen_dynamics/mocks/truth/truth_<model>_profiles
.ecsv) on 120 log-spaced radii, 0.003-90 pc (the tables end at 100 pc), fitted with mgefit's mge_fit_1d (Cappellari 2002). Run in an
environment with mgefit (astro312). Writes data/mge_test/mge_true_<model>.npz: L (Msun, total of each
circular 2-D Gaussian), sigma (pc), and the fitted profile.

Usage: python fit_true_mge.py [model ...]   (default: ibh20000 base)
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from mgefit.mge_fit_1d import mge_fit_1d

HERE = Path(__file__).resolve().parent
WS = HERE.parent
OD = WS.parent.parent/"ocen_dynamics"
OUT = WS/"data"/"mge_test"


def sigma_true(model, R):
    t = Table.read(OD/"mocks"/"truth"/f"truth_{model}_profiles.ecsv")
    r, rho = np.asarray(t["r_pc"], float), np.asarray(t["rho_star"], float)
    out = np.empty(len(R))
    for k, Rk in enumerate(R):
        z = np.concatenate([[0.], np.geomspace(1e-5, 300., 4000)])
        rr = np.hypot(Rk, z)
        d = np.where(rr <= r[-1], np.exp(np.interp(np.log(rr), np.log(r), np.log(rho))), 0.)
        out[k] = 2*np.trapezoid(d, z)
    return out, float(np.asarray(t["M_star_enc"], float)[-1])


def main(models):
    OUT.mkdir(parents=True, exist_ok=True)
    R = np.geomspace(0.003, 90., 120)          # the DF tables end at 100 pc
    for model in models:
        S, Mtot = sigma_true(model, R)
        m = mge_fit_1d(R, S, ngauss=20, quiet=True, plot=False, outer_slope=4)
        tc, sig = m.sol
        # convert to 2-D circular Gaussians: try both normalisations of the 1-D solution, keep the one that
        # reproduces the input profile
        cands = {"tc*sqrt(2pi)*sigma": tc*np.sqrt(2*np.pi)*sig, "tc": tc}
        best, err = None, np.inf
        for name, L in cands.items():
            model_S = np.sum(L[None, :]/(2*np.pi*sig[None, :]**2)*np.exp(-0.5*(R[:, None]/sig[None, :])**2), 1)
            e = np.max(np.abs(model_S/S-1))
            if e < err:
                best, err, Lbest, Sbest = name, e, L, model_S
        print(f"{model}: {len(sig)} Gaussians, sigma {sig.min():.4f}-{sig.max():.1f} pc; normalisation '{best}'; "
              f"max |Sigma_MGE/Sigma_true - 1| = {err:.3f} over 0.003-90 pc; sum L = {Lbest.sum():.4e} "
              f"(model stellar mass {Mtot:.4e})")
        np.savez(OUT/f"mge_true_{model}.npz", L=Lbest, sigma_pc=sig, R_pc=R, Sigma_true=S, Sigma_mge=Sbest,
                 M_star_total=Mtot)


if __name__ == "__main__":
    main(sys.argv[1:] or ["ibh20000", "base"])
