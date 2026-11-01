#!/usr/bin/env python3
"""The discrete star sample of the flattened mock and its kernel inputs for model_cluster.build_model_cluster_pm_star.

Sample: the clean stars (ocen_dynamics fast_stars clean() cuts, all magnitudes) inside R_MAX = 10" of the model
centre, at their real positions, in the model frame (X along the projected major axis). Proper motions: the
mock's observed PMs after the oMEGACat-style local correction (pmX_corr, pmY_corr), as the real catalogue gives
them; inside 10" the correction is <= 0.6 km/s (ocen_dynamics/mocks_flat/central_rotation.py), so the model
uses them as absolute. Line-of-sight velocities where MUSE has one, minus the systemic velocity measured as in
the LOS maps (Gauss-Hermite V of all LOS-map stars). Velocities in km/s at the mock's distance.

make(path) writes data/discrete_test/stars_<TAG>_R10.npz; kernel_inputs(stars, xi) returns the star_data dict
(ivar, lognorm for the velocity smoothings xi [km/s]).
Usage (astro312): python star_data.py
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
WS = HERE.parent
OD = WS.parent.parent/"ocen_dynamics"
TAG = "v2_cz1.2_k0.85_j70"
D_KPC = 5.36
R_MAX = 10.0
K = 4.740470*D_KPC                              # km/s per mas/yr
KPC_PER_AS = D_KPC/206264.806
OUT = WS/"data"/"discrete_test"/f"stars_{TAG}_R10.npz"


def make():
    sys.path.insert(0, str(OD/"maps"))
    import gh
    t = Table.read(WS/"data"/"mocks_flat"/f"mock_flat_{TAG}_rot_kinematics.fits")
    X, Y = np.asarray(t["X"], float), np.asarray(t["Y"], float)
    R = np.hypot(X, Y)
    los_map = np.asarray(t["in_los"], bool)
    vlos = np.asarray(t["vlos"], float)
    v_sys = float(gh.fit(vlos[los_map & np.isfinite(vlos)])[0])
    sel = np.asarray(t["in_clean30"], bool) & (R < R_MAX)
    v = np.zeros((sel.sum(), 3))
    e = np.ones((sel.sum(), 3))
    v[:, 0], v[:, 1] = np.asarray(t["pmX_corr"], float)[sel]*K, np.asarray(t["pmY_corr"], float)[sel]*K
    e[:, 0], e[:, 1] = np.asarray(t["pmX_err"], float)[sel]*K, np.asarray(t["pmY_err"], float)[sel]*K
    has_los = np.isfinite(vlos[sel]) & np.isfinite(np.asarray(t["vlos_err"], float)[sel])
    v[has_los, 2] = vlos[sel][has_los]-v_sys
    e[has_los, 2] = np.asarray(t["vlos_err"], float)[sel][has_los]
    mask = np.column_stack([np.ones(sel.sum(), bool), np.ones(sel.sum(), bool), has_los])
    assert np.all(np.isfinite(v)) and np.all(e[mask] > 0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, ID=np.asarray(t["ID"])[sel], X_as=X[sel], Y_as=Y[sel], R_as=R[sel],
             XY_kpc=np.column_stack([X[sel], Y[sel]])*KPC_PER_AS, v=v, e=e, mask=mask, v_sys=v_sys, D_kpc=D_KPC,
             vX_true=np.asarray(t["pmX_true"], float)[sel]*K, vY_true=np.asarray(t["pmY_true"], float)[sel]*K)
    print(f"wrote {OUT.relative_to(WS)}: {sel.sum()} stars inside {R_MAX:g}\" ({np.sum(R[sel] < 5)} inside 5\", "
          f"{np.sum(R[sel] < 1)} inside 1\"), {has_los.sum()} with v_los (v_sys {v_sys:.2f}); median PM error "
          f"{np.median(e[:, :2]):.2f} km/s")
    return OUT


def load(path=OUT):
    return dict(np.load(path))


def kernel_inputs(st, xi=(0.0,), dtype=np.float32):
    """star_data for build_model_cluster_pm_star: ivar = mask / (e^2 + xi^2), lognorm = -1/2 sum ln(2 pi (e^2 + xi^2))."""
    xi = np.asarray(xi, float)[:, None, None]
    var = st["e"][None]**2+xi**2
    m = st["mask"][None].astype(float)
    return dict(XY=st["XY_kpc"].astype(dtype), v=st["v"].astype(dtype), ivar=(m/var).astype(dtype),
                lognorm=(-0.5*np.sum(m*np.log(2*np.pi*var), axis=2)).astype(dtype))


if __name__ == "__main__":
    make()
