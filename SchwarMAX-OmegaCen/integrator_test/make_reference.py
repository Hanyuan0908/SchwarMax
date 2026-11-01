#!/usr/bin/env python3
"""Reference data for testing SchwarMAX's orbit integrator at globular-cluster scales.

Potential: the omega Cen DF model with a 2e4 Msun black hole (`ibh20000` of the DF mocks; stars from the
regularized DF of ocen_dm, Plummer dark remnants, point-mass BH). Rebuilt with the ocen_dm code, so this
script needs `python_script/ocen_dynamics` (and the ocen_dm clone it uses); the test itself does not.

Writes data/integrator_test/reference.npz with
  - the stellar potential tabulated for interpolation (r, Phi_star, dPhi_star/dr), and the analytic parts;
  - initial conditions: 140 orbits drawn from the DF at radii log-uniform in 0.002-50 pc, plus the 3 fastest
    of 300 DF draws at each of 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 pc (high-energy, eccentric orbits);
  - exact per-orbit quantities from the potential: E, L, r_peri, r_apo, T_circ(E), the radial period, the
    apsidal angle per radial period, and the time-averaged radial distribution in 30 bins between r_peri
    and r_apo (from dt/dr = 1/|v_r|);
  - AGAMA (DOP853, accuracy 1e-12) trajectories over 50 T_circ(E), 20001 uniform time samples each;
  - potential and force at 2000 random points, to check the interpolated potential of the test.
Units: pc, km/s, Msun; time in pc/(km/s) = 0.97779 Myr.

Usage: OMP_NUM_THREADS=4 python make_reference.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OD = Path(os.environ.get("OCEN_DYNAMICS", HERE.parents[2]/"ocen_dynamics"))
sys.path.insert(0, str(OD/"mocks"))
from make_mocks import MODELS, Sampler, build_df_model, config_for  # noqa: E402  (ocen_dm DF code)
import agama  # noqa: E402

OUT = HERE.parent/"data"/"integrator_test"
G = 4.300917270e-3                     # pc (km/s)^2 / Msun
N_TRAJ, N_PERIODS = 20001, 50
NBIN = 30


def exact_orbit(pot, E, L, rp, ra, n=20000):
    """Radial period, apsidal angle per radial period and time-averaged radial distribution (30 bins)."""
    psi = (np.arange(n)+0.5)*np.pi/n                       # r = rp + (ra-rp)(1-cos psi)/2
    r = rp+(ra-rp)*(1-np.cos(psi))/2
    drdpsi = (ra-rp)*np.sin(psi)/2
    phi = pot.potential(np.column_stack((r, 0*r, 0*r)))
    vr2 = np.maximum(2*(E-phi)-L**2/r**2, 0)
    w = np.where(vr2 > 0, drdpsi/np.sqrt(np.maximum(vr2, 1e-300)), 0.)*np.pi/n   # dt per psi cell
    T_r = 2*w.sum()
    dpsi_aps = 2*np.sum(w*L/r**2)                           # in-plane angle advance per radial period
    edges = np.linspace(rp, ra, NBIN+1)
    hist = np.histogram(r, edges, weights=w)[0]
    return T_r, dpsi_aps, hist/hist.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261021)
    p = MODELS["ibh20000"]
    t0 = time.time()
    model = build_df_model(config_for(p))
    print("model built", round(time.time()-t0), "s", flush=True)
    pot, star = model.potential, model.stellar_potential
    sm = Sampler(model)

    # stellar potential table (spherical: evaluate on the x axis)
    rt = np.geomspace(1e-7, 1e5, 8000)
    xyz = np.column_stack((rt, 0*rt, 0*rt))
    phi_star = star.potential(xyz)
    dphi_star = -star.force(xyz)[:, 0]

    # initial conditions: position (r, 0, 0), velocity from the DF at that position
    r_main = np.geomspace(0.002, 50., 140)
    v_main = sm.velocity(r_main, 0*r_main, rng)
    r_tail, v_tail = [], []
    for r in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        v = sm.velocity(np.full(300, r), np.zeros(300), rng)
        top = np.argsort(np.linalg.norm(v, axis=1))[-3:]
        r_tail += [r]*3
        v_tail.append(v[top])
    r0 = np.concatenate((r_main, r_tail))
    v0 = np.concatenate((v_main, np.concatenate(v_tail)))
    ic = np.column_stack((r0, 0*r0, 0*r0, v0))
    kind = np.array(["df"]*len(r_main)+["fast"]*len(r_tail))

    E = pot.potential(ic[:, :3])+0.5*np.sum(ic[:, 3:]**2, 1)
    L = np.linalg.norm(np.cross(ic[:, :3], ic[:, 3:]), axis=1)
    rp, ra = pot.Rperiapo(ic).T
    Tcirc = pot.Tcirc(E)
    ex = [exact_orbit(pot, *a) for a in zip(E, L, rp, ra)]
    T_r = np.array([e[0] for e in ex])
    dpsi = np.array([e[1] for e in ex])
    hist = np.array([e[2] for e in ex])

    # AGAMA reference trajectories over 50 T_circ(E)
    T_int = N_PERIODS*Tcirc
    t0 = time.time()
    res = agama.orbit(potential=pot, ic=ic, time=T_int, trajsize=N_TRAJ, accuracy=1e-12, verbose=False)
    t_agama = time.time()-t0
    traj = np.stack([np.asarray(o[1]) for o in res])                 # (N, N_TRAJ, 6)
    E_traj = pot.potential(traj[:, :, :3].reshape(-1, 3)).reshape(len(ic), -1)+0.5*np.sum(traj[:, :, 3:]**2, 2)
    dE_agama = np.max(np.abs(E_traj/E[:, None]-1), axis=1)
    print(f"AGAMA: {len(ic)} orbits in {t_agama:.1f} s, max |dE/E| median {np.median(dE_agama):.1e}, "
          f"worst {dE_agama.max():.1e}", flush=True)

    # random check points for the interpolated potential
    rc = np.exp(rng.uniform(np.log(1e-4), np.log(100.), 2000))
    u = rng.normal(size=(2000, 3))
    xyz_c = rc[:, None]*u/np.linalg.norm(u, axis=1)[:, None]

    np.savez_compressed(
        OUT/"reference.npz",
        G=G, M_bh=p["M_bh"], M_rem=p["M_rem"], a_rem=p["a_rem"], M_star=p["M_star"], D_kpc=p["D"],
        r_tab=rt, phi_star_tab=phi_star, dphi_star_tab=dphi_star, M_star_total=star.totalMass(),
        ic=ic, kind=kind, E=E, L=L, r_peri=rp, r_apo=ra, T_circ=Tcirc, T_r=T_r, dpsi_aps=dpsi, hist_exact=hist,
        T_int=T_int, traj_agama=traj.astype(np.float32), dE_agama=dE_agama, t_agama_s=t_agama,
        check_xyz=xyz_c, check_phi=pot.potential(xyz_c), check_force=pot.force(xyz_c))
    print("periods: T_circ(E) from %.2e to %.2e pc/(km/s); radial/circular period ratio median %.2f"
          % (Tcirc.min(), Tcirc.max(), np.median(T_r/Tcirc)), flush=True)
    print("wrote", OUT/"reference.npz")


if __name__ == "__main__":
    main()
