#!/usr/bin/env python3
"""Exactness test of integrates.integrate_adaptive_barred_chunked_fourier_dopri5_pm (the omega Cen path).

1. Its first 10 outputs (Fourier-ring 3-D block, surface density, line-of-sight h0..h4, valid, n_accepted,
   T_integrated) must be identical, element by element, to integrate_adaptive_barred_chunked_fourier_dopri5.
2. Its proper-motion outputs must be identical to those of integrate_adaptive_barred_chunked_dopri5_pm on the
   same inputs (same step, same proper-motion code; that function is checked against NumPy in
   test_pm_binning.py).
3. The batch (realisation-averaged) wrapper must agree with averaging the single-orbit outputs. This uses
   regular orbits (the spherical NFW halo alone, Omega = 0): in the chaotic bar the batch's different
   compilation changes the last bits and chaos turns that into percent-level differences (also seen in the
   unchanged line-of-sight outputs), which would hide the check.

Case: the rotating-bar galaxy of integrator_test (Omega = 40/Gyr), 40 orbits x 2 realisations, the
example's Voronoi bins for both channels, log rings (10 in R over 0.1-10 kpc, 6 in |z| over 0.05-3 kpc,
mmax = 6), galaxy settings. Usage: python test_pm_fourier.py [--x64]
"""
import pickle
import sys
from pathlib import Path

import jax
X64 = "--x64" in sys.argv
jax.config.update("jax_enable_x64", X64)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS/"integrator_test"))
from utils import makeRotationMatrix  # noqa: E402
from integrates import (_integrate_adaptive_chunked_fourier_dopri5_vmap,  # noqa: E402
                        _integrate_adaptive_chunked_fourier_dopri5_pm_vmap,
                        _integrate_adaptive_chunked_dopri5_pm_vmap,
                        integrate_adaptive_batch_chunked_fourier_dopri5_pm)
from float32_check import acc_A, ics_A, HALO  # noqa: E402
from potentials import NFW_acceleration, NFW_potential  # noqa: E402
jax.config.update("jax_enable_x64", X64)              # float32_check switches x64 off at import; restore
from test_pm_binning import jpot_A  # noqa: E402

DT = jnp.float64 if X64 else jnp.float32


def main():
    with open(WS.parent/"example"/"mock_Nbody_galaxy_beta65_gamma45_D50_GH.pkl", "rb") as f:
        d = pickle.load(f)
    nX, nY = (int(v) for v in d["nX_nY"])
    XY = jnp.asarray([d["X_minmax"], d["Y_minmax"]], DT)
    bm = jnp.asarray(d["bin_mapping"], jnp.int32)
    nb = int(d["total_bins"])
    npb = jnp.asarray(d["num_per_bin"], jnp.int32)
    v0, s = jnp.asarray(d["v0"], DT), jnp.asarray(d["s"], DT)
    rot = jnp.asarray(makeRotationMatrix(*d["orientation"]), DT)
    v0_pm, s_pm = jnp.stack([0.1*v0, -0.2*v0]).astype(DT), jnp.stack([s, 0.8*s]).astype(DT)
    Rzphi = jnp.asarray([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]], DT)
    mmax, nR_f, nZ_f = 6, 10, 6
    nseg = nR_f*nZ_f*(1+2*(mmax//2))
    w0, T = ics_A(40, seed=11)
    w0, T = jnp.asarray(w0, DT), jnp.asarray(T, DT)
    head = (w0, acc_A, jpot_A, 1800, 50*T, T/100, 40.0, 1e-7, 2e-5, 1e-5, 0.3, nb, bm, npb, Rzphi, XY,
            jnp.array([10, 6, 6]), jnp.array([nX, nY]))
    four = (mmax, nR_f, nZ_f, True, True, 0.1, 10.0, 0.05, 3.0, None, None, False, 4)
    pm = (nb, bm, npb, v0_pm, s_pm, True)
    parent = _integrate_adaptive_chunked_fourier_dopri5_vmap(*head, nseg, v0, s, rot, 100, *four)
    new = _integrate_adaptive_chunked_fourier_dopri5_pm_vmap(*head, nseg, v0, s, rot, 100, *four, *pm)
    regular = _integrate_adaptive_chunked_dopri5_pm_vmap(*head, 360, v0, s, rot, 100, 4, *pm)
    ok1 = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(parent, new[:10]))
    ok2 = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(regular[10:], new[10:]))
    print(f"[{'x64' if X64 else 'float32'}] Fourier 3-D, surface density, line-of-sight GH, valid, T identical to the parent: {ok1}")
    print(f"   proper-motion outputs identical to integrate_adaptive_barred_chunked_dopri5_pm: {ok2}"
          + ("" if ok2 else f" (max rel diff {max(float(np.abs(np.asarray(a)-np.asarray(b)).max()/np.abs(np.asarray(b)).max()) for a, b in zip(regular[10:], new[10:])):.1e})"))
    # batch wrapper: 2 realisations per particle (the second jittered), average of valid realisations;
    # regular orbits in the spherical NFW halo, Omega = 0
    def acc_S(x, y, z):
        a = NFW_acceleration(x, y, z, HALO)
        return a[0], a[1], a[2]

    def pot_S(x, y, z):
        return NFW_potential(x, y, z, HALO)
    rng = np.random.default_rng(0)
    w2 = jnp.stack([w0, w0*(1+1e-3*jnp.asarray(rng.normal(size=w0.shape), DT))], axis=1)
    T2, dt2 = jnp.stack([50*T, 50*T], 1), jnp.stack([T/100, T/100], 1)
    out_b = jax.vmap(lambda w, Tt, dti: integrate_adaptive_batch_chunked_fourier_dopri5_pm(
        w, acc_S, pot_S, 1800, Tt, dti, 0.0, 1e-7, 2e-5, 1e-5, 0.3, nb, bm, npb, Rzphi, XY, jnp.array([10, 6, 6]),
        jnp.array([nX, nY]), nseg, v0, s, rot, 100, *four, *pm))(w2, T2, dt2)
    single = [_integrate_adaptive_chunked_fourier_dopri5_pm_vmap(w2[:, r], acc_S, pot_S, 1800, T2[:, r], dt2[:, r], 0.0,
                                                                1e-7, 2e-5, 1e-5, 0.3, nb, bm, npb, Rzphi, XY,
                                                                jnp.array([10, 6, 6]), jnp.array([nX, nY]), nseg, v0, s,
                                                                rot, 100, *four, *pm) for r in (0, 1)]
    nval = np.maximum(np.asarray(single[0][7])+np.asarray(single[1][7]), 1)
    exp_sd = (np.asarray(single[0][10])+np.asarray(single[1][10]))/nval[:, None]
    exp_h = (np.asarray(single[0][11])+np.asarray(single[1][11]))/nval[:, None, None, None]
    tol = 1e-9
    e1 = np.abs(np.asarray(out_b[8])-exp_sd).max()/np.abs(exp_sd).max()
    e2 = np.abs(np.asarray(out_b[9])-exp_h).max()/np.abs(exp_h).max()
    exp_los = (np.asarray(single[0][1])+np.asarray(single[1][1]))/nval[:, None]
    e0 = np.abs(np.asarray(out_b[1])-exp_los).max()/np.abs(exp_los).max()
    # float64: exact to rounding. float32: the batch is compiled differently, so its float32 trajectories differ in
    # the last bits; the line-of-sight output of the unchanged parent code (e0) shows the size of that, and the
    # proper-motion mass must differ by the same amount (same samples, same bins), h0..h4 by at most a few times it.
    ok3 = (e1 < tol and e2 < tol) if X64 else (abs(e1-e0) <= 0.1*e0+1e-7 and e2 <= 3*e0)
    print(f"   batch wrapper: proper-motion outputs = average over valid realisations: {ok3} (rel. {e1:.1e}, {e2:.1e}); "
          f"same check on its line-of-sight surface density (parent code): {e0:.1e}")
    print(f"precision in force: {jnp.asarray(1.0).dtype}")
    print("ALL CHECKS PASSED" if (ok1 and ok2 and ok3) else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
