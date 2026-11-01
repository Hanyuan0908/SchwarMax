#!/usr/bin/env python3
"""Exactness test of the proper-motion integrators (integrates.integrate_adaptive_barred_chunked_dopri5_pm).

1. The line-of-sight outputs (the first 10) must be identical, element by element, to those of
   integrate_adaptive_barred_chunked_dopri5 on the same inputs.
2. The proper-motion outputs must match an independent NumPy computation from the same dense samples
   (cluster_integrator.integrate_dopri5_dense_traj, the same Dormand-Prince step): 4-fold images, rotation,
   pixel assignment, Voronoi mapping, radial/tangential (or X/Y) components, GH sums, /T.

Case: the rotating-bar galaxy of integrator_test (Omega = 40/Gyr), 40 orbits, the example's Voronoi bins
(60 x 40 pixels, 609 bins) used for both channels, its viewing angles, galaxy settings (rtol 2e-5,
N_max 1800, chunk 100).

Usage: python test_pm_binning.py [--x64]
"""
import sys
from functools import partial
from pathlib import Path

import jax
X64 = "--x64" in sys.argv
jax.config.update("jax_enable_x64", X64)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pickle  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS/"integrator_test"))
from constants import KPCGYR_TO_KMS  # noqa: E402
from utils import makeRotationMatrix  # noqa: E402
from integrates import (_integrate_adaptive_chunked_dopri5_vmap,  # noqa: E402
                        _integrate_adaptive_chunked_dopri5_pm_vmap)
from cluster_integrator import integrate_dopri5_dense_traj  # noqa: E402
from float32_check import acc_A, ics_A, phiA_np  # noqa: E402
jax.config.update("jax_enable_x64", X64)              # float32_check switches x64 off at import; restore

DT = jnp.float64 if X64 else jnp.float32
OMEGA = 40.0


def pot_A(x, y, z):
    return jnp.asarray(phiA_np(np.asarray(x), np.asarray(y), np.asarray(z)))


def jpot_A(x, y, z):          # JAX version for the validity test (same formula as phiA_np)
    from float32_check import _phi_db, HALO
    from potentials import NFW_potential
    return NFW_potential(x, y, z, HALO)+_phi_db(x, y, z)


def gauss_np(v, v0, s):
    y = (v-v0)/s
    return y, (2*np.pi)**-0.5/s*np.exp(-0.5*y*y)


def hermite_np(y):
    h0 = np.ones_like(y)
    h1 = np.sqrt(2)*y
    h = [h0, h1]
    for m in (2, 3, 4):
        h.append((np.sqrt(2)*y*h[m-1]-np.sqrt(m-1)*h[m-2])/np.sqrt(m))
    return h


def main():
    with open(WS.parent/"example"/"mock_Nbody_galaxy_beta65_gamma45_D50_GH.pkl", "rb") as f:
        d = pickle.load(f)
    nX, nY = (int(v) for v in d["nX_nY"])
    XY_minmax = jnp.asarray([d["X_minmax"], d["Y_minmax"]], DT)
    bm = jnp.asarray(d["bin_mapping"], jnp.int32)               # nX*nY pixels + the -1 sentinel for samples
    assert len(bm) == nX*nY+1                                     # outside the grid (assign_regular_grid -> nX*nY)
    nb = int(d["total_bins"])
    num_per_bin = jnp.asarray(d["num_per_bin"], jnp.int32)
    v0, s = jnp.asarray(d["v0"], DT), jnp.asarray(d["s"], DT)
    rot = jnp.asarray(makeRotationMatrix(*d["orientation"]), DT)
    v0_pm = jnp.stack([0.1*v0, -0.2*v0]).astype(DT)            # non-trivial base means
    s_pm = jnp.stack([s, 0.8*s]).astype(DT)
    Rzphi_minmax = jnp.asarray([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]], DT)
    nRzphi = jnp.array([10, 6, 6])
    w0, T_orb = ics_A(40, seed=11)
    w0 = jnp.asarray(w0, DT)
    T_orb = jnp.asarray(T_orb, DT)
    N_max, chunk, n_sub, rtol, atol, dt_min, dt_max = 1800, 100, 4, 2e-5, 1e-7, 1e-5, 0.3
    common = (w0, acc_A, jpot_A, N_max, 50*T_orb, T_orb/100, OMEGA, atol, rtol, dt_min, dt_max,
              nb, bm, num_per_bin, Rzphi_minmax, XY_minmax, nRzphi, jnp.array([nX, nY]), 360, v0, s, rot, chunk, n_sub)
    old = _integrate_adaptive_chunked_dopri5_vmap(*common)
    ok = True
    for polar in (True, False):
        new = _integrate_adaptive_chunked_dopri5_pm_vmap(*common, nb, bm, num_per_bin, v0_pm, s_pm, polar)
        same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(old, new[:10]))
        print(f"[{'x64' if X64 else 'float32'}] pm_polar={polar}: line-of-sight outputs identical to the parent: {same}")
        ok &= same
        # independent NumPy computation of the proper-motion outputs from the dense samples
        f = partial(integrate_dopri5_dense_traj, acc_fn=acc_A, N_max=N_max, rtol=rtol, Omega=OMEGA, n_sub=n_sub)
        g = jax.jit(jax.vmap(lambda w, dti: f(w, dt_init=dti, atol_vec=atol*jnp.ones(6, DT), dt_min=dt_min, dt_max=dt_max)))
        _, dts, dense, t_final, _ = g(w0, T_orb/100)
        dts, dense = np.asarray(dts, np.float64), np.asarray(dense, np.float64)
        sign = np.array([[1, 1, 1, 1, 1, 1], [1, 1, -1, 1, 1, -1], [-1, -1, 1, -1, -1, 1], [-1, -1, -1, -1, -1, -1]])
        R = np.asarray(rot, np.float64)
        area = ((float(XY_minmax[0, 1])-float(XY_minmax[0, 0]))/nX)*((float(XY_minmax[1, 1])-float(XY_minmax[1, 0]))/nY)*1e6
        sd_ref = np.zeros((len(w0), nb))
        h_ref = np.zeros((len(w0), 2, nb, 5))
        for k in range(len(w0)):
            ys = dense[k].reshape(-1, 6)
            wt = np.repeat(dts[k]/n_sub, n_sub)
            ysym = (ys[None]*sign[:, None]).reshape(-1, 6)
            wsym = np.tile(wt, 4)
            xr, vr = ysym[:, :3]@R.T, ysym[:, 3:]@R.T*KPCGYR_TO_KMS
            ux = (xr[:, 0]-float(XY_minmax[0, 0]))/(float(XY_minmax[0, 1])-float(XY_minmax[0, 0]))
            uy = (xr[:, 1]-float(XY_minmax[1, 0]))/(float(XY_minmax[1, 1])-float(XY_minmax[1, 0]))
            ix, iy = np.floor(ux*nX).astype(int), np.floor(uy*nY).astype(int)
            out = (ux < 0) | (ux >= 1) | (uy < 0) | (uy >= 1)
            b = np.where(out, -1, np.asarray(bm)[np.clip(ix, 0, nX-1)+np.clip(iy, 0, nY-1)*nX])
            m = b >= 0
            T = wsym.sum()
            sd_ref[k] = np.bincount(b[m], wsym[m], nb)/T/(np.asarray(num_per_bin)*area+1e-10)
            if polar:
                Rs = np.hypot(xr[:, 0], xr[:, 1])+1e-10
                comps = ((xr[:, 0]*vr[:, 0]+xr[:, 1]*vr[:, 1])/Rs, (xr[:, 0]*vr[:, 1]-xr[:, 1]*vr[:, 0])/Rs)
            else:
                comps = (vr[:, 0], vr[:, 1])
            for c in range(2):
                yy, gg = gauss_np(comps[c][m], np.asarray(v0_pm[c], np.float64)[b[m]], np.asarray(s_pm[c], np.float64)[b[m]])
                for n, hn in enumerate(hermite_np(yy)):
                    h_ref[k, c, :, n] = np.bincount(b[m], gg*wsym[m]*hn, nb)/T
        valid = np.asarray(new[7]) > 0.5
        sd_new, h_new = np.asarray(new[10], np.float64), np.asarray(new[11], np.float64)
        scale_sd, scale_h = np.abs(sd_ref).max(), np.abs(h_ref).max()
        err_sd = np.abs(sd_new[valid]-sd_ref[valid]).max()/scale_sd
        err_h = np.abs(h_new[valid]-h_ref[valid]).max()/scale_h
        tol = 1e-9 if X64 else 2e-3
        print(f"   proper motions vs independent NumPy ({valid.sum()} valid orbits): max |diff| / max |value| = "
              f"{err_sd:.1e} (mass), {err_h:.1e} (h0..h4); summed over orbits: "
              f"{np.abs(sd_new[valid].sum(0)-sd_ref[valid].sum(0)).max()/np.abs(sd_ref[valid].sum(0)).max():.1e}, "
              f"{np.abs(h_new[valid].sum(0)-h_ref[valid].sum(0)).max()/np.abs(h_ref[valid].sum(0)).max():.1e}  (tolerance {tol:.0e})")
        ok &= (err_sd < tol) and (err_h < tol)
        # the PM-bin mass must equal the line-of-sight mass when both channels use the same bins
        print(f"   PM-bin mass equals the line-of-sight surface density (same bins): "
              f"{np.allclose(np.asarray(new[1]), np.asarray(new[10]), rtol=1e-5 if not X64 else 1e-12, atol=0)}")
    print(f"precision in force: {jnp.asarray(1.0).dtype}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
