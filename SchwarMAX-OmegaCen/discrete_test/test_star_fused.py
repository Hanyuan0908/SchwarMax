#!/usr/bin/env python3
"""The fused-kernel integrator (integrates_star_fused, Pallas interpret mode on the CPU) against the XLA-kernel one
(integrates_star.*_sym_rcut) on a few orbits of the truth model, short integration, all 2431 stars, f_h 0.1, xi 0:
every output (GH, surface densities, twins, star_a, star_m) must agree to float32 round-off.
Usage (astro312): python test_star_fused.py [n_steps=400]
"""
import sys
import time

import numpy as np

from common import setup
import star_data
import jax
import jax.numpy as jnp
from model_cluster import cluster_initial_velocities
from integrates_star import integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut
from integrates_star_fused import integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
AS_KPC = 5.36/206264.806


def main(n_steps=400):
    n_steps = int(n_steps)
    d, meta, dens, pot, acc, Rm, dj, p = setup(DICT)
    params = {k: jnp.float32(v) for k, v in p.items()}
    S = {k: jnp.asarray(v) for k, v in star_data.kernel_inputs(star_data.load(), (0.0,)).items()}
    w0, Tc = cluster_initial_velocities(dj['w0_pos'], dj['ic_normal'], pot, acc, dens, {}, params)
    r = np.linalg.norm(np.asarray(w0[:, 0, :3]), axis=1)/AS_KPC
    pick = np.concatenate([np.argsort(r)[[100, 600, 1100]], [1, 2]])
    nL, nP = meta["nLOS"], meta["nPM"]

    def run(integ, extra):
        f = lambda wi, Ti: integ(                                         # noqa: E731
            wi, lambda x, y, z: acc(x, y, z, {}, params), lambda x, y, z: pot(x, y, z, {}, params), n_steps,
            50.0*Ti, Ti/100.0, 0.0, 1e-14, 1e-6, 1e-14, 3e-3, nL, dj['los_bin_mapping'], dj['los_num_per_bin'],
            jnp.array([[0., 1.], [-1., 1.], [-jnp.pi, jnp.pi]]), dj['XY_minmax'], jnp.array([1, 1, 1]), dj['nX_nY'],
            18*18, dj['v0_los'], dj['s_los'], Rm, 100, 0, 18, 18, True, True, 5e-5, 0.05, 5e-5, 0.05, None, None,
            True, 4, nP, dj['pm_bin_mapping'], dj['pm_num_per_bin'], dj['v0_pm'], dj['s_pm'], True,
            S['XY'], S['v'], S['ivar'], S['lognorm'], (0.1,), 1e-6, 50, dj['gh_rcut'], *extra)
        t0 = time.time()
        out = [np.asarray(x) for x in jax.vmap(f)(w0[pick], Tc[pick])]
        return out, time.time()-t0

    ref, t_ref = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut, ())
    for skip in (False, True):
        new, t_new = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused, (skip, True))
        gh = max(float(np.max(np.abs(a-b))) for a, b in zip(ref[:19], new[:19]))
        rel = [float(np.abs(new[i]-ref[i]).sum()/max(np.abs(ref[i]).sum(), 1e-30)) for i in (19, 20)]
        print(f"skip={skip}: GH/density/twin outputs max |diff| {gh:.1e}; star_a rel. L1 {rel[0]:.2e}, star_m {rel[1]:.2e} "
              f"(XLA {t_ref:.0f} s, fused/interpret {t_new:.0f} s, incl. compile); start radii {np.round(r[pick], 1)}",
              flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
