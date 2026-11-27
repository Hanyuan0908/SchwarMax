#!/usr/bin/env python3
"""Check of the central hole (integrates_star.*_sym_rcut): on a few orbits of the truth model (short integration),
gh_rcut = 0 must reproduce the sym integrator exactly; gh_rcut = 10" must leave out only light at R < 10" (the
3-D block and the star kernels unchanged; the binned sums smaller by the orbit's share inside the hole).
Usage (astro312): python test_rcut.py
"""
import numpy as np

from common import setup
import star_data
import jax
import jax.numpy as jnp
from model_cluster import cluster_initial_velocities
from integrates_star import (integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym,
                             integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut)

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz"
AS_KPC = 5.36/206264.806


def main():
    d, meta, dens, pot, acc, Rm, dj, p = setup(DICT)
    params = {k: jnp.float32(v) for k, v in p.items()}
    S = {k: jnp.asarray(v) for k, v in star_data.kernel_inputs(star_data.load(), (0.0,)).items()}
    w0, Tc = cluster_initial_velocities(dj['w0_pos'], dj['ic_normal'], pot, acc, dens, {}, params)
    r = np.linalg.norm(np.asarray(w0[:, 0, :3]), axis=1)/AS_KPC
    pick = np.concatenate([np.argsort(r)[[100, 600, 1100]], [1, 2]])
    nL, nP = meta["nLOS"], meta["nPM"]

    def run(integ, extra=()):
        f = lambda wi, Ti: integ(                                        # noqa: E731
            wi, lambda x, y, z: acc(x, y, z, {}, params), lambda x, y, z: pot(x, y, z, {}, params), 400, 50.0*Ti,
            Ti/100.0, 0.0, 1e-14, 1e-6, 1e-14, 3e-3, nL, dj['los_bin_mapping'], dj['los_num_per_bin'],
            jnp.array([[0., 1.], [-1., 1.], [-jnp.pi, jnp.pi]]), dj['XY_minmax'], jnp.array([1, 1, 1]), dj['nX_nY'],
            18*18, dj['v0_los'], dj['s_los'], Rm, 100, 0, 18, 18, True, True, 5e-5, 0.05, 5e-5, 0.05, None, None,
            True, 4, nP, dj['pm_bin_mapping'], dj['pm_num_per_bin'], dj['v0_pm'], dj['s_pm'], True,
            S['XY'], S['v'], S['ivar'], S['lognorm'], (0.1,), 1e-6, 50, *extra)
        return [np.asarray(x) for x in jax.lax.map(lambda a: f(*a), (w0[pick], Tc[pick]))]

    ref = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym)
    z = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut, (0.0,))
    h = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut, (10*AS_KPC,))
    print("orbit start radii [arcsec]:", np.round(r[pick], 1))
    print("gh_rcut = 0: max |difference| over all 21 outputs:", max(float(np.max(np.abs(a-b))) for a, b in zip(ref, z)))
    names = {0: "Rzphi (3-D)", 1: "sd_los", 8: "sd_pm", 9: "h_pm", 19: "star_a", 20: "star_m"}
    for i, nm in names.items():
        a, b = ref[i].reshape(len(pick), -1).sum(1), h[i].reshape(len(pick), -1).sum(1)
        print(f"gh_rcut = 10\": {nm:12s} sum ratio hole/no-hole per orbit {np.round(b/np.where(a != 0, a, 1), 3)}")


if __name__ == "__main__":
    main()
