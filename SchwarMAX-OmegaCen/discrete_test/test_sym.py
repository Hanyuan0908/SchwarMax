#!/usr/bin/env python3
"""CPU check of the symmetry copies (integrates_star *_sym, model_cluster.build_model_cluster_pm_star_sym).

On a few orbits of the truth model, short integration (N_max 400), all 2431 stars, f_h 0.1, xi 0 and 3:
  1. the integrated orbit's 10 GH/density outputs of the sym integrator = the star integrator's (same code);
  2. 2 x star_a[twin 0, :, flip 0] = the star integrator's star_a (images I, M), star_m equal;
  3. the twin = the star integrator run on the reflected initial conditions (y, v_y) -> (-y, -v_y): GH outputs
     and star kernels (equal up to the round-off growth of two separate integrations);
  4. the tail initial conditions (sample_cluster_ic_tail + cluster_tail_velocities) in the truth potential:
     speeds, energies, T_circ, and a short integration of a few of them (valid?).
Usage (astro312): python test_sym.py
"""
import time

import numpy as np

from common import setup
import star_data
import jax
import jax.numpy as jnp
from model_cluster import (cluster_initial_velocities, sample_cluster_ic_tail, cluster_tail_velocities)
from integrates_star import (integrate_adaptive_batch_chunked_fourier_dopri5_pm_star,
                             integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym, _TWIN)

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz"
KMS = 0.977792221                                # km/s per kpc/Gyr


def main():
    d, meta, dens, pot, acc, Rm, dj, p = setup(DICT)
    params = {k: jnp.float32(v) for k, v in p.items()}
    st = star_data.load()
    S = {k: jnp.asarray(v) for k, v in star_data.kernel_inputs(st, (0.0, 3.0)).items()}
    w0, Tc = cluster_initial_velocities(dj['w0_pos'], dj['ic_normal'], pot, acc, dens, {}, params)
    r_arc = np.linalg.norm(np.asarray(w0[:, 0, :3]), axis=1)/2.599e-5
    pick = np.concatenate([np.argsort(r_arc)[[10, 40, 200, 900]], [1, 2]])     # central and typical orbits
    N_max, chunk = 400, 100
    nL, nP = meta["nLOS"], meta["nPM"]

    def acc_fn(x, y, z):
        return acc(x, y, z, {}, params)

    def pot_fn(x, y, z):
        return pot(x, y, z, {}, params)

    def run(integ, w, T):
        args = lambda wi, Ti: integ(                                     # noqa: E731
            wi, acc_fn, pot_fn, N_max, 50.0*Ti, Ti/100.0, 0.0, 1e-14, 1e-6, 1e-14, 3e-3,
            nL, dj['los_bin_mapping'], dj['los_num_per_bin'], jnp.array([[0., 1.], [-1., 1.], [-jnp.pi, jnp.pi]]),
            dj['XY_minmax'], jnp.array([1, 1, 1]), dj['nX_nY'], 18*18, dj['v0_los'], dj['s_los'], Rm, chunk,
            0, 18, 18, True, True, 5e-5, 0.05, 5e-5, 0.05, None, None, True, 4,
            nP, dj['pm_bin_mapping'], dj['pm_num_per_bin'], dj['v0_pm'], dj['s_pm'], True,
            S['XY'], S['v'], S['ivar'], S['lognorm'], (0.1,), 1e-6, 50)
        return jax.lax.map(lambda a: args(*a), (w, T))

    w, T = w0[pick], Tc[pick]
    t0 = time.time()
    old = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star, w, T)
    t1 = time.time()
    new = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym, w, T)
    t2 = time.time()
    old_tw = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star, w*_TWIN, T)
    print(f"{len(pick)} orbits x {N_max} steps: star integrator {t1-t0:.1f} s, sym {t2-t1:.1f} s (both incl. compile)")
    print("orbit start radii [arcsec]:", np.round(r_arc[pick], 2), " valid:", np.asarray(old[7]))

    names = ["Rzphi", "sd_los", "h0", "h1", "h2", "h3", "h4", "n_valid", "sd_pm", "h_pm"]
    rel = lambda a, b: float(np.abs(np.asarray(a)-np.asarray(b)).sum()/max(np.abs(np.asarray(b)).sum(), 1e-30))  # noqa: E731
    print("1. integrated orbit, sym vs star integrator (relative L1):",
          {n: rel(new[i], old[i]) for i, n in enumerate(names)})
    a_old, m_old = np.asarray(old[10]), np.asarray(old[11])        # (n, 2 half, n_fh, n_xi, n_star)
    a_new, m_new = np.asarray(new[19]), np.asarray(new[20])        # (n, 2 twin, 2 half, 2 flip, n_fh, n_xi, n_star)
    print("2. 2 x a[twin 0, flip 0] vs star_a:", rel(2*a_new[:, 0, :, 0], a_old), "; star_m:", rel(m_new, m_old))
    print("   4-image vs 2-image a (twin 0), per orbit:",
          np.round([rel(a_new[j, 0].sum(1), 2*a_new[j, 0, :, 0]) for j in range(len(pick))], 3))
    print("3. twin vs star integrator on reflected ICs (relative L1):",
          {n: rel(new[10+i if i < 7 else 10+i-1], old_tw[i]) for i, n in enumerate(names) if n != "n_valid"},
          "; star_a:", rel(2*a_new[:, 1, :, 0], np.asarray(old_tw[10])), "; star_m:", rel(m_new, np.asarray(old_tw[11])))

    pos, nrm, u = sample_cluster_ic_tail(500, n_real=1, seed=20261028)
    wt, Tt = cluster_tail_velocities(jnp.asarray(pos), jnp.asarray(nrm), jnp.asarray(u), pot, acc, dens, {}, params)
    wt, Tt = np.asarray(wt[:, 0]), np.asarray(Tt[:, 0])
    rt = np.linalg.norm(wt[:, :3], axis=1)/2.599e-5
    sp = np.linalg.norm(wt[:, 3:], axis=1)*KMS
    v_main = np.linalg.norm(np.asarray(w0[:, 0, 3:]), axis=1)*KMS
    inner = r_arc < 10
    print(f"4. tail ICs: r {rt.min():.2f}-{rt.max():.2f}\"; speed percentiles 10/50/90 "
          f"{np.percentile(sp, [10, 50, 90]).round(1)} km/s; main ICs inside 10\" ({inner.sum()}): "
          f"{np.percentile(v_main[inner], [10, 50, 90]).round(1)} km/s; speed > 50 km/s: tail {np.sum(sp > 50)}, "
          f"main {np.sum(v_main[inner] > 50)}; T_circ {Tt.min()*1e3:.3f}-{Tt.max()*1e3:.1f} Myr")
    for lo, hi in ((0.1, 1), (1, 3), (3, 10)):
        sm, stl = (r_arc >= lo) & (r_arc < hi), (rt >= lo) & (rt < hi)
        print(f"   r {lo}-{hi}\": main {sm.sum()} (speed > 50 km/s: {np.sum(v_main[sm] > 50)}), "
              f"tail {stl.sum()} (> 50 km/s: {np.sum(sp[stl] > 50)})")
    sel = np.argsort(sp)[[0, 250, 499]]
    tl = run(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym, jnp.asarray(wt[sel, None]),
             jnp.asarray(Tt[sel, None]))
    print("   short integration of 3 tail orbits (slowest, median, fastest): valid", np.asarray(tl[7]))


if __name__ == "__main__":
    main()
