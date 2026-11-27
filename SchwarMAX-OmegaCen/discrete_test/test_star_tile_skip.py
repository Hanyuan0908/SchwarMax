#!/usr/bin/env python3
"""Accuracy of the fused star kernel's skips (star_kernel_pallas.star_chunk_fused, Pallas interpreter on the CPU) on
real orbit samples: one 250-step chunk (1000 dense samples) from each of n_orb orbits of the truth library at
i = 132 (dict and tail orbits as skip_fraction.py), all 2431 stars in compact sky tiles. Against skip=False:
  skip=12.5 (velocity part only), skip=('tile', 12.5) and ('tile', 8.0) (whole tiles, radial part too):
  relative L1 of the summed a and m, and the largest per-star relative change of a and of m (summed over orbits).
Usage (astro312): python test_star_tile_skip.py [n_orb=24] [step0=1500]
"""
import sys
import time

import numpy as np

from common import setup, WS
import star_data
import jax
import jax.numpy as jnp
from model_cluster import cluster_initial_velocities, sample_cluster_ic_tail, cluster_tail_velocities
from model_cluster_hybrid import _tile_order
from star_kernel_pallas import pack_stars, pack_params, pack_samples, star_chunk_fused, unpack

sys.path.insert(0, str(WS))
from cluster_integrator import integrate_dopri5_dense_traj  # noqa: E402

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"


def main(n_orb=24, step0=1500):
    n_orb, step0 = int(n_orb), int(step0)
    d, meta, dens, pot, acc, Rm, dj, p = setup(DICT)
    params = {k: jnp.float32(v) for k, v in p.items()}
    rng = np.random.default_rng(2)
    w0, Tc = cluster_initial_velocities(dj['w0_pos'], dj['ic_normal'], pot, acc, dens, {}, params)
    tp, tn, tu = sample_cluster_ic_tail(500, n_real=1, seed=20261028)
    wt, Tt = cluster_tail_velocities(jnp.asarray(tp, jnp.float32), jnp.asarray(tn, jnp.float32),
                                     jnp.asarray(tu, jnp.float32), pot, acc, dens, {}, params)
    n_t = max(1, n_orb // 11)
    pd, pt = rng.choice(w0.shape[0], n_orb - n_t, replace=False), rng.choice(wt.shape[0], n_t, replace=False)
    W = jnp.concatenate([w0[pd, 0], wt[pt, 0]])
    T = jnp.concatenate([Tc[pd, 0], Tt[pt, 0]])
    acc_fn = lambda x, y, z: acc(x, y, z, {}, params)                       # noqa: E731
    integ = jax.jit(jax.vmap(lambda w, t: integrate_dopri5_dense_traj(
        w, acc_fn, 4000, t/100.0, jnp.full(6, 1e-14, jnp.float32), 1e-6, 1e-14, 3e-3, n_sub=4)[1:3]))
    dts, dense = integ(W, T)
    y_chunk = dense[:, step0:step0 + 250].reshape(n_orb, -1, 6)               # (n_orb, 1000, 6)
    dt_chunk = jnp.repeat(dts[:, step0:step0 + 250] / 4.0, 4, axis=1)
    samp = jax.vmap(lambda y, t: pack_samples(y, t, 4))(y_chunk, dt_chunk)

    S = star_data.kernel_inputs(star_data.load(), (0.0,))
    perm = _tile_order(np.asarray(S["XY"]))
    XY, v, iv, ln = (jnp.asarray(S["XY"])[perm], jnp.asarray(S["v"])[perm], jnp.asarray(S["ivar"])[:, perm],
                     jnp.asarray(S["lognorm"])[:, perm])
    pack, par = pack_stars(XY, v, iv, ln, Rm), pack_params(Rm)
    n_star = XY.shape[0]

    def run(skip):
        t0 = time.time()
        f = jax.jit(jax.vmap(lambda s: star_chunk_fused(s, pack, par, (0.1,), 1e-6, 1, skip=skip, interpret=True)))
        a, m = unpack(f(samp), n_star, 1, 1)
        return np.asarray(a, np.float64).sum(0), np.asarray(m, np.float64).sum(0), time.time() - t0

    a0, m0, t_ref = run(False)
    A0, M0 = a0.sum(axis=(0, 1, 2, 3, 4)), m0.sum(axis=(0, 1))                 # per star
    print(f"{n_orb} orbits x 1000 samples, {n_star} stars in sky tiles; skip off {t_ref:.0f} s (interpreter)", flush=True)
    for skip in (12.5, ("tile", 12.5), ("tile", 8.0)):
        a, m, t = run(skip)
        A, M = a.sum(axis=(0, 1, 2, 3, 4)), m.sum(axis=(0, 1))
        ok = M0 > 1e-12 * M0.max()
        print(f"skip={skip}: rel. L1 a {np.abs(a - a0).sum()/np.abs(a0).sum():.1e}, m {np.abs(m - m0).sum()/np.abs(m0).sum():.1e}; "
              f"max per-star rel. change a {np.max(np.abs(A - A0)[ok]/np.maximum(A0[ok], 1e-300)):.1e}, "
              f"m {np.max(np.abs(M - M0)[ok]/M0[ok]):.1e} ({ok.sum()} stars with m > 0; {t:.0f} s)", flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
