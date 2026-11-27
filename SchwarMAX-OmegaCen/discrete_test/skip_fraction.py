#!/usr/bin/env python3
"""How much of the fused star kernel's velocity work its per-tile skip can remove (CPU, NumPy; no GPU).

The fused kernel (star_kernel_pallas) evaluates, for every orbit sample, z-mirror and tile of 128 stars, the radial
weights of the tile's stars, and the velocity part (4 images x exp) unless every star of the tile has a radial
exponent arg = (R* - R)^2 / (2 h^2) above the threshold (h = 0.1 R + h_min). This script integrates a random subset
of the truth library at i = 132 (dict orbits and tail orbits in the library's 10:1 ratio; the cluster DOPRI5 with
dense output at the production settings) and counts, per (sample, mirror):
  - the fraction of tiles skipped, for the stars in their input order and in model_cluster_hybrid._tile_order;
  - the fraction of single stars outside the band (the limit for a per-star skip);
  - (added 2026-11-05) for the tiled order, the fraction of (sample, mirror, tile) whose WHOLE work the kernel's
    tile-level skip (skip=('tile', thr)) removes: the bound |R*_c - R| - rho from the tile centre and radius;
at thresholds 30 (SKIP_ARG), 12.5 and 8 (contributions below 6e-6 and 3e-4 of the peak dropped).
Usage (astro312): python skip_fraction.py [n_dict=300] [n_tail=30] [step_stride=8] [seed=1]
Writes results/discrete_test/skip_fraction.json.
"""
import json
import sys
import time

import numpy as np

from common import setup, RESULTS, WS
import star_data
import jax
import jax.numpy as jnp
from model_cluster import cluster_initial_velocities, sample_cluster_ic_tail, cluster_tail_velocities
from model_cluster_hybrid import _tile_order

sys.path.insert(0, str(WS))
from cluster_integrator import integrate_dopri5_dense_traj  # noqa: E402

DICT = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
THR = (30.0, 12.5, 8.0)
TILE = 128


def main(n_dict=300, n_tail=30, step_stride=8, seed=1):
    n_dict, n_tail, stride = int(n_dict), int(n_tail), int(step_stride)
    d, meta, dens, pot, acc, Rm, dj, p = setup(DICT)
    params = {k: jnp.float32(v) for k, v in p.items()}
    rng = np.random.default_rng(int(seed))
    w0, Tc = cluster_initial_velocities(dj['w0_pos'], dj['ic_normal'], pot, acc, dens, {}, params)
    tp, tn, tu = sample_cluster_ic_tail(500, n_real=1, seed=20261028)
    wt, Tt = cluster_tail_velocities(jnp.asarray(tp, jnp.float32), jnp.asarray(tn, jnp.float32),
                                     jnp.asarray(tu, jnp.float32), pot, acc, dens, {}, params)
    pick_d = rng.choice(w0.shape[0], n_dict, replace=False)
    pick_t = rng.choice(wt.shape[0], n_tail, replace=False)
    W = jnp.concatenate([w0[pick_d, 0], wt[pick_t, 0]])
    T = jnp.concatenate([Tc[pick_d, 0], Tt[pick_t, 0]])
    acc_fn = lambda x, y, z: acc(x, y, z, {}, params)                       # noqa: E731
    integ = jax.jit(jax.vmap(lambda w, t: integrate_dopri5_dense_traj(
        w, acc_fn, 4000, t/100.0, jnp.full(6, 1e-14, jnp.float32), 1e-6, 1e-14, 3e-3, n_sub=4)[1:3]))
    t0 = time.time()
    dts, dense = (np.asarray(a) for a in integ(W, T))                         # (n, 4000), (n, 4000, 4, 6)
    print(f"integrated {W.shape[0]} orbits x 4000 steps in {time.time()-t0:.0f} s; accepted steps median "
          f"{np.median((dts > 0).sum(1)):.0f}", flush=True)

    S = star_data.kernel_inputs(star_data.load(), (0.0,))
    XY = np.asarray(S["XY"], np.float64)
    rot = np.asarray(Rm, np.float64)
    alpha = XY[:, :1]*rot[0][None] + XY[:, 1:2]*rot[1][None]                  # (n_star, 3)
    nv = rot[2]
    orders = {"input": np.arange(XY.shape[0]), "tiled": _tile_order(XY, TILE)}
    n_pad = -(-XY.shape[0] // TILE)*TILE
    # tile centres and radii of the tiled order, as star_kernel_pallas.pack_stars computes them
    at = alpha[orders["tiled"]]
    tiles = [at[k:k + TILE] for k in range(0, at.shape[0], TILE)]
    cen = np.array([t.mean(0) for t in tiles])
    rho = np.array([np.max(np.hypot(*((t - c) - ((t[:, 2] - c[2])/nv[2])[:, None]*nv)[:, :2].T))
                    for t, c in zip(tiles, cen)])

    tot = {f"{o}_{t:g}": 0.0 for o in orders for t in THR}
    tot.update({f"star_{t:g}": 0.0 for t in THR})
    tot.update({f"tilebound_{t:g}": 0.0 for t in THR})
    count = 0
    for j in range(W.shape[0]):
        ok = dts[j, ::stride] > 0
        smp = dense[j, ::stride][ok].reshape(-1, 6).astype(np.float64)       # accepted steps' dense samples
        R = np.hypot(smp[:, 0], smp[:, 1])
        h = 0.1*R + 1e-6
        for zs in (smp[:, 2], -smp[:, 2]):
            sst = (zs[:, None] - alpha[None, :, 2])/nv[2]
            Rst = np.hypot(alpha[None, :, 0] + sst*nv[0], alpha[None, :, 1] + sst*nv[1])
            arg = 0.5*((Rst - R[:, None])/h[:, None])**2                       # (n_samp, n_star)
            for t in THR:
                tot[f"star_{t:g}"] += np.mean(arg > t, axis=1).sum()
            sc = (zs[:, None] - cen[None, :, 2])/nv[2]
            gap = np.abs(np.hypot(cen[None, :, 0] + sc*nv[0], cen[None, :, 1] + sc*nv[1]) - R[:, None]) - rho[None]
            for t in THR:
                tot[f"tilebound_{t:g}"] += np.mean((gap > 0) & (0.5*(gap/h[:, None])**2 > t), axis=1).sum()
            for o, perm in orders.items():
                a = np.full((arg.shape[0], n_pad), np.inf)
                a[:, :arg.shape[1]] = arg[:, perm]
                amin = a.reshape(arg.shape[0], -1, TILE).min(2)               # (n_samp, n_tiles)
                for t in THR:
                    tot[f"{o}_{t:g}"] += np.mean(amin > t, axis=1).sum()
            count += arg.shape[0]
    frac = {k: v/count for k, v in tot.items()}
    res = dict(n_dict=n_dict, n_tail=n_tail, step_stride=stride, n_sample_mirror=count, skipped_fraction=frac)
    for t in THR:
        print(f"threshold {t:4g}: tiles skipped, input order {frac[f'input_{t:g}']:.3f}, tiled order "
              f"{frac[f'tiled_{t:g}']:.3f}; single stars outside the band {frac[f'star_{t:g}']:.3f}; whole tiles "
              f"skipped by the tile bound {frac[f'tilebound_{t:g}']:.3f}", flush=True)
    (RESULTS/"skip_fraction.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
