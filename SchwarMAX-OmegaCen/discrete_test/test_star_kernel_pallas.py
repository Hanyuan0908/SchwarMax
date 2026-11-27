#!/usr/bin/env python3
"""star_kernel_pallas.star_chunk_fused (Pallas interpret mode on the CPU) against integrates_star._star_chunk_sym
(XLA) for one chunk: realistic samples (positions within ~400", velocities ~20 km/s), all 2431 stars, f_h 0.1,
xi 0 and 3, vmapped over n_orb orbits. Relative L1 difference of a and m, with and without the skip.
Usage (astro312): python test_star_kernel_pallas.py [n_orb=3]
"""
import sys
import time

import numpy as np

import common  # noqa: F401  (paths, memory guard)
import star_data
import jax
import jax.numpy as jnp
from utils import makeRotationMatrix
from integrates_star import _star_chunk_sym
from star_kernel_pallas import pack_stars, pack_params, pack_samples, star_chunk_fused, unpack

AS = 5.36/206264.806


def main(n_orb=3):
    n_orb = int(n_orb)
    S = {k: jnp.asarray(v) for k, v in star_data.kernel_inputs(star_data.load(), (0.0, 3.0)).items()}
    n_star, n_xi, fh, hmin, n_sub = S["XY"].shape[0], 2, (0.1,), 1e-6, 4
    R = makeRotationMatrix(0., 132., 0.).astype(jnp.float32)
    rng = np.random.default_rng(3)
    r = np.exp(rng.uniform(np.log(0.3), np.log(400), (n_orb, 400)))*AS           # 0.3"-400"
    u = rng.standard_normal((n_orb, 400, 3)); u /= np.linalg.norm(u, axis=-1, keepdims=True)
    y = np.concatenate([r[..., None]*u, rng.standard_normal((n_orb, 400, 3))*20/0.9778], -1).astype(np.float32)
    dt = rng.uniform(0.5, 1.5, (n_orb, 400)).astype(np.float32)*1e-5
    y, dt = jnp.asarray(y), jnp.asarray(dt)

    a0, m0 = jnp.zeros((2, 2, 2, 1, n_xi, n_star)), jnp.zeros((2, 1, n_star))
    ref = jax.jit(jax.vmap(lambda yy, dd: _star_chunk_sym(yy, dd, a0, m0, R, S["XY"], S["v"], S["ivar"], S["lognorm"],
                                                          fh, hmin, 50, n_sub)))
    t0 = time.time(); a_x, m_x = jax.block_until_ready(ref(y, dt)); tx = time.time()-t0
    pk, par = pack_stars(S["XY"], S["v"], S["ivar"], S["lognorm"], R), pack_params(R)
    for skip in (False, True):
        f = jax.jit(jax.vmap(lambda yy, dd: star_chunk_fused(pack_samples(yy, dd, n_sub), pk, par, fh, hmin, n_xi,
                                                             skip=skip, interpret=True)))
        t0 = time.time(); acc = jax.block_until_ready(f(y, dt)); tf = time.time()-t0
        a_f, m_f = unpack(acc, n_star, 1, n_xi)
        rel = lambda p, q: float(jnp.abs(p-q).sum()/jnp.abs(q).sum())       # noqa: E731
        print(f"skip={skip}: a rel. L1 diff {rel(a_f, a_x):.2e}, m {rel(m_f, m_x):.2e}; max |a| diff / max a "
              f"{float(jnp.abs(a_f-a_x).max()/jnp.abs(a_x).max()):.2e}  (XLA {tx:.1f} s, Pallas interpret {tf:.1f} s, "
              f"both incl. compile)", flush=True)


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
