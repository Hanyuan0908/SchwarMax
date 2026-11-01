#!/usr/bin/env python3
"""Step 2 of the library test: the exact library at the float32 library's own sample times (float64).

For every orbit, the float32 run (lib_float32.py) defines the sample times: step k starts at
T_k = sum_{i<k} dt_i (the float32 step sizes, summed exactly) and its 4 dense samples are at
T_k + (j + 1/2) dt_k / 4. The reference integrates the same initial condition in float64 with
Dormand-Prince 5(4) at rtol 1e-10 (per-orbit atol 1e-13 x the orbit's radius and speed scale), shortening a
step whenever it would pass the next sample time so that it lands on it exactly. The samples get the same
weights and the same random rotations as in the float32 library, so the two libraries differ only through
the integration. All orbits are kept (no validity cut).

Writes data/library_test/ref_<tag>.npz (observables, per-orbit energy drift of the reference).

Usage: python lib_reference.py RTOL_OF_FLOAT32_RUN [N_MAX [N_ORBITS (0 = all) [IMAGE_SEED]]]
--f64: reference for the float64 run (f64_<tag>), written as ref_f64_<tag>.npz.
A different IMAGE_SEED gives a control: the same exact trajectories with independent random rotations
(ref_<tag>_seed<IMAGE_SEED>.npz), i.e. an equally valid exact library.
"""
import sys
import time

import jax
F64_RUN = "--f64" in sys.argv          # reference for the float64 run of lib_float32.py (f64_* files)
if F64_RUN:
    sys.argv.remove("--f64")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from common import DATA, N_SUB, SEED, Observables, WS, energy_np, load_ics, make_jax_potential  # noqa: E402
sys.path.insert(0, str(WS))
from cluster_integrator import _DP_A, _DP_B, _DP_E  # noqa: E402

RTOL_REF = 1e-10
B = 256
CHUNK = 50
MAX_ITER = 1_500_000

acc, _ = make_jax_potential(jnp, jnp.float64)


def deriv(s):
    ax, ay, az = acc(s[0], s[1], s[2])
    return jnp.array([s[3], s[4], s[5], ax, ay, az])


L_CHUNK = 2048     # iterations per compiled scan; repeated until every orbit has landed on all its samples


def landing_chunk(carry, targets, n_valid, atol_vec):
    """L_CHUNK iterations of the landing integrator for one orbit; emits (state, landed) per iteration."""
    M = targets.shape[0]

    def body(c, _):
        t, y, dt, k1, j = c
        tgt = targets[jnp.minimum(j, M-1)]
        active = j < n_valid
        land = t+dt >= tgt
        h = jnp.where(active, jnp.where(land, tgt-t, dt), 0.0)
        ks = [k1]
        for row in _DP_A:
            ks.append(deriv(y+h*sum(a*k for a, k in zip(row, ks))))
        y_new = y+h*sum(b*k for b, k in zip(_DP_B, ks))
        k7 = deriv(y_new)
        err = h*sum(e*k for e, k in zip(_DP_E, ks+[k7]))
        scale = atol_vec+RTOL_REF*jnp.maximum(jnp.abs(y), jnp.abs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = (err_norm <= 1.0) & active
        rec = accept & land
        t_new = jnp.where(accept, jnp.where(land, tgt, t+h), t)
        fac = jnp.clip(0.9*jnp.power(jnp.maximum(err_norm, 1e-10), -0.2), 0.2, 5.0)
        dt_new = jnp.where(active, jnp.where(rec, dt, h*fac), dt)
        c = (t_new, jnp.where(accept, y_new, y), dt_new, jnp.where(accept, k7, k1), j+rec.astype(j.dtype))
        return c, (y_new, rec)
    return jax.lax.scan(body, carry, xs=None, length=L_CHUNK)


run_chunk = jax.jit(jax.vmap(landing_chunk))
init = jax.jit(jax.vmap(lambda w, dt: (jnp.asarray(0.0), w, dt, deriv(w), jnp.asarray(0))))


def landing_batch(w0, targets, n_valid, dt_init, atol):
    """States at all targets (B, M, 6) and the iteration count, running chunks until every orbit is done."""
    carry = init(jnp.asarray(w0), jnp.asarray(dt_init))
    tg, nvj, at = jnp.asarray(targets), jnp.asarray(n_valid), jnp.asarray(atol)
    out = np.zeros(targets.shape+(6,))
    filled = np.zeros(len(w0), np.int64)
    it = 0
    while True:
        carry, (ys, rec) = run_chunk(carry, tg, nvj, at)
        ys, rec = np.asarray(ys), np.asarray(rec)
        it += L_CHUNK
        for i in np.flatnonzero(rec.any(1)):
            got = ys[i, rec[i]]
            out[i, filled[i]:filled[i]+len(got)] = got
            filled[i] += len(got)
        if np.all(filled >= n_valid) or it >= MAX_ITER:
            return out, filled, it


def main(rtol32, N_max=4000, n_lim=None, seed=SEED):
    tag = f"rtol{rtol32:.0e}_N{N_max}"+(f"_n{n_lim}" if n_lim else "")
    prefix = "f64" if F64_RUN else "f32"
    out_tag = ("f64_" if F64_RUN else "")+tag+("" if seed == SEED else f"_seed{seed}")
    f32 = np.load(DATA/f"{prefix}_{tag}.npz")
    dts = np.load(DATA/f"{prefix}_{tag}_dts.npy").astype(np.float64)
    w0, T_orb, weight, d = load_ics()
    n = len(dts)
    w0, T_orb, weight = w0[:n], T_orb[:n], weight[:n]
    t_final = f32["diag_t_final"]
    E0 = energy_np(w0)
    r_sc = np.linalg.norm(w0[:, :3], axis=1)
    v_sc = np.sqrt(2*np.abs(E0))
    atol = 1e-13*np.column_stack((np.repeat(r_sc[:, None], 3, 1), np.repeat(v_sc[:, None], 3, 1)))
    xs = (np.arange(N_SUB)+0.5)/N_SUB
    T_start = np.concatenate((np.zeros((n, 1)), np.cumsum(dts, 1)[:, :-1]), 1)
    times = (T_start[:, :, None]+xs[None, None, :]*dts[:, :, None]).reshape(n, -1)
    wsamp = np.repeat(dts/N_SUB, N_SUB, axis=1)/t_final[:, None]
    nv = (wsamp > 0).sum(1)
    order = np.argsort(nv+350*f32["diag_periods"])          # batch orbits of similar cost together
    obs = Observables(seed)
    dE_ref = np.zeros(n)
    iters = np.zeros(n)
    t0 = time.time()
    for s in range(0, n, B):
        idx = order[s:s+B]
        k = len(idx)
        M = int(nv[idx].max())
        tg = np.zeros((B, M))
        for i, o in enumerate(idx):
            tv = times[o][wsamp[o] > 0]
            tg[i, :len(tv)], tg[i, len(tv):] = tv, tv[-1]
        pad = np.concatenate((idx, np.full(B-k, idx[-1])))
        tg[k:] = tg[k-1]
        out, j, it = landing_batch(w0[pad], tg, nv[pad], T_orb[pad]/100/50, atol[pad])
        out, j = out[:k], j[:k]
        if np.any(j < nv[idx]):
            print(f"WARNING: {np.sum(j < nv[idx])} orbits hit MAX_ITER", flush=True)
        states = np.zeros((k, N_max*N_SUB, 6))
        for i, o in enumerate(idx):
            states[i, wsamp[o] > 0] = out[i, :nv[o]]
        E = energy_np(states)
        dE_ref[idx] = np.where(wsamp[idx] > 0, np.abs(E/E0[idx, None]-1), 0).max(1)
        iters[idx] = it
        wlib = wsamp[idx]*weight[idx, None]
        for c in range(0, k, CHUNK):
            obs.add(states[c:c+CHUNK], wlib[c:c+CHUNK], idx[c:c+CHUNK])
        print(f"{s+k}/{n} orbits, {time.time()-t0:.0f} s (iterations {it})", flush=True)
    obs.save(DATA/f"ref_{out_tag}.npz", rtol_ref=RTOL_REF, diag_dE_max=dE_ref, diag_iters=iters)
    print(f"reference {out_tag}: max|dE/E| median {np.median(dE_ref):.1e}, p99 {np.percentile(dE_ref, 99):.1e}, "
          f"worst {dE_ref.max():.1e}; iterations per batch median {np.median(iters):.0f}, max {iters.max():.0f}; "
          f"{time.time()-t0:.0f} s")


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), int(a[2]) if len(a) > 2 else 4000, (int(a[3]) or None) if len(a) > 3 else None,
         int(a[4]) if len(a) > 4 else SEED)
