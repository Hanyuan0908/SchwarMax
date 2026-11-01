#!/usr/bin/env python3
"""Step 1 of the library test: the orbit library as the GPU would build it, entirely in float32.

Integration: the package's Dormand-Prince 5(4) step with dense output (cluster_integrator.
integrate_dopri5_dense_traj, the same step, error norm and samples as integrates.*_chunked_dopri5), with
jax_enable_x64 off, component error scaling, N_max steps, 4 dense samples per step weighted dt/4, normalised
by t_final. Validity as the package: |E(end)/E(0) - 1| < 0.1 (float32 energies) and t_final > T_total/10 with
T_total = 50 T_orb; invalid orbits get zero weight, as the package zeroes them.
Settings for omega Cen: atol 1e-14, dt_min 1e-14, dt_max 3e-3 Gyr, dt_init = T_circ(E)/100.

The observables are projected and accumulated in float64 NumPy (common.Observables), so that the comparison
with the float64 reference (lib_reference.py) isolates the integration. Writes
data/library_test/f32_<tag>.npz (observables, per-orbit diagnostics) and f32_<tag>_dts.npy (the accepted
step sizes, from which the reference reconstructs the sample times).

Usage: python lib_float32.py RTOL [N_MAX [N_ORBITS (test)]] [--f64]
--f64 runs the identical integration in float64 (files f64_<tag>*), to separate precision from tolerance.
"""
import sys
import time
from functools import partial

import jax
X64 = "--f64" in sys.argv
if X64:
    sys.argv.remove("--f64")
jax.config.update("jax_enable_x64", X64)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from common import DATA, N_SUB, Observables, WS, energy_np, load_ics, make_jax_potential  # noqa: E402
sys.path.insert(0, str(WS))
from cluster_integrator import integrate_dopri5_dense_traj  # noqa: E402

B = 250              # orbits per compiled batch
CHUNK = 50           # orbits per projection call


def main(rtol, N_max=4000, n_lim=None):
    tag = f"rtol{rtol:.0e}_N{N_max}"+(f"_n{n_lim}" if n_lim else "")
    dtype, prefix = (jnp.float64, "f64") if X64 else (jnp.float32, "f32")
    acc, pot = make_jax_potential(jnp, dtype)
    w0, T_orb, weight, _ = load_ics()
    w0, T_orb, weight = w0[:n_lim], T_orb[:n_lim], weight[:n_lim]
    n = len(w0)
    f = partial(integrate_dopri5_dense_traj, acc_fn=acc, N_max=N_max, rtol=rtol, Omega=0.0, n_sub=N_SUB)
    atol = 1e-14*jnp.ones(6, dtype)

    @jax.jit
    def run(w, T):
        traj, dts, dense, t_final, n_acc = jax.vmap(lambda a, b: f(a, dt_init=b/100, atol_vec=atol, dt_min=1e-14,
                                                                   dt_max=3e-3))(w, T)
        E0 = jax.vmap(lambda s: pot(s[0], s[1], s[2])+0.5*jnp.sum(s[3:]**2))(w)
        E1 = jax.vmap(lambda s: pot(s[0], s[1], s[2])+0.5*jnp.sum(s[3:]**2))(traj[:, -1])
        valid = (jnp.abs(E1/E0-1) < 0.1) & (t_final > 50*T/10)
        return dts, dense, t_final, n_acc, valid

    obs = Observables()
    dts_all = np.zeros((n, N_max), np.float64 if X64 else np.float32)
    diag = {k: np.zeros(n) for k in ("t_final", "n_acc", "valid", "dE_max", "periods")}
    t0 = time.time()
    for s in range(0, n, B):
        idx = np.arange(s, min(s+B, n))
        pad = np.concatenate((idx, np.full(B-len(idx), idx[-1])))
        dts, dense, t_final, n_acc, valid = (np.asarray(a) for a in
                                             run(jnp.asarray(w0[pad], dtype), jnp.asarray(T_orb[pad], dtype)))
        k = len(idx)
        dts, dense, t_final, n_acc, valid = dts[:k], dense[:k], t_final[:k], n_acc[:k], valid[:k]
        assert dense.dtype == (np.float64 if X64 else np.float32)
        dts_all[idx] = dts
        wsamp = np.repeat(dts/N_SUB, N_SUB, axis=1).astype(np.float64)/t_final.astype(np.float64)[:, None]
        E = energy_np(dense.reshape(k, -1, 6))
        E0 = energy_np(w0[idx].astype(np.float64 if X64 else np.float32))
        dE = np.where(wsamp > 0, np.abs(E/E0[:, None]-1), 0).max(1)
        diag["t_final"][idx], diag["n_acc"][idx], diag["valid"][idx], diag["dE_max"][idx] = t_final, n_acc, valid, dE
        diag["periods"][idx] = t_final/T_orb[idx]
        wlib = wsamp*(weight[idx]*valid)[:, None]
        states = dense.reshape(k, -1, 6)
        for c in range(0, k, CHUNK):
            obs.add(states[c:c+CHUNK], wlib[c:c+CHUNK], idx[c:c+CHUNK])
        print(f"{idx[-1]+1}/{n} orbits, {time.time()-t0:.0f} s", flush=True)
    np.save(DATA/f"{prefix}_{tag}_dts.npy", dts_all)
    obs.save(DATA/f"{prefix}_{tag}.npz", rtol=rtol, N_max=N_max, **{f"diag_{k}": v for k, v in diag.items()})
    p, dE = diag["periods"], diag["dE_max"]
    print(f"{prefix} {tag}: valid {diag['valid'].mean():.4f}; periods median {np.median(p):.1f}, p10 {np.percentile(p, 10):.1f}, "
          f"min {p.min():.1f}; max|dE/E| median {np.median(dE):.1e}, p90 {np.percentile(dE, 90):.1e}, "
          f"p99 {np.percentile(dE, 99):.1e}, worst {dE.max():.1e}; <=1e-4 {np.mean(dE <= 1e-4):.0%}, "
          f"<=1e-3 {np.mean(dE <= 1e-3):.0%}; {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4000, int(sys.argv[3]) if len(sys.argv) > 3 else None)
