#!/usr/bin/env python3
"""Jacobi-energy conservation, samples per orbit and periods completed: old BS2(3) vs new Dormand-Prince 5(4).

The package's chunked integrators return library sums, not trajectories, so the same steps are run with the
trajectory versions in cluster_integrator.py:
  - integrate_bs23_scaled_traj is bit-identical to the package's BS2(3) step;
  - integrate_dopri5_scaled_traj uses the same tableau as integrate_adaptive_barred_chunked_dopri5, with
    floating-point operations in a different order.
Each is given the settings of compare_dopri5_package.py (scalar atol broadcast to the 6 components).

Cases as in compare_dopri5_package.py: (A) rotating barred galaxy, Omega = 40/Gyr; (B) omega Cen with a
2e4 Msun BH, Omega = 0 (E_J = E).
Per orbit:
  - max |E_J(t)/E_J(0) - 1| over the accepted states, and the final value (the package's validity test uses
    the final value < 0.1);
  - accepted steps;
  - weighted samples: accepted steps x n_sub, before the 4 symmetry images;
  - periods completed: t_final / T_orb, with the T_orb used for dt_init and T_total.

Usage: python ej_conservation.py     Writes results/ej_conservation.json.
"""
from __future__ import annotations

import json
import time
from functools import partial

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import sys  # noqa: E402
import compare_dopri5_package as C  # noqa: E402  (potentials, ICs, case B set-up)
sys.path.insert(0, str(C.WS))
from cluster_integrator import integrate_bs23_scaled_traj, integrate_dopri5_scaled_traj  # noqa: E402
from utils import estimate_orbital_timescale  # noqa: E402

N_SUB = 4


def run(scheme, w0, acc, pot, Omega, T_orb, N, rtol, atol, dt_min, dt_max):
    fn = integrate_bs23_scaled_traj if scheme == "old" else integrate_dopri5_scaled_traj
    f = partial(fn, acc_fn=acc, N_max=N, rtol=rtol, Omega=Omega)
    go = jax.jit(jax.vmap(lambda w, d: f(w, dt_init=d, atol_vec=atol*jnp.ones(6), dt_min=dt_min, dt_max=dt_max)))
    jax.block_until_ready(go(w0, T_orb/100))
    t0 = time.perf_counter()
    traj, dts, t_final, n_acc = jax.block_until_ready(go(w0, T_orb/100))
    wall = time.perf_counter()-t0
    traj, dts = np.asarray(traj), np.asarray(dts)

    potv = jax.jit(jnp.vectorize(pot))          # the package's NFW potential takes one point at a time

    def EJ(s):
        s = jnp.asarray(s)
        x, y, z, vx, vy, vz = (s[..., i] for i in range(6))
        return np.asarray(potv(x, y, z)+0.5*(vx*vx+vy*vy+vz*vz)-Omega*(x*vy-y*vx))
    EJ0 = EJ(np.asarray(w0))
    EJt = EJ(traj)
    acc_mask = dts > 0
    rel = np.abs(EJt/EJ0[:, None]-1)
    max_rel = np.where(acc_mask, rel, 0).max(1)
    final_rel = rel[:, -1]
    n_acc = np.asarray(n_acc)
    periods = np.asarray(t_final)/np.asarray(T_orb)
    samples = n_acc*(N_SUB if scheme == "new" else 1)
    valid = (final_rel < 0.1) & (np.asarray(t_final) > 5*np.asarray(T_orb))
    return dict(max_rel=max_rel, final_rel=final_rel, n_acc=n_acc, samples=samples, periods=periods,
                valid=valid, wall=wall, N=N)


def stats(x):
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(np.max(x)))


def main():
    w0A = C.ics_A()
    T_A = estimate_orbital_timescale(jnp.hypot(w0A[:, 0], w0A[:, 1]), lambda x, y, z: C.pot_A(x, y, z), (), 0.0)
    w0B, accB, potB, T_B, _, _ = C.case_B()
    cases = {
        "A_bar_Omega40": (w0A, C.acc_A, C.pot_A, C.OMEGA_A, T_A, 1e-12, 1e-12, 0.3),
        "B_omegaCen_BH": (w0B, accB, potB, 0.0, T_B, 1e-14, 1e-14, 3e-3),
    }
    runs = [  # name, scheme, N_max, rtol, production settings?
        ("old_prod  (BS23 rtol 1e-4, 5000 steps; build_model_acc settings)", "old", 5000, 1e-4, True),
        ("old_ref   (BS23 rtol 1e-7, 30000 steps)", "old", 30000, 1e-7, False),
        ("new_1e-6  (DOPRI5 rtol 1e-6, 2000 steps)", "new", 2000, 1e-6, False),
        ("new_1e-7  (DOPRI5 rtol 1e-7, 3000 steps)", "new", 3000, 1e-7, False),
        ("new_1e-9  (DOPRI5 rtol 1e-9, 6000 steps)", "new", 6000, 1e-9, False),
    ]
    out = {}
    for cname, (w0, acc, pot, Om, T_orb, atol, dtmin, dtmax) in cases.items():
        out[cname] = {}
        print("==", cname)
        for name, scheme, N, rtol, prod in runs:
            if prod:
                r = run(scheme, w0, acc, pot, Om, T_orb, N, 1e-4, 1e-7, 1e-5, 0.3)
            else:
                r = run(scheme, w0, acc, pot, Om, T_orb, N, rtol, atol, dtmin, dtmax)
            forces_per_step = 3 if scheme == "old" else 6
            out[cname][name] = dict(
                N_max=N, force_evals_per_orbit=N*forces_per_step, wall_s=r["wall"], valid_frac=float(r["valid"].mean()),
                max_dEJ=stats(r["max_rel"]), final_dEJ=stats(r["final_rel"]), accepted_steps=stats(r["n_acc"]),
                samples=stats(r["samples"]), periods=stats(r["periods"]))
            o = out[cname][name]
            print(f"  {name:62s} forces {o['force_evals_per_orbit']:6d} | valid {o['valid_frac']:4.0%} | max|dEJ/EJ| median "
                  f"{o['max_dEJ']['median']:.1e} p90 {o['max_dEJ']['p90']:.1e} worst {o['max_dEJ']['max']:.1e} | accepted "
                  f"{o['accepted_steps']['median']:6.0f} | samples {o['samples']['median']:6.0f} | periods median "
                  f"{o['periods']['median']:5.1f} (10%: {np.percentile(r['periods'], 10):5.1f}) | wall {o['wall_s']:.2f}s",
                  flush=True)
    (C.WS/"results"/"ej_conservation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
