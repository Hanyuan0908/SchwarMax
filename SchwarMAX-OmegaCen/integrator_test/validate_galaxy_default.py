#!/usr/bin/env python3
"""Validate the recommended galaxy-scale setting of the new integrators through the package code paths.

Setting: Dormand-Prince 5(4), rtol 2e-5, N_max 1800, chunk_size 600, n_sub 4, with the builders' production
atol 1e-7, dt_min 1e-5, dt_max 0.3. Rotating-bar test galaxy of compare_dopri5_package.py (300 orbits,
Omega 40/Gyr). Both package paths:
  regular grid  integrate_adaptive_barred_chunked(_dopri5)
  Fourier rings integrate_adaptive_barred_chunked_fourier(_dopri5)   (mmax 6, 10 x 6 rings: 420 coefficients)
Runs per path: old_ref (BS2(3) rtol 1e-7, 30000 steps), old_half (15000 steps: the floor from integrating a
different length of time), old_prod (BS2(3) rtol 1e-4, 5000 steps: today's builder setting), new_default.
Library outputs are compared with old_ref per orbit and summed over orbits (compare_dopri5_package.compare).
Jacobi-energy drift of the same steps comes from the trajectory versions (ej_conservation.run).

Usage: python validate_galaxy_default.py     Writes results/validate_galaxy_default.json.
"""
import json
import sys
import time
from functools import partial

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import compare_dopri5_package as C  # noqa: E402
sys.path.insert(0, str(C.WS))
from ej_conservation import run as run_traj, stats  # noqa: E402
from integrates import (integrate_adaptive_barred_chunked, integrate_adaptive_barred_chunked_dopri5,  # noqa: E402
                        integrate_adaptive_barred_chunked_fourier, integrate_adaptive_barred_chunked_fourier_dopri5)
from utils import estimate_orbital_timescale, makeRotationMatrix  # noqa: E402

OUTS = C.OUTS
PROD = dict(atol=1e-7, dt_min=1e-5, dt_max=0.3)


def run_pkg(fn, w0, T_orb, N, rtol, chunk, fourier, extra):
    nX = nY = 40
    nV = nX*nY
    kw = dict(acc_fn=C.acc_A, pot_fn=C.pot_A, N_max=N, Omega=C.OMEGA_A, rtol=rtol, num_Vbin=nV,
              bin_mapping=jnp.arange(nV, dtype=jnp.int32), num_per_bin=jnp.ones(nV, dtype=jnp.int32),
              Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]), XY_minmax=jnp.array([[-10., 10.], [-10., 10.]]),
              nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([nX, nY]), v0=jnp.zeros(nV), s=jnp.ones(nV)*150.,
              rotation_matrix=makeRotationMatrix(25., 65., 45.), chunk_size=chunk, **PROD, **extra)
    kw["num_segments_Rzphi"] = 10*6*(1+2*3) if fourier else 360
    if fourier:
        kw.update(mmax=6, nR_f=10, nZ_f=6)
    f = partial(fn, **kw)
    go = jax.jit(jax.vmap(lambda w, Tt, d: f(w, T_total=Tt, dt_init=d)))
    args = (w0, 50*T_orb, T_orb/100)
    jax.block_until_ready(go(*args))
    best = np.inf
    for _ in range(2):
        t0 = time.perf_counter()
        out = jax.block_until_ready(go(*args))
        best = min(best, time.perf_counter()-t0)
    res = {k: np.asarray(v) for k, v in zip(OUTS, out[:7])}
    res.update(valid=np.asarray(out[7]) > 0.5, periods=np.asarray(out[9])/4/np.asarray(T_orb), wall=best)
    return res


def main():
    w0 = C.ics_A()
    T_orb = estimate_orbital_timescale(jnp.hypot(w0[:, 0], w0[:, 1]), lambda x, y, z: C.pot_A(x, y, z), (), 0.0)
    out = {}
    for path, (old, new, four) in {"regular": (integrate_adaptive_barred_chunked, integrate_adaptive_barred_chunked_dopri5, False),
                                   "fourier": (integrate_adaptive_barred_chunked_fourier, integrate_adaptive_barred_chunked_fourier_dopri5, True)}.items():
        res = {"old_ref": run_pkg(old, w0, T_orb, 30000, 1e-7, 500, four, {}),
               "old_half": run_pkg(old, w0, T_orb, 15000, 1e-7, 500, four, {}),
               "old_prod": run_pkg(old, w0, T_orb, 5000, 1e-4, 500, four, {}),
               "new_default": run_pkg(new, w0, T_orb, 1800, 2e-5, 600, four, {"n_sub": 4})}
        out[path] = {k: C.compare(v, res["old_ref"]) for k, v in res.items() if k != "old_ref"}
        print("==", path, "path (reference: BS2(3) rtol 1e-7, 30000 steps; periods %.1f)" % np.median(res["old_ref"]["periods"]))
        for k, c in out[path].items():
            print(f"  {k:12s} valid {c['valid_frac']:4.0%} periods {c['median_periods']:5.1f} wall {c['wall_s']:5.2f}s | per orbit median "
                  + " ".join(f"{q} {c[q]['median']:.1e}" for q in OUTS))
            print(f"               summed over orbits " + " ".join(f"{q} {c[q]['summed']:.1e}" for q in OUTS)
                  + " | totals " + " ".join(f"{q} {c[q]['total_ratio']:.4f}" for q in ("Rzphi", "xy", "h0")), flush=True)
    ej = {}
    for name, scheme, N, rtol in (("old_prod", "old", 5000, 1e-4), ("new_default", "new", 1800, 2e-5)):
        r = run_traj(scheme, w0, C.acc_A, C.pot_A, C.OMEGA_A, T_orb, N, rtol, PROD["atol"], PROD["dt_min"], PROD["dt_max"])
        ej[name] = dict(force_evals=N*(3 if scheme == "old" else 6), max_dEJ=stats(r["max_rel"]), periods=stats(r["periods"]),
                        samples=stats(r["samples"]), accepted=stats(r["n_acc"]), valid=float(r["valid"].mean()))
        v = ej[name]
        print(f"E_J {name:12s} forces {v['force_evals']} | periods {v['periods']['median']:.1f} | samples {v['samples']['median']:.0f} | "
              f"max|dEJ/EJ| median {v['max_dEJ']['median']:.1e} p90 {v['max_dEJ']['p90']:.1e} worst {v['max_dEJ']['max']:.1e} | valid {v['valid']:.0%}")
    out["E_J"] = ej
    (C.WS/"results"/"validate_galaxy_default.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
