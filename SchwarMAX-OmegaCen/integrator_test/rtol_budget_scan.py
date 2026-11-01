#!/usr/bin/env python3
"""Which DOPRI5 rtol completes ~2x the production number of periods with fewer force evaluations?

Production (BS2(3), rtol 1e-4, atol 1e-7, 5000 steps) costs 15,000 force evaluations per orbit. The new
integrator gets the same budget or less: 2500 or 2000 steps of 6 evaluations. Measured per rtol, on the two
cases of ej_conservation.py: periods completed, Jacobi-energy drift, accepted steps and weighted samples
(n_sub = 4).

Usage: python rtol_budget_scan.py     Writes results/rtol_budget_scan.json.
"""
import json
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import compare_dopri5_package as C  # noqa: E402
sys.path.insert(0, str(C.WS))
from ej_conservation import run, stats  # noqa: E402
from utils import estimate_orbital_timescale  # noqa: E402

w0A = C.ics_A()
T_A = estimate_orbital_timescale(jnp.hypot(w0A[:, 0], w0A[:, 1]), lambda x, y, z: C.pot_A(x, y, z), (), 0.0)
w0B, accB, potB, T_B, _, _ = C.case_B()
cases = {"A_bar_Omega40": (w0A, C.acc_A, C.pot_A, C.OMEGA_A, T_A, 1e-12, 1e-12, 0.3),
         "B_omegaCen_BH": (w0B, accB, potB, 0.0, T_B, 1e-14, 1e-14, 3e-3)}
out = {}
for cname, (w0, acc, pot, Om, T_orb, atol, dtmin, dtmax) in cases.items():
    print("==", cname, flush=True)
    out[cname] = {}
    if cname.startswith("A"):
        r = run("old", w0, acc, pot, Om, T_orb, 5000, 1e-4, 1e-7, 1e-5, 0.3)
        out[cname]["production BS23 rtol 1e-4, 5000 steps"] = dict(
            forces=15000, periods=stats(r["periods"]), p10_periods=float(np.percentile(r["periods"], 10)),
            max_dEJ=stats(r["max_rel"]), samples=stats(r["samples"]), valid=float(r["valid"].mean()))
    for N in (2500, 2000):
        for rtol in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4):
            r = run("new", w0, acc, pot, Om, T_orb, N, rtol, atol, dtmin, dtmax)
            out[cname][f"DOPRI5 rtol {rtol:.0e}, {N} steps"] = dict(
                forces=6*N, periods=stats(r["periods"]), p10_periods=float(np.percentile(r["periods"], 10)),
                max_dEJ=stats(r["max_rel"]), samples=stats(r["samples"]), valid=float(r["valid"].mean()))
    for k, v in out[cname].items():
        print(f"  {k:40s} forces {v['forces']:6d} | periods median {v['periods']['median']:6.1f} (10%: {v['p10_periods']:5.1f}) | "
              f"max|dEJ/EJ| median {v['max_dEJ']['median']:.1e} p90 {v['max_dEJ']['p90']:.1e} worst {v['max_dEJ']['max']:.1e} | "
              f"samples {v['samples']['median']:6.0f} | valid {v['valid']:.0%}", flush=True)
(C.WS/"results"/"rtol_budget_scan.json").write_text(json.dumps(out, indent=1))
