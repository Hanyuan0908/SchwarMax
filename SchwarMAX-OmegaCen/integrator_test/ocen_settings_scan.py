#!/usr/bin/env python3
"""omega Cen (2e4 Msun BH) settings for the new integrator: which rtol and N_max?

Package-compatible settings: scalar atol = dt_min = 1e-14, dt_max = 3e-3 Gyr, T_orb = T_circ(E) per orbit
(dt_init = T_orb/100), Omega = 0. 158 orbits from the DF at 0.002-50 pc, including the fastest stars near the BH.
Per setting: force evaluations per orbit, circular periods completed (median and 10th percentile: in lockstep
N_max must cover the most eccentric orbits), max |dE/E| (median, p90, worst, fraction <= 1e-4), validity.

Usage: python ocen_settings_scan.py     Writes results/ocen_settings_scan.json.
"""
import json
import sys

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

import compare_dopri5_package as C  # noqa: E402
sys.path.insert(0, str(C.WS))
from ej_conservation import run  # noqa: E402

w0, acc, pot, T_orb, _, _ = C.case_B()
fast = C.np.asarray(__import__("test_integrator").REF["kind"]) == "fast"
out = {}
for rtol in (1e-7, 2e-7, 5e-7, 1e-6):
    for N in (3000, 4000, 5000, 6000):
        r = run("new", w0, acc, pot, 0.0, T_orb, N, rtol, 1e-14, 1e-14, 3e-3)
        m = r["max_rel"]
        v = dict(forces=6*N, periods_median=float(np.median(r["periods"])), periods_p10=float(np.percentile(r["periods"], 10)),
                 periods_min=float(r["periods"].min()), dE_median=float(np.median(m)), dE_p90=float(np.percentile(m, 90)),
                 dE_max=float(m.max()), frac_le_1e4=float(np.mean(m <= 1e-4)), fast_frac_le_1e4=float(np.mean(m[fast] <= 1e-4)),
                 valid=float(r["valid"].mean()), samples_median=float(np.median(r["samples"])))
        out[f"rtol {rtol:.0e}, N {N}"] = v
        print(f"rtol {rtol:.0e} N {N}: forces {v['forces']:6d} | periods median {v['periods_median']:5.1f} p10 {v['periods_p10']:5.1f} min "
              f"{v['periods_min']:4.1f} | max|dE/E| median {v['dE_median']:.1e} p90 {v['dE_p90']:.1e} worst {v['dE_max']:.1e} | "
              f"<=1e-4 all {v['frac_le_1e4']:.0%} fast {v['fast_frac_le_1e4']:.0%} | valid {v['valid']:.0%}", flush=True)
(C.WS/"results"/"ocen_settings_scan.json").write_text(json.dumps(out, indent=1))
