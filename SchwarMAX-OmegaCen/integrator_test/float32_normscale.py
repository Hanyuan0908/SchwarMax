#!/usr/bin/env python3
"""float32: Dormand-Prince 5(4) with radius/speed error scaling (+- compensated summation) vs component scaling.

Same cases, float32 integration and float64 energy measurement as float32_check.py.
Usage: python float32_normscale.py     Writes results/float32_normscale.json.
"""
import json
from functools import partial

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import float32_check as F  # noqa: E402
from cluster_integrator import integrate_dopri5_normscale_traj  # noqa: E402


def run_ns(w0, acc, phi_np, Omega, Torb, N, rtol, kahan, atol=0.0, dt_min=1e-14, dt_max=0.3):
    f = partial(integrate_dopri5_normscale_traj, acc_fn=acc, N_max=N, rtol=rtol, Omega=Omega, kahan=kahan)
    go = jax.jit(jax.vmap(lambda w, d: f(w, dt_init=d, atol=atol, dt_min=dt_min, dt_max=dt_max)))
    traj, dts, t_final, n_acc = go(jnp.asarray(w0, jnp.float32), jnp.asarray(Torb/100, jnp.float32))
    traj, dts = np.asarray(traj, np.float64), np.asarray(dts)

    def EJ(s):
        x, y, z, vx, vy, vz = (s[..., i] for i in range(6))
        return phi_np(x, y, z)+0.5*(vx*vx+vy*vy+vz*vz)-Omega*(x*vy-y*vx)
    E0 = EJ(np.asarray(w0, np.float32).astype(np.float64))
    rel = np.abs(EJ(traj)/E0[:, None]-1)
    return dict(max_rel=np.where(dts > 0, rel, 0).max(1), periods=np.asarray(t_final, np.float64)/Torb,
                n_acc=np.asarray(n_acc), stuck=float(np.mean(np.asarray(n_acc) < 10)))


res = {}
wA, TA = F.ics_A()
for kahan in (False, True):
    for rtol, N in ((2e-5, 1800), (1e-5, 1800)):
        res[f"A normscale{'+Kahan' if kahan else ''} rtol {rtol:.0e}, {N}"] = F.summary(
            run_ns(wA, F.acc_A, F.phiA_np, F.OMEGA, TA, N, rtol, kahan, atol=0.0, dt_min=1e-5, dt_max=0.3))
wB, TB = F.ics_B()
fast = F.REF["kind"] == "fast"
for kahan in (False, True):
    for rtol in (1e-6, 3e-7, 1e-7):
        res[f"B normscale{'+Kahan' if kahan else ''} rtol {rtol:.0e}, 4000"] = F.summary(
            run_ns(wB, F.acc_B, F.phiB_np, 0.0, TB, 4000, rtol, kahan, atol=0.0, dt_min=1e-14, dt_max=3e-3), fast)
for k, v in res.items():
    print(f"{k:38s} periods {v['periods_median']:5.1f} (p10 {v['periods_p10']:5.1f}) | max|dE/E| median {v['dE_median']:.1e} "
          f"p90 {v['dE_p90']:.1e} worst {v['dE_max']:.1e} | <=1e-4 {v['frac_le_1e4']:.0%} <=1e-3 {v['frac_le_1e3']:.0%}"
          + (f" fast<=1e-4 {v['fast_frac_le_1e4']:.0%}" if "fast_frac_le_1e4" in v else "") + f" | stuck {v['stuck']:.0%}")
(F.WS/"results"/"float32_normscale.json").write_text(json.dumps(res, indent=1))
