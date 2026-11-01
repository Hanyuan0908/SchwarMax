#!/usr/bin/env python3
"""Cost vs accuracy of the orbit integrator for omega Cen: which rtol keeps |dE/E| <= 1e-4, and at what cost?

Same potential and 158 orbits as test_integrator.py; per-orbit scaled settings (atol = 0.01 rtol x (R_c, v_c),
dt_min = 1e-8 T, dt_max = T, T = T_circ(E)). Two schemes:
  BS23    the package's Bogacki-Shampine RK2(3): 3 force evaluations per attempted step;
  DOPRI5  Dormand-Prince RK5(4) (cluster_integrator.integrate_dopri5_scaled_traj): 6 per attempted step.
Per orbit: force evaluations needed to reach 10, 20, 50 circular periods (attempted steps incl. rejections),
the largest |dE/E| up to then, and the error (L1) of the time-averaged radial distribution after 20 periods
binned two ways: step endpoints weighted by dt (as in the package), and 4 cubic-Hermite sub-samples per
step from the stored positions and velocities (no extra force evaluations).

Usage: python rtol_scan.py      Writes results/rtol_scan.json, figures/rtol_scan.png.
"""
from __future__ import annotations

import json
import time
from functools import partial

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import test_integrator as T  # noqa: E402  (potential, reference, helpers)
from cluster_integrator import (circular_period_from_energy, integrate_bs23_scaled_traj,  # noqa: E402
                                integrate_dopri5_scaled_traj)

SCHEMES = {"BS23": (integrate_bs23_scaled_traj, 3), "DOPRI5": (integrate_dopri5_scaled_traj, 6)}
CONFIGS = [("BS23", 1e-4, 12000), ("BS23", 3e-5, 16000), ("BS23", 1e-5, 25000), ("BS23", 3e-6, 35000),
           ("BS23", 1e-6, 50000), ("DOPRI5", 1e-5, 6000), ("DOPRI5", 1e-6, 8000), ("DOPRI5", 1e-7, 12000),
           ("DOPRI5", 1e-8, 18000)]
PERIODS = (10, 20, 50)
GROUPS = [("all", lambda: np.ones(len(T.REF["ic"]), bool)),
          ("BH-dominated r0<0.03 pc", lambda: T.REF["ic"][:, 0] < 0.03),
          ("0.03-3 pc", lambda: (T.REF["ic"][:, 0] >= 0.03) & (T.REF["ic"][:, 0] < 3)),
          ("3-50 pc", lambda: T.REF["ic"][:, 0] >= 3),
          ("fast stars", lambda: T.REF["kind"] == "fast")]


def hermite_subsample(t, x, v, k=4):
    """k cubic-Hermite points per step interval (positions and velocities at both ends); equal weights dt/k."""
    h = np.diff(t)[:, None]
    s = (np.arange(k)+0.5)/k
    h00, h10, h01, h11 = 2*s**3-3*s**2+1, s**3-2*s**2+s, -2*s**3+3*s**2, s**3-s**2
    xi = (h00[None, :, None]*x[:-1, None]+h10[None, :, None]*h[:, :, None]*v[:-1, None]
          + h01[None, :, None]*x[1:, None]+h11[None, :, None]*h[:, :, None]*v[1:, None])
    return np.linalg.norm(xi, axis=2).ravel(), np.repeat(np.diff(t)/k, k)


def l1(r, w, k):
    rp, ra = T.REF["r_peri"][k], T.REF["r_apo"][k]
    h = np.histogram(r, np.linspace(rp, ra, 31), weights=w)[0]/w.sum()
    return 0.5*(np.sum(np.abs(h-T.REF["hist_exact"][k]))+max(0., 1-h.sum()))


def run(scheme, rtol, N, w0, E0, Tc, Rc, vc):
    fn, evals = SCHEMES[scheme]
    atol = jnp.stack([0.01*rtol*Rc]*3+[0.01*rtol*vc]*3, axis=1)
    f = partial(fn, acc_fn=T.acc_fn, N_max=N, rtol=rtol)
    go = jax.jit(jax.vmap(lambda w, d, a, lo, hi: f(w, dt_init=d, atol_vec=a, dt_min=lo, dt_max=hi)))
    args = (w0, Tc/100, atol, 1e-8*Tc, Tc)
    jax.block_until_ready(go(*args))
    t0 = time.perf_counter()
    traj, dts, _, _ = jax.block_until_ready(go(*args))
    wall = time.perf_counter()-t0
    traj, dts = np.asarray(traj), np.asarray(dts)
    E = np.asarray(T.pot_fn(*jnp.asarray(traj[..., :3]).transpose(2, 0, 1)))+0.5*np.sum(traj[..., 3:]**2, 2)
    Tcn = np.asarray(Tc)
    n_orb = len(traj)
    out = {f"evals_{n}": np.full(n_orb, np.nan) for n in PERIODS}
    out.update({f"dE_{n}": np.full(n_orb, np.nan) for n in PERIODS})
    out.update(L1_binned_20=np.full(n_orb, np.nan), L1_sub4_20=np.full(n_orb, np.nan))
    for k in range(n_orb):
        t = np.cumsum(dts[k])
        dE = np.abs(E[k]/float(E0[k])-1)
        for n in PERIODS:
            i = np.searchsorted(t, n*Tcn[k])
            if i < N:
                out[f"evals_{n}"][k] = (i+1)*evals
                out[f"dE_{n}"][k] = dE[:i+1].max()
        i = np.searchsorted(t, 20*Tcn[k])
        if i < N:
            acc = dts[k, :i+1] > 0
            x = traj[k, :i+1][acc]
            r = np.linalg.norm(x[:, :3], axis=1)*1e3
            out["L1_binned_20"][k] = l1(r, dts[k, :i+1][acc], k)
            ta = np.concatenate(([0.], np.cumsum(dts[k, :i+1][acc])))
            xs = np.concatenate((np.asarray(w0[k])[None, :3], x[:, :3]))*1e3
            vs = np.concatenate((np.asarray(w0[k])[None, 3:], x[:, 3:]))*1e3
            rs, ws = hermite_subsample(ta, xs, vs)
            out["L1_sub4_20"][k] = l1(rs, ws, k)
    out["wall_s"] = wall
    return out


def main():
    ic = T.REF["ic"]
    w0 = jnp.asarray(np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*T.CV)))
    E0 = T.pot_fn(*w0[:, :3].T)+0.5*jnp.sum(w0[:, 3:]**2, 1)
    Tc, Rc, vc = circular_period_from_energy(E0, T.pot_r, T.dpot_r)
    res, summary = {}, {}
    for scheme, rtol, N in CONFIGS:
        key = f"{scheme} rtol={rtol:.0e}"
        o = run(scheme, rtol, N, w0, E0, Tc, Rc, vc)
        res[key] = o
        summary[key] = dict(scheme=scheme, rtol=rtol, N_max=N, wall_s=o["wall_s"], groups={})
        for g, sel in GROUPS:
            m = sel()
            summary[key]["groups"][g] = dict(
                evals_per_period=float(np.nanmedian(o["evals_20"][m]/20)),
                reached_50=float(np.mean(np.isfinite(o["evals_50"][m]))),
                dE_20_median=float(np.nanmedian(o["dE_20"][m])), dE_20_p90=float(np.nanpercentile(o["dE_20"][m], 90)),
                dE_50_median=float(np.nanmedian(o["dE_50"][m])) if np.any(np.isfinite(o["dE_50"][m])) else None,
                frac_dE20_below_1em4=float(np.nanmean(o["dE_20"][m] <= 1e-4)),
                L1_binned_20=float(np.nanmedian(o["L1_binned_20"][m])), L1_sub4_20=float(np.nanmedian(o["L1_sub4_20"][m])))
        a = summary[key]["groups"]["all"]
        print(f"{key:18s} evals/period {a['evals_per_period']:6.0f} | dE@20 median {a['dE_20_median']:.1e} p90 "
              f"{a['dE_20_p90']:.1e} | <=1e-4: {a['frac_dE20_below_1em4']:.0%} | L1@20 binned {a['L1_binned_20']:.3f} "
              f"sub4 {a['L1_sub4_20']:.3f} | wall {o['wall_s']:.2f}s", flush=True)
    (T.WS/"results"/"rtol_scan.json").write_text(json.dumps(summary, indent=1))
    plot(summary)


def plot(summary):
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
    cols = {"BS23": "#D55E00", "DOPRI5": "#0072B2"}
    for j, (g, ylab, key) in enumerate((("all", "median max |ΔE/E| after 20 periods", "dE_20_median"),
                                        ("fast stars", "median max |ΔE/E| after 20 periods", "dE_20_median"),
                                        ("all", "median L1 of radial distribution, 20 periods", None))):
        a = ax[j]
        for scheme in SCHEMES:
            ks = [k for k, v in summary.items() if v["scheme"] == scheme]
            x = [summary[k]["groups"][g]["evals_per_period"] for k in ks]
            if key:
                y = [summary[k]["groups"][g][key] for k in ks]
                a.plot(x, y, "o-", color=cols[scheme], label=scheme)
                for k, xi, yi in zip(ks, x, y):
                    a.annotate(f"{summary[k]['rtol']:.0e}", (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=8)
                a.axhline(1e-4, color="0.4", ls=":")
            else:
                for q, ls in (("L1_binned_20", "--"), ("L1_sub4_20", "-")):
                    y = [summary[k]["groups"][g][q] for k in ks]
                    a.plot(x, y, "o"+ls, color=cols[scheme],
                           label=f"{scheme}, {'endpoints weighted by dt' if q == 'L1_binned_20' else '4 Hermite sub-samples per step'}")
        a.set(xscale="log", yscale="log", xlabel="force evaluations per circular period (median)", ylabel=ylab,
              title=f"{g} orbits" if key else "time-averaged radial distribution (all orbits)")
        a.legend(fontsize=8, frameon=False)
    fig.suptitle("Integrator cost vs accuracy on the omega Cen potential with a 2×10⁴ Msun BH (labels: rtol)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(T.WS/"figures"/"rtol_scan.png", dpi=120)


if __name__ == "__main__":
    main()
