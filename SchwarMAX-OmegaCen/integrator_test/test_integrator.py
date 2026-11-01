#!/usr/bin/env python3
"""Is SchwarMAX's orbit integrator valid at globular-cluster scales? Benchmark against exact orbits and AGAMA.

Potential: omega Cen DF model with a 2e4 Msun black hole (see make_reference.py), interpolated in JAX
(cubic Hermite in ln r for the stars; analytic Plummer remnants and point-mass BH). 158 orbits from the
DF at 0.002-50 pc, including the fastest stars near the BH; circular periods from ~30 yr to ~15 Myr.

Configurations, all Bogacki-Shampine RK2(3) with rtol = 1e-4 and Omega = 0:
  A_production   integrates.integrate_adaptive_barred_withtraj with build_model_acc's settings: 5000 steps,
                 T_orb = utils.estimate_orbital_timescale(R0) (dR = 1e-3 kpc), T_total = 50 T_orb,
                 dt_init = T_orb/100, atol = 1e-7, dt_min = 1e-5 Gyr, dt_max = 0.3 Gyr
  B_shrunk       same function, every scale shrunk as for pc instead of kpc and 20 instead of 200 km/s
                 (length x1e-3, time x1e-2): dR = 1e-6 kpc, atol = 1e-10, dt_min = 1e-7, dt_max = 3e-3 Gyr
  B_nofloor      same function with the floors removed: dR = 1e-6, atol = 1e-14, dt_min = 1e-14, dt_max = 3e-3
  C_scaled       cluster_integrator.integrate_bs23_scaled_traj: T_orb = T_circ(E); atol per component
                 = 0.01 rtol x (R_c, v_c); dt_min = 1e-8 T_orb, dt_max = T_orb; 5000 steps
  C_scaled_20k   the same with 20000 steps
Each orbit is scored against exact values from the potential (make_reference.py):
  - validity as the package defines it (|dE/E| < 0.1 and t_final > T_total/10; invalid orbits are zeroed
    in the library), and the number of circular periods reached;
  - the largest |dE/E| along the orbit;
  - L1 distance (0 = identical, 1 = disjoint) of the time-weighted radial distribution from the exact one
    (dt/dr = 1/|v_r|, 30 bins between r_peri and r_apo); the AGAMA reference gives the finite-time floor;
  - the apsidal angle per radial period against the exact one (eccentric orbits, r_apo/r_peri > 1.2).

Usage: python test_integrator.py     Writes results/integrator_test.json, figures/integrator_test.png.
"""
from __future__ import annotations

import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS))
from constants import G as G_KPC, KMS_TO_KPCGYR  # noqa: E402
from integrates import integrate_adaptive_barred_withtraj  # noqa: E402
from utils import estimate_orbital_timescale  # noqa: E402
from cluster_integrator import circular_period_from_energy, integrate_bs23_scaled_traj  # noqa: E402

REF = np.load(WS/"data"/"integrator_test"/"reference.npz")
CV = KMS_TO_KPCGYR                       # km/s -> kpc/Gyr
PC2GYR = 1e-3/CV                         # 1 pc/(km/s) in Gyr
RTOL = 1e-4

# ---------------------------------------------------------------- potential (kpc, Gyr, Msun)
r_tab = jnp.asarray(REF["r_tab"]*1e-3)
U0, HU = float(np.log(r_tab[0])), float(np.log(r_tab[1]/r_tab[0]))
P_TAB = jnp.asarray(REF["phi_star_tab"]*CV**2)
DPDU_TAB = jnp.asarray(REF["dphi_star_tab"]*CV**2*1e3)*r_tab        # dPhi/d ln r
GM_REM, A_REM, GM_BH = G_KPC*float(REF["M_rem"]), float(REF["a_rem"])*1e-3, G_KPC*float(REF["M_bh"])
NT = len(r_tab)


def _star(r):
    s = (jnp.log(jnp.maximum(r, 1e-300))-U0)/HU
    i = jnp.clip(jnp.floor(s).astype(jnp.int32), 0, NT-2)
    t = jnp.clip(s-i, 0., 1.)
    p0, p1, m0, m1 = P_TAB[i], P_TAB[i+1], DPDU_TAB[i]*HU, DPDU_TAB[i+1]*HU
    t2, t3 = t*t, t*t*t
    phi = (2*t3-3*t2+1)*p0+(t3-2*t2+t)*m0+(-2*t3+3*t2)*p1+(t3-t2)*m1
    dphidt = (6*t2-6*t)*p0+(3*t2-4*t+1)*m0+(-6*t2+6*t)*p1+(3*t2-2*t)*m1
    return phi, dphidt/HU/r


def pot_r(r):
    return _star(r)[0]-GM_REM/jnp.sqrt(r*r+A_REM**2)-GM_BH/r


def dpot_r(r):
    return _star(r)[1]+GM_REM*r/(r*r+A_REM**2)**1.5+GM_BH/(r*r)


def pot_fn(x, y, z):
    return pot_r(jnp.sqrt(x*x+y*y+z*z))


def acc_fn(x, y, z):
    r = jnp.sqrt(x*x+y*y+z*z)+1e-300
    g = dpot_r(r)/r
    return -g*x, -g*y, -g*z


def check_potential():
    xyz = jnp.asarray(REF["check_xyz"]*1e-3)
    phi = np.asarray(pot_fn(*xyz.T))/CV**2
    a = np.stack([np.asarray(c) for c in acc_fn(*xyz.T)], 1)/(CV**2*1e3)
    f = REF["check_force"]
    return dict(max_rel_phi=float(np.max(np.abs(phi/REF["check_phi"]-1))),
                max_rel_force=float(np.max(np.linalg.norm(a-f, axis=1)/np.linalg.norm(f, axis=1))),
                median_rel_force=float(np.median(np.linalg.norm(a-f, axis=1)/np.linalg.norm(f, axis=1))))


# ---------------------------------------------------------------- runs
def run_package(w0, R0, N_max, dR, atol, dt_min, dt_max):
    T_orb = estimate_orbital_timescale(R0, pot_fn, (), 0.0, dR)
    f = partial(integrate_adaptive_barred_withtraj, acc_fn=acc_fn, pot_fn=pot_fn, N_max=N_max, Omega=0.0,
                atol=atol, rtol=RTOL, dt_min=dt_min, dt_max=dt_max)
    run = jax.jit(jax.vmap(lambda w, T, d: f(w, T_total=T, dt_init=d)))
    args = (w0, 50*T_orb, T_orb/100)
    jax.block_until_ready(run(*args))                    # compile
    t0 = time.perf_counter()
    out = jax.block_until_ready(run(*args))
    dt_wall = time.perf_counter()-t0
    traj = np.asarray(out[10]).copy()
    traj[..., 3:] *= CV                                   # o_traj velocities are in km/s
    dts = np.diff(np.asarray(out[11]), prepend=0., axis=1)
    # A rejected step leaves the state unchanged. Recovering dt from the cumulative time is not exact
    # (JAX's cumsum is not strictly sequential: zero increments come back as ~1e-19), so take acceptance
    # from the state itself.
    moved = np.any(np.diff(traj[..., :3], axis=1, prepend=np.asarray(w0)[:, None, :3]) != 0, axis=2)
    dts = np.where(moved, dts, 0.)
    return traj, dts, np.asarray(out[7]) > 0.5, np.asarray(50*T_orb), dt_wall


def run_scaled(w0, E0, N_max, rtol=RTOL):
    T_orb, Rc, vc = circular_period_from_energy(E0, pot_r, dpot_r)
    atol = jnp.stack([0.01*rtol*Rc]*3+[0.01*rtol*vc]*3, axis=1)
    f = partial(integrate_bs23_scaled_traj, acc_fn=acc_fn, N_max=N_max, rtol=rtol)
    run = jax.jit(jax.vmap(lambda w, d, a, lo, hi: f(w, dt_init=d, atol_vec=a, dt_min=lo, dt_max=hi)))
    args = (w0, T_orb/100, atol, 1e-8*T_orb, T_orb)
    jax.block_until_ready(run(*args))
    t0 = time.perf_counter()
    traj, dts, t_final, _ = jax.block_until_ready(run(*args))
    dt_wall = time.perf_counter()-t0
    traj, dts = np.asarray(traj), np.asarray(dts)
    E_end = np.asarray(pot_fn(*traj[:, -1, :3].T))+0.5*np.sum(traj[:, -1, 3:]**2, 1)
    valid = (np.abs(E_end/np.asarray(E0)-1) < 0.1) & (np.asarray(t_final) > 50*np.asarray(T_orb)/10)
    return traj, dts, valid, np.asarray(50*T_orb), dt_wall


# ---------------------------------------------------------------- scoring
def in_plane_angle(xyz, x0, v0):
    e1 = x0/np.linalg.norm(x0)
    Lv = np.cross(x0, v0)
    e2 = np.cross(Lv, x0)
    e2 /= np.linalg.norm(e2)
    return np.unwrap(np.arctan2(xyz@e2, xyz@e1))


def apsidal(r, psi, rp, ra):
    """Mean in-plane angle advance between pericentres; only minima within 25% of (r_apo - r_peri) of the
    true pericentre count, so floating-point wiggles during tiny steps cannot pose as pericentres."""
    i = np.flatnonzero((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]) & (r[1:-1] < rp+0.25*(ra-rp)))+1
    return (psi[i[-1]]-psi[i[0]])/(len(i)-1) if len(i) >= 3 else np.nan


def dense_r(x0, t, x, v, n=20000):
    """|x(t)| on a uniform time grid by cubic Hermite interpolation between accepted steps (x and v at both ends)."""
    tt = np.linspace(0, t[-1], n)
    j = np.clip(np.searchsorted(t, tt, side="right")-1, 0, len(t)-2)
    h = (t[j+1]-t[j])[:, None]
    s = ((tt-t[j])[:, None]/h)
    h00, h10, h01, h11 = 2*s**3-3*s**2+1, s**3-2*s**2+s, -2*s**3+3*s**2, s**3-s**2
    xi = h00*x[j]+h10*h*v[j]+h01*x[j+1]+h11*h*v[j+1]
    return np.linalg.norm(xi, axis=1)


def score(traj_kpc, dts, w0, E0):
    """traj in kpc and kpc/Gyr; dts in Gyr (0 = rejected step)."""
    n = len(traj_kpc)
    out = dict(dE=np.full(n, np.nan), t_final=np.zeros(n), L1=np.full(n, np.nan), L1_dense=np.full(n, np.nan),
               aps_err_deg=np.full(n, np.nan), steps=np.zeros(n))
    for k in range(n):
        acc = dts[k] > 0
        if acc.sum() < 10:
            continue
        x, w = traj_kpc[k, acc], dts[k, acc]
        r_pc = np.linalg.norm(x[:, :3], axis=1)*1e3
        E = np.asarray(pot_fn(*jnp.asarray(x[:, :3]).T))+0.5*np.sum(x[:, 3:]**2, 1)
        out["dE"][k] = np.max(np.abs(E/E0[k]-1))
        out["t_final"][k] = w.sum()
        rp, ra = REF["r_peri"][k], REF["r_apo"][k]
        edges = np.linspace(rp, ra, 31)
        h = np.histogram(r_pc, edges, weights=w)[0]/w.sum()
        out["L1"][k] = 0.5*(np.sum(np.abs(h-REF["hist_exact"][k]))+max(0., 1-h.sum()))
        out["steps"][k] = acc.sum()
        t = np.concatenate(([0.], np.cumsum(w)))
        xs = np.concatenate((w0[k][None, :3], x[:, :3]))*1e3
        vs = np.concatenate((w0[k][None, 3:], x[:, 3:]))*1e3            # pc per Gyr, consistent with t in Gyr
        rd = dense_r(None, t, xs, vs)
        hd = np.histogram(rd, edges)[0]/len(rd)
        out["L1_dense"][k] = 0.5*(np.sum(np.abs(hd-REF["hist_exact"][k]))+max(0., 1-hd.sum()))
        if ra/rp > 1.2:
            psi = in_plane_angle(x[:, :3]*1e3, REF["ic"][k, :3], REF["ic"][k, 3:])
            out["aps_err_deg"][k] = np.degrees(apsidal(r_pc, psi, rp, ra)-REF["dpsi_aps"][k])
    return out


def score_agama():
    traj = REF["traj_agama"].astype(float)
    n = len(traj)
    L1, aps = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        r = np.linalg.norm(traj[k, :, :3], axis=1)
        rp, ra = REF["r_peri"][k], REF["r_apo"][k]
        h = np.histogram(r, np.linspace(rp, ra, 31))[0]/len(r)
        L1[k] = 0.5*(np.sum(np.abs(h-REF["hist_exact"][k]))+max(0., 1-h.sum()))
        if ra/rp > 1.2:
            aps[k] = np.degrees(apsidal(r, in_plane_angle(traj[k, :, :3], REF["ic"][k, :3], REF["ic"][k, 3:]), rp, ra)
                                - REF["dpsi_aps"][k])
    return dict(L1=L1, L1_dense=L1, steps=np.full(n, np.nan), aps_err_deg=aps, dE=REF["dE_agama"], valid=np.ones(n, bool),
                periods=np.full(n, 50.), wall_s=float(REF["t_agama_s"]))


def main():
    pc = check_potential()
    print("interpolated potential vs AGAMA:", pc, flush=True)
    ic = REF["ic"]
    w0 = jnp.asarray(np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*CV)))
    R0 = jnp.asarray(ic[:, 0]*1e-3)
    E0 = pot_fn(*w0[:, :3].T)+0.5*jnp.sum(w0[:, 3:]**2, 1)
    Tc_gyr = REF["T_circ"]*PC2GYR
    configs = {
        "A_production": lambda: run_package(w0, R0, 5000, 1e-3, 1e-7, 1e-5, 0.3),
        "B_shrunk": lambda: run_package(w0, R0, 5000, 1e-6, 1e-10, 1e-7, 3e-3),
        "B_nofloor": lambda: run_package(w0, R0, 5000, 1e-6, 1e-14, 1e-14, 3e-3),
        "C_scaled": lambda: run_scaled(w0, E0, 5000),
        "C_scaled_20k": lambda: run_scaled(w0, E0, 20000),
        "C_rtol1e-5": lambda: run_scaled(w0, E0, 5000, 1e-5),
        "C_rtol1e-6": lambda: run_scaled(w0, E0, 5000, 1e-6),
        "C_rtol1e-6_20k": lambda: run_scaled(w0, E0, 20000, 1e-6),
    }
    res = {"AGAMA": score_agama()}
    for name, fn in configs.items():
        traj, dts, valid, T_total, wall = fn()
        s = score(traj, dts, np.asarray(w0), np.asarray(E0))
        s.update(valid=valid, periods=s["t_final"]/Tc_gyr, wall_s=wall, T_total_over_Tcirc=T_total/Tc_gyr)
        res[name] = s
        print(f"{name:13s} wall {wall:6.2f} s | valid {valid.mean():.0%} | median |dE/E| {np.nanmedian(s['dE']):.1e} | "
              f"median L1 {np.nanmedian(s['L1']):.3f} dense {np.nanmedian(s['L1_dense']):.3f} | periods {np.nanmedian(s['periods']):.0f} | median |aps err| {np.nanmedian(np.abs(s['aps_err_deg'])):.2f} deg",
              flush=True)
    summary = summarise(res, pc)
    (WS/"results").mkdir(exist_ok=True)
    (WS/"results"/"integrator_test.json").write_text(json.dumps(summary, indent=1))
    plot(res)


GROUPS = [("r0 < 0.03 pc (BH-dominated)", lambda: REF["ic"][:, 0] < 0.03),
          ("0.03-0.3 pc", lambda: (REF["ic"][:, 0] >= 0.03) & (REF["ic"][:, 0] < 0.3)),
          ("0.3-3 pc", lambda: (REF["ic"][:, 0] >= 0.3) & (REF["ic"][:, 0] < 3)),
          ("3-50 pc", lambda: REF["ic"][:, 0] >= 3),
          ("fast stars (0.005-0.2 pc)", lambda: REF["kind"] == "fast")]


def summarise(res, pc):
    out = dict(potential_check=pc, n_orbits=int(len(REF["ic"])), configs={})
    for name, s in res.items():
        c = dict(wall_s=s["wall_s"], groups={})
        for g, sel in GROUPS:
            m = sel()
            c["groups"][g] = dict(
                n=int(m.sum()), valid_frac=float(np.mean(s["valid"][m])),
                median_periods=float(np.nanmedian(s["periods"][m])),
                median_dE=float(np.nanmedian(s["dE"][m])), max_dE=float(np.nanmax(s["dE"][m])),
                median_L1=float(np.nanmedian(s["L1"][m])), p90_L1=float(np.nanpercentile(s["L1"][m], 90)),
                median_L1_dense=float(np.nanmedian(s["L1_dense"][m])),
                median_steps_per_period=float(np.nanmedian(s["steps"][m]/np.maximum(s["periods"][m], 1e-9))) if name != "AGAMA" else None,
                median_abs_aps_err_deg=float(np.nanmedian(np.abs(s["aps_err_deg"][m]))) if np.any(np.isfinite(s["aps_err_deg"][m])) else None)
        out["configs"][name] = c
    return out


def plot(res):
    styles = {"AGAMA": ("k", "o"), "A_production": ("#D55E00", "x"), "B_shrunk": ("#E69F00", "^"),
              "B_nofloor": ("#CC79A7", "v"), "C_scaled": ("#56B4E9", "s"), "C_scaled_20k": ("#0072B2", "s"),
              "C_rtol1e-5": ("#009E73", "D"), "C_rtol1e-6": ("#7B3294", "P"), "C_rtol1e-6_20k": ("#3B0F70", "*")}
    r0 = REF["ic"][:, 0]
    fig, ax = plt.subplots(2, 3, figsize=(21, 11))
    panels = [("valid_periods", "circular periods integrated (open: invalid, zeroed in the library)"),
              ("dE", "max |ΔE/E| along the orbit"),
              ("steps_per_period", "accepted steps per circular period"),
              ("L1", "L1 of the radial distribution, step endpoints weighted by dt (as binned)"),
              ("L1_dense", "L1 of the radial distribution, Hermite-interpolated between steps"),
              ("aps_err_deg", "|apsidal angle error| per radial period [deg]")]
    for a, (key, title) in zip(ax.ravel(), panels):
        for name, s in res.items():
            col, mk = styles[name]
            if key == "valid_periods":
                y = s["periods"]
                a.scatter(r0[s["valid"]], y[s["valid"]], s=12, color=col, marker=mk, label=name)
                a.scatter(r0[~s["valid"]], y[~s["valid"]], s=12, facecolors="none", edgecolors=col, marker="o")
            elif key == "steps_per_period":
                if name == "AGAMA":
                    continue
                a.scatter(r0, s["steps"]/np.maximum(s["periods"], 1e-9), s=12, color=col, marker=mk, label=name)
            else:
                y = np.abs(s[key]) if key == "aps_err_deg" else s[key]
                a.scatter(r0, y, s=12, color=col, marker=mk, label=name, alpha=0.8)
        a.set(xscale="log", yscale="log", xlabel="starting radius [pc]")
        a.set_title(title, fontsize=10)
        if key == "valid_periods":
            a.axhline(50, color="0.5", ls=":", lw=1)
        a.axvspan(1e-3, 0.03, color="0.93", zorder=0)
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    fig.suptitle("SchwarMAX orbit integrator on the omega Cen potential with a 2×10⁴ Msun BH: 158 orbits; "
                 "5000 steps unless stated (grey: BH-dominated starts)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    (WS/"figures").mkdir(exist_ok=True)
    fig.savefig(WS/"figures"/"integrator_test.png", dpi=110)


if __name__ == "__main__":
    main()
