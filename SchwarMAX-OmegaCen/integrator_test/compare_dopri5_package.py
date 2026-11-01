#!/usr/bin/env python3
"""Validate integrates.integrate_adaptive_barred_chunked_dopri5 against integrate_adaptive_barred_chunked.

Both are called the same way, on the same initial conditions, with the same grids, rotation matrix, symmetry
images and GH base (v0, s). Their library outputs are compared orbit by orbit: the 3-D cell occupancies
(Rzphi), the surface density (xy), and the un-normalised GH sums h0..h4.

Case A, rotating bar (the package's regime): NFW halo + Miyamoto-Nagai disc (package functions) + a triaxial
logarithmic bar, pattern speed Omega = 40 / Gyr, kpc units; 300 disc orbits.
Case B, omega Cen with a 2e4 Msun black hole (Omega = 0): the 158 orbits of make_reference.py.

Runs:
  old_ref      BS2(3), rtol 1e-7: the reference
  old_half     the same with half the steps: the floor set by integrating a different length of time
  old_prod     BS2(3) with build_model_acc's settings (rtol 1e-4, atol 1e-7, dt_min 1e-5, dt_max 0.3, 5000 steps), case A
  new_1e-7     DOPRI5 + 4 dense states per step, rtol 1e-7
  new_1e-9     DOPRI5 + 4 dense states per step, rtol 1e-9
Metric per orbit and output: sum_b |X - X_ref| / sum_b |X_ref| (for h1..h4 the denominator is sum_b |h0_ref|).

Usage: python compare_dopri5_package.py     Writes results/compare_dopri5_package.json.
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
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
from constants import G, KMS_TO_KPCGYR  # noqa: E402
from integrates import integrate_adaptive_barred_chunked, integrate_adaptive_barred_chunked_dopri5  # noqa: E402
from potentials import NFW_potential, NFW_acceleration, MiyamotoNagai_potential  # noqa: E402
from utils import estimate_orbital_timescale, logMenc_logc_to_logM_logRs, makeRotationMatrix  # noqa: E402

OUTS = ("Rzphi", "xy", "h0", "h1", "h2", "h3", "h4")


# ---------------------------------------------------------------- case A: rotating barred galaxy
logM_h, logRs_h = logMenc_logc_to_logM_logRs(10.8, 1.0, r_enc=10.0, Delta=200., rho_crit=277.54)
HALO = dict(logM=logM_h, Rs=10**logRs_h, a=1., b=1., c=1., x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
DISC = dict(logM_disc=10.7, Rs_disc=3.0, Hs_disc=0.3, x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
VB, RC, QY, QZ = 100.*KMS_TO_KPCGYR, 1.0, 0.7, 0.6           # logarithmic bar: v_b, core, axis ratios
OMEGA_A = 40.0                                                 # 1/Gyr (~39 km/s/kpc)


def _phi_disc_bar(x, y, z):
    return MiyamotoNagai_potential(x, y, z, DISC)+0.5*VB**2*jnp.log(RC**2+x**2+(y/QY)**2+(z/QZ)**2)


def pot_A(x, y, z):
    return NFW_potential(x, y, z, HALO)+_phi_disc_bar(x, y, z)


_grad_db = jax.grad(lambda p: _phi_disc_bar(p[0], p[1], p[2]))


def acc_A(x, y, z):
    a = NFW_acceleration(x, y, z, HALO)-_grad_db(jnp.array([x, y, z]))
    return a[0], a[1], a[2]


def ics_A(n=300, seed=3):
    rng = np.random.default_rng(seed)
    R = np.clip(rng.exponential(3.0, n), 0.5, 9.0)
    phi = rng.uniform(0, 2*np.pi, n)
    z = np.clip(rng.normal(0, 0.3, n), -1, 1)
    x, y = R*np.cos(phi), R*np.sin(phi)
    ax = np.array([np.asarray(acc_A(Ri, 0., 0.)[0]) for Ri in R])
    vc = np.sqrt(R*np.abs(ax))
    vt = vc*rng.uniform(0.7, 1.0, n)+rng.normal(0, 30, n)*KMS_TO_KPCGYR
    vr = rng.normal(0, 40, n)*KMS_TO_KPCGYR
    vz = rng.normal(0, 25, n)*KMS_TO_KPCGYR
    vx = vr*np.cos(phi)-vt*np.sin(phi)
    vy = vr*np.sin(phi)+vt*np.cos(phi)
    return jnp.asarray(np.column_stack((x, y, z, vx, vy, vz)))


# ---------------------------------------------------------------- case B: omega Cen
def case_B():
    import test_integrator as T
    from cluster_integrator import circular_period_from_energy
    ic = T.REF["ic"]
    w0 = jnp.asarray(np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*T.CV)))
    E0 = T.pot_fn(*w0[:, :3].T)+0.5*jnp.sum(w0[:, 3:]**2, 1)
    T_orb = circular_period_from_energy(E0, T.pot_r, T.dpot_r)[0]
    grids = dict(Rzphi_minmax=jnp.array([[0, 0.03], [-0.03, 0.03], [-jnp.pi, jnp.pi]]),
                 XY_minmax=jnp.array([[-0.01, 0.01], [-0.01, 0.01]]), s=20.)
    return w0, T.acc_fn, T.pot_fn, T_orb, 0.0, grids


def run(fn, w0, acc, pot, T_orb, Omega, N, rtol, atol, dt_min, dt_max, grids, extra):
    nX = nY = 40
    nV = nX*nY
    kw = dict(acc_fn=acc, pot_fn=pot, N_max=N, Omega=Omega, atol=atol, rtol=rtol, dt_min=dt_min, dt_max=dt_max,
              num_Vbin=nV, bin_mapping=jnp.arange(nV, dtype=jnp.int32), num_per_bin=jnp.ones(nV, dtype=jnp.int32),
              Rzphi_minmax=grids["Rzphi_minmax"], XY_minmax=grids["XY_minmax"], nRzphi=jnp.array([10, 6, 6]),
              nXY=jnp.array([nX, nY]), num_segments_Rzphi=360, v0=jnp.zeros(nV), s=jnp.ones(nV)*grids["s"],
              rotation_matrix=makeRotationMatrix(25., 65., 45.), chunk_size=500, **extra)
    f = partial(fn, **kw)
    go = jax.jit(jax.vmap(lambda w, Tt, d: f(w, T_total=Tt, dt_init=d)))
    args = (w0, 50*T_orb, T_orb/100)
    jax.block_until_ready(go(*args))
    t0 = time.perf_counter()
    out = jax.block_until_ready(go(*args))
    wall = time.perf_counter()-t0
    res = {k: np.asarray(v) for k, v in zip(OUTS, out[:7])}
    res.update(valid=np.asarray(out[7]) > 0.5, periods=np.asarray(out[9])/4/np.asarray(T_orb), wall=wall)
    return res


def compare(a, ref):
    both = a["valid"] & ref["valid"]
    out = dict(valid_frac=float(a["valid"].mean()), both_valid=int(both.sum()),
               median_periods=float(np.median(a["periods"])), wall_s=a["wall"])
    for k in OUTS:
        den = np.sum(np.abs(ref["h0" if k in ("h1", "h2", "h3", "h4") else k][both]), axis=1)
        rel = np.sum(np.abs(a[k][both]-ref[k][both]), axis=1)/np.maximum(den, 1e-300)
        # the library summed over orbits: random per-orbit phase noise averages down, systematic differences do not
        agg_den = np.sum(np.abs(np.sum(ref["h0" if k in ("h1", "h2", "h3", "h4") else k][both], axis=0)))
        agg = np.sum(np.abs(np.sum(a[k][both], axis=0)-np.sum(ref[k][both], axis=0)))/agg_den
        out[k] = dict(median=float(np.median(rel)), p90=float(np.percentile(rel, 90)), summed=float(agg),
                      total_ratio=float(np.sum(a[k][both])/np.sum(ref[k][both])) if k in ("Rzphi", "xy", "h0") else None)
    return out


def main():
    old, new = integrate_adaptive_barred_chunked, integrate_adaptive_barred_chunked_dopri5
    w0A = ics_A()
    T_A = estimate_orbital_timescale(jnp.hypot(w0A[:, 0], w0A[:, 1]), lambda x, y, z: pot_A(x, y, z), (), 0.0)
    gA = dict(Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
              XY_minmax=jnp.array([[-10., 10.], [-10., 10.]]), s=150.)
    w0B, accB, potB, T_B, OmB, gB = case_B()
    cases = {
        "A_bar_Omega40": (w0A, acc_A, pot_A, T_A, OMEGA_A, gA, 1e-12, 1e-12, 0.3, [
            ("old_ref", old, 30000, 1e-7, {}), ("old_half", old, 15000, 1e-7, {}),
            ("old_prod", old, 5000, 1e-4, "prod"),
            ("new_1e-7", new, 3000, 1e-7, {"n_sub": 4}), ("new_1e-9", new, 6000, 1e-9, {"n_sub": 4})]),
        "B_omegaCen_BH": (w0B, accB, potB, T_B, OmB, gB, 1e-14, 1e-14, 3e-3, [
            ("old_ref", old, 30000, 1e-7, {}), ("old_half", old, 15000, 1e-7, {}),
            ("new_1e-7", new, 3000, 1e-7, {"n_sub": 4}), ("new_1e-9", new, 6000, 1e-9, {"n_sub": 4})]),
    }
    summary = {}
    for cname, (w0, acc, pot, T_orb, Om, g, atol, dtmin, dtmax, runs) in cases.items():
        res = {}
        for name, fn, N, rtol, extra in runs:
            if extra == "prod":
                res[name] = run(fn, w0, acc, pot, T_orb, Om, N, 1e-4, 1e-7, 1e-5, 0.3, g, {})
            else:
                res[name] = run(fn, w0, acc, pot, T_orb, Om, N, rtol, atol, dtmin, dtmax, g, extra)
            print(f"{cname} {name:9s} done: wall {res[name]['wall']:.2f} s, valid {res[name]['valid'].mean():.0%}, "
                  f"median periods {np.median(res[name]['periods']):.0f}", flush=True)
        summary[cname] = {name: compare(r, res["old_ref"]) for name, r in res.items() if name != "old_ref"}
        summary[cname]["old_ref"] = dict(valid_frac=float(res["old_ref"]["valid"].mean()),
                                         median_periods=float(np.median(res["old_ref"]["periods"])), wall_s=res["old_ref"]["wall"])
    (WS/"results"/"compare_dopri5_package.json").write_text(json.dumps(summary, indent=1))
    for cname, s in summary.items():
        print("==", cname, "| reference old_ref:", s["old_ref"])
        for name, c in s.items():
            if name == "old_ref":
                continue
            print(f"  {name:9s} valid {c['valid_frac']:4.0%} periods {c['median_periods']:5.0f} wall {c['wall_s']:5.2f}s | "
                  + " ".join(f"{k} {c[k]['median']:.1e}/{c[k]['p90']:.1e}" for k in OUTS)
                  + " | totals " + " ".join(f"{k} {c[k]['total_ratio']:.4f}" for k in ("Rzphi", "xy", "h0")))
            print("            summed over orbits: " + " ".join(f"{k} {c[k]['summed']:.1e}" for k in OUTS))


if __name__ == "__main__":
    main()
