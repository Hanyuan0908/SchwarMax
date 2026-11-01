#!/usr/bin/env python3
"""The integrators in float32, as on the GPU (jax_enable_x64 off).

Integration runs entirely in float32 (potentials, initial conditions, steps). Energy conservation is then
measured in float64 with NumPy copies of the same potentials, so the result reflects the float32 integration
and not rounding in the energy diagnostic. (Near the BH the potential is up to ~1e3-1e4 times the orbit's
binding energy, so a float32 energy evaluation alone can be off by ~1e-4.) Validity as the package defines
it (|dE_J/E_J| < 0.1 at the end, evaluated in float32) is reported too.

Cases (as compare_dopri5_package.py): A rotating barred galaxy (Omega 40/Gyr, 300 orbits); B omega Cen with a
2e4 Msun BH (158 orbits).

Usage: python float32_check.py     Writes results/float32_check.json.
"""
import json
import sys
from functools import partial
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS))
from constants import G as G_KPC, KMS_TO_KPCGYR  # noqa: E402
from potentials import NFW_potential, NFW_acceleration, MiyamotoNagai_potential  # noqa: E402
from utils import logMenc_logc_to_logM_logRs  # noqa: E402
from cluster_integrator import integrate_bs23_scaled_traj, integrate_dopri5_kahan_traj, integrate_dopri5_scaled_traj  # noqa: E402

CV = KMS_TO_KPCGYR

# ---------------------------------------------------------------- case A (float32 JAX + float64 NumPy)
logM_h, logRs_h = logMenc_logc_to_logM_logRs(10.8, 1.0, r_enc=10.0, Delta=200., rho_crit=277.54)
logM_h, logRs_h = float(logM_h), float(logRs_h)
HALO = dict(logM=logM_h, Rs=10**logRs_h, a=1., b=1., c=1., x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
DISC = dict(logM_disc=10.7, Rs_disc=3.0, Hs_disc=0.3, x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
VB, RC, QY, QZ, OMEGA = 100.*CV, 1.0, 0.7, 0.6, 40.0


def _phi_db(x, y, z):
    return MiyamotoNagai_potential(x, y, z, DISC)+0.5*VB**2*jnp.log(RC**2+x**2+(y/QY)**2+(z/QZ)**2)


_grad_db = jax.grad(lambda q: _phi_db(q[0], q[1], q[2]))


def acc_A(x, y, z):
    a = NFW_acceleration(x, y, z, HALO)-_grad_db(jnp.array([x, y, z]))
    return a[0], a[1], a[2]


def phiA_np(x, y, z):
    r = np.sqrt(x*x+y*y+z*z)
    nfw = -G_KPC*10**logM_h*np.log1p(r/10**logRs_h)/r
    mn = -G_KPC*10**DISC["logM_disc"]/np.sqrt(x*x+y*y+(DISC["Rs_disc"]+np.sqrt(z*z+DISC["Hs_disc"]**2))**2)
    return nfw+mn+0.5*VB**2*np.log(RC**2+x**2+(y/QY)**2+(z/QZ)**2)


def ics_A(n=300, seed=3):
    rng = np.random.default_rng(seed)
    R = np.clip(rng.exponential(3.0, n), 0.5, 9.0)
    phi = rng.uniform(0, 2*np.pi, n)
    z = np.clip(rng.normal(0, 0.3, n), -1, 1)
    d = 1e-4
    vc = np.sqrt(R*(phiA_np(R+d, 0*R, 0*R)-phiA_np(R-d, 0*R, 0*R))/(2*d))
    vt = vc*rng.uniform(0.7, 1.0, n)+rng.normal(0, 30, n)*CV
    vr, vz = rng.normal(0, 40, n)*CV, rng.normal(0, 25, n)*CV
    w = np.column_stack((R*np.cos(phi), R*np.sin(phi), z, vr*np.cos(phi)-vt*np.sin(phi), vr*np.sin(phi)+vt*np.cos(phi), vz))
    Torb = 2*np.pi*R/vc
    return w, Torb


# ---------------------------------------------------------------- case B
REF = np.load(WS/"data"/"integrator_test"/"reference.npz")
r_tab = REF["r_tab"]*1e-3
U0, HU = float(np.log(r_tab[0])), float(np.log(r_tab[1]/r_tab[0]))
P_np = REF["phi_star_tab"]*CV**2
DP_np = REF["dphi_star_tab"]*CV**2*1e3*r_tab
GM_REM, A_REM, GM_BH = G_KPC*float(REF["M_rem"]), float(REF["a_rem"])*1e-3, G_KPC*float(REF["M_bh"])
P_j, DP_j = jnp.asarray(P_np, jnp.float32), jnp.asarray(DP_np, jnp.float32)
NT = len(r_tab)


def _herm(xp, r, P, DP, log, floor):
    s = (log(xp.maximum(r, floor))-U0)/HU
    i = xp.clip(xp.floor(s).astype(np.int32), 0, NT-2)
    t = xp.clip(s-i, 0., 1.)
    t2, t3 = t*t, t*t*t
    phi = (2*t3-3*t2+1)*P[i]+(t3-2*t2+t)*DP[i]*HU+(-2*t3+3*t2)*P[i+1]+(t3-t2)*DP[i+1]*HU
    dphi = ((6*t2-6*t)*P[i]+(3*t2-4*t+1)*DP[i]*HU+(-6*t2+6*t)*P[i+1]+(3*t2-2*t)*DP[i+1]*HU)/HU/r
    return phi, dphi


def acc_B(x, y, z):
    r = jnp.sqrt(x*x+y*y+z*z)+1e-30
    _, ds = _herm(jnp, r, P_j, DP_j, jnp.log, 1e-30)
    g = (ds+GM_REM*r/(r*r+A_REM**2)**1.5+GM_BH/(r*r))/r
    return -g*x, -g*y, -g*z


def phiB_np(x, y, z):
    r = np.sqrt(x*x+y*y+z*z)
    ps, _ = _herm(np, r, P_np, DP_np, np.log, 1e-300)
    return ps-GM_REM/np.sqrt(r*r+A_REM**2)-GM_BH/r


def ics_B():
    ic = REF["ic"]
    w = np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*CV))
    return w, REF["T_circ"]*1e-3/CV


# ---------------------------------------------------------------- runs
def run(scheme, w0, acc, phi_np, Omega, Torb, N, rtol, atol, dt_min, dt_max):
    fn = {"old": integrate_bs23_scaled_traj, "new": integrate_dopri5_scaled_traj, "kahan": integrate_dopri5_kahan_traj}[scheme]
    f = partial(fn, acc_fn=acc, N_max=N, rtol=rtol, Omega=Omega)
    go = jax.jit(jax.vmap(lambda w, d: f(w, dt_init=d, atol_vec=atol*jnp.ones(6, jnp.float32), dt_min=dt_min, dt_max=dt_max)))
    traj, dts, t_final, n_acc = go(jnp.asarray(w0, jnp.float32), jnp.asarray(Torb/100, jnp.float32))
    traj = np.asarray(traj, np.float64)
    dts = np.asarray(dts)
    assert traj.dtype == np.float64 and np.asarray(t_final).dtype == np.float32

    def EJ(s):
        x, y, z, vx, vy, vz = (s[..., i] for i in range(6))
        return phi_np(x, y, z)+0.5*(vx*vx+vy*vy+vz*vz)-Omega*(x*vy-y*vx)
    E0 = EJ(np.asarray(w0, np.float32).astype(np.float64))
    rel = np.abs(EJ(traj)/E0[:, None]-1)
    max_rel = np.where(dts > 0, rel, 0).max(1)
    periods = np.asarray(t_final, np.float64)/Torb
    return dict(max_rel=max_rel, periods=periods, n_acc=np.asarray(n_acc), stuck=float(np.mean(np.asarray(n_acc) < 10)))


def summary(r, extra=None):
    m = r["max_rel"]
    out = dict(periods_median=float(np.median(r["periods"])), periods_p10=float(np.percentile(r["periods"], 10)),
               dE_median=float(np.median(m)), dE_p90=float(np.percentile(m, 90)), dE_max=float(m.max()),
               frac_le_1e4=float(np.mean(m <= 1e-4)), frac_le_1e3=float(np.mean(m <= 1e-3)), stuck=r["stuck"])
    if extra is not None:
        out["fast_frac_le_1e4"] = float(np.mean(m[extra] <= 1e-4))
    return out


def main():
    print("devices:", jax.devices(), "| x64:", jax.config.jax_enable_x64)
    res = {}
    wA, TA = ics_A()
    for name, scheme, N, rtol, atol, lo, hi in (
            ("A production BS23 rtol 1e-4, 5000", "old", 5000, 1e-4, 1e-7, 1e-5, 0.3),
            ("A new DOPRI5 rtol 2e-5, 1800", "new", 1800, 2e-5, 1e-7, 1e-5, 0.3),
            ("A new DOPRI5+Kahan rtol 2e-5, 1800", "kahan", 1800, 2e-5, 1e-7, 1e-5, 0.3)):
        res[name] = summary(run(scheme, wA, acc_A, phiA_np, OMEGA, TA, N, rtol, atol, lo, hi))
    wB, TB = ics_B()
    fast = REF["kind"] == "fast"
    for rtol in (1e-6, 3e-6):
        name = f"B new DOPRI5 rtol {rtol:.0e}, 4000"
        res[name] = summary(run("new", wB, acc_B, phiB_np, 0.0, TB, 4000, rtol, 1e-14, 1e-14, 3e-3), fast)
    for rtol in (1e-7, 3e-7, 1e-6, 3e-6):
        name = f"B DOPRI5+Kahan rtol {rtol:.0e}, 4000"
        res[name] = summary(run("kahan", wB, acc_B, phiB_np, 0.0, TB, 4000, rtol, 1e-14, 1e-14, 3e-3), fast)
    for k, v in res.items():
        print(f"{k:38s} periods {v['periods_median']:5.1f} (p10 {v['periods_p10']:5.1f}) | max|dE/E| median {v['dE_median']:.1e} "
              f"p90 {v['dE_p90']:.1e} worst {v['dE_max']:.1e} | <=1e-4 {v['frac_le_1e4']:.0%} <=1e-3 {v['frac_le_1e3']:.0%}"
              + (f" fast<=1e-4 {v['fast_frac_le_1e4']:.0%}" if "fast_frac_le_1e4" in v else "") + f" | stuck {v['stuck']:.0%}")
    (WS/"results"/"float32_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
