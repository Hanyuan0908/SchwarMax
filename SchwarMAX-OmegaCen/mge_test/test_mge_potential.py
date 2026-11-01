#!/usr/bin/env python3
"""Tests of the cluster-scale MGE potential (mge_model.mge_potential_cluster, get_phi_m_exact_cluster,
make_mge_funcs_cluster), float64, on the MGE of the omega Cen ibh20000 model (fit_true_mge.py).

1. Quadrature: mge_potential and mge_potential_cluster against the exact potential of the spherical MGE,
   sum_j -G M_j erf(r / sqrt2 sigma_j) / r, at 0.001-200 pc.
2. Representation: the MGE's 3-D density and potential against the DF model's true stellar density and
   potential (spherical).
3. Spline: Phi and acceleration of get_phi_m_exact_cluster (m = 0, 80 x 60 nodes over 0.001-300 pc) against
   direct mge_potential_cluster and its autodiff gradient, at 4000 random points (r log-uniform in
   0.001-200 pc, random directions), for the spherical MGE and for a flattened one (projected q' = 0.88 for
   every Gaussian, deprojected at i = 48 deg). For comparison: the galaxy-scale get_phi_m_exact, whose nodes
   start at 1 pc.
4. Cost of one acceleration evaluation (spline), vectorised over 1e5 points, float32 and float64.

Writes results/mge_potential_test.json.
"""
import json
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import erf  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
from constants import G, KMS_TO_KPCGYR  # noqa: E402
from mge_model import (deproject_mge, get_phi_m_exact, get_phi_m_exact_cluster, mge_density,  # noqa: E402
                       mge_potential, mge_potential_cluster)
from CylindricalSpline import evaluate_phi, get_acc  # noqa: E402
from astropy.table import Table  # noqa: E402

OD = WS.parent.parent/"ocen_dynamics"
G_PC = 4.30092e-3


def main():
    d = np.load(WS/"data"/"mge_test"/"mge_true_ibh20000.npz")
    L, sig = d["L"], d["sigma_pc"]*1e-3                       # Msun, kpc
    res = {}
    # ---------------- 1. quadrature
    M, S, P, Q = (jnp.asarray(a) for a in (L, sig, np.full_like(sig, 0.999999), np.ones_like(sig)))
    r_pc = np.geomspace(1e-3, 200., 60)
    x = jnp.asarray(r_pc*1e-3)
    exact = np.sum(-G*L[None, :]*erf(r_pc[:, None]*1e-3/(np.sqrt(2)*sig[None, :]))/(r_pc[:, None]*1e-3), 1)
    old = np.asarray(mge_potential(x, 0*x, 0*x, M, S, P, Q))
    new = np.asarray(mge_potential_cluster(x, 0*x, 0*x, M, S, P, Q))
    res["quadrature_max_rel_err"] = dict(old=float(np.max(np.abs(old/exact-1))), cluster=float(np.max(np.abs(new/exact-1))),
                                         old_at_r_pc=float(r_pc[np.argmax(np.abs(old/exact-1))]))
    print(f"1. quadrature vs exact (spherical MGE, 0.001-200 pc): mge_potential max rel err {res['quadrature_max_rel_err']['old']:.1e} "
          f"(at {res['quadrature_max_rel_err']['old_at_r_pc']:.0f} pc), mge_potential_cluster {res['quadrature_max_rel_err']['cluster']:.1e}")
    # ---------------- 2. representation of the true model
    t = Table.read(OD/"mocks"/"truth"/"truth_ibh20000_profiles.ecsv")
    rt, rho_t = np.asarray(t["r_pc"], float), np.asarray(t["rho_star"], float)
    Mt = np.asarray(t["M_star_enc"], float)
    rr = np.geomspace(3e-3, 60., 40)
    rho_mge = np.asarray(mge_density(jnp.asarray(rr*1e-3), 0*jnp.asarray(rr), 0*jnp.asarray(rr), M, S, P, Q))*1e-9   # Msun/pc^3
    rho_true = np.exp(np.interp(np.log(rr), np.log(rt), np.log(rho_t)))
    outer = np.array([np.trapezoid(4*np.pi*rt[rt >= ri]*rho_t[rt >= ri], rt[rt >= ri]) for ri in rr])
    phi_true = -G_PC*(np.interp(rr, rt, Mt)/rr+outer)*KMS_TO_KPCGYR**2
    phi_mge = np.asarray(mge_potential_cluster(jnp.asarray(rr*1e-3), 0*jnp.asarray(rr), 0*jnp.asarray(rr), M, S, P, Q))
    res["representation"] = dict(density_max_rel=float(np.max(np.abs(rho_mge/rho_true-1))),
                                 density_rel_at=[[float(a), float(b)] for a, b in zip(rr[::8], (rho_mge/rho_true-1)[::8])],
                                 potential_max_rel=float(np.max(np.abs(phi_mge/phi_true-1))))
    print(f"2. MGE vs the true model (0.003-60 pc): 3-D density max rel err {res['representation']['density_max_rel']:.3f}; "
          f"stellar potential max rel err {res['representation']['potential_max_rel']:.1e}")
    print("   density rel err at r [pc]: " + ", ".join(f"{a:.3g}: {b:+.3f}" for a, b in res["representation"]["density_rel_at"]))
    # ---------------- 3. spline vs direct
    rng = np.random.default_rng(1)
    n = 4000
    rp = np.exp(rng.uniform(np.log(1e-3), np.log(200.), n))*1e-3
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    pts = rp[:, None]*u
    X, Y, Z = (jnp.asarray(pts[:, i]) for i in range(3))
    cases = {"spherical": (M, S, P, Q)}
    inc = 48.
    Md, Sd, Pd, Qd = deproject_mge(L, sig, np.full_like(sig, 0.88), inc, 0., 0., 0., ML=1.0)
    cases["flattened (q'=0.88, i=48)"] = tuple(jnp.asarray(a) for a in (Md, Sd, Pd, Qd))
    res["intrinsic_q_flattened"] = float(Qd[0])
    res["spline"] = {}
    for name, (m_, s_, p_, q_) in cases.items():
        phi_dir = np.asarray(mge_potential_cluster(X, Y, Z, m_, s_, p_, q_))
        grad = jax.vmap(jax.grad(lambda v: mge_potential_cluster(v[0], v[1], v[2], m_, s_, p_, q_)))(jnp.asarray(pts))
        acc_dir = -np.asarray(grad)
        for label, builder in (("cluster", lambda: get_phi_m_exact_cluster(m_, s_, p_, q_, 80, 60, 1e-6, 0.3, 1e-6, 0.3, 0, 1)),
                               ("galaxy-scale get_phi_m_exact", lambda: get_phi_m_exact(m_, s_, p_, q_, 80, 60, 1e-6, 0.3, 1e-6, 0.3, 0, 1))):
            dphi = builder()
            phi_s = np.asarray(jax.vmap(lambda a, b, c: evaluate_phi(a, b, c, dphi))(X, Y, Z))
            acc_s = np.asarray(jax.vmap(lambda a, b, c: get_acc(a, b, c, dphi))(X, Y, Z))
            ephi = np.abs(phi_s/phi_dir-1)
            eacc = np.linalg.norm(acc_s-acc_dir, axis=1)/np.linalg.norm(acc_dir, axis=1)
            bins = ((1e-3, 0.01), (0.01, 0.1), (0.1, 1), (1, 10), (10, 200))
            per = {f"{lo}-{hi} pc": dict(phi_max=float(ephi[(rp*1e3 >= lo) & (rp*1e3 < hi)].max()),
                                         acc_median=float(np.median(eacc[(rp*1e3 >= lo) & (rp*1e3 < hi)])),
                                         acc_p99=float(np.percentile(eacc[(rp*1e3 >= lo) & (rp*1e3 < hi)], 99)))
                   for lo, hi in bins}
            res["spline"][f"{name} / {label}"] = per
            print(f"3. spline vs direct, {name}, {label}:")
            for k, v in per.items():
                print(f"   r {k:12s}: Phi max rel err {v['phi_max']:.1e}; acceleration rel err median {v['acc_median']:.1e}, p99 {v['acc_p99']:.1e}")
    # ---------------- 4. cost
    dphi = get_phi_m_exact_cluster(M, S, P, Q, 80, 60, 1e-6, 0.3, 1e-6, 0.3, 0, 1)
    f = jax.jit(jax.vmap(lambda a, b, c: get_acc(a, b, c, dphi)))
    big = np.exp(rng.uniform(np.log(1e-3), np.log(200.), 100000))*1e-3
    for dt in (jnp.float64, jnp.float32):
        a = jnp.asarray(big, dt)
        jax.block_until_ready(f(a, 0.3*a, 0.2*a))
        t0 = time.time()
        for _ in range(10):
            jax.block_until_ready(f(a, 0.3*a, 0.2*a))
        res[f"acc_ns_per_point_{jnp.dtype(dt).name}"] = (time.time()-t0)/10/1e5*1e9
    print(f"4. spline acceleration cost: {res['acc_ns_per_point_float64']:.0f} ns/point (float64), "
          f"{res['acc_ns_per_point_float32']:.0f} ns/point (float32 inputs), CPU, vectorised")
    (WS/"results"/"mge_potential_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
