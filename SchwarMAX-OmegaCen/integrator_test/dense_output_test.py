#!/usr/bin/env python3
"""Dense output of Dormand-Prince 5(4) for the orbit library: accuracy and speed.

1. Consistency: the continuous extension at x = 1 must reproduce the step's end state, i.e.
   sum_j P[i, j] = b_i for every stage.
2. Accuracy of interpolated states: largest |E/E0 - 1| at the step midpoints, from the 4th-order dense output
   and from a cubic Hermite through the end states, against the same at the step ends.
3. Time-averaged radial distribution after 20 periods (L1 against the exact one), binned from
   (a) step ends weighted by dt, (b) 4 dense-output states per step, (c) 4 Hermite states per step.
4. Speed: a vmapped run of the 158 orbits with an on-the-fly binning stage like the package's
   (rotation, sky-grid cell, three velocity components, GH sums H0..H4 into 300 bins), comparing
   BS23 (rtol 1e-6, one sample per step) with DOPRI5 (rtol 1e-7, 4 dense samples per step).

Usage: python dense_output_test.py      Writes results/dense_output_test.json.
"""
from __future__ import annotations

import json
import time
from functools import partial

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import test_integrator as T  # noqa: E402
from rtol_scan import hermite_subsample, l1  # noqa: E402
from cluster_integrator import (DP_DENSE_P, _DP_A, _DP_B, _deriv, circular_period_from_energy,  # noqa: E402
                                integrate_dopri5_dense_traj)

N_BIN, NG = 300, 64          # Voronoi-like bins; sky grid of NG x NG cells over +-10 pc


def energy(states):
    s = jnp.asarray(states)
    return np.asarray(T.pot_fn(*jnp.moveaxis(s[..., :3], -1, 0)))+0.5*np.sum(np.asarray(s)[..., 3:]**2, -1)


def accuracy(w0, E0, Tc, Rc, vc, rtol=1e-7, N=4000):
    atol = jnp.stack([0.01*rtol*Rc]*3+[0.01*rtol*vc]*3, axis=1)
    f = partial(integrate_dopri5_dense_traj, acc_fn=T.acc_fn, N_max=N, rtol=rtol, n_sub=4)
    traj, dts, dense, _, _ = jax.jit(jax.vmap(lambda w, d, a, lo, hi: f(w, dt_init=d, atol_vec=a, dt_min=lo, dt_max=hi)))(
        w0, Tc/100, atol, 1e-8*Tc, Tc)
    traj, dts, dense = np.asarray(traj), np.asarray(dts), np.asarray(dense)
    E0n, Tcn = np.asarray(E0), np.asarray(Tc)
    out = {k: [] for k in ("dE_ends", "dE_dense_mid", "dE_hermite_mid", "L1_ends", "L1_dense4", "L1_hermite4")}
    for k in range(len(traj)):
        t = np.cumsum(dts[k])
        i = min(np.searchsorted(t, 20*Tcn[k]), N-1)
        acc = dts[k, :i+1] > 0
        ends = traj[k, :i+1][acc]
        mids = dense[k, :i+1][acc]                            # (n_acc, 4, 6); x = 1/8, 3/8, 5/8, 7/8
        out["dE_ends"].append(np.max(np.abs(energy(ends)/E0n[k]-1)))
        out["dE_dense_mid"].append(np.max(np.abs(energy(mids)/E0n[k]-1)))
        ta = np.concatenate(([0.], np.cumsum(dts[k, :i+1][acc])))
        xs = np.concatenate((np.asarray(w0[k])[None], ends))
        h = np.diff(ta)[:, None]
        s = np.array([0.125, 0.375, 0.625, 0.875])
        h00, h10, h01, h11 = 2*s**3-3*s**2+1, s**3-2*s**2+s, -2*s**3+3*s**2, s**3-s**2
        # Cubic Hermite positions from the end states (velocities as derivatives). Velocities would need
        # accelerations, so this energy check pairs Hermite positions with the dense-output velocities:
        # it measures the position error of the cubic interpolation.
        hp = (h00[None, :, None]*xs[:-1, None, :3]+h10[None, :, None]*h[:, :, None]*xs[:-1, None, 3:]
              + h01[None, :, None]*xs[1:, None, :3]+h11[None, :, None]*h[:, :, None]*xs[1:, None, 3:])
        out["dE_hermite_mid"].append(np.max(np.abs(energy(np.concatenate((hp, mids[..., 3:]), -1))/E0n[k]-1)))
        r_e = np.linalg.norm(ends[:, :3], axis=1)*1e3
        out["L1_ends"].append(l1(r_e, dts[k, :i+1][acc], k))
        r_d = np.linalg.norm(mids[..., :3], axis=2).ravel()*1e3
        out["L1_dense4"].append(l1(r_d, np.repeat(dts[k, :i+1][acc]/4, 4), k))
        rs, ws = hermite_subsample(ta, xs[:, :3]*1e3, xs[:, 3:]*1e3)
        out["L1_hermite4"].append(l1(rs, ws, k))
    return {k: np.array(v) for k, v in out.items()}


def binning_stage(states, w, rot, cell_to_bin):
    """Package-like binning of samples (n, 6) with weights w: GH sums H0..H4 for vx, vy, vz into N_BIN bins."""
    x = states[:, :3]@rot.T
    v = states[:, 3:]@rot.T
    ix = jnp.clip(((x[:, 0]+0.01)/0.02*NG).astype(jnp.int32), 0, NG-1)
    iy = jnp.clip(((x[:, 1]+0.01)/0.02*NG).astype(jnp.int32), 0, NG-1)
    b = cell_to_bin[iy*NG+ix]
    acc = jnp.zeros((N_BIN, 3, 5))
    for c in range(3):
        y = v[:, c]/20.
        g = jnp.exp(-0.5*y*y)
        H = jnp.stack([jnp.ones_like(y), y, (2*y*y-1)/jnp.sqrt(2.), (2*y**3-3*y)/jnp.sqrt(3.), (4*y**4-12*y*y+3)/jnp.sqrt(24.)], 1)
        acc = acc.at[:, c, :].set(jax.ops.segment_sum((w*g)[:, None]*H, b, num_segments=N_BIN))
    return acc


def speed(w0, E0, Tc, Rc, vc):
    rot = jnp.asarray(np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0])
    cell_to_bin = jnp.asarray(np.random.default_rng(2).integers(0, N_BIN, NG*NG))

    def bs23(w, d, a, lo, hi, N, rtol):
        e1, e2, e3, e4 = -5/72, 1/12, 1/9, -1/8

        def step(c, _):
            t, y, dt, k1, A = c
            k2 = _deriv(y+0.5*dt*k1, T.acc_fn, 0.)
            k3 = _deriv(y+0.75*dt*k2, T.acc_fn, 0.)
            yn = y+dt*(2/9*k1+1/3*k2+4/9*k3)
            k4 = _deriv(yn, T.acc_fn, 0.)
            en = jnp.sqrt(jnp.mean((dt*(e1*k1+e2*k2+e3*k3+e4*k4)/(a+rtol*jnp.maximum(jnp.abs(y), jnp.abs(yn))))**2))
            ok = en <= 1
            A = A+binning_stage(yn[None], jnp.where(ok, dt, 0.)[None], rot, cell_to_bin)
            fac = jnp.clip(0.9*jnp.maximum(en, 1e-10)**(-1/3), 0.2, 5.)
            return (jnp.where(ok, t+dt, t), jnp.where(ok, yn, y), jnp.clip(dt*fac, lo, hi), jnp.where(ok, k4, k1), A), None
        c, _ = jax.lax.scan(step, (0., w, d, _deriv(w, T.acc_fn, 0.), jnp.zeros((N_BIN, 3, 5))), None, length=N)
        return c[4], c[1]

    def dp5(w, d, a, lo, hi, N, rtol, n_sub, with_binning=True, dense_only=False):
        xs = (jnp.arange(n_sub)+0.5)/n_sub
        pw = jnp.stack([xs, xs**2, xs**3, xs**4], 1)
        E = jnp.asarray((71/57600, 0., -71/16695, 71/1920, -17253/339200, 22/525, -1/40))

        def step(c, _):
            t, y, dt, k1, A, S = c
            ks = [k1]
            for row in _DP_A:
                ks.append(_deriv(y+dt*sum(q*k for q, k in zip(row, ks)), T.acc_fn, 0.))
            yn = y+dt*sum(b*k for b, k in zip(_DP_B, ks))
            k7 = _deriv(yn, T.acc_fn, 0.)
            K = jnp.stack(ks+[k7])
            en = jnp.sqrt(jnp.mean((dt*(E@K)/(a+rtol*jnp.maximum(jnp.abs(y), jnp.abs(yn))))**2))
            ok = en <= 1
            if with_binning or dense_only:
                dense = y[None]+dt*(pw@(DP_DENSE_P.T@K))
                if dense_only:      # interpolate but do not bin: feed the states into a scalar reduction
                    S = S+jnp.where(ok, jnp.sum(dense*dense), 0.)
                else:
                    A = A+binning_stage(dense, jnp.full(n_sub, jnp.where(ok, dt/n_sub, 0.)), rot, cell_to_bin)
            fac = jnp.clip(0.9*jnp.maximum(en, 1e-10)**(-0.2), 0.2, 5.)
            return (jnp.where(ok, t+dt, t), jnp.where(ok, yn, y), jnp.clip(dt*fac, lo, hi), jnp.where(ok, k7, k1), A, S), None
        c, _ = jax.lax.scan(step, (0., w, d, _deriv(w, T.acc_fn, 0.), jnp.zeros((N_BIN, 3, 5)), 0.), None, length=N)
        return c[4], c[1], c[5]        # the final state too, so the integration cannot be optimised away

    def timed(fn, rtol, N, **kw):
        atol = jnp.stack([0.01*rtol*Rc]*3+[0.01*rtol*vc]*3, axis=1)
        go = jax.jit(jax.vmap(lambda w, d, a, lo, hi: fn(w, d, a, lo, hi, N=N, rtol=rtol, **kw)))
        args = (w0, Tc/100, atol, 1e-8*Tc, Tc)
        jax.block_until_ready(go(*args))
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(go(*args))
            best = min(best, time.perf_counter()-t0)
        return best
    # step budgets for ~20 periods of typical orbits (rtol_scan medians: BS23 1e-6 ~377 steps/period,
    # DOPRI5 1e-7 ~87 attempted steps/period)
    res = {
        "BS23 rtol 1e-6, 7500 steps, 1 sample/step": timed(bs23, 1e-6, 7500),
        "DOPRI5 rtol 1e-7, 1750 steps, integration only": timed(dp5, 1e-7, 1750, n_sub=4, with_binning=False),
        "DOPRI5 rtol 1e-7, 1750 steps, + 1 interpolated state/step, no binning": timed(dp5, 1e-7, 1750, n_sub=1, with_binning=False, dense_only=True),
        "DOPRI5 rtol 1e-7, 1750 steps, + 4 interpolated states/step, no binning": timed(dp5, 1e-7, 1750, n_sub=4, with_binning=False, dense_only=True),
        "DOPRI5 rtol 1e-7, 1750 steps, + 8 interpolated states/step, no binning": timed(dp5, 1e-7, 1750, n_sub=8, with_binning=False, dense_only=True),
        "DOPRI5 rtol 1e-7, 1750 steps, 1 dense sample/step": timed(dp5, 1e-7, 1750, n_sub=1),
        "DOPRI5 rtol 1e-7, 1750 steps, 4 dense samples/step": timed(dp5, 1e-7, 1750, n_sub=4),
        "DOPRI5 rtol 1e-7, 1750 steps, 8 dense samples/step": timed(dp5, 1e-7, 1750, n_sub=8)}
    return res


def main():
    P = np.asarray(DP_DENSE_P)
    consistency = float(np.max(np.abs(P.sum(1)-np.array(list(_DP_B)+[0.]))))
    print("dense output at x = 1 vs b coefficients, max difference:", consistency)
    ic = T.REF["ic"]
    w0 = jnp.asarray(np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*T.CV)))
    E0 = T.pot_fn(*w0[:, :3].T)+0.5*jnp.sum(w0[:, 3:]**2, 1)
    Tc, Rc, vc = circular_period_from_energy(E0, T.pot_r, T.dpot_r)
    acc = accuracy(w0, E0, Tc, Rc, vc)
    summ = {k: dict(median=float(np.nanmedian(v)), p90=float(np.nanpercentile(v, 90))) for k, v in acc.items()}
    for k, v in summ.items():
        print(f"  {k:16s} median {v['median']:.2e}  p90 {v['p90']:.2e}")
    sp = speed(w0, E0, Tc, Rc, vc)
    for k, v in sp.items():
        print(f"  {k:40s} {v:6.3f} s for 158 orbits")
    (T.WS/"results"/"dense_output_test.json").write_text(json.dumps(dict(consistency=consistency, accuracy=summ, speed_s=sp), indent=1))


if __name__ == "__main__":
    main()
