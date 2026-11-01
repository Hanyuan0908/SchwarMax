"""Scale-free variant of SchwarMAX's Bogacki-Shampine RK2(3) orbit integrator, for star clusters.

Same scheme, error norm and step control as `integrates.integrate_adaptive_barred_withtraj`, but every
scale is set per orbit instead of globally:
  - absolute tolerance per component (positions, velocities), so the floor scales with the orbit's size
    and speed;
  - step bounds dt_min, dt_max per orbit (as multiples of its own period);
  - the period comes from the orbit's energy, T_circ(E) = 2 pi R_c / v_c(R_c) with E_circ(R_c) = E,
    instead of a finite-difference circular period at the starting radius.
Galaxy settings are global: dt_min = 1e-5 Gyr, atol = 1e-7 for all components, and a timescale whose
finite difference floors R at 2 pc. A cluster's periods span ~5 decades, from ~30 yr near its black hole
to ~15 Myr.

Workstream module (SchwarMAX-OmegaCen); not part of the shared package. Units as the package: kpc, Gyr,
kpc/Gyr, Msun. Pattern speed Omega = 0 for a non-rotating potential.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


def _deriv(state, acc_fn, Omega):
    """Same right-hand side as integrates._deriv_barred (co-rotating frame; Omega = 0 is inertial)."""
    x, y, z, vx, vy, vz = state
    ax, ay, az = acc_fn(x, y, z)
    return jnp.array([vx+Omega*y, vy-Omega*x, vz, ax+Omega*vy, ay-Omega*vx, az])


def circular_period_from_energy(E, pot_r, dpot_r, r_lo=1e-9, r_hi=1e3, n_iter=80):
    """T_circ(E) for a spherical potential: bisection in ln r on E_circ(r) = Phi(r) + r Phi'(r)/2 = E.

    pot_r(r), dpot_r(r): potential and its radial derivative (vectorised). Returns (T, R_c, v_c).
    """
    lo, hi = jnp.log(r_lo)*jnp.ones_like(E), jnp.log(r_hi)*jnp.ones_like(E)

    def body(_, lh):
        lo, hi = lh
        mid = 0.5*(lo+hi)
        r = jnp.exp(mid)
        ec = pot_r(r)+0.5*r*dpot_r(r)
        go_up = ec < E
        return jnp.where(go_up, mid, lo), jnp.where(go_up, hi, mid)
    lo, hi = jax.lax.fori_loop(0, n_iter, body, (lo, hi))
    Rc = jnp.exp(0.5*(lo+hi))
    vc = jnp.sqrt(Rc*dpot_r(Rc))
    return 2*jnp.pi*Rc/vc, Rc, vc


@partial(jax.jit, static_argnames=("acc_fn", "N_max"))
def integrate_bs23_scaled_traj(w0, acc_fn, N_max, dt_init, atol_vec, rtol, dt_min, dt_max, Omega=0.0):
    """One orbit, N_max attempted steps (no early stop, as in the package).

    atol_vec: (6,) absolute tolerance per component. Returns (traj (N_max, 6), dt (N_max) with 0 for
    rejected steps, t_final, n_accepted).
    """
    e1, e2, e3, e4 = -5.0/72.0, 1.0/12.0, 1.0/9.0, -1.0/8.0
    safety = 0.9
    k1_init = _deriv(w0, acc_fn, Omega)

    def step(carry, _):
        t, y, dt, k1 = carry
        k2 = _deriv(y+0.5*dt*k1, acc_fn, Omega)
        k3 = _deriv(y+0.75*dt*k2, acc_fn, Omega)
        y_new = y+dt*(2.0/9.0*k1+1.0/3.0*k2+4.0/9.0*k3)
        k4 = _deriv(y_new, acc_fn, Omega)
        err = dt*(e1*k1+e2*k2+e3*k3+e4*k4)
        scale = atol_vec+rtol*jnp.maximum(jnp.abs(y), jnp.abs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = err_norm <= 1.0
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t+dt, t)
        k1_new = jnp.where(accept, k4, k1)
        fac = jnp.clip(safety*jnp.power(jnp.maximum(err_norm, 1e-10), -1.0/3.0), 0.2, 5.0)
        dt_new = jnp.clip(dt*fac, dt_min, dt_max)
        return (t_new, y_out, dt_new, k1_new), (y_out, jnp.where(accept, dt, 0.0))

    (t_final, _, _, _), (traj, dts) = jax.lax.scan(step, (0.0, w0, dt_init, k1_init), xs=None, length=N_max)
    return traj, dts, t_final, jnp.sum(dts > 0)


# Dormand-Prince 5(4) tableau (FSAL: the 7th stage of an accepted step is the next step's first)
_DP_A = ((1/5,), (3/40, 9/40), (44/45, -56/15, 32/9), (19372/6561, -25360/2187, 64448/6561, -212/729),
         (9017/3168, -355/33, 46732/5247, 49/176, -5103/18656))
_DP_B = (35/384, 0., 500/1113, 125/192, -2187/6784, 11/84)
_DP_E = (71/57600, 0., -71/16695, 71/1920, -17253/339200, 22/525, -1/40)


# Continuous extension of order 4 for Dormand-Prince 5(4) (Hairer, Norsett & Wanner; as scipy's RK45.P):
# y(t + x h) = y + h * sum_i k_i * sum_j P[i, j] x^(j+1), with k_7 = f(y_new). At x = 1 it gives y_new.
DP_DENSE_P = jnp.array([
    [1., -8048581381/2820520608, 8663915743/2820520608, -12715105075/11282082432],
    [0., 0., 0., 0.],
    [0., 131558114200/32700410799, -68118460800/10900136933, 87487479700/32700410799],
    [0., -1754552775/470086768, 14199869525/1410260304, -10690763975/1880347072],
    [0., 127303824393/49829197408, -318862633887/49829197408, 701980252875/199316789632],
    [0., -282668133/205662961, 2019193451/616988883, -1453857185/822651844],
    [0., 40617522/29380423, -110615467/29380423, 69997945/29380423]])


@partial(jax.jit, static_argnames=("acc_fn", "N_max", "n_sub"))
def integrate_dopri5_dense_traj(w0, acc_fn, N_max, dt_init, atol_vec, rtol, dt_min, dt_max, Omega=0.0, n_sub=4):
    """Dormand-Prince 5(4) as integrate_dopri5_scaled_traj, also returning n_sub dense-output states per step.

    The states are at the step midpoints x = (j + 1/2)/n_sub from the 4th-order continuous extension. They
    use the step's own stages, so they cost no force evaluations. Each carries weight dt/n_sub (0 for
    rejected steps), so time averages can be binned with these weights instead of the endpoints.
    Returns (traj (N_max, 6), dts (N_max), dense (N_max, n_sub, 6), t_final, n_accepted).
    """
    safety = 0.9
    k1_init = _deriv(w0, acc_fn, Omega)
    xs = (jnp.arange(n_sub)+0.5)/n_sub
    powers = jnp.stack([xs, xs**2, xs**3, xs**4], axis=1)          # (n_sub, 4)

    def step(carry, _):
        t, y, dt, k1 = carry
        ks = [k1]
        for row in _DP_A:
            ks.append(_deriv(y+dt*sum(a*k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y+dt*sum(b*k for b, k in zip(_DP_B, ks))
        k7 = _deriv(y_new, acc_fn, Omega)
        K = jnp.stack(ks+[k7])                                      # (7, 6)
        err = dt*(jnp.asarray(_DP_E)@K)
        scale = atol_vec+rtol*jnp.maximum(jnp.abs(y), jnp.abs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = err_norm <= 1.0
        dense = y[None, :]+dt*(powers@(DP_DENSE_P.T@K))             # (n_sub, 6)
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t+dt, t)
        k1_new = jnp.where(accept, k7, k1)
        fac = jnp.clip(safety*jnp.power(jnp.maximum(err_norm, 1e-10), -0.2), 0.2, 5.0)
        dt_new = jnp.clip(dt*fac, dt_min, dt_max)
        return (t_new, y_out, dt_new, k1_new), (y_out, jnp.where(accept, dt, 0.0), dense)

    (t_final, _, _, _), (traj, dts, dense) = jax.lax.scan(step, (0.0, w0, dt_init, k1_init), xs=None, length=N_max)
    return traj, dts, dense, t_final, jnp.sum(dts > 0)


@partial(jax.jit, static_argnames=("acc_fn", "N_max", "kahan"))
def integrate_dopri5_normscale_traj(w0, acc_fn, N_max, dt_init, atol, rtol, dt_min, dt_max, Omega=0.0, kahan=False):
    """Dormand-Prince 5(4) whose error scale uses the orbit's radius and speed, not each component.

    scale = atol + rtol * (max(|x|, |x_new|) for the 3 position components, max(|v|, |v_new|) for the 3
    velocity components). A component passing through zero no longer makes its allowed error tiny, which in
    float32 (where the error estimate carries rounding noise ~1e-7 of the increment) makes the step size
    collapse. The error control is scale-free, so atol can be ~0. Optional compensated summation of the
    state and the time (kahan=True).
    """
    safety = 0.9
    k1_init = _deriv(w0, acc_fn, Omega)

    def step(carry, _):
        t, ct, y, cy, dt, k1 = carry
        ks = [k1]
        for row in _DP_A:
            ks.append(_deriv(y+dt*sum(a*k for a, k in zip(row, ks)), acc_fn, Omega))
        inc = dt*sum(b*k for b, k in zip(_DP_B, ks))
        if kahan:
            yk = inc-cy
            y_new = y+yk
            cy_new = (y_new-y)-yk
        else:
            y_new, cy_new = y+inc, cy
        k7 = _deriv(y_new, acc_fn, Omega)
        err = dt*sum(e*k for e, k in zip(_DP_E, ks+[k7]))
        sx = jnp.maximum(jnp.linalg.norm(y[:3]), jnp.linalg.norm(y_new[:3]))
        sv = jnp.maximum(jnp.linalg.norm(y[3:]), jnp.linalg.norm(y_new[3:]))
        scale = atol+rtol*jnp.concatenate([jnp.full(3, sx), jnp.full(3, sv)])
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = err_norm <= 1.0
        if kahan:
            tk = dt-ct
            t_new = t+tk
            ct_new = (t_new-t)-tk
        else:
            t_new, ct_new = t+dt, ct
        out = (jnp.where(accept, t_new, t), jnp.where(accept, ct_new, ct), jnp.where(accept, y_new, y),
               jnp.where(accept, cy_new, cy))
        fac = jnp.clip(safety*jnp.power(jnp.maximum(err_norm, 1e-10), -0.2), 0.2, 5.0)
        return out+(jnp.clip(dt*fac, dt_min, dt_max), jnp.where(accept, k7, k1)), (out[2], jnp.where(accept, dt, 0.0))

    zero = jnp.zeros_like(w0)
    (t_final, _, _, _, _, _), (traj, dts) = jax.lax.scan(
        step, (jnp.zeros((), w0.dtype), jnp.zeros((), w0.dtype), w0, zero, jnp.asarray(dt_init, w0.dtype), k1_init),
        xs=None, length=N_max)
    return traj, dts, t_final, jnp.sum(dts > 0)


@partial(jax.jit, static_argnames=("acc_fn", "N_max"))
def integrate_dopri5_kahan_traj(w0, acc_fn, N_max, dt_init, atol_vec, rtol, dt_min, dt_max, Omega=0.0):
    """integrate_dopri5_scaled_traj with compensated (Kahan) summation of the state and the time.

    In float32 the update y + dt*sum(b k) loses ~1e-7 of |y| per step; over thousands of steps this
    rounding, not the truncation error, sets the energy drift. A compensation vector carries the lost
    low-order bits into the next step (XLA does not reassociate floating-point additions, so it survives
    compilation). The stages, the error estimate and the step control are unchanged.
    """
    safety = 0.9
    k1_init = _deriv(w0, acc_fn, Omega)

    def step(carry, _):
        t, ct, y, cy, dt, k1 = carry
        ks = [k1]
        for row in _DP_A:
            ks.append(_deriv(y+dt*sum(a*k for a, k in zip(row, ks)), acc_fn, Omega))
        inc = dt*sum(b*k for b, k in zip(_DP_B, ks))
        # Kahan: y_new = y + inc, with the rounding error of this addition kept in cy
        yk = inc-cy
        y_sum = y+yk
        cy_new = (y_sum-y)-yk
        k7 = _deriv(y_sum, acc_fn, Omega)
        err = dt*sum(e*k for e, k in zip(_DP_E, ks+[k7]))
        scale = atol_vec+rtol*jnp.maximum(jnp.abs(y), jnp.abs(y_sum))
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = err_norm <= 1.0
        tk = dt-ct
        t_sum = t+tk
        ct_new = (t_sum-t)-tk
        y_out = jnp.where(accept, y_sum, y)
        cy_out = jnp.where(accept, cy_new, cy)
        t_out = jnp.where(accept, t_sum, t)
        ct_out = jnp.where(accept, ct_new, ct)
        k1_new = jnp.where(accept, k7, k1)
        fac = jnp.clip(safety*jnp.power(jnp.maximum(err_norm, 1e-10), -0.2), 0.2, 5.0)
        dt_new = jnp.clip(dt*fac, dt_min, dt_max)
        return (t_out, ct_out, y_out, cy_out, dt_new, k1_new), (y_out, jnp.where(accept, dt, 0.0))

    zero = jnp.zeros_like(w0)
    (t_final, _, _, _, _, _), (traj, dts) = jax.lax.scan(
        step, (jnp.zeros((), w0.dtype), jnp.zeros((), w0.dtype), w0, zero, jnp.asarray(dt_init, w0.dtype), k1_init),
        xs=None, length=N_max)
    return traj, dts, t_final, jnp.sum(dts > 0)


@partial(jax.jit, static_argnames=("acc_fn", "N_max"))
def integrate_dopri5_scaled_traj(w0, acc_fn, N_max, dt_init, atol_vec, rtol, dt_min, dt_max, Omega=0.0):
    """Dormand-Prince RK5(4) with the same error norm, tolerances and outputs as integrate_bs23_scaled_traj.

    6 new force evaluations per attempted step (BS2(3): 3); step factor safety * err^(-1/5).
    """
    safety = 0.9
    k1_init = _deriv(w0, acc_fn, Omega)

    def step(carry, _):
        t, y, dt, k1 = carry
        ks = [k1]
        for row in _DP_A:
            ks.append(_deriv(y+dt*sum(a*k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y+dt*sum(b*k for b, k in zip(_DP_B, ks))
        k7 = _deriv(y_new, acc_fn, Omega)
        err = dt*sum(e*k for e, k in zip(_DP_E, ks+[k7]))
        scale = atol_vec+rtol*jnp.maximum(jnp.abs(y), jnp.abs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err/scale)**2))
        accept = err_norm <= 1.0
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t+dt, t)
        k1_new = jnp.where(accept, k7, k1)
        fac = jnp.clip(safety*jnp.power(jnp.maximum(err_norm, 1e-10), -0.2), 0.2, 5.0)
        dt_new = jnp.clip(dt*fac, dt_min, dt_max)
        return (t_new, y_out, dt_new, k1_new), (y_out, jnp.where(accept, dt, 0.0))

    (t_final, _, _, _), (traj, dts) = jax.lax.scan(step, (0.0, w0, dt_init, k1_init), xs=None, length=N_max)
    return traj, dts, t_final, jnp.sum(dts > 0)
