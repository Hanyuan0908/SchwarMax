import jax
import jax.numpy as jnp
from functools import partial
from constants import *
from utils import assign_regular_grid
from fourier3d import even_harmonics
from ghmoments import gauss, H0, H1, H2, H3, H4

def _deriv_barred(state, acc_fn, Omega):
    """RHS of the co-rotating frame ODE.

    State = [x, y, z, vx, vy, vz] where velocities are inertial
    components rotated into bar-frame axes.

    ODE:  dx/dt  = vx + Omega*y      dvx/dt = ax + Omega*vy
          dy/dt  = vy - Omega*x      dvy/dt = ay - Omega*vx
          dz/dt  = vz                dvz/dt = az
    """
    x, y_pos, z, vx, vy, vz = state[0], state[1], state[2], state[3], state[4], state[5]
    ax, ay, az = acc_fn(x, y_pos, z)
    return jnp.array([
        vx + Omega * y_pos,
        vy - Omega * x,
        vz,
        ax + Omega * vy,
        ay - Omega * vx,
        az,
    ])

def _compute_EJ(y, pot_fn, Omega):
    """Jacobi energy: E_J = 0.5*v^2 + Phi - Omega*(x*vy - y*vx)."""
    x, y_pos, z, vx, vy, vz = y[0], y[1], y[2], y[3], y[4], y[5]
    E_kin = 0.5 * (vx**2 + vy**2 + vz**2)
    E_pot = pot_fn(x[jnp.newaxis], y_pos[jnp.newaxis], z[jnp.newaxis])[0]
    Lz = x * vy - y_pos * vx
    return E_kin + E_pot - Omega * Lz

@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi'))
def integrate_adaptive_barred_chunked(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=1e-6,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
):
    """Adaptive BS2(3) integrator with chunked binning.

    Same physics as integrate_adaptive_barred, but instead of storing the full
    (N_max, 6) trajectory and binning at the end, it processes the orbit in
    chunks of `chunk_size` steps: each chunk stores a small (chunk_size, 6)
    trajectory buffer, bins it vectorially, and accumulates into running sums.

    Memory per orbit: O(chunk_size * 6 + num_Vbin + num_segments_Rzphi)
    instead of O(N_max * 6 + num_Vbin + num_segments_Rzphi).

    N_max must be divisible by chunk_size.
    """
    n_chunks = N_max // chunk_size

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    # BS23 error coefficients
    e1, e2, e3, e4 = -5.0/72.0, 1.0/12.0, 1.0/9.0, -1.0/8.0
    safety = 0.9

    # ── Inner scan: one RK step ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        k2 = _deriv_barred(y + 0.5 * dt * k1, acc_fn, Omega)
        k3 = _deriv_barred(y + 0.75 * dt * k2, acc_fn, Omega)
        y_new = y + dt * (2.0/9.0 * k1 + 1.0/3.0 * k2 + 4.0/9.0 * k3)
        k4 = _deriv_barred(y_new, acc_fn, Omega)

        err_vec = dt * (e1 * k1 + e2 * k2 + e3 * k3 + e4 * k4)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k4, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -1.0/3.0)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt, 0.0)
        return (t_new, y_out, dt_new, k1_new), (y_out, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # Rzphi binning (pre-rotation frame)
        R_vals = jnp.sqrt(y_sym[:, 0]**2 + y_sym[:, 1]**2)
        phi_vals = jnp.arctan2(y_sym[:, 1], y_sym[:, 0])
        Rzphi = jnp.stack([R_vals, y_sym[:, 2], phi_vals], axis=-1)

        Rzphi_indices = assign_regular_grid(Rzphi,
                                            grid_min=Rzphi_minmax[:, 0],
                                            grid_max=Rzphi_minmax[:, 1],
                                            n_bins=nRzphi,
                                            strides=Rzphi_strides)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(dt_sym, Rzphi_indices, num_segments=num_segments_Rzphi)
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated


_integrate_adaptive_chunked_vmap = jax.vmap(integrate_adaptive_barred_chunked,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None))


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi'))
def integrate_adaptive_batch_chunked(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=1e-6,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500):
    """Batch adaptive integration with chunked binning, analogous to integrate_adaptive_batch."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated = _integrate_adaptive_chunked_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum()


_integrate_adaptive_batch_chunked_vmap = jax.vmap(integrate_adaptive_batch_chunked,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None))



# ===========================================================================================================

@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'num_Vbin', 'num_segments_Rzphi'))
def integrate_adaptive_barred_withtraj(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=1e-6,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
):
    """Bogacki-Shampine RK2(3) integrator with embedded error control.

    Uses 3 acc_fn calls per step (FSAL). No pot_fn calls during integration.
    Step size controlled by local truncation error, not energy conservation.
    E_J checked only at orbit level for validity.

    Parameters
    ----------
    w0 : array (6,)
        Initial phase-space state [x, y, z, vx, vy, vz] in bar frame.
    acc_fn : callable
        Acceleration function acc_fn(x, y, z) -> (ax, ay, az) in bar frame.
    pot_fn : callable
        Potential function pot_fn(x, y, z) -> Phi (only for orbit-level E_J check).
    N_max : int
        Maximum number of scan iterations (static for jit).
    T_total : float
        Total integration time.
    dt_init : float
        Initial step size.
    Omega : float
        Bar pattern speed.
    atol : float
        Absolute error tolerance (per component).
    rtol : float
        Relative error tolerance (per component).
    dt_min, dt_max : float
        Step size bounds.

    Returns
    -------
    8-tuple: (Rzphi_bin_counts, surface_density, h1, h2, h3, h4, valid, n_accepted)
    """
    # Compute initial derivative (FSAL: reused as k1 in first step)
    k1_init = _deriv_barred(w0, acc_fn, Omega)

    # Compute initial E_J for orbit-level validity check
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    # BS23 error coefficients: err = y3 - y2
    # err = dt * (-5/72*k1 + 1/12*k2 + 1/9*k3 - 1/8*k4)
    e1, e2, e3, e4 = -5.0/72.0, 1.0/12.0, 1.0/9.0, -1.0/8.0

    safety = 0.9

    def scan_body(carry, _):
        t, y, dt, k1 = carry

        # No early stopping — all N_max iterations do useful work.
        # Orbits past T_total keep integrating; extra points improve
        # the time-averaged density/kinematics at no extra cost.

        # ── Bogacki-Shampine RK2(3) stages ──
        # k1 is carried from previous step (FSAL)
        k2 = _deriv_barred(y + 0.5 * dt * k1, acc_fn, Omega)          # stage 2
        k3 = _deriv_barred(y + 0.75 * dt * k2, acc_fn, Omega)         # stage 3
        y_new = y + dt * (2.0/9.0 * k1 + 1.0/3.0 * k2 + 4.0/9.0 * k3)  # 3rd order
        k4 = _deriv_barred(y_new, acc_fn, Omega)                       # stage 4 (FSAL)

        # ── Embedded error estimate ──
        err_vec = dt * (e1 * k1 + e2 * k2 + e3 * k3 + e4 * k4)

        # Per-component scaling (AGAMA-style)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_scaled = err_vec / scale
        err_norm = jnp.sqrt(jnp.mean(err_scaled**2))  # RMS norm

        # Accept if err_norm <= 1
        accept = err_norm <= 1.0

        # Update state
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        # FSAL: if accepted, next k1 = k4; if rejected, keep old k1
        k1_new = jnp.where(accept, k4, k1)

        # Step size adjustment: dt_new = dt * safety * err^(-1/3) for 3rd order method
        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -1.0/3.0)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = dt * scale_factor
        dt_new = jnp.clip(dt_new, dt_min, dt_max)

        valid_flag = accept.astype(jnp.float32)
        # Output dt_used for time-weighting (0 if rejected)
        dt_out = jnp.where(accept, dt, 0.0)

        return (t_new, y_out, dt_new, k1_new), (y_out, valid_flag, dt_out)

    init_carry = (0.0, w0, dt_init, k1_init)
    (t_final, y_final, dt_final, _), (y_traj, valid_mask, dt_traj) = jax.lax.scan(
        scan_body, init_carry, xs=None, length=N_max
    )
    t_traj = jnp.cumsum(dt_traj)
    x_pos = y_traj[:, :3]
    v_vel = y_traj[:, 3:] * KPCGYR_TO_KMS
    o_traj = jnp.concatenate([x_pos, v_vel], axis=-1)

    n_accepted = jnp.sum(valid_mask)

    # Orbit-level validity: check total E_J drift (same threshold as leapfrog)
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)#

    # ── Post-scan binning with dt-weighting ──
    # Rzphi binning (pre-rotation frame)
    R_vals = jnp.sqrt(y_traj[:, 0]**2 + y_traj[:, 1]**2)
    phi_vals = jnp.arctan2(y_traj[:, 1], y_traj[:, 0])
    Rzphi = jnp.stack([R_vals, y_traj[:, 2], phi_vals], axis=-1)

    # Rotation for XY projection (new convention: project onto (x_rot, y_rot),
    # line-of-sight = z_rot, matching generate_mock_correctGH.py).
    x_pos = y_traj[:, :3]
    v_vel = y_traj[:, 3:]
    x_rot = (rotation_matrix @ x_pos.T).T
    v_rot = (rotation_matrix @ v_vel.T).T
    wN_rot = jnp.concatenate([x_rot, v_rot], axis=-1)
    XY = jnp.stack([wN_rot[:, 0], wN_rot[:, 1]], axis=-1)

    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    Rzphi_indices = assign_regular_grid(Rzphi,
                                        grid_min=Rzphi_minmax[:, 0],
                                        grid_max=Rzphi_minmax[:, 1],
                                        n_bins=nRzphi,
                                        strides=Rzphi_strides)

    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    XY_indices = assign_regular_grid(XY,
                                     grid_min=XY_minmax[:, 0],
                                     grid_max=XY_minmax[:, 1],
                                     n_bins=nXY,
                                     strides=XY_strides)

    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    Vbin_indices = bin_mapping[XY_indices]

    # Time-weight: divide by T_integrated so per-orbit contributions are O(1) at unit weight.
    T_integrated = jnp.sum(dt_traj) + EPSILON
    dt_norm = dt_traj / T_integrated

    Rzphi_bin_counts = jax.ops.segment_sum(dt_norm,
                                           Rzphi_indices,
                                           num_segments=num_segments_Rzphi)

    v0_cell = v0[Vbin_indices]
    s_cell  = s[Vbin_indices]

    # vdMF / option-b GH accumulation: project on z_rot (= LOS), build sw_k = sum dt · α(y)/s · H_k(y).
    vz = wN_rot[:, 5] * KPCGYR_TO_KMS
    _y, _gau = gauss(vz, v0_cell, s_cell)
    _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

    counts = jax.ops.segment_sum(dt_norm, Vbin_indices, num_segments=num_Vbin)
    sw0    = jax.ops.segment_sum(dt_norm * _gau * _H0, Vbin_indices, num_segments=num_Vbin)
    sw1    = jax.ops.segment_sum(dt_norm * _gau * _H1, Vbin_indices, num_segments=num_Vbin)
    sw2    = jax.ops.segment_sum(dt_norm * _gau * _H2, Vbin_indices, num_segments=num_Vbin)
    sw3    = jax.ops.segment_sum(dt_norm * _gau * _H3, Vbin_indices, num_segments=num_Vbin)
    sw4    = jax.ops.segment_sum(dt_norm * _gau * _H4, Vbin_indices, num_segments=num_Vbin)

    # Un-normalised moments (dt already normalised by T_integrated above).
    h0 = sw0
    h1 = sw1
    h2 = sw2
    h3 = sw3
    h4 = sw4
    surface_density = counts / (num_per_bin * area_pixel + EPSILON)

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated, o_traj, t_traj




# ============================================================================================
#  FOURIER 3-D CONSTRAINT, TRAJECTORY-RETAINING PATH.  ADDED -- the originals above are
#  byte-identical.  Used by model.get_model_with_orbit_acc_fourier, i.e. by the digital twin.
# ============================================================================================
def integrate_adaptive_barred_withtraj_fourier(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=1e-6,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
    R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
    pow_R=None, pow_z=None, close_inner=False,
):
    """Fourier-3-D variant of integrate_adaptive_barred_withtraj.  ADDED; the original is
    byte-identical.  Only the 3-D density accumulator differs -- see the block marked
    FOURIER 3-D BLOCK below and FOURIER_3D_GRID.md.

    Bogacki-Shampine RK2(3) integrator with embedded error control.

    Uses 3 acc_fn calls per step (FSAL). No pot_fn calls during integration.
    Step size controlled by local truncation error, not energy conservation.
    E_J checked only at orbit level for validity.

    Parameters
    ----------
    w0 : array (6,)
        Initial phase-space state [x, y, z, vx, vy, vz] in bar frame.
    acc_fn : callable
        Acceleration function acc_fn(x, y, z) -> (ax, ay, az) in bar frame.
    pot_fn : callable
        Potential function pot_fn(x, y, z) -> Phi (only for orbit-level E_J check).
    N_max : int
        Maximum number of scan iterations (static for jit).
    T_total : float
        Total integration time.
    dt_init : float
        Initial step size.
    Omega : float
        Bar pattern speed.
    atol : float
        Absolute error tolerance (per component).
    rtol : float
        Relative error tolerance (per component).
    dt_min, dt_max : float
        Step size bounds.

    Returns
    -------
    8-tuple: (Rzphi_bin_counts, surface_density, h1, h2, h3, h4, valid, n_accepted)
    """
    # Compute initial derivative (FSAL: reused as k1 in first step)
    k1_init = _deriv_barred(w0, acc_fn, Omega)

    # Compute initial E_J for orbit-level validity check
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    # BS23 error coefficients: err = y3 - y2
    # err = dt * (-5/72*k1 + 1/12*k2 + 1/9*k3 - 1/8*k4)
    e1, e2, e3, e4 = -5.0/72.0, 1.0/12.0, 1.0/9.0, -1.0/8.0

    safety = 0.9

    def scan_body(carry, _):
        t, y, dt, k1 = carry

        # No early stopping — all N_max iterations do useful work.
        # Orbits past T_total keep integrating; extra points improve
        # the time-averaged density/kinematics at no extra cost.

        # ── Bogacki-Shampine RK2(3) stages ──
        # k1 is carried from previous step (FSAL)
        k2 = _deriv_barred(y + 0.5 * dt * k1, acc_fn, Omega)          # stage 2
        k3 = _deriv_barred(y + 0.75 * dt * k2, acc_fn, Omega)         # stage 3
        y_new = y + dt * (2.0/9.0 * k1 + 1.0/3.0 * k2 + 4.0/9.0 * k3)  # 3rd order
        k4 = _deriv_barred(y_new, acc_fn, Omega)                       # stage 4 (FSAL)

        # ── Embedded error estimate ──
        err_vec = dt * (e1 * k1 + e2 * k2 + e3 * k3 + e4 * k4)

        # Per-component scaling (AGAMA-style)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_scaled = err_vec / scale
        err_norm = jnp.sqrt(jnp.mean(err_scaled**2))  # RMS norm

        # Accept if err_norm <= 1
        accept = err_norm <= 1.0

        # Update state
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        # FSAL: if accepted, next k1 = k4; if rejected, keep old k1
        k1_new = jnp.where(accept, k4, k1)

        # Step size adjustment: dt_new = dt * safety * err^(-1/3) for 3rd order method
        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -1.0/3.0)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = dt * scale_factor
        dt_new = jnp.clip(dt_new, dt_min, dt_max)

        valid_flag = accept.astype(jnp.float32)
        # Output dt_used for time-weighting (0 if rejected)
        dt_out = jnp.where(accept, dt, 0.0)

        return (t_new, y_out, dt_new, k1_new), (y_out, valid_flag, dt_out)

    init_carry = (0.0, w0, dt_init, k1_init)
    (t_final, y_final, dt_final, _), (y_traj, valid_mask, dt_traj) = jax.lax.scan(
        scan_body, init_carry, xs=None, length=N_max
    )
    t_traj = jnp.cumsum(dt_traj)
    x_pos = y_traj[:, :3]
    v_vel = y_traj[:, 3:] * KPCGYR_TO_KMS
    o_traj = jnp.concatenate([x_pos, v_vel], axis=-1)

    n_accepted = jnp.sum(valid_mask)

    # Orbit-level validity: check total E_J drift (same threshold as leapfrog)
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)#

    # ── Post-scan binning with dt-weighting ──
    # ==========================================================================================
    #  THE 4-FOLD BAR SYMMETRY -- APPLIED HERE TO *EVERY* BLOCK, which the original
    #  integrate_adaptive_barred_withtraj does NOT do.  This is the whole reason a digital twin
    #  never reproduced the chi2 of the fit it was supposed to realise.
    #
    #  integrate_adaptive_barred_chunked (the FIT's integrator, integrates.py:73) expands each
    #  point into the four bar images before binning -- Rzphi, XY and the GH moments alike -- and
    #  then divides by T_acc = sum(dt_sym) = 4*sum(dt).  The factor four therefore CANCELS: the
    #  symmetrised design matrix is not four times bigger, it is a DIFFERENTLY DISTRIBUTED matrix
    #  with the same normalisation.  (An earlier version of this comment claimed the withtraj
    #  blocks were 1/4 the size and the weights four times larger.  That was wrong -- the two
    #  T_integrated conventions already differ by exactly four.)
    #
    #  So the original withtraj path solves the NNLS against the UNSYMMETRISED density and LOSVDs,
    #  i.e. a different problem from the one the sampler fitted.  MEASURED on the moregas MAP,
    #  same theta, same 7500 seeds, chi2 per fitted bin:
    #        fit path (build_model_acc_fourier, n_realizations=1)   logSig 1.468  h1 1.357
    #        twin path, unsymmetrised                               logSig 1.086  h1 23.726
    #  n_realizations is NOT the cause: the fit path at n_realizations=1 is unchanged from 4.
    #
    #  y_traj (the RETURNED trajectory) stays the identity image -- make_bestfit_package.py draws
    #  one of the four images per particle at sampling time, which is the same operation.
    # ==========================================================================================
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])
    y_sym = (y_traj[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
    dt_sym = jnp.tile(dt_traj, 4)
    R_vals = jnp.sqrt(y_sym[:, 0]**2 + y_sym[:, 1]**2)
    _az = jnp.abs(y_sym[:, 2])

    # Rotation for XY projection (new convention: project onto (x_rot, y_rot),
    # line-of-sight = z_rot, matching generate_mock_correctGH.py).
    x_pos = y_sym[:, :3]
    v_vel = y_sym[:, 3:]
    x_rot = (rotation_matrix @ x_pos.T).T
    v_rot = (rotation_matrix @ v_vel.T).T
    wN_rot = jnp.concatenate([x_rot, v_rot], axis=-1)
    XY = jnp.stack([wN_rot[:, 0], wN_rot[:, 1]], axis=-1)

    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    XY_indices = assign_regular_grid(XY,
                                     grid_min=XY_minmax[:, 0],
                                     grid_max=XY_minmax[:, 1],
                                     n_bins=nXY,
                                     strides=XY_strides)

    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    Vbin_indices = bin_mapping[XY_indices]

    # Time-weight: divide by T_integrated so per-orbit contributions are O(1) at unit weight.
    T_integrated = jnp.sum(dt_sym) + EPSILON          # = 4*sum(dt), exactly as bin_chunk does
    dt_norm = dt_sym / T_integrated

    # ring index, uniform in the transform u (u = v linear, u = log v); OUT-OF-BOX POINTS ARE
    # DROPPED, matching assign_regular_grid's sentinel behaviour -- see FOURIER_3D_GRID.md sec 6.
    _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
    _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
    _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
    _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
    _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
    _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
    _ring = _iR + nR_f*_iZ
    # close_inner=True: bin 0 runs 0 -> e_1.  jnp.maximum + jnp.clip above ALREADY map every
    # sub-lo point onto index 0; the two lower-bound terms were the only thing discarding them,
    # and deleting them is strictly less arithmetic.  See fourier3d.fourier_edges.
    _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
           ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
            (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_norm.dtype)
    _dtm = dt_norm*_in
    _H = even_harmonics(y_sym[:, 0], y_sym[:, 1], mmax)
    _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)
    Rzphi_bin_counts = jax.ops.segment_sum(
        _W, _ring, num_segments=nR_f*nZ_f).ravel()          # ring-major: ring*n_mode + mode

    v0_cell = v0[Vbin_indices]
    s_cell  = s[Vbin_indices]

    # vdMF / option-b GH accumulation: project on z_rot (= LOS), build sw_k = sum dt · α(y)/s · H_k(y).
    vz = wN_rot[:, 5] * KPCGYR_TO_KMS
    _y, _gau = gauss(vz, v0_cell, s_cell)
    _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

    counts = jax.ops.segment_sum(dt_norm, Vbin_indices, num_segments=num_Vbin)
    sw0    = jax.ops.segment_sum(dt_norm * _gau * _H0, Vbin_indices, num_segments=num_Vbin)
    sw1    = jax.ops.segment_sum(dt_norm * _gau * _H1, Vbin_indices, num_segments=num_Vbin)
    sw2    = jax.ops.segment_sum(dt_norm * _gau * _H2, Vbin_indices, num_segments=num_Vbin)
    sw3    = jax.ops.segment_sum(dt_norm * _gau * _H3, Vbin_indices, num_segments=num_Vbin)
    sw4    = jax.ops.segment_sum(dt_norm * _gau * _H4, Vbin_indices, num_segments=num_Vbin)

    # Un-normalised moments (dt already normalised by T_integrated above).
    h0 = sw0
    h1 = sw1
    h2 = sw2
    h3 = sw3
    h4 = sw4
    surface_density = counts / (num_per_bin * area_pixel + EPSILON)

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated, o_traj, t_traj




_integrate_adaptive_withtraj_fourier_vmap = jax.vmap(integrate_adaptive_barred_withtraj_fourier,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None))


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'num_Vbin', 'num_segments_Rzphi',
                                   'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner'))
def integrate_adaptive_withtraj_batch_fourier(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=1e-6,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                             R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                             pow_R=None, pow_z=None, close_inner=False):
    """Fourier variant of integrate_adaptive_withtraj_batch.  num_segments_Rzphi means
    n_ring*n_mode = nR_f*nZ_f*(1 + 2*(mmax//2))."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, _, _, y_traj, t_traj = \
        _integrate_adaptive_withtraj_fourier_vmap(
            w0, acc_fn, pot_fn, N_max, T_total,
            dt_init, Omega, atol, rtol, dt_min, dt_max,
            num_Vbin, bin_mapping, num_per_bin,
            Rzphi_minmax, XY_minmax,
            nRzphi, nXY, num_segments_Rzphi,
            v0, s, rotation_matrix,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
        close_inner)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0, A_h1, A_h2, A_h3, A_h4 = h0.T, h1.T, h2.T, h3.T, h4.T
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.
    return (A_Rzphi @ weights, A_xy @ weights, A_h0 @ weights, A_h1 @ weights,
            A_h2 @ weights, A_h3 @ weights, A_h4 @ weights, valid.sum(), y_traj, t_traj)


_integrate_adaptive_withtraj_batch_fourier_vmap = jax.vmap(integrate_adaptive_withtraj_batch_fourier,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None))

_integrate_adaptive_withtraj_vmap = jax.vmap(integrate_adaptive_barred_withtraj,
                    in_axes=(
                            0, None, None, None, 0,    # w0 per-orbit, T_total per-orbit
                            0, None,       # dt_init per-orbit, Omega broadcast
                            None, None,    # atol, rtol broadcast
                            None, None,    # dt_min, dt_max
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None))

@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'num_Vbin', 'num_segments_Rzphi'))
def integrate_adaptive_withtraj_batch(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=1e-6,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3)):
    """Batch adaptive integration over multiple orbits, analogous to integrate_batch."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, _, _, y_traj, t_traj = _integrate_adaptive_withtraj_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix)

    # New (option-b) convention: h_k = sw_k / T_integrated, un-normalised; A_h0 exposed.
    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform-average across realisations: sw_k is linear in orbit density,
    # so a plain mean is correct (no A_xy weighting needed under option-b).
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out  = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum(), y_traj, t_traj


_integrate_adaptive_withtraj_batch_vmap = jax.vmap(integrate_adaptive_withtraj_batch,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None))


# ==============================================================================================
#  FOURIER 3-D CONSTRAINT VARIANT.  ADDED -- integrate_adaptive_barred_chunked above is untouched.
#
#  The ONLY difference is the 3-D density accumulator.  Instead of binning phi into cells, it
#  accumulates the even azimuthal harmonics of each (R,|z|) ring:
#
#      A_0, c_2, s_2, c_4, s_4, ... , c_mmax, s_mmax        c_m = sum dt cos(m phi)
#
#  flattened RING-MAJOR, index = ring*n_mode + mode, ring = iR + nR*iZ.  model.py's Fourier
#  target must use the identical ordering -- it does, via target_fourier_modes(...).ravel().
#
#  R and z are binned uniformly in a monotonic transform u (u = v linear, u = log v), so linear
#  and log grids are the same code path; log_R / log_z are STATIC and compile away.
#  No arctan2: cos2phi = (x^2-y^2)/R^2, sin2phi = 2xy/R^2, then Chebyshev.
#
#  See FOURIER_3D_GRID.md.  `num_segments_Rzphi` here means n_ring*n_mode.
# ==============================================================================================
@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin',
                                   'num_segments_Rzphi', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner'))
def integrate_adaptive_barred_chunked_fourier(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=1e-6,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
    R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
    pow_R=None, pow_z=None, close_inner=False,
):
    """Adaptive BS2(3) integrator with chunked binning.

    Same physics as integrate_adaptive_barred, but instead of storing the full
    (N_max, 6) trajectory and binning at the end, it processes the orbit in
    chunks of `chunk_size` steps: each chunk stores a small (chunk_size, 6)
    trajectory buffer, bins it vectorially, and accumulates into running sums.

    Memory per orbit: O(chunk_size * 6 + num_Vbin + num_segments_Rzphi)
    instead of O(N_max * 6 + num_Vbin + num_segments_Rzphi).

    N_max must be divisible by chunk_size.
    """
    n_chunks = N_max // chunk_size

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    # BS23 error coefficients
    e1, e2, e3, e4 = -5.0/72.0, 1.0/12.0, 1.0/9.0, -1.0/8.0
    safety = 0.9

    # ── Inner scan: one RK step ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        k2 = _deriv_barred(y + 0.5 * dt * k1, acc_fn, Omega)
        k3 = _deriv_barred(y + 0.75 * dt * k2, acc_fn, Omega)
        y_new = y + dt * (2.0/9.0 * k1 + 1.0/3.0 * k2 + 4.0/9.0 * k3)
        k4 = _deriv_barred(y_new, acc_fn, Omega)

        err_vec = dt * (e1 * k1 + e2 * k2 + e3 * k3 + e4 * k4)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k4, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -1.0/3.0)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt, 0.0)
        return (t_new, y_out, dt_new, k1_new), (y_out, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # --- FOURIER RINGS: (R, |z|) index, uniform in u = v (linear) or log v (log) ---------
        # ONE IMAGE, NOT FOUR.  The 4-fold bar symmetry sends (x,y,z) to (x,y,-z), (-x,-y,z) and
        # (-x,-y,-z): all four share R and |z|, and cos(m(phi+pi)) = cos(m phi) for EVEN m, so all
        # four land on the SAME (ring, mode) entry with the same weight.  Binning y_sym therefore
        # does exactly 4x the work for exactly the same answer; bin y_chunk and multiply by 4.
        # VERIFIED numerically against the 4-fold expansion: agreement 7.9e-16 (float64).
        # This matters because the weight matrix is n_mode WIDE -- at chunk_size 100 the
        # symmetrised version materialises (400, 7) per chunk per orbit inside a vmapped scan.
        # The regular-grid path cannot do this: its four images fall in FOUR DIFFERENT phi cells.
        # NOTE the arctan2 that used to sit here is gone -- the Fourier path never needs phi.
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        # uniform in a monotonic transform: pow_* (1 linear, 0.5 sqrt) wins over log_*
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        # DROP out-of-box points, exactly as assign_regular_grid does (it sends them to the
        # sentinel index n_bins.prod(), which segment_sum then discards).  Without this the clip
        # above dumps every excursion beyond R_hi / above z_hi -- and everything inside R_lo /
        # below z_lo -- onto the boundary rings, which the analytic target does not contain.
        # MEASURED on the moregas MAP, log grid R 0.1-10 / |z| 0.05-3: clipping gave
        # A_0(model)/A_0(target) = 1.276 overall and 1.751 in the outermost ring.
        # close_inner=True: bin 0 runs 0 -> e_1 -- see fourier3d.fourier_edges.  The UPPER
        # bounds always stay; beyond R_hi / above z_hi the target genuinely has no cell.
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0            # x4 = the three other bar images, exactly
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)          # (N, 2*(mmax//2))
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(
            _W, _ring, num_segments=nR_f*nZ_f).ravel()          # ring-major flatten
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated


_integrate_adaptive_chunked_fourier_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier,
    in_axes=(
            0, None, None, None, 0,
            0, None,
            None, None,
            None, None,
            None, None, None,
            None, None,
            None, None, None,
            None, None, None,
            None,
            None, None, None, None, None,
            None, None, None, None, None, None, None))


def integrate_adaptive_batch_chunked_fourier(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=1e-6,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500,
                             mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                             R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                             pow_R=None, pow_z=None, close_inner=False):
    """Fourier-constraint batch integration.  ADDED; integrate_adaptive_batch_chunked untouched.

    Identical to it except the 3-D accumulator returns the even azimuthal harmonics of each
    (R,|z|) ring, flattened RING-MAJOR as ring*n_mode + mode.  `num_segments_Rzphi` therefore
    means n_ring*n_mode = nR_f*nZ_f*(1 + 2*(mmax//2)).  See FOURIER_3D_GRID.md."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated = _integrate_adaptive_chunked_fourier_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
        close_inner)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum()


_integrate_adaptive_batch_chunked_fourier_vmap = jax.vmap(integrate_adaptive_batch_chunked_fourier,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None))



# ============================================================================================
#  DORMAND-PRINCE 5(4) WITH DENSE OUTPUT, CHUNKED BINNING.  ADDED 2026-10-21 (SchwarMAX-OmegaCen)
#  -- every function above is unchanged.  Drop-in counterparts of integrate_adaptive_barred_chunked,
#  integrate_adaptive_batch_chunked and their vmaps (and, further down, of the Fourier 3-D versions):
#  same arguments and outputs, plus n_sub (dense states per step, static).  Default rtol 2e-5, to be used
#  with N_max = 1800 at galaxy scale.  Validation: SchwarMAX-OmegaCen/integrator_test/compare_dopri5_package.py.
# ============================================================================================
_DP5_A = ((1/5,),
          (3/40, 9/40),
          (44/45, -56/15, 32/9),
          (19372/6561, -25360/2187, 64448/6561, -212/729),
          (9017/3168, -355/33, 46732/5247, 49/176, -5103/18656))
_DP5_B = (35/384, 0., 500/1113, 125/192, -2187/6784, 11/84)
_DP5_E = (71/57600, 0., -71/16695, 71/1920, -17253/339200, 22/525, -1/40)
# Continuous extension of order 4: y(t + x h) = y + h * sum_i k_i * sum_j P[i, j] x^(j+1); at x = 1 it gives y_new.
# Plain tuples, turned into arrays inside the integrator so they take the precision in force at trace time.
_DP5_DENSE_P = (
    [1., -8048581381/2820520608, 8663915743/2820520608, -12715105075/11282082432],
    [0., 0., 0., 0.],
    [0., 131558114200/32700410799, -68118460800/10900136933, 87487479700/32700410799],
    [0., -1754552775/470086768, 14199869525/1410260304, -10690763975/1880347072],
    [0., 127303824393/49829197408, -318862633887/49829197408, 701980252875/199316789632],
    [0., -282668133/205662961, 2019193451/616988883, -1453857185/822651844],
    [0., 40617522/29380423, -110615467/29380423, 69997945/29380423])


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi', 'n_sub'))
def integrate_adaptive_barred_chunked_dopri5(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=2e-5,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    n_sub=4,
):
    """Adaptive Dormand-Prince RK5(4) integrator with dense output and chunked binning.

    Same arguments, binning (4-fold symmetry, Rzphi cells, XY/Voronoi bins, GH sums h0..h4),
    normalisation, validity test and outputs as integrate_adaptive_barred_chunked, with:
      - the step: Dormand-Prince 5(4) (6 force evaluations per attempted step, FSAL), step factor
        safety * err^(-1/5); the error norm, atol/rtol, dt_min/dt_max and acceptance are unchanged;
      - the samples: each step contributes n_sub states from the 4th-order continuous extension
        (Hairer, Norsett & Wanner; scipy RK45.P) at x = (j + 1/2)/n_sub, each with weight dt/n_sub,
        instead of one end state with weight dt. They use the step's own stages, so they cost no
        force evaluations; with long 5th-order steps they keep the time averages fine-grained.
    The same rtol is far more accurate here than for BS2(3); do not reuse the BS2(3) value.
    Galaxy-scale default (rotating-bar test potential, SchwarMAX-OmegaCen/integrator_test):
    rtol = 2e-5 with N_max = 1800 costs 10,800 force evaluations per orbit (BS2(3) at rtol 1e-4 with
    5000 steps: 15,000), completes ~47 circular periods (41) and keeps max |dE_J/E_J| at median 5.7e-5,
    p90 1.8e-4, worst 8.6e-4 (1.0e-3, 2.3e-3, 8.4e-3); the same holds in float32 (6.2e-5, 2.0e-4, 1.5e-3).
    Star clusters with a central black hole: rtol 1e-7 reaches 1e-4 only in float64; for float32 see
    docs/devlog_omegacen.md. N_max must be a multiple of chunk_size (checked; 1800 works with 100, 300, 600).
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)          # (n_sub, 4)

    # ── Inner scan: one Dormand-Prince 5(4) step with dense output ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)                                # FSAL
        K = jnp.stack(ks + [k7])                                                 # (7, 6)

        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        # dense output: n_sub states inside [t, t + dt] from the same stages
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))                    # (n_sub, 6)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # Rzphi binning (pre-rotation frame)
        R_vals = jnp.sqrt(y_sym[:, 0]**2 + y_sym[:, 1]**2)
        phi_vals = jnp.arctan2(y_sym[:, 1], y_sym[:, 0])
        Rzphi = jnp.stack([R_vals, y_sym[:, 2], phi_vals], axis=-1)

        Rzphi_indices = assign_regular_grid(Rzphi,
                                            grid_min=Rzphi_minmax[:, 0],
                                            grid_max=Rzphi_minmax[:, 1],
                                            n_bins=nRzphi,
                                            strides=Rzphi_strides)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(dt_sym, Rzphi_indices, num_segments=num_segments_Rzphi)
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk: (chunk_size, n_sub, 6) dense states -> (chunk_size * n_sub, 6)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated


_integrate_adaptive_chunked_dopri5_vmap = jax.vmap(integrate_adaptive_barred_chunked_dopri5,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None))


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi', 'n_sub'))
def integrate_adaptive_batch_chunked_dopri5(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=2e-5,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500, n_sub=4):
    """integrate_adaptive_batch_chunked with the Dormand-Prince 5(4) dense-output integrator."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated = _integrate_adaptive_chunked_dopri5_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size, n_sub)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum()


_integrate_adaptive_batch_chunked_dopri5_vmap = jax.vmap(integrate_adaptive_batch_chunked_dopri5,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None))


# --------------------------------------------------------------------------------------------
#  Fourier 3-D counterparts (used by build_model_acc_fourier / build_model_acc_meff_fourier).
# --------------------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin',
                                   'num_segments_Rzphi', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner', 'n_sub'))
def integrate_adaptive_barred_chunked_fourier_dopri5(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=2e-5,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
    R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
    pow_R=None, pow_z=None, close_inner=False,
    n_sub=4,
):
    """integrate_adaptive_barred_chunked_fourier with the Dormand-Prince 5(4) dense-output step.

    Same arguments (plus n_sub), Fourier-ring 3-D accumulator, XY/Voronoi bins, GH sums, normalisation,
    validity test and outputs as integrate_adaptive_barred_chunked_fourier; the step and the sampling are
    those of integrate_adaptive_barred_chunked_dopri5 (n_sub dense-output states per step, weight dt/n_sub).
    Galaxy-scale default (rotating-bar test potential, SchwarMAX-OmegaCen/integrator_test):
    rtol = 2e-5 with N_max = 1800 costs 10,800 force evaluations per orbit (BS2(3) at rtol 1e-4 with
    5000 steps: 15,000), completes ~47 circular periods (41) and keeps max |dE_J/E_J| at median 5.7e-5,
    p90 1.8e-4, worst 8.6e-4 (1.0e-3, 2.3e-3, 8.4e-3); the same holds in float32 (6.2e-5, 2.0e-4, 1.5e-3).
    Star clusters with a central black hole: rtol 1e-7 reaches 1e-4 only in float64; for float32 see
    docs/devlog_omegacen.md. N_max must be a multiple of chunk_size (checked; 1800 works with 100, 300, 600).
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)          # (n_sub, 4)

    # ── Inner scan: one Dormand-Prince 5(4) step with dense output ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)                                # FSAL
        K = jnp.stack(ks + [k7])                                                 # (7, 6)

        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        # dense output: n_sub states inside [t, t + dt] from the same stages
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))                    # (n_sub, 6)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # --- FOURIER RINGS: (R, |z|) index, uniform in u = v (linear) or log v (log) ---------
        # ONE IMAGE, NOT FOUR.  The 4-fold bar symmetry sends (x,y,z) to (x,y,-z), (-x,-y,z) and
        # (-x,-y,-z): all four share R and |z|, and cos(m(phi+pi)) = cos(m phi) for EVEN m, so all
        # four land on the SAME (ring, mode) entry with the same weight.  Binning y_sym therefore
        # does exactly 4x the work for exactly the same answer; bin y_chunk and multiply by 4.
        # VERIFIED numerically against the 4-fold expansion: agreement 7.9e-16 (float64).
        # This matters because the weight matrix is n_mode WIDE -- at chunk_size 100 the
        # symmetrised version materialises (400, 7) per chunk per orbit inside a vmapped scan.
        # The regular-grid path cannot do this: its four images fall in FOUR DIFFERENT phi cells.
        # NOTE the arctan2 that used to sit here is gone -- the Fourier path never needs phi.
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        # uniform in a monotonic transform: pow_* (1 linear, 0.5 sqrt) wins over log_*
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        # DROP out-of-box points, exactly as assign_regular_grid does (it sends them to the
        # sentinel index n_bins.prod(), which segment_sum then discards).  Without this the clip
        # above dumps every excursion beyond R_hi / above z_hi -- and everything inside R_lo /
        # below z_lo -- onto the boundary rings, which the analytic target does not contain.
        # MEASURED on the moregas MAP, log grid R 0.1-10 / |z| 0.05-3: clipping gave
        # A_0(model)/A_0(target) = 1.276 overall and 1.751 in the outermost ring.
        # close_inner=True: bin 0 runs 0 -> e_1 -- see fourier3d.fourier_edges.  The UPPER
        # bounds always stay; beyond R_hi / above z_hi the target genuinely has no cell.
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0            # x4 = the three other bar images, exactly
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)          # (N, 2*(mmax//2))
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(
            _W, _ring, num_segments=nR_f*nZ_f).ravel()          # ring-major flatten
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk: (chunk_size, n_sub, 6) dense states -> (chunk_size * n_sub, 6)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated


_integrate_adaptive_chunked_fourier_dopri5_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5,
    in_axes=(
            0, None, None, None, 0,
            0, None,
            None, None,
            None, None,
            None, None, None,
            None, None,
            None, None, None,
            None, None, None,
            None,
            None, None, None, None, None,
            None, None, None, None, None, None, None,
            None))


def integrate_adaptive_batch_chunked_fourier_dopri5(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=2e-5,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500,
                             mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                             R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                             pow_R=None, pow_z=None, close_inner=False, n_sub=4):
    """integrate_adaptive_batch_chunked_fourier with the Dormand-Prince 5(4) dense-output integrator."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated = _integrate_adaptive_chunked_fourier_dopri5_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
        close_inner, n_sub)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum()


_integrate_adaptive_batch_chunked_fourier_dopri5_vmap = jax.vmap(integrate_adaptive_batch_chunked_fourier_dopri5,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None,
                            None))


# --------------------------------------------------------------------------------------------
#  Proper-motion channels (SchwarMAX-OmegaCen, 2026-10-21): the Dormand-Prince chunked integrators
#  above, plus Gauss-Hermite sums of the two sky-plane velocity components in their own Voronoi bins.
#  Generated from the source text of integrate_adaptive_barred_chunked_dopri5 and
#  integrate_adaptive_batch_chunked_dopri5: every line of the line-of-sight path is the same.
# --------------------------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi', 'n_sub',
                                   'num_PMbin', 'pm_polar'))
def integrate_adaptive_barred_chunked_dopri5_pm(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=2e-5,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    n_sub=4,
    num_PMbin=1028, pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
    v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0,
    pm_polar=True,
):
    """integrate_adaptive_barred_chunked_dopri5 plus Gauss-Hermite sums of the two sky-plane (proper-motion)
    velocity components.

    Everything the parent function computes is computed with the same code and returned first, unchanged
    (Rzphi, surface density and line-of-sight h0..h4 in the `bin_mapping` bins, valid, n_accepted,
    T_integrated). In addition, from the same samples (dense output, 4-fold images, rotation):
      - the two sky-plane components of each sample's velocity after `rotation_matrix` (km/s): with
        pm_polar=True (STATIC, default) the radial and tangential components about the projected origin,
        v_R = (X v_X + Y v_Y)/R and v_T = (X v_Y - Y v_X)/R with R = sqrt(X^2 + Y^2), as in proper-motion
        maps of star clusters; with pm_polar=False the components along the projected X and Y axes;
      - binned with their own Voronoi mapping `pm_bin_mapping` (num_PMbin bins, STATIC) on the same XY pixel
        grid as `bin_mapping`; pixels outside the proper-motion footprint map to -1, as in `bin_mapping`;
      - each component about its own per-bin base Gaussian (v0_pm[c], s_pm[c]), c = 0 (v_R or v_X), 1 (v_T or
        v_Y), with the same un-normalised sums as the line-of-sight channel, sw_k = sum dt N(v; v0, s) H_k.
    Extra outputs: pm_surface_density (num_PMbin,), the time-weighted mass in each proper-motion bin per unit
    area (as surface_density), and pm_h (2, num_PMbin, 5)[c, b, k] = sw_k / T_integrated. Invalid orbits get
    zeros, as in the parent. The 11 proper-motion sums use one segment_sum per chunk.
    This version carries the regular (linear) Rzphi 3-D grid. For omega Cen use the Fourier-ring version,
    integrate_adaptive_barred_chunked_fourier_dopri5_pm (log-spaced rings); its proper-motion outputs are
    identical to these.
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)          # (n_sub, 4)

    # ── Inner scan: one Dormand-Prince 5(4) step with dense output ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)                                # FSAL
        K = jnp.stack(ks + [k7])                                                 # (7, 6)

        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        # dense output: n_sub states inside [t, t + dt] from the same stages
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))                    # (n_sub, 6)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # Rzphi binning (pre-rotation frame)
        R_vals = jnp.sqrt(y_sym[:, 0]**2 + y_sym[:, 1]**2)
        phi_vals = jnp.arctan2(y_sym[:, 1], y_sym[:, 0])
        Rzphi = jnp.stack([R_vals, y_sym[:, 2], phi_vals], axis=-1)

        Rzphi_indices = assign_regular_grid(Rzphi,
                                            grid_min=Rzphi_minmax[:, 0],
                                            grid_max=Rzphi_minmax[:, 1],
                                            n_bins=nRzphi,
                                            strides=Rzphi_strides)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(dt_sym, Rzphi_indices, num_segments=num_segments_Rzphi)
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        # Proper-motion channels: the two sky-plane components, own bins and base Gaussians
        PMbin_indices = pm_bin_mapping[XY_indices]
        vX = v_rot[:, 0] * KPCGYR_TO_KMS
        vY = v_rot[:, 1] * KPCGYR_TO_KMS
        if pm_polar:
            R_sky = jnp.sqrt(x_rot[:, 0]**2 + x_rot[:, 1]**2) + EPSILON
            cos_p, sin_p = x_rot[:, 0] / R_sky, x_rot[:, 1] / R_sky
            v_pm = (cos_p * vX + sin_p * vY, cos_p * vY - sin_p * vX)          # (v_R, v_T)
        else:
            v_pm = (vX, vY)
        pm_cols = [dt_sym]
        for c in range(2):
            _yp, _gp = gauss(v_pm[c], v0_pm[c][PMbin_indices], s_pm[c][PMbin_indices])
            w_p = _gp * dt_sym
            pm_cols += [w_p * H0(_yp), w_p * H1(_yp), w_p * H2(_yp), w_p * H3(_yp), w_p * H4(_yp)]
        pm_acc = pm_acc + jax.ops.segment_sum(jnp.stack(pm_cols, axis=1), PMbin_indices, num_segments=num_PMbin)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk: (chunk_size, n_sub, 6) dense states -> (chunk_size * n_sub, 6)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
        jnp.zeros((num_PMbin, 11)),     # pm_acc: mass, then h0..h4 of each component
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    pm_surface_density = (pm_acc[:, 0] / T_integrated) / (num_per_PMbin * area_pixel + EPSILON)
    pm_h = jnp.transpose(pm_acc[:, 1:].reshape(num_PMbin, 2, 5), (1, 0, 2)) / T_integrated   # (2, num_PMbin, 5)
    pm_surface_density = jnp.where(valid > 0.5, pm_surface_density, jnp.zeros_like(pm_surface_density))
    pm_h = jnp.where(valid > 0.5, pm_h, jnp.zeros_like(pm_h))

    return (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
            pm_surface_density, pm_h)


_integrate_adaptive_chunked_dopri5_pm_vmap = jax.vmap(integrate_adaptive_barred_chunked_dopri5_pm,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None,
                            None, None, None,
                            None, None,
                            None))


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi', 'n_sub',
                                   'num_PMbin', 'pm_polar'))
def integrate_adaptive_batch_chunked_dopri5_pm(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=2e-5,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500, n_sub=4,
                             num_PMbin=1028, pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
                             v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0,
                             pm_polar=True):
    """integrate_adaptive_batch_chunked_dopri5 plus the proper-motion channels of
    integrate_adaptive_barred_chunked_dopri5_pm, averaged over realisations in the same way.

    Returns the 8 outputs of integrate_adaptive_batch_chunked_dopri5, then pm_surface_density (num_PMbin,)
    and pm_h (2, num_PMbin, 5).
    """

    (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
     pm_surface_density, pm_h) = _integrate_adaptive_chunked_dopri5_pm_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size, n_sub,
        num_PMbin, pm_bin_mapping, num_per_PMbin,
        v0_pm, s_pm,
        pm_polar)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    pm_surface_density_out = pm_surface_density.T @ weights
    pm_h_out = jnp.tensordot(weights, pm_h, axes=(0, 0))          # (2, num_PMbin, 5)

    return (Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum(),
            pm_surface_density_out, pm_h_out)


_integrate_adaptive_batch_chunked_dopri5_pm_vmap = jax.vmap(integrate_adaptive_batch_chunked_dopri5_pm,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None,
                            None, None, None,
                            None, None,
                            None))


# --------------------------------------------------------------------------------------------
#  Proper-motion channels on the Fourier 3-D block (SchwarMAX-OmegaCen, 2026-10-21): generated from the
#  source text of integrate_adaptive_barred_chunked_fourier_dopri5 / integrate_adaptive_batch_chunked_
#  fourier_dopri5 with the same proper-motion block as *_chunked_dopri5_pm. The intended omega Cen path.
# --------------------------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin',
                                   'num_segments_Rzphi', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner', 'n_sub', 'num_PMbin', 'pm_polar'))
def integrate_adaptive_barred_chunked_fourier_dopri5_pm(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=2e-5,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
    R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
    pow_R=None, pow_z=None, close_inner=False,
    n_sub=4,
    num_PMbin=1028, pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
    v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0,
    pm_polar=True,
):
    """integrate_adaptive_barred_chunked_fourier_dopri5 plus Gauss-Hermite sums of the two sky-plane
    (proper-motion) velocity components: the Fourier-ring 3-D target (log/power-spaced rings in R and |z|,
    even harmonics up to mmax; mmax = 0 for an axisymmetric model) with proper motions. This is the
    integrator for omega Cen (SchwarMAX-OmegaCen).

    Everything the parent computes is computed with the same code and returned first, unchanged (Fourier
    3-D block, surface density and line-of-sight h0..h4 in the `bin_mapping` bins, valid, n_accepted,
    T_integrated). The proper-motion channels are those of integrate_adaptive_barred_chunked_dopri5_pm:
      - v_R = (X v_X + Y v_Y)/R and v_T = (X v_Y - Y v_X)/R about the projected origin (pm_polar=True,
        STATIC, default), or v_X, v_Y (pm_polar=False), in km/s, after `rotation_matrix`;
      - binned with their own Voronoi mapping `pm_bin_mapping` (num_PMbin bins, STATIC) on the same XY
        pixel grid as `bin_mapping`, which must also end with the -1 sentinel for samples off the grid;
      - each component about its own base Gaussian (v0_pm[c], s_pm[c]), sw_k = sum dt N(v; v0, s) H_k.
    Extra outputs: pm_surface_density (num_PMbin,) and pm_h (2, num_PMbin, 5)[c, b, k] = sw_k / T_integrated;
    zero for invalid orbits.
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)          # (n_sub, 4)

    # ── Inner scan: one Dormand-Prince 5(4) step with dense output ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)                                # FSAL
        K = jnp.stack(ks + [k7])                                                 # (7, 6)

        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        # dense output: n_sub states inside [t, t + dt] from the same stages
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))                    # (n_sub, 6)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # --- FOURIER RINGS: (R, |z|) index, uniform in u = v (linear) or log v (log) ---------
        # ONE IMAGE, NOT FOUR.  The 4-fold bar symmetry sends (x,y,z) to (x,y,-z), (-x,-y,z) and
        # (-x,-y,-z): all four share R and |z|, and cos(m(phi+pi)) = cos(m phi) for EVEN m, so all
        # four land on the SAME (ring, mode) entry with the same weight.  Binning y_sym therefore
        # does exactly 4x the work for exactly the same answer; bin y_chunk and multiply by 4.
        # VERIFIED numerically against the 4-fold expansion: agreement 7.9e-16 (float64).
        # This matters because the weight matrix is n_mode WIDE -- at chunk_size 100 the
        # symmetrised version materialises (400, 7) per chunk per orbit inside a vmapped scan.
        # The regular-grid path cannot do this: its four images fall in FOUR DIFFERENT phi cells.
        # NOTE the arctan2 that used to sit here is gone -- the Fourier path never needs phi.
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        # uniform in a monotonic transform: pow_* (1 linear, 0.5 sqrt) wins over log_*
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        # DROP out-of-box points, exactly as assign_regular_grid does (it sends them to the
        # sentinel index n_bins.prod(), which segment_sum then discards).  Without this the clip
        # above dumps every excursion beyond R_hi / above z_hi -- and everything inside R_lo /
        # below z_lo -- onto the boundary rings, which the analytic target does not contain.
        # MEASURED on the moregas MAP, log grid R 0.1-10 / |z| 0.05-3: clipping gave
        # A_0(model)/A_0(target) = 1.276 overall and 1.751 in the outermost ring.
        # close_inner=True: bin 0 runs 0 -> e_1 -- see fourier3d.fourier_edges.  The UPPER
        # bounds always stay; beyond R_hi / above z_hi the target genuinely has no cell.
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0            # x4 = the three other bar images, exactly
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)          # (N, 2*(mmax//2))
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(
            _W, _ring, num_segments=nR_f*nZ_f).ravel()          # ring-major flatten
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        # Proper-motion channels: the two sky-plane components, own bins and base Gaussians
        PMbin_indices = pm_bin_mapping[XY_indices]
        vX = v_rot[:, 0] * KPCGYR_TO_KMS
        vY = v_rot[:, 1] * KPCGYR_TO_KMS
        if pm_polar:
            R_sky = jnp.sqrt(x_rot[:, 0]**2 + x_rot[:, 1]**2) + EPSILON
            cos_p, sin_p = x_rot[:, 0] / R_sky, x_rot[:, 1] / R_sky
            v_pm = (cos_p * vX + sin_p * vY, cos_p * vY - sin_p * vX)          # (v_R, v_T)
        else:
            v_pm = (vX, vY)
        pm_cols = [dt_sym]
        for c in range(2):
            _yp, _gp = gauss(v_pm[c], v0_pm[c][PMbin_indices], s_pm[c][PMbin_indices])
            w_p = _gp * dt_sym
            pm_cols += [w_p * H0(_yp), w_p * H1(_yp), w_p * H2(_yp), w_p * H3(_yp), w_p * H4(_yp)]
        pm_acc = pm_acc + jax.ops.segment_sum(jnp.stack(pm_cols, axis=1), PMbin_indices, num_segments=num_PMbin)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk: (chunk_size, n_sub, 6) dense states -> (chunk_size * n_sub, 6)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
        jnp.zeros((num_PMbin, 11)),     # pm_acc: mass, then h0..h4 of each component
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    pm_surface_density = (pm_acc[:, 0] / T_integrated) / (num_per_PMbin * area_pixel + EPSILON)
    pm_h = jnp.transpose(pm_acc[:, 1:].reshape(num_PMbin, 2, 5), (1, 0, 2)) / T_integrated   # (2, num_PMbin, 5)
    pm_surface_density = jnp.where(valid > 0.5, pm_surface_density, jnp.zeros_like(pm_surface_density))
    pm_h = jnp.where(valid > 0.5, pm_h, jnp.zeros_like(pm_h))

    return (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
            pm_surface_density, pm_h)


_integrate_adaptive_chunked_fourier_dopri5_pm_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5_pm,
    in_axes=(
            0, None, None, None, 0,
            0, None,
            None, None,
            None, None,
            None, None, None,
            None, None,
            None, None, None,
            None, None, None,
            None,
            None, None, None, None, None,
            None, None, None, None, None, None, None,
            None,
            None, None, None,
            None, None,
            None))


def integrate_adaptive_batch_chunked_fourier_dopri5_pm(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=2e-5,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500,
                             mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                             R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                             pow_R=None, pow_z=None, close_inner=False, n_sub=4,
                             num_PMbin=1028, pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
                             v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0,
                             pm_polar=True):
    """integrate_adaptive_batch_chunked_fourier_dopri5 plus the proper-motion channels of
    integrate_adaptive_barred_chunked_fourier_dopri5_pm, averaged over realisations in the same way.

    Returns the 8 outputs of integrate_adaptive_batch_chunked_fourier_dopri5, then pm_surface_density
    (num_PMbin,) and pm_h (2, num_PMbin, 5).
    """

    (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
     pm_surface_density, pm_h) = _integrate_adaptive_chunked_fourier_dopri5_pm_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
        close_inner, n_sub,
        num_PMbin, pm_bin_mapping, num_per_PMbin,
        v0_pm, s_pm,
        pm_polar)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    pm_surface_density_out = pm_surface_density.T @ weights
    pm_h_out = jnp.tensordot(weights, pm_h, axes=(0, 0))          # (2, num_PMbin, 5)

    return (Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum(),
            pm_surface_density_out, pm_h_out)


_integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap = jax.vmap(integrate_adaptive_batch_chunked_fourier_dopri5_pm,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None,
                            None,
                            None, None, None,
                            None, None,
                            None))


# ======================================================================================
# LUMINOSITY-WEIGHTED binning (ADDED; nothing above is modified).  The observable
# channels -- the Voronoi surface density and the GH moments h0..h4 -- deposit
# dt/Upsilon(R); the 3-D Fourier ring block keeps dt.  Generated from the source text
# of the dopri5 Fourier pair, so every other line is theirs.
# ======================================================================================
@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin',
                                   'num_segments_Rzphi', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner', 'n_sub', 'inv_ups_fn'))
def integrate_adaptive_barred_chunked_fourier_dopri5_ml(
    w0, acc_fn, pot_fn, N_max, T_total,
    dt_init=0.010, Omega=0.0,
    atol=1e-8, rtol=2e-5,
    dt_min=1e-5, dt_max=0.1,
    num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
    num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
    Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
    XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
    nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
    num_segments_Rzphi=360,
    v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
    rotation_matrix=jnp.eye(3),
    chunk_size=500,
    mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
    R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
    pow_R=None, pow_z=None, close_inner=False,
    n_sub=4,
    inv_ups_fn=None,
):
    """LUMINOSITY-WEIGHTED variant: the observable channels deposit dt/Upsilon(R).

    inv_ups_fn : callable R -> 1/Upsilon(R), STATIC.  Each dense-output sample contributes
        dt / Upsilon(R) to the Voronoi surface density and to the five GH sums, instead of dt.
        The 3-D Fourier ring block keeps dt, so it stays the MASS distribution that is
        self-consistent with the potential the orbits were integrated in.
        None reproduces the parent bit-for-bit.

    UNITS.  T_integrated is UNCHANGED (the sum of dt).  It is what makes a library column a
    PER-UNIT-ORBIT-MASS quantity: dt/T is the fraction of its time the orbit spends at each
    sample.  With the 1/Upsilon factor the xy and GH columns become LIGHT per unit orbit mass
    while the Rzphi columns stay MASS per unit orbit mass, so the NNLS weights remain MASSES
    and  sum_i w_i A_xy,i,b  is the LIGHT in bin b.  The caller therefore passes the observed
    surface photometry as the xy target with NO conversion (mass_to_light_ratio = 1) and feeds
    the potential a density that is already Upsilon(R) * light.

    THE SAME Upsilon MUST BE USED IN BOTH PLACES.  A mismatch is silent and would look exactly
    like a real gradient.

    Parent docstring follows.
    integrate_adaptive_barred_chunked_fourier with the Dormand-Prince 5(4) dense-output step.

    Same arguments (plus n_sub), Fourier-ring 3-D accumulator, XY/Voronoi bins, GH sums, normalisation,
    validity test and outputs as integrate_adaptive_barred_chunked_fourier; the step and the sampling are
    those of integrate_adaptive_barred_chunked_dopri5 (n_sub dense-output states per step, weight dt/n_sub).
    Galaxy-scale default (rotating-bar test potential, SchwarMAX-OmegaCen/integrator_test):
    rtol = 2e-5 with N_max = 1800 costs 10,800 force evaluations per orbit (BS2(3) at rtol 1e-4 with
    5000 steps: 15,000), completes ~47 circular periods (41) and keeps max |dE_J/E_J| at median 5.7e-5,
    p90 1.8e-4, worst 8.6e-4 (1.0e-3, 2.3e-3, 8.4e-3); the same holds in float32 (6.2e-5, 2.0e-4, 1.5e-3).
    Star clusters with a central black hole: rtol 1e-7 reaches 1e-4 only in float64; for float32 see
    docs/devlog_omegacen.md. N_max must be a multiple of chunk_size (checked; 1800 works with 100, 300, 600).
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
    Rzphi_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nRzphi[:-1])])
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    # 4-fold bar symmetry signs
    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    # Initial derivative and E_J
    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)          # (n_sub, 4)

    # ── Inner scan: one Dormand-Prince 5(4) step with dense output ──
    def rk_step(carry, _):
        t, y, dt, k1 = carry

        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)                                # FSAL
        K = jnp.stack(ks + [k7])                                                 # (7, 6)

        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0

        # dense output: n_sub states inside [t, t + dt] from the same stages
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))                    # (n_sub, 6)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    # ── Bin a chunk of trajectory points (vectorized) ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)
        # ---- LUMINOSITY weight for the OBSERVABLE channels ------------------------------
        # All four bar images share R (the symmetry only flips signs), so evaluate
        # 1/Upsilon once on the chunk and tile it exactly as dt_sym is tiled.
        if inv_ups_fn is None:
            w_light = dt_sym
        else:
            _R_ml = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
            w_light = dt_sym * jnp.tile(inv_ups_fn(_R_ml), 4)

        # --- FOURIER RINGS: (R, |z|) index, uniform in u = v (linear) or log v (log) ---------
        # ONE IMAGE, NOT FOUR.  The 4-fold bar symmetry sends (x,y,z) to (x,y,-z), (-x,-y,z) and
        # (-x,-y,-z): all four share R and |z|, and cos(m(phi+pi)) = cos(m phi) for EVEN m, so all
        # four land on the SAME (ring, mode) entry with the same weight.  Binning y_sym therefore
        # does exactly 4x the work for exactly the same answer; bin y_chunk and multiply by 4.
        # VERIFIED numerically against the 4-fold expansion: agreement 7.9e-16 (float64).
        # This matters because the weight matrix is n_mode WIDE -- at chunk_size 100 the
        # symmetrised version materialises (400, 7) per chunk per orbit inside a vmapped scan.
        # The regular-grid path cannot do this: its four images fall in FOUR DIFFERENT phi cells.
        # NOTE the arctan2 that used to sit here is gone -- the Fourier path never needs phi.
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        # uniform in a monotonic transform: pow_* (1 linear, 0.5 sqrt) wins over log_*
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        # DROP out-of-box points, exactly as assign_regular_grid does (it sends them to the
        # sentinel index n_bins.prod(), which segment_sum then discards).  Without this the clip
        # above dumps every excursion beyond R_hi / above z_hi -- and everything inside R_lo /
        # below z_lo -- onto the boundary rings, which the analytic target does not contain.
        # MEASURED on the moregas MAP, log grid R 0.1-10 / |z| 0.05-3: clipping gave
        # A_0(model)/A_0(target) = 1.276 overall and 1.751 in the outermost ring.
        # close_inner=True: bin 0 runs 0 -> e_1 -- see fourier3d.fourier_edges.  The UPPER
        # bounds always stay; beyond R_hi / above z_hi the target genuinely has no cell.
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0            # x4 = the three other bar images, exactly
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)          # (N, 2*(mmax//2))
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        # XY binning (post-rotation)
        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)

        XY_indices = assign_regular_grid(XY,
                                         grid_min=XY_minmax[:, 0],
                                         grid_max=XY_minmax[:, 1],
                                         n_bins=nXY,
                                         strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        # GH moment accumulation (unnormalized — we normalize at the end)
        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(
            _W, _ring, num_segments=nR_f*nZ_f).ravel()          # ring-major flatten
        counts_acc = counts_acc + jax.ops.segment_sum(w_light, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)

        h0 = jax.ops.segment_sum(_gau * w_light * _H0, Vbin_indices, num_segments=num_Vbin)
        h1 = jax.ops.segment_sum(_gau * w_light * _H1, Vbin_indices, num_segments=num_Vbin)
        h2 = jax.ops.segment_sum(_gau * w_light * _H2, Vbin_indices, num_segments=num_Vbin)
        h3 = jax.ops.segment_sum(_gau * w_light * _H3, Vbin_indices, num_segments=num_Vbin)
        h4 = jax.ops.segment_sum(_gau * w_light * _H4, Vbin_indices, num_segments=num_Vbin)

        # h1 = h1 / (h0 + EPSILON)
        # h2 = h2 / (h0 + EPSILON)
        # h3 = h3 / (h0 + EPSILON)
        # h4 = h4 / (h0 + EPSILON)

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        # Inner scan: chunk_size RK steps
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        # Bin the chunk: (chunk_size, n_sub, 6) dense states -> (chunk_size * n_sub, 6)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), None

    # Initialize accumulators
    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi),  # Rzphi_acc
        jnp.zeros(num_Vbin),            # counts_acc
        jnp.zeros(num_Vbin),            # sw0_acc
        jnp.zeros(num_Vbin),            # sw1_acc
        jnp.zeros(num_Vbin),            # sw2_acc
        jnp.zeros(num_Vbin),            # sw3_acc
        jnp.zeros(num_Vbin),            # sw4_acc
        0.0,                            # T_acc
    )

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), _ = \
        jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated ──
    # We deliberately keep the GH moments un-normalised by sw0 (Agama "option b"):
    # each orbit's contribution per bin is sw_k / T_integrated for k = 0..4.
    # Dividing by T (rather than dropping the division entirely) keeps the per-orbit
    # entries O(1) when an orbit weight is O(1), regardless of integration length.
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated


_integrate_adaptive_chunked_fourier_dopri5_ml_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5_ml,
    in_axes=(
            0, None, None, None, 0,
            0, None,
            None, None,
            None, None,
            None, None, None,
            None, None,
            None, None, None,
            None, None, None,
            None,
            None, None, None, None, None,
            None, None, None, None, None, None, None,
            None, None))   # + inv_ups_fn

def integrate_adaptive_batch_chunked_fourier_dopri5_ml(w0, acc_fn, pot_fn, N_max, T_total,
                             dt_init=0.010, Omega=0.0,
                             atol=1e-8, rtol=2e-5,
                             dt_min=1e-5, dt_max=0.1,
                             num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
                             num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
                             Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                             XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]),
                             nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
                             num_segments_Rzphi=360,
                             v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0,
                             rotation_matrix=jnp.eye(3),
                             chunk_size=500,
                             mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                             R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                             pow_R=None, pow_z=None, close_inner=False, n_sub=4,
                             inv_ups_fn=None):
    """Luminosity-weighted batch wrapper; see integrate_adaptive_barred_chunked_fourier_dopri5_ml."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated = _integrate_adaptive_chunked_fourier_dopri5_ml_vmap(
        w0, acc_fn, pot_fn, N_max, T_total,
        dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin,
        Rzphi_minmax, XY_minmax,
        nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix,
        chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
        close_inner, n_sub, inv_ups_fn)

    A_Rzphi = Rzphi_bin_counts.T
    A_xy = surface_density.T
    A_h0 = h0.T
    A_h1 = h1.T
    A_h2 = h2.T
    A_h3 = h3.T
    A_h4 = h4.T

    # Uniform average across realisations for the per-particle library entry.
    # h_k_T = sw_k / T_integrated is linear in the orbit phase-space density,
    # so a linear (un-weighted) average across jitter realisations is correct.
    weights = jnp.ones(A_Rzphi.shape[1]) / jnp.maximum(valid.sum(), 1.0)
    # NOT `+ 0.1`.  That guard was a divide-by-zero epsilon, but it sits in the DENOMINATOR
    # of the realisation average, so it under-scales the WHOLE design matrix by
    # n/(n+0.1): 2.44% at n_realizations = 4, and 9.09% at n_realizations = 1, which is what
    # get_model_with_orbit_acc* forces for the digital twin.  Every chi2 is blind to it (A
    # shrinks, the NNLS weights grow to compensate) but `mass_per_orbit` comes from the
    # TARGET, which was never scaled -- so sum(w)*mass_per_orbit came out 10% HIGH and every
    # twin inherited a flat 10% mass offset with correct shapes.  MEASURED: particle/design
    # in-box fraction 1.1028 (close_inner twin) and 1.1056 (control) against the predicted
    # 1.1000.  jnp.maximum keeps the zero-valid case finite; those columns are already
    # zeroed by the `jnp.where(valid > 0.5, ...)` above, so the guard never rescues data.

    Rzphi_bin_counts_out = A_Rzphi @ weights
    surface_density_out = A_xy @ weights
    h0_out = A_h0 @ weights
    h1_out = A_h1 @ weights
    h2_out = A_h2 @ weights
    h3_out = A_h3 @ weights
    h4_out = A_h4 @ weights

    return Rzphi_bin_counts_out, surface_density_out, h0_out, h1_out, h2_out, h3_out, h4_out, valid.sum()



_integrate_adaptive_batch_chunked_fourier_dopri5_ml_vmap = jax.vmap(integrate_adaptive_batch_chunked_fourier_dopri5_ml,
                    in_axes=(
                            0, None, None, None, 0,
                            0, None,
                            None, None,
                            None, None,
                            None, None, None,
                            None, None,
                            None, None, None,
                            None, None, None,
                            None,
                            None, None, None, None, None,
                            None, None, None, None, None, None, None,
                            None, None))   # + inv_ups_fn

