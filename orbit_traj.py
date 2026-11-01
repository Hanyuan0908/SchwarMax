"""Digital-twin path on the Dormand-Prince 5(4) integrator.  ADDED 2026-10-22 (SchwarMAX-Nbody).

Nothing in integrates.py or model.py is changed.  The fit (build_model_acc[_meff]_fourier with
integrator='dopri5') bins every orbit with integrates.integrate_adaptive_barred_chunked_fourier_dopri5
and keeps only the maps.  A digital twin also needs the orbits themselves, to draw particles from:

  integrate_adaptive_barred_withtraj_fourier_dopri5
      the fit's integrator, line for line, which ALSO returns the trajectory.  The trajectory is
      upsampled inside the integrator: every accepted step stores n_traj states, at x = 1/n_traj,
      2/n_traj, ..., 1 of the step, from the step's own 4th-order continuous extension (the last
      one is the step end y_new itself).  The cubic spline of sample_orbit_particles then only
      interpolates between states the integrator has already resolved.  The binning is unchanged
      (n_sub dense states at x = (j + 1/2)/n_sub, weight dt/n_sub, binned chunk by chunk), so its
      memory does not grow with N_max; the trajectory costs (N_max*n_traj + 1)*7 floats per orbit,
      0.2 MB in float32 at N_max 1800, n_traj 4.
  get_model_with_orbit_acc_fourier_dopri5
      get_model_with_orbit_acc_fourier on that integrator: same Jeans ICs, jitter, Fourier target,
      NNLS and returned keys, one realisation per orbit, so every library column IS one stored
      trajectory.
  sample_orbit_particles
      the NGC1512 twin sampler (ngc1512_pipeline/code/make_bestfit_package.py): particles
      allocated multinomially in proportion to the NNLS weight, times uniform over each orbit's own
      span, the 6-D state from a CubicSpline through the knots, one random 4-fold bar image each.

UNITS.  y_traj[..., :3] in kpc, y_traj[..., 3:] in KM/S -- converted once, here, exactly as the
BS2(3) withtraj integrators' o_traj -- and t_traj in Gyr.  The velocities are INERTIAL components
in the bar-frame axes (integrates._deriv_barred): never add Omega x r, and never convert again
(make_bestfit_package.py multiplies them by 0.97779 a second time).
"""
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

from constants import KPCGYR_TO_KMS, EPSILON
from utils import (assign_regular_grid, makeRotationMatrix, get_rotation_curve,
                   estimate_orbital_timescale)
from fourier3d import (even_harmonics, target_fourier_modes, fourier_edges, fourier_sigma,
                       fourier_sigma_a0, fourier_sigma_amplitude)
from ghmoments import gauss, H0, H1, H2, H3, H4
from integrates import _deriv_barred, _compute_EJ, _DP5_A, _DP5_B, _DP5_E, _DP5_DENSE_P
from nnls import solve_nnls_admm_bootstrap
from jeans import get_w0_new_improved
from model import compute_model_single_GH_vmap


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin',
                                   'num_segments_Rzphi', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner', 'n_sub', 'n_traj'))
def integrate_adaptive_barred_withtraj_fourier_dopri5(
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
    n_sub=4, n_traj=4,
):
    """integrates.integrate_adaptive_barred_chunked_fourier_dopri5 plus the trajectory.

    Same arguments (plus n_traj), step, binning, validity test and maps; every line of the step and
    of bin_chunk is copied from it.  Additionally returns
        o_traj : (N_max*n_traj + 1, 6)  w0 at t = 0, then n_traj states per step at x = 1/n_traj ... 1.
                 Positions in kpc, velocities in KM/S (inertial components, bar-frame axes).
        t_traj : (N_max*n_traj + 1,)    Gyr.  NaN for the knots of a REJECTED step (their states are
                 the unchanged y); mask on np.isfinite before splining.
    """
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")

    # Precompute grid constants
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
    # trajectory knots: x = 1/n_traj ... 1, so consecutive steps never store the same state twice
    x_trj = (jnp.arange(n_traj) + 1.0) / n_traj
    x_trj_pow = jnp.stack([x_trj, x_trj**2, x_trj**3, x_trj**4], axis=1)     # (n_traj, 4)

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
        # the trajectory knots, from the same continuous extension; the last one IS y_new
        y_knot = (y[None, :] + dt * (x_trj_pow @ (dp5_p.T @ K))).at[-1].set(y_new)   # (n_traj, 6)
        y_knot = jnp.where(accept, y_knot, y[None, :])
        t_knot = jnp.where(accept, t + x_trj * dt, jnp.nan)

        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)

        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)

        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out, y_knot, t_knot)

    # ── Bin a chunk of trajectory points (vectorized) -- integrates' bin_chunk, unchanged ──
    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc):
        # Apply 4-fold symmetry: (chunk_size, 6) -> (4*chunk_size, 6)
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)

        # Fourier rings: ONE image times 4 (all four images share R, |z| and the even-m harmonics)
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        # out-of-box points are DROPPED, not clipped onto the boundary rings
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

        sw0_acc = sw0_acc + h0
        sw1_acc = sw1_acc + h1
        sw2_acc = sw2_acc + h2
        sw3_acc = sw3_acc + h3
        sw4_acc = sw4_acc + h4

        T_acc = T_acc + jnp.sum(dt_sym)

        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc

    # ── Outer scan: process one chunk per iteration, emit its trajectory knots ──
    def chunk_body(carry, _):
        t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = carry

        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk, y_knots, t_knots) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size
        )

        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc)

        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), \
            (y_knots, t_knots)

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

    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc), \
        (y_knots, t_knots) = jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    # (n_chunks, chunk_size, n_traj, 6) -> (N_max*n_traj, 6), w0 first; velocities to km/s ONCE
    y_traj = jnp.concatenate([w0[None, :], y_knots.reshape(-1, 6)], axis=0)
    t_traj = jnp.concatenate([jnp.zeros(1, dtype=t_knots.dtype), t_knots.reshape(-1)])
    o_traj = jnp.concatenate([y_traj[:, :3], y_traj[:, 3:] * KPCGYR_TO_KMS], axis=1)

    # ── Orbit-level validity ──
    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    # ── Normalize bin-occupancy quantities by T_integrated (option b, as integrates) ──
    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated

    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)

    n_accepted = T_acc / (dt_init + EPSILON)  # approximate

    # Zero out bad orbits (their trajectories are returned as they are; `valid` says which)
    Rzphi_bin_counts = jnp.where(valid > 0.5, Rzphi_bin_counts, jnp.zeros_like(Rzphi_bin_counts))
    surface_density = jnp.where(valid > 0.5, surface_density, jnp.zeros_like(surface_density))
    h0 = jnp.where(valid > 0.5, h0, jnp.zeros_like(h0))
    h1 = jnp.where(valid > 0.5, h1, jnp.zeros_like(h1))
    h2 = jnp.where(valid > 0.5, h2, jnp.zeros_like(h2))
    h3 = jnp.where(valid > 0.5, h3, jnp.zeros_like(h3))
    h4 = jnp.where(valid > 0.5, h4, jnp.zeros_like(h4))

    return Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated, o_traj, t_traj


# 37 arguments; w0, T_total and dt_init are mapped
_IN_AXES = (0, None, None, None, 0, 0) + (None,) * 31

_integrate_adaptive_withtraj_fourier_dopri5_vmap = jax.vmap(
    integrate_adaptive_barred_withtraj_fourier_dopri5, in_axes=_IN_AXES)


@partial(jax.jit, static_argnames=('acc_fn', 'pot_fn', 'N_max', 'chunk_size', 'num_Vbin', 'num_segments_Rzphi',
                                   'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z', 'pow_R', 'pow_z',
                                   'close_inner', 'n_sub', 'n_traj'))
def integrate_adaptive_withtraj_batch_fourier_dopri5(w0, acc_fn, pot_fn, N_max, T_total,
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
                             pow_R=None, pow_z=None, close_inner=False, n_sub=4, n_traj=4):
    """Realisation average of integrate_adaptive_barred_withtraj_fourier_dopri5 for ONE seed orbit
    (the same uniform average over valid realisations as integrates' batch functions), plus the
    per-realisation trajectories (n_realizations, N_max*n_traj + 1, 6) and times."""

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, _, _, y_traj, t_traj = \
        _integrate_adaptive_withtraj_fourier_dopri5_vmap(
            w0, acc_fn, pot_fn, N_max, T_total,
            dt_init, Omega, atol, rtol, dt_min, dt_max,
            num_Vbin, bin_mapping, num_per_bin,
            Rzphi_minmax, XY_minmax,
            nRzphi, nXY, num_segments_Rzphi,
            v0, s, rotation_matrix,
            chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
            close_inner, n_sub, n_traj)

    weights = jnp.ones(Rzphi_bin_counts.shape[0]) / jnp.maximum(valid.sum(), 1.0)
    return (Rzphi_bin_counts.T @ weights, surface_density.T @ weights, h0.T @ weights, h1.T @ weights,
            h2.T @ weights, h3.T @ weights, h4.T @ weights, valid.sum(), y_traj, t_traj)


_integrate_adaptive_withtraj_batch_fourier_dopri5_vmap = jax.vmap(
    integrate_adaptive_withtraj_batch_fourier_dopri5, in_axes=_IN_AXES)


# ============================================================================================
#  get_model_with_orbit_acc_fourier on the Dormand-Prince integrator.  The body is
#  model.get_model_with_orbit_acc_fourier's, with three differences, all to match the FIT
#  (build_model_acc_fourier(integrator='dopri5')):
#    1. the step: DOPRI5, rtol 2e-5, N_max 1800, chunk 100, n_sub_dense samples per step;
#    2. anisotropy_b is forwarded to the Jeans seeder (the BS2(3) twin never passed it);
#    3. the trajectory is stored at n_traj knots per step and the per-orbit validity is returned.
# ============================================================================================
@partial(jax.jit, static_argnames=('density_func', 'potential_func', 'acceleration_func', 'potential_func_axi',
                                   'density_func_axi', 'num_Vbin', 'Rzphi_n_tot', 'nnls_maxiter',
                                   'jeans_z_int_max', 'anisotropy_b', 'mmax', 'nR_f', 'nZ_f', 'log_R', 'log_z',
                                   'n_phi_t', 'n_sub_t', 'pow_R', 'pow_z', 'sigma_scheme', 'close_inner',
                                   'integrator_rtol', 'integrator_n_max', 'n_sub_dense', 'n_traj'))
def get_model_with_orbit_acc_fourier_dopri5(density_func, potential_func, acceleration_func, potential_func_axi,
                        density_func_axi,
                        params_halo_pot, params_disk_rho, dict_data, num_Vbin,
                        jeans_z_int_max=5.0, anisotropy_b=1.0,
                        mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True,
                        R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05, z_hi_f=3.0,
                        n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.04, floor_frac_3d=0.06,
                        v_sys=0.0, pow_R=None, pow_z=None, sigma_scheme='a0',
                        sigma_frac_m0=None, close_inner=False,
                        Rzphi_n_tot=360, Rzphi_n_grid=jnp.array([10, 6, 6]),
                        Rzphi_lim_grid=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
                        xy_lim_grid=jnp.array([[-10., 10.], [-3., 3.]]), xy_n_grid=jnp.array([60, 40]),
                        nnls_maxiter=200, regularization=1.0,
                        integrator_rtol=None, integrator_n_max=None, n_sub_dense=4, n_traj=4,
                        ):
    """Trajectory-retaining model for the digital twin, on the integrator the fit uses.

    Arguments are get_model_with_orbit_acc_fourier's plus
        anisotropy_b       : Jeans anisotropy of the seeder (STATIC) -- pass the chain's ANISO_B.
        integrator_rtol, integrator_n_max : None -> 2e-5 and 1800, build_model_acc_fourier's
                             dopri5 defaults.  N_max must be a multiple of 100.  STATIC.
        n_sub_dense        : dense samples per step used for the BINNING -- pass the chain's value
                             (N_SUB_DENSE).  STATIC.
        n_traj             : trajectory knots stored per step, at x = 1/n_traj ... 1.  STATIC.

    One realisation per seed orbit (no jitter averaging), so column j of the library is exactly
    trajectory j.  Returns get_model_with_orbit_acc_fourier's dict, with
        y_traj : (n_particles, 1, N_max*n_traj + 1, 6)  kpc and KM/S (inertial, bar-frame axes)
        t_traj : (n_particles, 1, N_max*n_traj + 1)     Gyr; NaN on the knots of rejected steps
    and two more keys: 'valid' (n_particles,) and 'n_traj'.
    """
    w0 = dict_data['w0']
    n_particles = w0.shape[0]
    # build_model_acc does v0 = dict_data['v0'] - v_sys; so must the twin (h1 26.6 vs 1.36 without it)
    v0 = dict_data['v0'] - v_sys
    s = dict_data['s']
    num_per_bin = dict_data['num_per_bin']
    bin_mapping = dict_data['bin_mapping']

    #=========================================== Get potential parameters =====================================================
    params_baryon = {
        'logM_disc': params_disk_rho.get('logM_disc', 0.0),
        'Rs_disc': params_disk_rho.get('Rs_disc', 0.0),
        'Hs_disc': params_disk_rho.get('Hs_disc', 0.0),
        'logM_bar': params_disk_rho.get('logM_bar', 0.0),
        'L_bar': params_disk_rho.get('L_bar', 0.0),
        'a_bar': params_disk_rho.get('a_bar', 0.0),
        'b_bar': params_disk_rho.get('b_bar', 0.0),

        'x_origin': params_disk_rho.get('x_origin', 0.0),
        'y_origin': params_disk_rho.get('y_origin', 0.0),
        'z_origin': params_disk_rho.get('z_origin', 0.0),
        'dirx': params_disk_rho.get('dirx', 0.0),
        'diry': params_disk_rho.get('diry', 0.0),
        'dirz': params_disk_rho.get('dirz', 0.0),
    }

    light_to_mass_ratio = 1/params_disk_rho['mass_to_light_ratio']

    Omega_bar = params_disk_rho['Omega_bar']
    alpha, beta, gamma = params_disk_rho['alpha'], params_disk_rho['beta'], params_disk_rho['gamma']
    rotation_matrix = makeRotationMatrix(alpha, beta, gamma)

    #=========================================== GET initial condition ===================================================
    key1, key2, key3 = jax.random.PRNGKey(42), jax.random.PRNGKey(109), jax.random.PRNGKey(2026)
    w0_new = get_w0_new_improved(w0, key1, key2, key3, n_particles,
                                 params_baryon, params_halo_pot, potential_func_axi, density_func_axi,
                                 z_int_max=jeans_z_int_max, anisotropy_b=anisotropy_b)

    #======================================== Calculate orbital timescale =====================================================
    _R = jnp.sqrt(w0_new[:, 0]**2 + w0_new[:, 1]**2)
    _z = w0_new[:, 2]

    _Vc = jax.vmap(get_rotation_curve, in_axes=(0, None, None, 0))(
        _R, potential_func, (params_baryon, params_halo_pot), _z,
    )

    # ONE realisation per seed orbit: the jitter is drawn once, as in get_model_with_orbit_acc_fourier
    n_realizations = 1
    key = jax.random.PRNGKey(911)
    keys = jax.random.split(key, 6)
    d_scale = 0.1 * jnp.ones(_R.shape)
    v_scale = 0.1 * _Vc
    v_scale = jnp.clip(v_scale, a_min=1, a_max=15)
    noise_x  = (jax.random.uniform(keys[0], (n_particles, n_realizations,)) - 0.5) * d_scale[:, jnp.newaxis]
    noise_y  = (jax.random.uniform(keys[1], (n_particles, n_realizations,)) - 0.5) * d_scale[:, jnp.newaxis]
    noise_z  = (jax.random.uniform(keys[2], (n_particles, n_realizations,)) - 0.5) * d_scale[:, jnp.newaxis]
    noise_vx = (jax.random.uniform(keys[3], (n_particles, n_realizations,)) - 0.5) * v_scale[:, jnp.newaxis]
    noise_vy = (jax.random.uniform(keys[4], (n_particles, n_realizations,)) - 0.5) * v_scale[:, jnp.newaxis]
    noise_vz = (jax.random.uniform(keys[5], (n_particles, n_realizations,)) - 0.5) * v_scale[:, jnp.newaxis]

    w0_new_batch = w0_new[:, jnp.newaxis, :]
    w0_new_batch = w0_new_batch + jnp.stack([noise_x, noise_y, noise_z, noise_vx, noise_vy, noise_vz], axis=-1)
    T_orb = jax.vmap(estimate_orbital_timescale, in_axes=(0, None, None, 0))(
        _R, potential_func, (params_baryon, params_halo_pot), _z,
    )
    T_orb_batch = T_orb[:, jnp.newaxis].repeat(n_realizations, axis=1)

    #=========================================== Construct orbital library (with trajectories) =================================
    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo_pot)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo_pot)

    # build_model_acc_fourier(integrator='dopri5') exactly: T_total and dt_init from the BS2(3)
    # 100-steps-per-orbit, 50-orbit budget (T_total only enters the validity test), then
    # N_max 1800 and rtol 2e-5 unless overridden
    N_step_per_orb = 100
    N_dynamical_time = 50
    T_total_batch = T_orb_batch * N_dynamical_time
    dt_init_batch = T_orb_batch / N_step_per_orb
    atol = 1e-7
    dt_min, dt_max = 1e-5, 0.3
    N_max = 1800 if integrator_n_max is None else integrator_n_max
    rtol = 2e-5 if integrator_rtol is None else integrator_rtol

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, y_traj, t_traj = \
        _integrate_adaptive_withtraj_batch_fourier_dopri5_vmap(
            w0_new_batch, acc_fn, pot_fn, N_max, T_total_batch,
            dt_init_batch, Omega_bar,
            atol, rtol,
            dt_min, dt_max,
            num_Vbin, bin_mapping, num_per_bin,
            Rzphi_lim_grid, xy_lim_grid,
            Rzphi_n_grid, xy_n_grid, Rzphi_n_tot,
            v0, s, rotation_matrix,
            100,  # chunk size, as the fit
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z,
            close_inner, n_sub_dense, n_traj,
        )
    A_Rzphi = Rzphi_bin_counts.T
    A_xy    = surface_density.T
    A_h1    = h1.T
    A_h2    = h2.T
    A_h3    = h3.T
    A_h4    = h4.T

    #================================== Construct 3D density target ============================================
    @jax.jit
    def density_func_Rz(R, z, phi, params):
        x = R * jnp.cos(phi)
        y = R * jnp.sin(phi)
        return density_func(x, y, z, params)

    _Re = jnp.asarray(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, p=pow_R, close_inner=close_inner))
    _ze = jnp.asarray(fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, p=pow_z, close_inner=close_inner))
    _modes = target_fourier_modes(_Re, _ze, density_func_Rz, params_disk_rho, mmax,
                                  -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = _modes.ravel()
    # MUST match the scheme the CHAIN was run with
    if sigma_scheme == 'a0':
        sig_Rzphi = fourier_sigma_a0(_modes, sigma_frac_3d, sigma_frac_m0).ravel()
    elif sigma_scheme == 'equiv':
        sig_Rzphi = fourier_sigma(_modes, sigma_frac_3d).ravel()
    else:
        sig_Rzphi = fourier_sigma_amplitude(_modes, sigma_frac_3d, floor_frac_3d).ravel()

    #================================== Read surface density and kinematic targets ============================================
    y_xy   = dict_data['XY_density_data'] / light_to_mass_ratio
    sig_xy = (dict_data['XY_density_data_err'] + EPSILON) / light_to_mass_ratio

    y_h1 = dict_data['h1_data']
    y_h2 = dict_data['h2_data']
    y_h3 = dict_data['h3_data']
    y_h4 = dict_data['h4_data']
    sig_A1 = dict_data['h1_data_err'] + EPSILON
    sig_A2 = dict_data['h2_data_err'] + EPSILON
    sig_A3 = dict_data['h3_data_err'] + EPSILON
    sig_A4 = dict_data['h4_data_err'] + EPSILON

    #================================== Renormalise the 3D and 2D density constraint ===========================================
    mean_mass_per_orb = jnp.sum(_modes[:, 0]) / A_Rzphi.shape[1]   # m=0 column only
    y_xy      = y_xy / mean_mass_per_orb
    sig_xy    = sig_xy / mean_mass_per_orb
    y_Rzphi   = y_Rzphi / mean_mass_per_orb
    sig_Rzphi = sig_Rzphi / mean_mass_per_orb

    #=========================================== Gamma_kin (option-b normalisation) ============================================
    X_minmax_arr = dict_data['X_minmax']
    Y_minmax_arr = dict_data['Y_minmax']
    nXY_arr      = dict_data['nX_nY']
    area_per_pixel_pc2 = ((X_minmax_arr[1] - X_minmax_arr[0]) / nXY_arr[0]) * \
                        ((Y_minmax_arr[1] - Y_minmax_arr[0]) / nXY_arr[1]) * 1e6
    M_per_bin = y_xy * num_per_bin * area_per_pixel_pc2
    norm_GH   = 1.0 + y_h4 * jnp.sqrt(6.0) / 4.0
    gamma_kin = M_per_bin / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s + EPSILON)

    #=========================================== Bootstrap NNLS solver (shared with build_model) ===============================
    y_xy_boot = y_xy[None, :] + dict_data['XY_standard_normal'] * sig_xy[None, :]
    y_h1_boot = y_h1[None, :] + dict_data['h1_standard_normal'] * sig_A1[None, :]
    y_h2_boot = y_h2[None, :] + dict_data['h2_standard_normal'] * sig_A2[None, :]
    y_h3_boot = y_h3[None, :] + dict_data['h3_standard_normal'] * sig_A3[None, :]
    y_h4_boot = y_h4[None, :] + dict_data['h4_standard_normal'] * sig_A4[None, :]

    weights_all = solve_nnls_admm_bootstrap(
                            A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4,
                            y_Rzphi, y_xy, gamma_kin,
                            y_xy_boot, y_h1_boot, y_h2_boot, y_h3_boot, y_h4_boot,
                            sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                            lambda_reg=regularization, maxiter=nnls_maxiter,
    )  # (N_boot, n_orb)

    #===================================== Compute model maps per bootstrap ==================================================
    density_3d_model, density_all, h1_all, h2_all, h3_all, h4_all, V_all, sigma_all = \
        compute_model_single_GH_vmap(weights_all, A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, v0, s)
    density_all = density_all * mean_mass_per_orb * light_to_mass_ratio   # back to luminosity units

    return {
        'weights':           weights_all[0],          # unperturbed (row 0 of bootstrap)
        'weights_all_boot':  weights_all,
        'y_traj':            y_traj,
        't_traj':            t_traj,
        'valid':             valid,
        'n_traj':            n_traj,
        'rotation_matrix':   rotation_matrix,
        'Omega_bar':         Omega_bar,
        'n_particles':       n_particles,
        'n_realizations':    n_realizations,
        'mass_per_orbit':    mean_mass_per_orb,
        'density_3d':        y_Rzphi,
        'density_3d_model':  density_3d_model,
        'surface_density':   density_all,
        'h1':                h1_all,
        'h2':                h2_all,
        'h3':                h3_all,
        'h4':                h4_all,
        'V':                 V_all,
        'sigma':             sigma_all,
    }


# ============================================================================================
#  Particle realisation -- the NGC1512 twin scheme (make_bestfit_package.py), as a function.
# ============================================================================================
SIGN_SYM = np.array([[ 1,  1,  1,  1,  1,  1],        # identity
                     [ 1,  1, -1,  1,  1, -1],        # mirror in z
                     [-1, -1,  1, -1, -1,  1],        # 180 deg rotation about z
                     [-1, -1, -1, -1, -1, -1]], float)   # point inversion


def sample_orbit_particles(y_traj, t_traj, weights, n_star, seed=0, mass_per_orbit=None,
                           symmetrise=True, degen_kpc=1e-6, w_min_frac=1e-6, verbose=True):
    """Draw n_star equal-mass particles from a weighted orbit library.

    y_traj  : (n_orb, n_real, n_knot, 6)  kpc and km/s, as get_model_with_orbit_acc_fourier_dopri5
              returns it.  (n_orb, n_knot, 6) is also accepted.  NOT converted here.
    t_traj  : (n_orb, n_real, n_knot) or (n_orb, n_knot), Gyr; NaN marks a rejected step
    weights : (n_orb,) NNLS weights
    mass_per_orbit : the model's 'mass_per_orbit'; the particle mass is sum(w)*mass_per_orbit/n_star
              (from the weights, not from an analytic M_star).  None -> no mass returned.

    The scheme: particles per trajectory MULTINOMIAL with p proportional to the weight (spread
    evenly over realisations); within a trajectory, times UNIFORM over its own integrated span, which
    is the dt weighting in the continuous variable, so nothing is reweighted; the 6-D state at those
    times from a CubicSpline through the finite, strictly increasing knots.  Trajectories with fewer
    than 4 knots, or whose position never moves by degen_kpc, are dropped BEFORE the allocation.
    Coincident float32 positions are drifted along their own velocity by < 1e-6 Gyr; then each
    particle takes one of the 4 bar images at random (symmetrise=True), the symmetry the fit bins.

    Returns dict:
        xv      (n_star, 6) float64: x, y, z [kpc], vx, vy, vz [km/s], bar frame, inertial velocities
        orbit   (n_star,) the library column each particle came from
        image   (n_star,) the bar image applied (0 = identity), or None
        mass    (n_star,) particle masses, or None
        n_used, n_drop, n_degen, knots_median
    """
    from scipy.interpolate import CubicSpline

    Y = np.asarray(y_traj)
    T = np.asarray(t_traj)
    if Y.ndim == 3:
        Y, T = Y[:, None], T[:, None]
    n_orb, n_real = Y.shape[:2]
    W = np.maximum(np.asarray(weights, float), 0.0)
    assert W.shape == (n_orb,), (W.shape, n_orb)
    rng = np.random.default_rng(seed)

    # usable trajectories FIRST, so the multinomial never allocates to one that is then skipped
    tj_o, tj_r, tj_w, tj_k = [], [], [], []
    n_drop = n_degen = 0
    for o in np.where(W > w_min_frac * W.max())[0]:
        for r in range(n_real):
            tt = np.asarray(T[o, r], float)
            # finite FIRST (inf - finite > 0 would pass the monotonicity test), then strictly increasing
            kp = np.isfinite(tt)
            kp[kp] = np.concatenate(([True], np.diff(tt[kp]) > 0))
            if kp.sum() >= 2 and not np.all(np.diff(tt[kp]) > 0):
                kp[:] = False                 # pathological: drop the trajectory outright
            if kp.sum() < 4:
                n_drop += 1
                continue
            ext = float(np.max(np.ptp(np.asarray(Y[o, r, :, :3], float)[kp], axis=0)))
            if not np.isfinite(ext) or ext < degen_kpc:
                n_degen += 1
                continue
            tj_o.append(o); tj_r.append(r); tj_w.append(W[o] / n_real); tj_k.append(kp)
    tj_w = np.asarray(tj_w)
    assert tj_w.size > 0, 'no usable weighted trajectory'
    n_i = rng.multinomial(n_star, tj_w / tj_w.sum())

    parts, orbit, knots = [], [], []
    for j in np.where(n_i > 0)[0]:
        kp = tj_k[j]
        tv = np.asarray(T[tj_o[j], tj_r[j]], float)[kp]
        yv = np.asarray(Y[tj_o[j], tj_r[j]], float)[kp]
        assert np.all(np.isfinite(yv)) and np.all(np.diff(tv) > 0), (
            'trajectory %d/%d is non-finite or non-monotonic after masking' % (tj_o[j], tj_r[j]))
        parts.append(CubicSpline(tv, yv, axis=0)(rng.uniform(tv[0], tv[-1], n_i[j])))
        orbit.append(np.full(n_i[j], tj_o[j]))
        knots.append(tv.size)
    PS = np.vstack(parts)
    orbit = np.concatenate(orbit)
    assert PS.shape[0] == n_star, (PS.shape, n_star)

    # no two particles at the same float32 position: drift stragglers along their own velocity
    # (km/s -> kpc/Gyr for the drift; < 1e-6 Gyr moves them by < 1e-6 kpc)
    for it in range(8):
        _, inv, cnt = np.unique(np.ascontiguousarray(PS[:, :3].astype(np.float32)), axis=0,
                                return_inverse=True, return_counts=True)
        dup = cnt[inv.ravel()] > 1
        if not dup.any():
            break
        PS[dup, :3] += (rng.random((int(dup.sum()), 1)) * 1e-6) * PS[dup, 3:6] / KPCGYR_TO_KMS

    image = None
    if symmetrise:
        image = rng.integers(0, 4, size=n_star)
        PS = PS * SIGN_SYM[image]
    ship = np.ascontiguousarray(PS.astype(np.float32))
    n_dist = np.unique(ship, axis=0).shape[0]
    assert n_dist == n_star, '%d duplicated 6-D states at float32' % (n_star - n_dist)

    mass = None
    if mass_per_orbit is not None:
        mass = np.full(n_star, float(W.sum() * np.asarray(mass_per_orbit)) / n_star)
    out = dict(xv=PS, orbit=orbit, image=image, mass=mass, n_used=len(parts), n_drop=n_drop,
               n_degen=n_degen, knots_median=int(np.median(knots)))
    if verbose:
        print('sample_orbit_particles: %d particles from %d trajectories (%d dropped for < 4 knots, '
              '%d for not moving); knots per orbit median %d'
              % (n_star, len(parts), n_drop, n_degen, out['knots_median']))
    return out
