"""Per-star kernels for discrete (individual-star) Schwarzschild likelihoods, accumulated on the fly.
ADDED 2026-10-27 (SchwarMAX-OmegaCen). Nothing in integrates.py is changed.
ADDED 2026-10-28: the *_sym functions at the end add every exact symmetry copy (SYMMETRY COPIES).

integrate_adaptive_barred_chunked_fourier_dopri5_pm_star is integrates.integrate_adaptive_barred_chunked_fourier_
dopri5_pm line for line (same Dormand-Prince step and dense samples; the Fourier 3-D block, the LOS and PM GH
channels are computed by the same code and returned first, unchanged), plus two accumulators per star k of a
discrete sample, filled in the same chunk loop as the GH sums, so no trajectory is stored:

    m_k = sum_samples 2 dt K_h(R*_k - R_s) / (2 pi R*_k |n_z|)                 the orbit's surface density at
                                                                               the star's exact sky position
    a_k = sum_samples 2 dt K_h(R*_k - R_s) / (2 pi R*_k |n_z|) N(v*_k; v_k, C)  the same times the probability
                                                                               of the star's velocity

so that, for orbit weights w, P(v_k | x_k) = sum_j w_j a_jk / sum_j w_j m_jk.

INFINITE AZIMUTHAL COPIES (axisymmetric potential). A sample at (R_s, phi_s, z_s) with cylindrical velocity
(v_R, v_phi, v_z) stands for the whole ring of copies at every phi. The line of sight through star k,
x(s) = X_k e_X + Y_k e_Y + s n (e_X, e_Y, n = the rows of rotation_matrix), crosses the plane z = z_s exactly once,
at s* = (z_s - X_k e_X,z - Y_k e_Y,z) / n_z, i.e. at cylindrical radius R*_k and azimuth phi*_k. A ring of mass dt
at (R_s, z_s) has density dt delta(R - R_s) delta(z - z_s) / (2 pi R), so its surface density at the star is
dt delta(R*_k - R_s) / (2 pi R*_k |n_z|): the phi-average is done exactly, and the delta in R becomes a Gaussian
kernel K_h of width h = f_h R_s + h_min (normalised in R, so each sample keeps its mass). The copy that the line
of sight meets moves with velocity (v_R, v_phi, v_z) rotated to phi*_k; its sky components v* = rotation_matrix
@ v (X, Y and line of sight, km/s) enter a Gaussian in the star's measured components.
Each sample is also used with its mirror image (z, v_z) -> (-z, -v_z); with weight 2 dt per image the totals
match the 4 dt of the GH channels (whose 4-fold images all lie on these two rings), so m integrates to the same
orbit mass over the sky. Near the symmetry axis R*_k is floored at h (the kernel width there).

Star inputs (km/s, kpc; unmeasured components have zero inverse variance and drop out):
  star_XY (n_star, 2)          sky position in the rotated frame [kpc]
  star_v (n_star, 3)           measured (v_X, v_Y, v_los) [km/s] (proper motions as velocities)
  star_ivar (n_xi, n_star, 3)  1 / (e^2 + xi^2) per measured component (0 if not measured), one row per
                               velocity smoothing xi
  star_lognorm (n_xi, n_star)  -1/2 sum over measured components of ln(2 pi (e^2 + xi^2))
  star_fh (tuple, STATIC)      the kernel widths f_h to accumulate at once; star_hmin [kpc]
  star_block (STATIC)          samples per block of the inner scan (memory: block x n_star per orbit)
Outputs (after the 12 of the parent): star_a (2, n_fh, n_xi, n_star) and star_m (2, n_fh, n_star), per unit
weight and per pc^2, normalised by T_integrated like the GH sums, zero for invalid orbits. The leading axis
splits the samples by the parity of their step (half A = even steps, half B = odd), for noise estimates;
their sum is the full estimate.
"""
import jax
import jax.numpy as jnp

from constants import EPSILON, KPCGYR_TO_KMS
from utils import assign_regular_grid
from fourier3d import even_harmonics
from ghmoments import gauss, H0, H1, H2, H3, H4
from integrates import _deriv_barred, _compute_EJ, _DP5_A, _DP5_B, _DP5_E, _DP5_DENSE_P

_SQRT2PI = 2.5066282746310002


def _star_chunk(y_chunk, dt_chunk, a_acc, m_acc, rotation_matrix, star_XY, star_v, star_ivar, star_lognorm,
                star_fh, star_hmin, star_block, n_sub):
    """Add one chunk of dense samples (n_s, 6), weights dt (n_s,) to the star accumulators (see the module
    docstring). The chunk's even steps (half A) and odd steps (half B; chunk_size is even, so the parity is
    global) are scanned separately in blocks of star_block samples. Everything per (sample, star) is
    elementwise and ends in a sum over the block's samples, which XLA fuses without materialising the
    (block, n_star) arrays: MEASURED 3x faster on a laptop CPU than an einsum over them."""
    yh = y_chunk.reshape(-1, n_sub, 6)
    dh = dt_chunk.reshape(-1, n_sub)
    halves = ((yh[0::2].reshape(-1, 6), dh[0::2].reshape(-1)), (yh[1::2].reshape(-1, 6), dh[1::2].reshape(-1)))
    eX, eY, nv = rotation_matrix[0], rotation_matrix[1], rotation_matrix[2]
    SX, SY = star_XY[:, 0], star_XY[:, 1]
    abs_nz = jnp.abs(nv[2])
    n_xi = star_ivar.shape[0]

    def block(carry, inp):
        a, m = carry
        y, dt = inp
        R = jnp.sqrt(y[:, 0]**2 + y[:, 1]**2) + EPSILON
        c, s = y[:, 0] / R, y[:, 1] / R
        vR = y[:, 3] * c + y[:, 4] * s
        vp = -y[:, 3] * s + y[:, 4] * c
        for mirror in (1.0, -1.0):
            z, vz = mirror * y[:, 2], mirror * y[:, 5]
            s_star = (z[:, None] - SX * eX[2] - SY * eY[2]) / nv[2]                       # (B, n_star)
            xs = SX * eX[0] + SY * eY[0] + s_star * nv[0]
            ys = SX * eX[1] + SY * eY[1] + s_star * nv[1]
            Rst = jnp.sqrt(xs**2 + ys**2)
            cp, sp = xs / (Rst + EPSILON), ys / (Rst + EPSILON)
            vx = vR[:, None] * cp - vp[:, None] * sp
            vy = vR[:, None] * sp + vp[:, None] * cp
            vsky = [(rotation_matrix[i, 0] * vx + rotation_matrix[i, 1] * vy + rotation_matrix[i, 2] * vz[:, None])
                    * KPCGYR_TO_KMS for i in range(3)]
            dv2 = [(vsky[i] - star_v[:, i])**2 for i in range(3)]
            Kv = [jnp.exp(star_lognorm[x] - 0.5 * (dv2[0] * star_ivar[x, :, 0] + dv2[1] * star_ivar[x, :, 1]
                                                   + dv2[2] * star_ivar[x, :, 2])) for x in range(n_xi)]
            for fi, fh in enumerate(star_fh):
                h = (fh * R + star_hmin)[:, None]
                w = (2.0 * dt)[:, None] * jnp.exp(-0.5 * ((Rst - R[:, None]) / h)**2) / (_SQRT2PI * h) \
                    / (2.0 * jnp.pi * jnp.maximum(Rst, h) * abs_nz) * 1e-6                 # per pc^2
                m = m.at[fi].add(w.sum(0))
                a = a.at[fi].add(jnp.stack([(w * Kv[x]).sum(0) for x in range(n_xi)]))
        return (a, m), None

    for hi, (yb, db) in enumerate(halves):
        n_blk = yb.shape[0] // star_block
        (a_h, m_h), _ = jax.lax.scan(block, (a_acc[hi], m_acc[hi]),
                                     (yb.reshape(n_blk, star_block, 6), db.reshape(n_blk, star_block)))
        a_acc, m_acc = a_acc.at[hi].set(a_h), m_acc.at[hi].set(m_h)
    return a_acc, m_acc


def integrate_adaptive_barred_chunked_fourier_dopri5_pm_star(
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
    star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
    star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100,
):
    """integrates.integrate_adaptive_barred_chunked_fourier_dopri5_pm plus the per-star accumulators of the
    module docstring. Returns the parent's 12 outputs, then star_a (2, n_fh, n_xi, n_star) and
    star_m (2, n_fh, n_star). STATIC as the parent, plus star_fh and star_block (chunk_size even, chunk_size/2 * n_sub a
    multiple of star_block)."""
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")
    if chunk_size % 2 or (chunk_size // 2 * n_sub) % star_block:
        raise ValueError(f"chunk_size = {chunk_size} must be even and chunk_size / 2 * n_sub a multiple of "
                         f"star_block = {star_block} (the two halves are scanned in blocks)")
    n_star = star_XY.shape[0]
    n_xi = star_ivar.shape[0]
    n_fh = len(star_fh)

    # ---- everything below up to the star part is the parent's code, unchanged ----
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)

    def rk_step(carry, _):
        t, y, dt, k1 = carry
        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)
        K = jnp.stack(ks + [k7])
        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)
        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)
        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc):
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)
        XY_indices = assign_regular_grid(XY, grid_min=XY_minmax[:, 0], grid_max=XY_minmax[:, 1],
                                         n_bins=nXY, strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(_W, _ring, num_segments=nR_f*nZ_f).ravel()
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)
        sw0_acc = sw0_acc + jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        sw1_acc = sw1_acc + jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        sw2_acc = sw2_acc + jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        sw3_acc = sw3_acc + jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        sw4_acc = sw4_acc + jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)
        T_acc = T_acc + jnp.sum(dt_sym)

        PMbin_indices = pm_bin_mapping[XY_indices]
        vX = v_rot[:, 0] * KPCGYR_TO_KMS
        vY = v_rot[:, 1] * KPCGYR_TO_KMS
        if pm_polar:
            R_sky = jnp.sqrt(x_rot[:, 0]**2 + x_rot[:, 1]**2) + EPSILON
            cos_p, sin_p = x_rot[:, 0] / R_sky, x_rot[:, 1] / R_sky
            v_pm = (cos_p * vX + sin_p * vY, cos_p * vY - sin_p * vX)
        else:
            v_pm = (vX, vY)
        pm_cols = [dt_sym]
        for c in range(2):
            _yp, _gp = gauss(v_pm[c], v0_pm[c][PMbin_indices], s_pm[c][PMbin_indices])
            w_p = _gp * dt_sym
            pm_cols += [w_p * H0(_yp), w_p * H1(_yp), w_p * H2(_yp), w_p * H3(_yp), w_p * H4(_yp)]
        pm_acc = pm_acc + jax.ops.segment_sum(jnp.stack(pm_cols, axis=1), PMbin_indices, num_segments=num_PMbin)
        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc

    def chunk_body(carry, _):
        (t, y, dt, k1, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc,
         a_acc, m_acc) = carry
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc = \
            bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc)
        # ---- the star accumulators (new) ----
        a_acc, m_acc = _star_chunk(y_chunk, dt_chunk, a_acc, m_acc, rotation_matrix, star_XY, star_v, star_ivar,
                                   star_lognorm, star_fh, star_hmin, star_block, n_sub)
        return (t_new, y_new, dt_new, k1_new, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc,
                T_acc, pm_acc, a_acc, m_acc), None

    init_carry = (
        0.0, w0, dt_init, k1_init,
        jnp.zeros(num_segments_Rzphi), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin),
        jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), 0.0, jnp.zeros((num_PMbin, 11)),
        jnp.zeros((2, n_fh, n_xi, n_star)), jnp.zeros((2, n_fh, n_star)),
    )
    (t_final, y_final, _, _, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc,
     a_acc, m_acc), _ = jax.lax.scan(chunk_body, init_carry, xs=None, length=n_chunks)

    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)

    T_integrated = T_acc + EPSILON
    Rzphi_bin_counts = Rzphi_acc / T_integrated
    h0 = sw0_acc / T_integrated
    h1 = sw1_acc / T_integrated
    h2 = sw2_acc / T_integrated
    h3 = sw3_acc / T_integrated
    h4 = sw4_acc / T_integrated
    surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)
    n_accepted = T_acc / (dt_init + EPSILON)

    ok = valid > 0.5
    Rzphi_bin_counts = jnp.where(ok, Rzphi_bin_counts, 0.0)
    surface_density = jnp.where(ok, surface_density, 0.0)
    h0, h1, h2, h3, h4 = (jnp.where(ok, h, 0.0) for h in (h0, h1, h2, h3, h4))
    pm_surface_density = (pm_acc[:, 0] / T_integrated) / (num_per_PMbin * area_pixel + EPSILON)
    pm_h = jnp.transpose(pm_acc[:, 1:].reshape(num_PMbin, 2, 5), (1, 0, 2)) / T_integrated
    pm_surface_density = jnp.where(ok, pm_surface_density, 0.0)
    pm_h = jnp.where(ok, pm_h, 0.0)
    star_a = jnp.where(ok, a_acc / T_integrated, 0.0)
    star_m = jnp.where(ok, m_acc / T_integrated, 0.0)

    return (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
            pm_surface_density, pm_h, star_a, star_m)


# one realisation per row of w0 (as integrates._integrate_adaptive_chunked_fourier_dopri5_pm_vmap) + 7 star args
_IN_AXES_REAL = ((0, None, None, None, 0, 0) + (None,) * 36 + (None,) * 7)
_integrate_adaptive_chunked_fourier_dopri5_pm_star_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5_pm_star, in_axes=_IN_AXES_REAL)


def integrate_adaptive_batch_chunked_fourier_dopri5_pm_star(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init=0.010, Omega=0.0, atol=1e-8, rtol=2e-5, dt_min=1e-5,
        dt_max=0.1, num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
        num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
        Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
        XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]), nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
        num_segments_Rzphi=360, v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0, rotation_matrix=jnp.eye(3),
        chunk_size=500, mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True, R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05,
        z_hi_f=3.0, pow_R=None, pow_z=None, close_inner=False, n_sub=4, num_PMbin=1028,
        pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32), num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
        v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0, pm_polar=True,
        star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
        star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100):
    """integrates.integrate_adaptive_batch_chunked_fourier_dopri5_pm plus the star accumulators, averaged over
    the realisations of one orbit in the same way. Returns its 10 outputs, then star_a (2, n_fh, n_xi, n_star)
    and star_m (2, n_fh, n_star)."""
    (Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
     pm_surface_density, pm_h, star_a, star_m) = _integrate_adaptive_chunked_fourier_dopri5_pm_star_vmap(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin, Rzphi_minmax, XY_minmax, nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix, chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z, close_inner, n_sub,
        num_PMbin, pm_bin_mapping, num_per_PMbin, v0_pm, s_pm, pm_polar,
        star_XY, star_v, star_ivar, star_lognorm, star_fh, star_hmin, star_block)
    # uniform average over the valid realisations, as the parent (see its comment on the n/(n+0.1) guard)
    weights = jnp.ones(valid.shape[0]) / jnp.maximum(valid.sum(), 1.0)
    return (Rzphi_bin_counts.T @ weights, surface_density.T @ weights, h0.T @ weights, h1.T @ weights,
            h2.T @ weights, h3.T @ weights, h4.T @ weights, valid.sum(),
            pm_surface_density.T @ weights, jnp.tensordot(weights, pm_h, axes=(0, 0)),
            jnp.tensordot(weights, star_a, axes=(0, 0)), jnp.tensordot(weights, star_m, axes=(0, 0)))


# one orbit per row (every orbit at once, the GPU path), as integrates._integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap
_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_vmap = jax.vmap(
    integrate_adaptive_batch_chunked_fourier_dopri5_pm_star, in_axes=_IN_AXES_REAL)


# ---------------------------------------------------------------------------------------------------------------
#  SYMMETRY COPIES (ADDED 2026-10-28)
# ---------------------------------------------------------------------------------------------------------------
# The potential is static, axisymmetric and symmetric about z = 0. Its symmetries are the rotations about z, the
# reflection M (z, v_z) -> (-z, -v_z), the reflections P through a meridional plane (phi -> -phi, v_phi -> -v_phi)
# and time reversal T (v -> -v). Those that keep E and L_z map an orbit onto itself (a regular orbit onto its own
# torus): the rotations (done exactly by the ring, see the module docstring), M, TP = (v_R, v_z) -> (-v_R, -v_z) at
# the same (R, z) with v_phi kept, and MTP = (z, v_R) -> (-z, -v_R). So every sample gives 4 exact images of the
# SAME orbit, I, M, TP, MTP, each with weight dt (total 4 dt, as before). The star kernels so far used I and M.
# Only TP adds velocities at the same point; it does not add orbits.
# P and T flip L_z: they give the counter-rotating orbit, a DIFFERENT orbit, which cannot share a column (that
# would force every orbit to be non-rotating) but is a free extra column: the "twin" (P-reflected samples), with its
# own GH sums. Nothing else is exact: further copies of an orbit at other phases need its torus (approximate for
# the MGE + black hole potential); the time samples provide those.
# In the star kernels the sky velocity of an image splits into a part even in v_phi (ev) and a part odd in
# (v_R, v_z) (od): v_sky = s_twin ev + s_flip od.
_TWIN = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])


def _star_chunk_sym(y_chunk, dt_chunk, a_acc, m_acc, rotation_matrix, star_XY, star_v, star_ivar, star_lognorm,
                    star_fh, star_hmin, star_block, n_sub):
    """_star_chunk with the 4 images of the same orbit (I, M; flip TP, MTP) and the twin (v_phi -> -v_phi), see
    SYMMETRY COPIES. a_acc (2 twin, 2 half, 2 flip, n_fh, n_xi, n_star), m_acc (2 half, n_fh, n_star): m does not
    depend on the flip or the twin. Each image has weight dt, so for the integrated orbit 2 x a[0, :, 0] is
    _star_chunk's estimate (images I, M) and a[0, :, 0] + a[0, :, 1] the 4-image one."""
    yh = y_chunk.reshape(-1, n_sub, 6)
    dh = dt_chunk.reshape(-1, n_sub)
    halves = ((yh[0::2].reshape(-1, 6), dh[0::2].reshape(-1)), (yh[1::2].reshape(-1, 6), dh[1::2].reshape(-1)))
    eX, eY, nv = rotation_matrix[0], rotation_matrix[1], rotation_matrix[2]
    SX, SY = star_XY[:, 0], star_XY[:, 1]
    abs_nz = jnp.abs(nv[2])
    n_xi = star_ivar.shape[0]

    def block(carry, inp):
        a, m = carry                                            # a (2 twin, 2 flip, n_fh, n_xi, n_star)
        y, dt = inp
        R = jnp.sqrt(y[:, 0]**2 + y[:, 1]**2) + EPSILON
        c, s = y[:, 0] / R, y[:, 1] / R
        vR = y[:, 3] * c + y[:, 4] * s
        vp = -y[:, 3] * s + y[:, 4] * c
        for mirror in (1.0, -1.0):
            z, vz = mirror * y[:, 2], mirror * y[:, 5]
            s_star = (z[:, None] - SX * eX[2] - SY * eY[2]) / nv[2]                       # (B, n_star)
            xs = SX * eX[0] + SY * eY[0] + s_star * nv[0]
            ys = SX * eX[1] + SY * eY[1] + s_star * nv[1]
            Rst = jnp.sqrt(xs**2 + ys**2)
            cp, sp = xs / (Rst + EPSILON), ys / (Rst + EPSILON)
            ev = [(-rotation_matrix[i, 0] * sp + rotation_matrix[i, 1] * cp) * vp[:, None] * KPCGYR_TO_KMS
                  for i in range(3)]
            od = [((rotation_matrix[i, 0] * cp + rotation_matrix[i, 1] * sp) * vR[:, None]
                   + rotation_matrix[i, 2] * vz[:, None]) * KPCGYR_TO_KMS for i in range(3)]
            ws = []
            for fi, fh in enumerate(star_fh):
                h = (fh * R + star_hmin)[:, None]
                w = dt[:, None] * jnp.exp(-0.5 * ((Rst - R[:, None]) / h)**2) / (_SQRT2PI * h) \
                    / (2.0 * jnp.pi * jnp.maximum(Rst, h) * abs_nz) * 1e-6                 # per pc^2, per image
                m = m.at[fi].add(2.0 * w.sum(0))                                           # both flips
                ws.append(w)
            for tw, s_tw in enumerate((1.0, -1.0)):
                for fl, s_fl in enumerate((1.0, -1.0)):
                    dv2 = [(s_tw * ev[i] + s_fl * od[i] - star_v[:, i])**2 for i in range(3)]
                    Kv = [jnp.exp(star_lognorm[x] - 0.5 * (dv2[0] * star_ivar[x, :, 0] + dv2[1] * star_ivar[x, :, 1]
                                                           + dv2[2] * star_ivar[x, :, 2])) for x in range(n_xi)]
                    for fi, w in enumerate(ws):
                        a = a.at[tw, fl, fi].add(jnp.stack([(w * Kv[x]).sum(0) for x in range(n_xi)]))
        return (a, m), None

    for hi, (yb, db) in enumerate(halves):
        n_blk = yb.shape[0] // star_block
        (a_h, m_h), _ = jax.lax.scan(block, (a_acc[:, hi], m_acc[hi]),
                                     (yb.reshape(n_blk, star_block, 6), db.reshape(n_blk, star_block)))
        a_acc, m_acc = a_acc.at[:, hi].set(a_h), m_acc.at[hi].set(m_h)
    return a_acc, m_acc


def integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym(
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
    star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
    star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100,
):
    """integrate_adaptive_barred_chunked_fourier_dopri5_pm_star with every exact copy of the samples (see
    SYMMETRY COPIES above): the 4 images per sample in the star kernels (_star_chunk_sym) and, for the
    counter-rotating twin, a second set of GH/density sums of the reflected samples (y -> -y) from the same
    integration. Returns the parent's 12 outputs (the integrated orbit, unchanged), the twin's 9 (Rzphi,
    surface_density, h0..h4, pm_surface_density, pm_h), then star_a (2 twin, 2 half, 2 flip, n_fh, n_xi, n_star) and
    star_m (2 half, n_fh, n_star). STATIC as integrate_adaptive_barred_chunked_fourier_dopri5_pm_star."""
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")
    if chunk_size % 2 or (chunk_size // 2 * n_sub) % star_block:
        raise ValueError(f"chunk_size = {chunk_size} must be even and chunk_size / 2 * n_sub a multiple of "
                         f"star_block = {star_block} (the two halves are scanned in blocks)")
    n_star = star_XY.shape[0]
    n_xi = star_ivar.shape[0]
    n_fh = len(star_fh)

    # ---- everything below up to the star part is the parent's code, unchanged ----
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)

    def rk_step(carry, _):
        t, y, dt, k1 = carry
        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)
        K = jnp.stack(ks + [k7])
        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)
        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)
        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc):
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)
        XY_indices = assign_regular_grid(XY, grid_min=XY_minmax[:, 0], grid_max=XY_minmax[:, 1],
                                         n_bins=nXY, strides=XY_strides)
        Vbin_indices = bin_mapping[XY_indices]

        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(_W, _ring, num_segments=nR_f*nZ_f).ravel()
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)
        sw0_acc = sw0_acc + jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        sw1_acc = sw1_acc + jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        sw2_acc = sw2_acc + jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        sw3_acc = sw3_acc + jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        sw4_acc = sw4_acc + jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)
        T_acc = T_acc + jnp.sum(dt_sym)

        PMbin_indices = pm_bin_mapping[XY_indices]
        vX = v_rot[:, 0] * KPCGYR_TO_KMS
        vY = v_rot[:, 1] * KPCGYR_TO_KMS
        if pm_polar:
            R_sky = jnp.sqrt(x_rot[:, 0]**2 + x_rot[:, 1]**2) + EPSILON
            cos_p, sin_p = x_rot[:, 0] / R_sky, x_rot[:, 1] / R_sky
            v_pm = (cos_p * vX + sin_p * vY, cos_p * vY - sin_p * vX)
        else:
            v_pm = (vX, vY)
        pm_cols = [dt_sym]
        for c in range(2):
            _yp, _gp = gauss(v_pm[c], v0_pm[c][PMbin_indices], s_pm[c][PMbin_indices])
            w_p = _gp * dt_sym
            pm_cols += [w_p * H0(_yp), w_p * H1(_yp), w_p * H2(_yp), w_p * H3(_yp), w_p * H4(_yp)]
        pm_acc = pm_acc + jax.ops.segment_sum(jnp.stack(pm_cols, axis=1), PMbin_indices, num_segments=num_PMbin)
        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc

    def chunk_body(carry, _):
        (t, y, dt, k1, acc_o, acc_t, a_acc, m_acc) = carry
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        acc_o = bin_chunk(y_chunk, dt_chunk, *acc_o)
        acc_t = bin_chunk(y_chunk * _TWIN, dt_chunk, *acc_t)              # the counter-rotating twin
        a_acc, m_acc = _star_chunk_sym(y_chunk, dt_chunk, a_acc, m_acc, rotation_matrix, star_XY, star_v,
                                       star_ivar, star_lognorm, star_fh, star_hmin, star_block, n_sub)
        return (t_new, y_new, dt_new, k1_new, acc_o, acc_t, a_acc, m_acc), None

    def zero_acc():
        return (jnp.zeros(num_segments_Rzphi), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin),
                jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), 0.0, jnp.zeros((num_PMbin, 11)))

    init_carry = (0.0, w0, dt_init, k1_init, zero_acc(), zero_acc(),
                  jnp.zeros((2, 2, 2, n_fh, n_xi, n_star)), jnp.zeros((2, n_fh, n_star)))
    (t_final, y_final, _, _, acc_o, acc_t, a_acc, m_acc), _ = jax.lax.scan(chunk_body, init_carry, xs=None,
                                                                          length=n_chunks)

    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)
    T_integrated = acc_o[7] + EPSILON
    n_accepted = acc_o[7] / (dt_init + EPSILON)
    ok = valid > 0.5

    def finish(acc):                                   # as the parent's normalisation and validity mask
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, _, pm_acc = acc
        Rzphi_bin_counts = Rzphi_acc / T_integrated
        surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)
        hs = [sw / T_integrated for sw in (sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc)]
        pm_surface_density = (pm_acc[:, 0] / T_integrated) / (num_per_PMbin * area_pixel + EPSILON)
        pm_h = jnp.transpose(pm_acc[:, 1:].reshape(num_PMbin, 2, 5), (1, 0, 2)) / T_integrated
        return tuple(jnp.where(ok, q, 0.0) for q in (Rzphi_bin_counts, surface_density, *hs, pm_surface_density,
                                                      pm_h))

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, pm_surface_density, pm_h = finish(acc_o)
    star_a = jnp.where(ok, a_acc / T_integrated, 0.0)
    star_m = jnp.where(ok, m_acc / T_integrated, 0.0)
    return ((Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
             pm_surface_density, pm_h) + finish(acc_t) + (star_a, star_m))


_integrate_adaptive_chunked_fourier_dopri5_pm_star_sym_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym, in_axes=_IN_AXES_REAL)


def integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init=0.010, Omega=0.0, atol=1e-8, rtol=2e-5, dt_min=1e-5,
        dt_max=0.1, num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
        num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
        Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
        XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]), nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
        num_segments_Rzphi=360, v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0, rotation_matrix=jnp.eye(3),
        chunk_size=500, mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True, R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05,
        z_hi_f=3.0, pow_R=None, pow_z=None, close_inner=False, n_sub=4, num_PMbin=1028,
        pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32), num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
        v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0, pm_polar=True,
        star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
        star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100):
    """integrate_adaptive_batch_chunked_fourier_dopri5_pm_star with the symmetry copies: its 10 outputs for the
    integrated orbit, the twin's 9 (Rzphi, surface_density, h0..h4, valid-free; pm_surface_density, pm_h), then
    star_a (2 twin, 2 half, 2 flip, n_fh, n_xi, n_star) and star_m (2 half, n_fh, n_star), averaged over the
    realisations as the parent."""
    out = _integrate_adaptive_chunked_fourier_dopri5_pm_star_sym_vmap(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin, Rzphi_minmax, XY_minmax, nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix, chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z, close_inner, n_sub,
        num_PMbin, pm_bin_mapping, num_per_PMbin, v0_pm, s_pm, pm_polar,
        star_XY, star_v, star_ivar, star_lognorm, star_fh, star_hmin, star_block)
    valid = out[7]
    weights = jnp.ones(valid.shape[0]) / jnp.maximum(valid.sum(), 1.0)
    vec = lambda q: q.T @ weights                                       # noqa: E731
    ten = lambda q: jnp.tensordot(weights, q, axes=(0, 0))              # noqa: E731
    Rz, sd, h0, h1, h2, h3, h4, _, _, _, pmsd, pmh = out[:12]
    Rz_t, sd_t, h0_t, h1_t, h2_t, h3_t, h4_t, pmsd_t, pmh_t = out[12:21]
    star_a, star_m = out[21:]
    return (vec(Rz), vec(sd), vec(h0), vec(h1), vec(h2), vec(h3), vec(h4), valid.sum(), vec(pmsd), ten(pmh),
            vec(Rz_t), vec(sd_t), vec(h0_t), vec(h1_t), vec(h2_t), vec(h3_t), vec(h4_t), vec(pmsd_t), ten(pmh_t),
            ten(star_a), ten(star_m))


_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_vmap = jax.vmap(
    integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym, in_axes=_IN_AXES_REAL)


# ---------------------------------------------------------------------------------------------------------------
#  CENTRAL HOLE IN THE GH CHANNELS (ADDED 2026-11-04): the discrete stars at R < rcut leave the binned maps
# ---------------------------------------------------------------------------------------------------------------
_IN_AXES_REAL_RCUT = _IN_AXES_REAL + (None,)


def integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym_rcut(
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
    star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
    star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100,
    gh_rcut=0.0,
):
    """integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym with a central hole in the GH and surface-density
    channels (ADDED 2026-11-04): samples (all 4 GH images, and the twin's) whose sky radius sqrt(X^2 + Y^2) is below
    gh_rcut [kpc] are left out of the LOS and PM GH sums and of both surface densities, as the data maps leave out
    the stars at R < rcut (they are the discrete stars; ocen_dynamics/mocks_flat/rotated_maps.py RCUT). The 3-D
    density block and the star kernels are unchanged. gh_rcut = 0 is the sym integrator exactly. Pair it with
    fractional {pm,los}_num_per_bin (the bins' area outside the hole; flat_mock/make_dict_data.py RCUT)."""
    n_chunks = N_max // chunk_size
    if N_max % chunk_size:
        raise ValueError(f"N_max = {N_max} is not a multiple of chunk_size = {chunk_size}: only "
                         f"{n_chunks * chunk_size} steps would be integrated")
    if chunk_size % 2 or (chunk_size // 2 * n_sub) % star_block:
        raise ValueError(f"chunk_size = {chunk_size} must be even and chunk_size / 2 * n_sub a multiple of "
                         f"star_block = {star_block} (the two halves are scanned in blocks)")
    n_star = star_XY.shape[0]
    n_xi = star_ivar.shape[0]
    n_fh = len(star_fh)

    # ---- everything below up to the star part is the parent's code, unchanged ----
    XY_strides = jnp.concatenate([jnp.array([1]), jnp.cumprod(nXY[:-1])])
    area_pixel = ((XY_minmax[0, 1] - XY_minmax[0, 0]) / nXY[0]) * \
                 ((XY_minmax[1, 1] - XY_minmax[1, 0]) / nXY[1]) * 1e6

    sign_sym = jnp.array([
        [ 1,  1,  1,  1,  1,  1],
        [ 1,  1, -1,  1,  1, -1],
        [-1, -1,  1, -1, -1,  1],
        [-1, -1, -1, -1, -1, -1],
    ])

    k1_init = _deriv_barred(w0, acc_fn, Omega)
    EJ_0 = _compute_EJ(w0, pot_fn, Omega)

    safety = 0.9
    dp5_e = jnp.asarray(_DP5_E)
    dp5_p = jnp.asarray(_DP5_DENSE_P)
    x_sub = (jnp.arange(n_sub) + 0.5) / n_sub
    x_pow = jnp.stack([x_sub, x_sub**2, x_sub**3, x_sub**4], axis=1)

    def rk_step(carry, _):
        t, y, dt, k1 = carry
        ks = [k1]
        for row in _DP5_A:
            ks.append(_deriv_barred(y + dt * sum(a * k for a, k in zip(row, ks)), acc_fn, Omega))
        y_new = y + dt * sum(b * k for b, k in zip(_DP5_B, ks))
        k7 = _deriv_barred(y_new, acc_fn, Omega)
        K = jnp.stack(ks + [k7])
        err_vec = dt * (dp5_e @ K)
        scale = atol + rtol * jnp.maximum(jnp.fabs(y), jnp.fabs(y_new))
        err_norm = jnp.sqrt(jnp.mean((err_vec / scale)**2))
        accept = err_norm <= 1.0
        y_dense = y[None, :] + dt * (x_pow @ (dp5_p.T @ K))
        y_out = jnp.where(accept, y_new, y)
        t_new = jnp.where(accept, t + dt, t)
        k1_new = jnp.where(accept, k7, k1)
        scale_factor = safety * jnp.power(jnp.maximum(err_norm, 1e-10), -0.2)
        scale_factor = jnp.clip(scale_factor, 0.2, 5.0)
        dt_new = jnp.clip(dt * scale_factor, dt_min, dt_max)
        dt_out = jnp.where(accept, dt / n_sub, 0.0) * jnp.ones(n_sub)
        return (t_new, y_out, dt_new, k1_new), (y_dense, dt_out)

    def bin_chunk(y_chunk, dt_chunk, Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc):
        y_sym = (y_chunk[None, :, :] * sign_sym[:, None, :]).reshape(-1, 6)
        dt_sym = jnp.tile(dt_chunk, 4)
        R_vals = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2)
        _az = jnp.abs(y_chunk[:, 2])
        _fR = (lambda v: v**pow_R) if pow_R is not None else ((lambda v: jnp.log(v)) if log_R else (lambda v: v))
        _fZ = (lambda v: v**pow_z) if pow_z is not None else ((lambda v: jnp.log(v)) if log_z else (lambda v: v))
        _uR = _fR(jnp.maximum(R_vals, R_lo_f)); _aR = _fR(R_lo_f); _bR = _fR(R_hi_f)
        _uZ = _fZ(jnp.maximum(_az, z_lo_f));   _aZ = _fZ(z_lo_f); _bZ = _fZ(z_hi_f)
        _iR = jnp.clip(jnp.floor((_uR - _aR)/(_bR - _aR)*nR_f).astype(jnp.int32), 0, nR_f - 1)
        _iZ = jnp.clip(jnp.floor((_uZ - _aZ)/(_bZ - _aZ)*nZ_f).astype(jnp.int32), 0, nZ_f - 1)
        _ring = _iR + nR_f*_iZ
        _in = (((R_vals < R_hi_f) & (_az < z_hi_f)) if close_inner else
               ((R_vals >= R_lo_f) & (R_vals < R_hi_f) &
                (_az >= z_lo_f) & (_az < z_hi_f))).astype(dt_chunk.dtype)
        _dtm = dt_chunk*_in*4.0
        _H = even_harmonics(y_chunk[:, 0], y_chunk[:, 1], mmax)
        _W = jnp.concatenate([_dtm[:, None], _dtm[:, None]*_H], axis=-1)

        x_pos = y_sym[:, :3]
        v_vel = y_sym[:, 3:]
        x_rot = (rotation_matrix @ x_pos.T).T
        v_rot = (rotation_matrix @ v_vel.T).T
        XY = jnp.stack([x_rot[:, 0], x_rot[:, 1]], axis=-1)
        XY_indices = assign_regular_grid(XY, grid_min=XY_minmax[:, 0], grid_max=XY_minmax[:, 1],
                                         n_bins=nXY, strides=XY_strides)
        _hole = (x_rot[:, 0]**2 + x_rot[:, 1]**2) < gh_rcut**2           # central hole (sky radius < gh_rcut)
        Vbin_indices = jnp.where(_hole, -1, bin_mapping[XY_indices])

        vz = v_rot[:, 2] * KPCGYR_TO_KMS
        v0_cell = v0[Vbin_indices]
        s_cell = s[Vbin_indices]
        Rzphi_acc = Rzphi_acc + jax.ops.segment_sum(_W, _ring, num_segments=nR_f*nZ_f).ravel()
        counts_acc = counts_acc + jax.ops.segment_sum(dt_sym, Vbin_indices, num_segments=num_Vbin)

        _y, _gau = gauss(vz, v0_cell, s_cell)
        _H0, _H1, _H2, _H3, _H4 = H0(_y), H1(_y), H2(_y), H3(_y), H4(_y)
        sw0_acc = sw0_acc + jax.ops.segment_sum(_gau * dt_sym * _H0, Vbin_indices, num_segments=num_Vbin)
        sw1_acc = sw1_acc + jax.ops.segment_sum(_gau * dt_sym * _H1, Vbin_indices, num_segments=num_Vbin)
        sw2_acc = sw2_acc + jax.ops.segment_sum(_gau * dt_sym * _H2, Vbin_indices, num_segments=num_Vbin)
        sw3_acc = sw3_acc + jax.ops.segment_sum(_gau * dt_sym * _H3, Vbin_indices, num_segments=num_Vbin)
        sw4_acc = sw4_acc + jax.ops.segment_sum(_gau * dt_sym * _H4, Vbin_indices, num_segments=num_Vbin)
        T_acc = T_acc + jnp.sum(dt_sym)

        PMbin_indices = jnp.where(_hole, -1, pm_bin_mapping[XY_indices])
        vX = v_rot[:, 0] * KPCGYR_TO_KMS
        vY = v_rot[:, 1] * KPCGYR_TO_KMS
        if pm_polar:
            R_sky = jnp.sqrt(x_rot[:, 0]**2 + x_rot[:, 1]**2) + EPSILON
            cos_p, sin_p = x_rot[:, 0] / R_sky, x_rot[:, 1] / R_sky
            v_pm = (cos_p * vX + sin_p * vY, cos_p * vY - sin_p * vX)
        else:
            v_pm = (vX, vY)
        pm_cols = [dt_sym]
        for c in range(2):
            _yp, _gp = gauss(v_pm[c], v0_pm[c][PMbin_indices], s_pm[c][PMbin_indices])
            w_p = _gp * dt_sym
            pm_cols += [w_p * H0(_yp), w_p * H1(_yp), w_p * H2(_yp), w_p * H3(_yp), w_p * H4(_yp)]
        pm_acc = pm_acc + jax.ops.segment_sum(jnp.stack(pm_cols, axis=1), PMbin_indices, num_segments=num_PMbin)
        return Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, T_acc, pm_acc

    def chunk_body(carry, _):
        (t, y, dt, k1, acc_o, acc_t, a_acc, m_acc) = carry
        (t_new, y_new, dt_new, k1_new), (y_chunk, dt_chunk) = jax.lax.scan(
            rk_step, (t, y, dt, k1), xs=None, length=chunk_size)
        y_chunk = y_chunk.reshape(-1, 6)
        dt_chunk = dt_chunk.reshape(-1)
        acc_o = bin_chunk(y_chunk, dt_chunk, *acc_o)
        acc_t = bin_chunk(y_chunk * _TWIN, dt_chunk, *acc_t)              # the counter-rotating twin
        a_acc, m_acc = _star_chunk_sym(y_chunk, dt_chunk, a_acc, m_acc, rotation_matrix, star_XY, star_v,
                                       star_ivar, star_lognorm, star_fh, star_hmin, star_block, n_sub)
        return (t_new, y_new, dt_new, k1_new, acc_o, acc_t, a_acc, m_acc), None

    def zero_acc():
        return (jnp.zeros(num_segments_Rzphi), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin),
                jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), jnp.zeros(num_Vbin), 0.0, jnp.zeros((num_PMbin, 11)))

    init_carry = (0.0, w0, dt_init, k1_init, zero_acc(), zero_acc(),
                  jnp.zeros((2, 2, 2, n_fh, n_xi, n_star)), jnp.zeros((2, n_fh, n_star)))
    (t_final, y_final, _, _, acc_o, acc_t, a_acc, m_acc), _ = jax.lax.scan(chunk_body, init_carry, xs=None,
                                                                          length=n_chunks)

    EJ_final = _compute_EJ(y_final, pot_fn, Omega)
    delta_EJ = jnp.fabs(EJ_final / EJ_0 - 1.0)
    valid = jnp.where((delta_EJ < 0.1) & (t_final > T_total / 10), 1.0, 0.0)
    T_integrated = acc_o[7] + EPSILON
    n_accepted = acc_o[7] / (dt_init + EPSILON)
    ok = valid > 0.5

    def finish(acc):                                   # as the parent's normalisation and validity mask
        Rzphi_acc, counts_acc, sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc, _, pm_acc = acc
        Rzphi_bin_counts = Rzphi_acc / T_integrated
        surface_density = (counts_acc / T_integrated) / (num_per_bin * area_pixel + EPSILON)
        hs = [sw / T_integrated for sw in (sw0_acc, sw1_acc, sw2_acc, sw3_acc, sw4_acc)]
        pm_surface_density = (pm_acc[:, 0] / T_integrated) / (num_per_PMbin * area_pixel + EPSILON)
        pm_h = jnp.transpose(pm_acc[:, 1:].reshape(num_PMbin, 2, 5), (1, 0, 2)) / T_integrated
        return tuple(jnp.where(ok, q, 0.0) for q in (Rzphi_bin_counts, surface_density, *hs, pm_surface_density,
                                                      pm_h))

    Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, pm_surface_density, pm_h = finish(acc_o)
    star_a = jnp.where(ok, a_acc / T_integrated, 0.0)
    star_m = jnp.where(ok, m_acc / T_integrated, 0.0)
    return ((Rzphi_bin_counts, surface_density, h0, h1, h2, h3, h4, valid, n_accepted, T_integrated,
             pm_surface_density, pm_h) + finish(acc_t) + (star_a, star_m))


_integrate_adaptive_chunked_fourier_dopri5_pm_star_sym_rcut_vmap = jax.vmap(
    integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym_rcut, in_axes=_IN_AXES_REAL_RCUT)


def integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init=0.010, Omega=0.0, atol=1e-8, rtol=2e-5, dt_min=1e-5,
        dt_max=0.1, num_Vbin=1028, bin_mapping=jnp.zeros(2400, dtype=jnp.int32),
        num_per_bin=jnp.zeros(1028, dtype=jnp.int32),
        Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]),
        XY_minmax=jnp.array([[-10., 10.], [-2., 2.]]), nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 30]),
        num_segments_Rzphi=360, v0=jnp.zeros(1028), s=jnp.ones(1028) * 5.0, rotation_matrix=jnp.eye(3),
        chunk_size=500, mmax=6, nR_f=10, nZ_f=6, log_R=True, log_z=True, R_lo_f=0.1, R_hi_f=10.0, z_lo_f=0.05,
        z_hi_f=3.0, pow_R=None, pow_z=None, close_inner=False, n_sub=4, num_PMbin=1028,
        pm_bin_mapping=jnp.zeros(2400, dtype=jnp.int32), num_per_PMbin=jnp.zeros(1028, dtype=jnp.int32),
        v0_pm=jnp.zeros((2, 1028)), s_pm=jnp.ones((2, 1028)) * 5.0, pm_polar=True,
        star_XY=jnp.zeros((1, 2)), star_v=jnp.zeros((1, 3)), star_ivar=jnp.zeros((1, 1, 3)),
        star_lognorm=jnp.zeros((1, 1)), star_fh=(0.1,), star_hmin=1e-6, star_block=100, gh_rcut=0.0):
    """integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym with the central hole gh_rcut [kpc] of
    integrate_adaptive_barred_chunked_fourier_dopri5_pm_star_sym_rcut (ADDED 2026-11-04). As the sym version: its 10 outputs for the
    integrated orbit, the twin's 9 (Rzphi, surface_density, h0..h4, valid-free; pm_surface_density, pm_h), then
    star_a (2 twin, 2 half, 2 flip, n_fh, n_xi, n_star) and star_m (2 half, n_fh, n_star), averaged over the
    realisations as the parent."""
    out = _integrate_adaptive_chunked_fourier_dopri5_pm_star_sym_rcut_vmap(
        w0, acc_fn, pot_fn, N_max, T_total, dt_init, Omega, atol, rtol, dt_min, dt_max,
        num_Vbin, bin_mapping, num_per_bin, Rzphi_minmax, XY_minmax, nRzphi, nXY, num_segments_Rzphi,
        v0, s, rotation_matrix, chunk_size,
        mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, pow_R, pow_z, close_inner, n_sub,
        num_PMbin, pm_bin_mapping, num_per_PMbin, v0_pm, s_pm, pm_polar,
        star_XY, star_v, star_ivar, star_lognorm, star_fh, star_hmin, star_block, gh_rcut)
    valid = out[7]
    weights = jnp.ones(valid.shape[0]) / jnp.maximum(valid.sum(), 1.0)
    vec = lambda q: q.T @ weights                                       # noqa: E731
    ten = lambda q: jnp.tensordot(weights, q, axes=(0, 0))              # noqa: E731
    Rz, sd, h0, h1, h2, h3, h4, _, _, _, pmsd, pmh = out[:12]
    Rz_t, sd_t, h0_t, h1_t, h2_t, h3_t, h4_t, pmsd_t, pmh_t = out[12:21]
    star_a, star_m = out[21:]
    return (vec(Rz), vec(sd), vec(h0), vec(h1), vec(h2), vec(h3), vec(h4), valid.sum(), vec(pmsd), ten(pmh),
            vec(Rz_t), vec(sd_t), vec(h0_t), vec(h1_t), vec(h2_t), vec(h3_t), vec(h4_t), vec(pmsd_t), ten(pmh_t),
            ten(star_a), ten(star_m))


_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_vmap = jax.vmap(
    integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut, in_axes=_IN_AXES_REAL_RCUT)
