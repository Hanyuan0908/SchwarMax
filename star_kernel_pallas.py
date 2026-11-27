"""A fused GPU kernel (JAX Pallas, Triton backend) for the per-star accumulators of integrates_star._star_chunk_sym.
ADDED 2026-11-04 (SchwarMAX-OmegaCen). Nothing else in the package is changed.

WHY. _star_chunk_sym evaluates every (sample, star) pair with XLA array operations. Under the vmap over orbits XLA
materialises several (orbits x block x stars) temporaries per block step, so on the GPU the kernel is limited by
memory traffic and memory size (measured on an L4: ~160 s per 5500-orbit library, 46 GB for one vmap over all
orbits). Here each Pallas program takes ONE orbit and a tile of TILE stars, keeps that tile's accumulators in
registers and loops over the chunk's samples, so nothing of size (samples x stars) is ever stored.

WHAT IT COMPUTES. Exactly _star_chunk_sym's sums for one chunk (see integrates_star, SYMMETRY COPIES): per sample
and z-mirror, the star's line-of-sight crossing of the sample's plane z, the radial kernel
w = dt K_h(R* - R) / (2 pi max(R*, h) |n_z|) 1e-6 (h = f_h R + h_min), m += 2 w, and a += w N(v*; v_k, C) for the twin
(v_phi sign) x flip ((v_R, v_z) sign) images, split by the parity of the step (halves A/B). When no star of the tile
has a radial weight above exp(-SKIP_ARG) of its peak, the velocity part of that sample is skipped (lax.cond): only
contributions below ~1e-13 of the peak are dropped.

LAYOUT. Accumulator rows: a(half, twin, flip, f_h, xi) at half*NA + ((twin*2 + flip)*n_fh + fi)*n_xi + x,
NA = 4 n_fh n_xi; m(half, f_h) at 2 NA + half*n_fh + fi; padded to NACC rows. Stars padded to a multiple of TILE
(padding stars sit far outside the cluster: weight 0). unpack() turns the rows into _star_chunk_sym's (a, m) layout.

CPU: interpret=True runs the same kernel through the Pallas interpreter (slow; for tests). On a CPU run of the
model use integrates_star's XLA kernel instead.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from constants import EPSILON, KPCGYR_TO_KMS

TILE = 128          # stars per program (one per thread in 4 warps)
SKIP_ARG = 30.0     # skip the velocity part when every star's (R* - R)^2 / (2 h^2) exceeds this
_SQRT2PI = 2.5066282746310002
FAR = 1e3           # kpc: where padding stars are put


def n_acc(n_fh, n_xi):
    na = 4 * n_fh * n_xi
    return na, 2 * na + 2 * n_fh


def _pow2(n):
    return 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))


def pack_stars(star_XY, star_v, star_ivar, star_lognorm, rotation_matrix):
    """Per-star constants (rows, n_star_pad): alpha = X e_X + Y e_Y (3 rows: x, y, z components, the line of sight
    is alpha + s n), v (3), ivar (n_xi x 3), lognorm (n_xi); padded to a power-of-2 row count and to a multiple of
    TILE stars. Depends on the rotation matrix (inclination): build it inside the traced model."""
    n_star = star_XY.shape[0]
    n_xi = star_ivar.shape[0]
    eX, eY = rotation_matrix[0], rotation_matrix[1]
    alpha = star_XY[:, 0:1] * eX[None, :] + star_XY[:, 1:2] * eY[None, :]                  # (n_star, 3)
    rows = [alpha[:, 0], alpha[:, 1], alpha[:, 2], star_v[:, 0], star_v[:, 1], star_v[:, 2]]
    rows += [star_ivar[x, :, c] for x in range(n_xi) for c in range(3)]
    rows += [star_lognorm[x] for x in range(n_xi)]
    P = jnp.stack(rows).astype(jnp.float32)                                                  # (6 + 4 n_xi, n_star)
    n_pad = -(-n_star // TILE) * TILE
    pad = jnp.zeros((P.shape[0], n_pad - n_star), jnp.float32).at[0].set(FAR).at[1].set(FAR)
    P = jnp.concatenate([P, pad], axis=1)
    # ADDED 2026-11-05, rows 6 + 4 n_xi ... + 3: per-tile constants for the tile-level skip (skip=('tile', thr)), the
    # same value in every column of a tile: the centre c of the tile's real stars (3 rows) and rho = max_k |d_k,xy|,
    # d_k = (alpha_k - c) - ((alpha_k,z - c_z) / n_z) n. Parallel lines of sight cross any plane z at points that
    # differ by d_k, so |R*_k - R*_c| <= rho at every z.
    nv = rotation_matrix[2]
    real = (jnp.arange(n_pad) < n_star).reshape(-1, TILE).astype(jnp.float32)
    a_t = jnp.concatenate([alpha, jnp.zeros((n_pad - n_star, 3), alpha.dtype)]).reshape(-1, TILE, 3)
    c = (a_t * real[..., None]).sum(1) / jnp.maximum(real.sum(1), 1.0)[:, None]          # (n_tiles, 3)
    dvec = (a_t - c[:, None, :]) - ((a_t[..., 2] - c[:, None, 2]) / nv[2])[..., None] * nv
    rho = jnp.max(real * jnp.sqrt(dvec[..., 0]**2 + dvec[..., 1]**2), axis=1)              # (n_tiles,)
    P = jnp.concatenate([P, jnp.stack([jnp.repeat(c[:, 0], TILE), jnp.repeat(c[:, 1], TILE),
                                       jnp.repeat(c[:, 2], TILE), jnp.repeat(rho, TILE)]).astype(jnp.float32)])
    r_pad = _pow2(P.shape[0])
    return jnp.concatenate([P, jnp.zeros((r_pad - P.shape[0], n_pad), jnp.float32)], axis=0)


def pack_params(rotation_matrix):
    """The rotation matrix (9), n_x, n_y, 1/n_z, |n_z| as one (16,) vector of scalars for the kernel."""
    nv = rotation_matrix[2]
    v = jnp.concatenate([rotation_matrix.reshape(-1), jnp.stack([nv[0], nv[1], 1.0 / nv[2], jnp.abs(nv[2])])])
    return jnp.concatenate([v, jnp.zeros(16 - v.shape[0])]).astype(jnp.float32)


def pack_samples(y_chunk, dt_chunk, n_sub):
    """Per-sample scalars (S_pad, 8): R, v_R, v_phi, z, v_z, dt, half (0/1), 0; padded with dt = 0 to a power of 2."""
    R = jnp.sqrt(y_chunk[:, 0]**2 + y_chunk[:, 1]**2) + EPSILON
    c, s = y_chunk[:, 0] / R, y_chunk[:, 1] / R
    vR = y_chunk[:, 3] * c + y_chunk[:, 4] * s
    vp = -y_chunk[:, 3] * s + y_chunk[:, 4] * c
    half = ((jnp.arange(y_chunk.shape[0]) // n_sub) % 2).astype(jnp.float32)
    S = jnp.stack([R, vR, vp, y_chunk[:, 2], y_chunk[:, 5], dt_chunk, half, jnp.zeros_like(R)], axis=1)
    s_pad = _pow2(S.shape[0])
    return jnp.concatenate([S, jnp.zeros((s_pad - S.shape[0], 8), S.dtype).at[:, 0].set(1.0)], axis=0)


def _kernel(samp_ref, star_ref, par_ref, out_ref, *, n_samp, star_fh, star_hmin, n_xi, nacc, skip):
    n_fh = len(star_fh)
    NA, n_rows = n_acc(n_fh, n_xi)
    ax, ay, az = star_ref[0, :], star_ref[1, :], star_ref[2, :]
    vk = [star_ref[3 + c, :] for c in range(3)]
    iv = [[star_ref[6 + 3 * x + c, :] for c in range(3)] for x in range(n_xi)]
    ln = [star_ref[6 + 3 * n_xi + x, :] for x in range(n_xi)]
    rot = [par_ref[k] for k in range(9)]
    nx, ny, inz, anz = par_ref[9], par_ref[10], par_ref[11], par_ref[12]
    zero = jnp.zeros_like(ax)
    tile = isinstance(skip, tuple)                       # ('tile', thr): also skip whole tiles (added 2026-11-05)
    if tile:
        t0 = 6 + 4 * n_xi
        tcx, tcy, tcz, trho = (star_ref[t0 + k, 0] for k in range(4))
        fh_max = max(star_fh)

    def body(i, acc):
        acc = list(acc)
        R, vR, vp, z0, vz0, dt, half = (samp_ref[i, k] for k in range(7))
        h0, h1 = 1.0 - half, half
        def one_mirror(acc, z, vz):
            acc = list(acc)
            sst = (z - az) * inz
            xs = ax + sst * nx
            ys = ay + sst * ny
            Rst = jnp.sqrt(xs * xs + ys * ys)
            inv = 1.0 / (Rst + EPSILON)
            cp, sp = xs * inv, ys * inv
            ev = [(-rot[3 * c] * sp + rot[3 * c + 1] * cp) * vp * KPCGYR_TO_KMS for c in range(3)]
            od = [((rot[3 * c] * cp + rot[3 * c + 1] * sp) * vR + rot[3 * c + 2] * vz) * KPCGYR_TO_KMS for c in range(3)]
            ws, args = [], []
            for fi, fh in enumerate(star_fh):
                h = fh * R + star_hmin
                arg = 0.5 * ((Rst - R) / h)**2
                w = dt * jnp.exp(-arg) / (_SQRT2PI * h) / (2.0 * jnp.pi * jnp.maximum(Rst, h) * anz) * 1e-6
                for hv, hh in ((h0, 0), (h1, 1)):
                    r = 2 * NA + hh * n_fh + fi
                    acc[r] = acc[r] + hv * 2.0 * w
                ws.append(w)
                args.append(arg)

            def vel(acc):
                acc = list(acc)
                for tw, s_tw in enumerate((1.0, -1.0)):
                    for fl, s_fl in enumerate((1.0, -1.0)):
                        dv = [s_tw * ev[c] + s_fl * od[c] - vk[c] for c in range(3)]
                        for x in range(n_xi):
                            Kv = jnp.exp(ln[x] - 0.5 * (dv[0] * dv[0] * iv[x][0] + dv[1] * dv[1] * iv[x][1]
                                                        + dv[2] * dv[2] * iv[x][2]))
                            for fi in range(n_fh):
                                wk = ws[fi] * Kv
                                for hv, hh in ((h0, 0), (h1, 1)):
                                    r = hh * NA + ((tw * 2 + fl) * n_fh + fi) * n_xi + x
                                    acc[r] = acc[r] + hv * wk
                return tuple(acc)

            if skip:
                thr = SKIP_ARG if skip is True else float(skip[1] if tile else skip)   # a float: that threshold
                amin = args[0]
                for a in args[1:]:
                    amin = jnp.minimum(amin, a)
                acc = list(jax.lax.cond(jnp.min(amin) < thr, vel, lambda a: a, tuple(acc)))
            else:
                acc = list(vel(tuple(acc)))
            return tuple(acc)

        for mirror in (1.0, -1.0):
            z, vz = mirror * z0, mirror * vz0
            if tile:
                # lower bound on every star's |R* - R| from the tile centre's crossing point: skip the tile's radial
                # AND velocity work when even that bound puts all its stars beyond the threshold (widest kernel)
                sc = (z - tcz) * inz
                gap = jnp.abs(jnp.sqrt((tcx + sc * nx)**2 + (tcy + sc * ny)**2) - R) - trho
                far = (gap > 0) & (0.5 * (gap / (fh_max * R + star_hmin))**2 > float(skip[1]))
                acc = list(jax.lax.cond(far, lambda a: a, lambda a: one_mirror(a, z, vz), tuple(acc)))
            else:
                acc = list(one_mirror(tuple(acc), z, vz))
        return tuple(acc)

    acc = jax.lax.fori_loop(0, n_samp, body, tuple(zero for _ in range(n_rows)))
    for r in range(n_rows):
        out_ref[r, :] = acc[r]
    for r in range(n_rows, nacc):
        out_ref[r, :] = zero


def star_chunk_fused(samp, star_pack, par, star_fh, star_hmin, n_xi, skip=True, interpret=False):
    """One orbit's chunk: samp (S_pad, 8) from pack_samples, star_pack (rows, n_star_pad) from pack_stars, par (16,)
    from pack_params. Returns the chunk's accumulator rows (NACC, n_star_pad). vmap over orbits adds a grid axis.
    skip: True (threshold SKIP_ARG on the radial exponent), a float (that threshold; added 2026-11-04), False, or
    ('tile', thr) (added 2026-11-05): threshold thr, and a sample's whole work for a tile (radial part too) is skipped
    when a bound from the tile's centre and radius (pack_stars) puts every star of the tile beyond thr."""
    n_samp = samp.shape[0]
    n_pad = star_pack.shape[1]
    _, n_rows = n_acc(len(star_fh), n_xi)
    nacc = _pow2(n_rows)
    kern = partial(_kernel, n_samp=n_samp, star_fh=tuple(star_fh), star_hmin=star_hmin, n_xi=n_xi, nacc=nacc,
                   skip=skip)
    kw = {}
    if not interpret:
        from jax.experimental.pallas import triton as plgpu
        params = getattr(plgpu, "CompilerParams", None) or plgpu.TritonCompilerParams     # renamed in jax 0.6
        kw["compiler_params"] = params(num_warps=4, num_stages=1)
    return pl.pallas_call(
        kern, out_shape=jax.ShapeDtypeStruct((nacc, n_pad), jnp.float32), grid=(n_pad // TILE,),
        in_specs=[pl.BlockSpec((n_samp, 8), lambda j: (0, 0)),
                  pl.BlockSpec((star_pack.shape[0], TILE), lambda j: (0, j)),
                  pl.BlockSpec((16,), lambda j: (0,))],
        out_specs=pl.BlockSpec((nacc, TILE), lambda j: (0, j)),
        interpret=interpret, **kw)(samp, star_pack, par)


def unpack(acc, n_star, n_fh, n_xi):
    """Accumulator rows (..., NACC, n_star_pad) -> (a (..., 2 twin, 2 half, 2 flip, n_fh, n_xi, n_star),
    m (..., 2 half, n_fh, n_star)) in _star_chunk_sym's layout."""
    NA, _ = n_acc(n_fh, n_xi)
    lead = acc.shape[:-2]
    a = acc[..., :2 * NA, :n_star].reshape(lead + (2, 2, 2, n_fh, n_xi, n_star))        # (half, tw, fl, ...)
    a = jnp.moveaxis(a, len(lead) + 1, len(lead))                                          # (tw, half, fl, ...)
    m = acc[..., 2 * NA:2 * NA + 2 * n_fh, :n_star].reshape(lead + (2, n_fh, n_star))
    return a, m
