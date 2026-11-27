"""Schwarzschild models of star clusters: MGE potential, Fourier 3-D target, line-of-sight and proper-motion GH.

ADDED for SchwarMAX-OmegaCen (2026-10-22); nothing else in the package is modified. The cluster counterpart of
model.build_model_acc_fourier, built from the same pieces:
  - orbits: integrates.integrate_adaptive_batch_chunked_fourier_dopri5_pm (Dormand-Prince 5(4) + dense output,
    Fourier rings in (R, |z|), line-of-sight and two proper-motion GH channels in their own Voronoi bins);
  - 3-D target: fourier3d.target_fourier_modes of the deprojected MGE (m = 0 for an axisymmetric cluster);
  - solver: the bootstrap ADMM of nnls, with the kinematic rows of all channels stacked; by default its
    column-scaled variant nnls.solve_nnls_admm_bootstrap_scaled, 500 iterations (speed, for the MCMC).
    MEASURED on the flattened omega Cen mock at the truth (5000 orbits, 3-D at 2% with the floor below, two
    passes): kinematic chi2 1794.5 after 500 iterations against 1792.3 after 2000; 2-D 209.4 / 209.2; 3-D
    26.1 / 26.5. Earlier, BEFORE the 3-D floor existed (3-D at 5%, 3220 rows; flat_mock/solver_compare.py),
    against the exact float64 optimum (scipy bvls, chi2 3084.6): unscaled 200 / 1000 / 4000 iterations gave
    25486 / 15842 / 7856; scaled 1000 / 1500 / 2000 gave 3704 / 3085.0 / 3084.7. The library's orbit columns
    span orders of magnitude in norm (inner orbits touch one 3-D ring, outer ones hundreds of sky bins), and
    the floor-less needle rings made the system much worse conditioned;
  - model maps: model.compute_model_single_GH_vmap.

What differs from the galaxy builder, and why:
  - Potential. Stars = M/L x the MGE (one spline of the unit-M/L potential per inclination, so M/L, the BH and
    the remnants are traced parameters: no recompilation within an MCMC at fixed inclination), plus an optional
    Plummer for dark remnants and a softened point-mass black hole. make_cluster_potential.
  - Initial conditions. Positions from the deprojected light plus a log-uniform share in radius that populates
    the black hole's sphere of influence (sample_cluster_ic_positions, NumPy, once per inclination).
    Velocities: isotropic Gaussian with the spherical isotropic Jeans dispersion of the light in the current
    potential (computed along the equator), capped at a fraction of the local escape speed; fixed standard
    normals in dict_data, so they rescale with M/L and M_bh. Both senses of rotation are equally present;
    the weights choose. (The galaxy builder seeds axisymmetric Jeans velocities with one sense of rotation
    and kpc-scale jitter; neither fits a cluster.)
  - Timescale. T_circ(E), the period of the circular orbit of the same energy (equatorial plane), not the
    circular period at the starting radius: an orbit started near pericentre would otherwise get far too few
    periods. Integration settings validated for omega Cen in float32 (SchwarMAX-OmegaCen/library_test):
    rtol 1e-6, N_max 4000 steps, 4 dense samples per step, T_total = 50 T_circ(E), dt_init = T_circ(E)/100,
    atol = dt_min = 1e-14, dt_max = 3e-3 Gyr.
  - Parallelism and memory. n_orb_batch=None (default; the GPU path) integrates every orbit at once with
    integrates._integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap, as build_model_acc_fourier does with
    its dopri5 integrator. An integer integrates batches of n_orb_batch orbits with jax.lax.map (vmap inside a
    batch, batches one after another), so peak memory is set by the batch, not by the library size: for a
    laptop CPU, where the full vmap would not fit in RAM.
  - Channels. Line of sight in the LOS Voronoi bins; the two proper-motion components (radial/tangential,
    pm_polar=True, or X/Y) in the PM bins; the 2-D density constraint in the PM bins. Each kinematic row set
    has its own base Gaussians (v0, s) and GH normaliser gamma_kin = M_b / ((1 + h4 sqrt6/4) 2 sqrt(pi) s).
  - Locally corrected proper motions (oMEGACat). Their mean motion is removed by construction, so the PM h1
    rows are dropped (use_pm_h1=False, default). The model's own mean PM still widens its distribution about
    v0_pm; to compare shapes about each one's own mean, rebuild with v0_pm set to the model's per-bin mean
    from a first solution (dict_data['v0_pm']).

Units: kpc, Msun, Gyr, kpc/Gyr inside; km/s for every velocity in dict_data; light in arbitrary units L
(the MGE and the surface densities in the same unit); M/L in Msun per L.

dict_data (all arrays; see SchwarMAX-OmegaCen/flat_mock/make_dict_data.py):
  w0_pos (N, 3) kpc                 IC positions
  ic_normal (N, n_real, 6)          standard normals: [:, :, 3:] the velocity draws; [:, :, :3] position jitter
  XY_minmax (2, 2) kpc, nX_nY (2,)  the sky pixel grid shared by all channels (X = rows' fastest index)
  los_bin_mapping (nX*nY + 1,)      pixel -> LOS bin, -1 outside, trailing -1 sentinel
  los_num_per_bin (nLOS,)           pixels per LOS bin
  pm_bin_mapping, pm_num_per_bin    the same for the PM bins
  Sigma_los (nLOS,)                 data surface density in each LOS bin [L / pc^2] (for gamma_kin)
  Sigma_pm, Sigma_pm_err (nPM,)     data surface density in each PM bin and its error [L / pc^2] (2-D rows)
  v0_los, s_los, h3_los, h4_los, eh1_los..eh4_los (nLOS,)      data GH (h1 = h2 = 0 by construction)
  v0_pm, s_pm, h3_pm, h4_pm, eh1_pm..eh4_pm (2, nPM)           the same per PM component
  boot_xy (N_boot, nPM), boot_h (N_boot, 4, nLOS + 2 nPM)      standard normals for the bootstrap (row 0 = 0)
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from constants import G as G_KPC, KMS_TO_KPCGYR, EPSILON
from fourier3d import target_fourier_modes, fourier_sigma_a0, fourier_edges
from integrates import (integrate_adaptive_batch_chunked_fourier_dopri5_pm,
                        _integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap)
from integrates_star import (integrate_adaptive_batch_chunked_fourier_dopri5_pm_star,
                             _integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_vmap,
                             integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym,
                             _integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_vmap,
                             integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut,
                             _integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_vmap)
from nnls import solve_nnls_admm_bootstrap, solve_nnls_admm_bootstrap_scaled
from model import compute_model_single_GH_vmap

ARCSEC_PER_RAD = 206264.806


# ---------------------------------------------------------------------------------------------------------------
#  MGE: deprojection and potential
# ---------------------------------------------------------------------------------------------------------------
def deproject_cluster_mge(L, sigma_arcsec, q_obs, inc_deg, distance_kpc):
    """Projected MGE (total light, major-axis sigma in arcsec, projected axis ratio) -> intrinsic oblate Gaussians
    (L, sigma [kpc], p = 1, q) at inclination inc_deg (90 = edge-on; i and 180 - i give the same shape).
    Raises if some q_obs is too flat for this inclination (q_obs <= |cos i|)."""
    L = np.asarray(L, float); q_obs = np.asarray(q_obs, float)
    ci2 = np.cos(np.radians(inc_deg))**2
    if np.any(q_obs**2 <= ci2 + 1e-6):
        raise ValueError(f"inclination {inc_deg} deg is not allowed: needs q_obs > |cos i| = {np.sqrt(ci2):.3f}, "
                         f"min q_obs = {q_obs.min():.3f}")
    q = np.sqrt((q_obs**2 - ci2) / (1.0 - ci2 + 1e-300))
    S = np.asarray(sigma_arcsec, float) * distance_kpc / ARCSEC_PER_RAD
    return L, S, np.ones_like(S), q


def make_cluster_potential(L, S, P, Q, NR=96, NZ=72, Rmin=1e-6, Rmax=1.0, Zmin=1e-6, Zmax=1.0, bh_soft=1e-6):
    """Light density and the potential / acceleration of: M/L x MGE + Plummer remnants + softened point-mass BH.

    L, S, P, Q: intrinsic Gaussians (light, kpc). The unit-M/L stellar potential is splined once
    (mge_model.get_phi_m_exact_cluster: exact quadrature at the nodes, R = 0 and z = 0 nodes, no 1 pc floor),
    over Rmin-Rmax, Zmin-Zmax kpc (default 0.001 pc - 1 kpc; beyond the grid the stellar part is 0). The BH is a
    Plummer sphere of scale bh_soft kpc (default 1e-6 = 0.001 pc).

    Returns light_density_func(x, y, z, params_baryon) [L/kpc^3], potential_func and acceleration_func
    (x, y, z, params_baryon, params_halo); params_halo = dict(ML, M_bh, M_rem, a_rem) (Msun/L, Msun, Msun, kpc).
    Build once per inclination; the callables are static arguments of build_model_cluster_pm.
    """
    from mge_model import get_phi_m_exact_cluster
    from CylindricalSpline import evaluate_phi, get_acc
    L = jnp.asarray(L); S = jnp.asarray(S); P = jnp.asarray(P); Q = jnp.asarray(Q)
    dphi = get_phi_m_exact_cluster(L, S, P, Q, NR, NZ, Rmin, Rmax, Zmin, Zmax, 0, 1)
    nu0 = L / ((2 * jnp.pi) ** 1.5 * S ** 3 * P * Q)
    eps2 = bh_soft ** 2

    @jax.jit
    def light_density_func(x, y, z, params_baryon):
        r2 = (x ** 2 + y ** 2 / P ** 2 + z ** 2 / Q ** 2) / S ** 2
        return jnp.sum(nu0 * jnp.exp(-0.5 * r2))

    @jax.jit
    def potential_func(x, y, z, params_baryon, params_halo):
        r2 = x * x + y * y + z * z
        return (params_halo['ML'] * evaluate_phi(x, y, z, dphi)
                - G_KPC * params_halo['M_rem'] / jnp.sqrt(r2 + params_halo['a_rem'] ** 2)
                - G_KPC * params_halo['M_bh'] / jnp.sqrt(r2 + eps2))

    @jax.jit
    def acceleration_func(x, y, z, params_baryon, params_halo):
        r2 = x * x + y * y + z * z
        g = (G_KPC * params_halo['M_rem'] / (r2 + params_halo['a_rem'] ** 2) ** 1.5
             + G_KPC * params_halo['M_bh'] / (r2 + eps2) ** 1.5)
        return params_halo['ML'] * get_acc(x, y, z, dphi) - g * jnp.array([x, y, z])

    return light_density_func, potential_func, acceleration_func


# ---------------------------------------------------------------------------------------------------------------
#  initial conditions
# ---------------------------------------------------------------------------------------------------------------
def sample_cluster_ic_positions(L, S, P, Q, n, frac_log=0.5, r_lo=3e-6, r_hi=0.05, seed=20261022):
    """IC positions (n, 3) kpc: a fraction 1 - frac_log drawn from the MGE light (pick a Gaussian by its light,
    then x ~ N(0, S), y ~ N(0, P S), z ~ N(0, Q S)), and frac_log log-uniform in r over [r_lo, r_hi] kpc with
    isotropic directions, so the black hole's sphere of influence holds orbits (the light alone puts ~1e-4 of
    them inside 0.1 pc). The orbit weights, not this distribution, set the model's density."""
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float); S = np.asarray(S, float); P = np.asarray(P, float); Q = np.asarray(Q, float)
    n_log = int(round(frac_log * n))
    n_mge = n - n_log
    j = rng.choice(len(L), size=n_mge, p=L / L.sum())
    xyz = rng.standard_normal((n_mge, 3)) * (S[j, None] * np.stack([np.ones_like(P), P, Q], 1)[j])
    r = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), n_log))
    u = rng.standard_normal((n_log, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    pos = np.concatenate([xyz, r[:, None] * u])
    return pos[rng.permutation(n)]


def _equator_tables(potential_func, acceleration_func, light_density_func, params_baryon, params_halo,
                    r_lo=1e-7, r_hi=2.0, n_grid=320):
    """On a log grid along the equator: Phi, radial force g, light density, isotropic Jeans sigma^2 and the
    energy and period of circular orbits."""
    lr = jnp.linspace(jnp.log(r_lo), jnp.log(r_hi), n_grid)
    r = jnp.exp(lr)
    z0 = jnp.zeros_like(r)
    phi = jax.vmap(lambda x: potential_func(x, 0.0, 0.0, params_baryon, params_halo))(r)
    g = -jax.vmap(lambda x: acceleration_func(x, 0.0, 0.0, params_baryon, params_halo)[0])(r)
    nu = jax.vmap(lambda x: light_density_func(x, 0.0, 0.0, params_baryon))(r)
    # sigma^2(r) nu(r) = int_r^inf nu g dr = int nu g r dln r   (cumulative from outside, trapezoid)
    f = nu * g * r
    seg = 0.5 * (f[1:] + f[:-1]) * (lr[1] - lr[0])
    tail = jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1)])
    sig2 = tail / jnp.maximum(nu, 1e-30)
    vc2 = jnp.maximum(r * g, 1e-30)
    Ec = phi + 0.5 * vc2
    Tc = 2 * jnp.pi * r / jnp.sqrt(vc2)
    del z0
    return r, phi, g, nu, sig2, Ec, Tc


def cluster_initial_velocities(w0_pos, ic_normal, potential_func, acceleration_func, light_density_func,
                               params_baryon, params_halo, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0):
    """Velocities and T_circ(E) for the IC positions, in the current potential (jittable).

    v = sigma_J(r) * ic_normal[..., 3:]: isotropic Gaussian with the spherical isotropic Jeans dispersion of the
    light at r = |x| (equatorial tables), capped at v_max_frac x the local escape speed (direction kept).
    Realisation k > 0 of a particle: position x (1 + pos_jitter * ic_normal[..., :3]) and the same velocity draw
    plus vel_jitter x sigma_J x a second draw (vel_jitter = 0: realisations differ only in position).
    Returns w0 (N, n_real, 6) [kpc, kpc/Gyr] and T_circ (N, n_real) [Gyr]."""
    r_t, phi_t, g_t, nu_t, sig2_t, Ec_t, Tc_t = _equator_tables(potential_func, acceleration_func,
                                                                light_density_func, params_baryon, params_halo)
    n_real = ic_normal.shape[1]
    first = (jnp.arange(n_real) == 0)[None, :, None]
    pos = w0_pos[:, None, :] * jnp.where(first, 1.0, 1.0 + pos_jitter * ic_normal[..., :3])
    r = jnp.sqrt(jnp.sum(pos ** 2, -1))
    sig = jnp.sqrt(jnp.interp(jnp.log(r), jnp.log(r_t), sig2_t))
    v = sig[..., None] * ic_normal[:, :1, 3:]
    v = v + jnp.where(first, 0.0, vel_jitter) * sig[..., None] * jnp.roll(ic_normal[..., 3:], 1, axis=-1)
    phi = jax.vmap(jax.vmap(lambda p: potential_func(p[0], p[1], p[2], params_baryon, params_halo)))(pos)
    vesc = jnp.sqrt(-2.0 * phi)
    speed = jnp.sqrt(jnp.sum(v ** 2, -1)) + 1e-30
    v = v * jnp.minimum(1.0, v_max_frac * vesc / speed)[..., None]
    E = phi + 0.5 * jnp.sum(v ** 2, -1)
    T = jnp.interp(E, Ec_t, Tc_t)
    return jnp.concatenate([pos, v], -1), T


# ---------------------------------------------------------------------------------------------------------------
#  the model
# ---------------------------------------------------------------------------------------------------------------
_MASS_DENSITY_CACHE = {}


def _mass_density_Rz_factory(light_density_func):
    """rho(R, z, phi, params) = params['ML'] x the light density, broadcasting, for target_fourier_modes. One
    function object per light_density_func, so the static argument hashes the same on every call."""
    if light_density_func not in _MASS_DENSITY_CACHE:
        def rho(R, z, phi, params):
            nu = jnp.vectorize(lambda a, b, c: light_density_func(a * jnp.cos(c), a * jnp.sin(c), b, {}))(R, z, phi)
            return params['ML'] * nu
        _MASS_DENSITY_CACHE[light_density_func] = rho
    return _MASS_DENSITY_CACHE[light_density_func]


@partial(jax.jit, static_argnames=('light_density_func', 'potential_func', 'acceleration_func', 'num_LOSbin',
                                   'num_PMbin', 'n_orb_batch', 'N_max', 'n_sub', 'chunk_size', 'mmax', 'nR_f',
                                   'nZ_f', 'log_R', 'log_z', 'close_inner', 'pm_polar', 'use_pm_h1',
                                   'nnls_maxiter', 'n_phi_t', 'n_sub_t', 'return_design', 'solver',
                                   'ic_light_density_func'))
def build_model_cluster_pm(light_density_func, potential_func, acceleration_func,
                           params_halo, dict_data, rotation_matrix, num_LOSbin, num_PMbin,
                           params_baryon=None,
                           n_orb_batch=None, N_max=4000, n_sub=4, chunk_size=100, N_period=50.0,
                           rtol=1e-6, atol=1e-14, dt_min=1e-14, dt_max=3e-3,
                           mmax=0, nR_f=18, nZ_f=18, log_R=True, log_z=True,
                           R_lo_f=5e-5, R_hi_f=0.05, z_lo_f=5e-5, z_hi_f=0.05, close_inner=True,
                           n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.02, floor_3d_orb=0.05,
                           pm_polar=True, use_pm_h1=False, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0,
                           regularization=1.0, nnls_maxiter=500, solver='scaled', return_design=False,
                           ic_light_density_func=None):
    """Orbit library + NNLS bootstrap fit of one cluster model (see the module docstring).

    params_halo: dict(ML, M_bh, M_rem, a_rem); rotation_matrix: utils.makeRotationMatrix(0, inclination, 0) for
    data rotated so that the projected major axis is X. Static: the three callables, the bin counts,
    n_orb_batch (None = all orbits in one vmap, the GPU path; an integer = lax.map batches, for a laptop), the
    integration and ring settings, pm_polar, use_pm_h1, nnls_maxiter, solver ('scaled' = column-scaled ADMM,
    'plain' = nnls.solve_nnls_admm_bootstrap; see the module docstring), return_design. Defaults: 3-D rings from
    0.05 to 50 pc in R and |z| (18 x 18 log rings, the innermost closed to 0), 2% on each ring's mass (the A_0
    error of the galaxy notebooks, SIG_FRAC_A0), added in quadrature to a floor of floor_3d_orb x the mean mass
    per orbit. WHY the floor: on log rings in both R and |z| the cells at small R and large |z| are needles
    along the axis holding ~1/20 of one orbit's mass; a few per cent of that is far below the library's shot
    noise, and without the floor those few cells made 3-D chi2 swing from 880 to 1740 between two equally
    valid 5000-orbit libraries (flat_mock, 324 rings, 5%) while every ring's total mass matched to 0.1%.
    Errors used by the NNLS and by chi2 are the same: 3-D as above; 2-D = dict_data['Sigma_pm_err'] (Poisson
    for the mock); kinematics = the data's eh1..eh4.

    Returns a dict: weights (N_boot, N), the model's 3-D rings, surface density (PM bins, fitted, and LOS bins,
    not fitted; in L/pc^2) and
    V, sigma, h1..h4 of every kinematic row (LOS rows first, then PM component 0, then 1, as in the stacked
    data), chi2 of each block for every bootstrap, the fraction of valid orbits, and with return_design the
    design matrices.
    ic_light_density_func (ADDED 2026-11-23): None (default: the IC velocities use light_density_func, as before) or
    the tracer density for the IC velocities only (the isotropic Jeans dispersion and T_circ of the initial
    conditions, e.g. tapered_ic_tracer's); the model's density targets keep light_density_func.
    """
    if params_baryon is None:
        params_baryon = {}
    d = dict_data
    nLOS, nPM = num_LOSbin, num_PMbin
    ML = params_halo['ML']

    # ---------------- initial conditions and timescales
    _ld_ic = light_density_func if ic_light_density_func is None else ic_light_density_func
    w0, T_circ = cluster_initial_velocities(d['w0_pos'], d['ic_normal'], potential_func, acceleration_func,
                                            _ld_ic, params_baryon, params_halo,
                                            v_max_frac=v_max_frac, pos_jitter=pos_jitter, vel_jitter=vel_jitter)
    T_total = N_period * T_circ
    dt_init = T_circ / 100.0

    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo)

    n_mode = 1 + 2 * (mmax // 2)
    n_3d = nR_f * nZ_f * n_mode
    dummy_Rzphi = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-jnp.pi, jnp.pi]])
    v0_pm = d['v0_pm']; s_pm = d['s_pm']

    def library(integrator, w, T, dt):
        return integrator(
            w, acc_fn, pot_fn, N_max, T, dt, 0.0, atol, rtol, dt_min, dt_max,
            nLOS, d['los_bin_mapping'], d['los_num_per_bin'], dummy_Rzphi, d['XY_minmax'],
            jnp.array([1, 1, 1]), d['nX_nY'], n_3d,
            d['v0_los'], d['s_los'], rotation_matrix, chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, None, None, close_inner, n_sub,
            nPM, d['pm_bin_mapping'], d['pm_num_per_bin'], v0_pm, s_pm, pm_polar)

    if n_orb_batch is None:          # every orbit at once (GPU)
        lib = library(_integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap, w0, T_total, dt_init)
    else:                            # batches one after another (laptop RAM)
        lib = jax.lax.map(lambda a: library(integrate_adaptive_batch_chunked_fourier_dopri5_pm, *a),
                          (w0, T_total, dt_init), batch_size=n_orb_batch)
    (Rzphi, sd_los, h0_los, h1_los, h2_los, h3_los, h4_los, n_valid, sd_pm, h_pm) = lib

    A_Rzphi = Rzphi.T                                                     # (n_3d, N)
    A_xy = sd_pm.T                                                        # (nPM, N) mass per pc^2 per unit weight
    A_h = [jnp.concatenate([h_los.T, h_pm[:, 0, :, k].T, h_pm[:, 1, :, k].T])
           for k, h_los in enumerate((h0_los, h1_los, h2_los, h3_los, h4_los))]   # each (nLOS + 2 nPM, N)
    n_orb = A_Rzphi.shape[1]

    # ---------------- 3-D target: Fourier modes of M/L x the MGE light in the rings
    modes = target_fourier_modes(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, close_inner=close_inner),
                                 fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, close_inner=close_inner),
                                 _mass_density_Rz_factory(light_density_func), dict(ML=ML), mmax,
                                 -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = modes.ravel()
    sig_Rzphi = fourier_sigma_a0(modes, sigma_frac_3d).ravel()

    # ---------------- 2-D density (PM bins) and kinematic data, stacked LOS | PM0 | PM1
    def clean(v, e):
        bad = ~jnp.isfinite(v) | ~jnp.isfinite(e) | (e <= 0)
        return jnp.where(bad, 0.0, v), jnp.where(bad, 1e10, e)

    y_xy, sig_xy = clean(d['Sigma_pm'] * ML, d['Sigma_pm_err'] * ML)
    v0_all = jnp.concatenate([d['v0_los'], v0_pm[0], v0_pm[1]])
    s_all = jnp.concatenate([d['s_los'], s_pm[0], s_pm[1]])
    zeros = jnp.zeros(nLOS + 2 * nPM)
    y_h = [zeros, zeros,
           jnp.concatenate([d['h3_los'], d['h3_pm'][0], d['h3_pm'][1]]),
           jnp.concatenate([d['h4_los'], d['h4_pm'][0], d['h4_pm'][1]])]
    e_h = [jnp.concatenate([d[f'eh{k}_los'], d[f'eh{k}_pm'][0], d[f'eh{k}_pm'][1]]) for k in (1, 2, 3, 4)]
    if not use_pm_h1:
        e_h[0] = e_h[0].at[nLOS:].set(1e10)
    yh_clean = [clean(y, e) for y, e in zip(y_h, e_h)]
    y_h = [a for a, _ in yh_clean]
    e_h = [b for _, b in yh_clean]

    # ---------------- normalisation and GH normaliser
    mean_mass_per_orb = jnp.sum(modes[:, 0]) / n_orb
    y_Rzphi_n = y_Rzphi / mean_mass_per_orb
    sig_Rzphi_n = jnp.sqrt((sig_Rzphi / mean_mass_per_orb) ** 2 + floor_3d_orb ** 2)   # mean orbit mass = 1 here
    y_xy_n, sig_xy_n = y_xy / mean_mass_per_orb, sig_xy / mean_mass_per_orb
    XY = d['XY_minmax']
    area_pc2 = ((XY[0, 1] - XY[0, 0]) / d['nX_nY'][0]) * ((XY[1, 1] - XY[1, 0]) / d['nX_nY'][1]) * 1e6
    M_los = d['Sigma_los'] * ML / mean_mass_per_orb * d['los_num_per_bin'] * area_pc2
    M_pm = d['Sigma_pm'] * ML / mean_mass_per_orb * d['pm_num_per_bin'] * area_pc2
    M_b = jnp.concatenate([M_los, M_pm, M_pm])
    norm_GH = 1.0 + y_h[3] * jnp.sqrt(6.0) / 4.0
    gamma_kin = jnp.where(jnp.isfinite(M_b), M_b, 0.0) / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s_all + EPSILON)

    # ---------------- bootstrap NNLS
    y_xy_boot = y_xy_n[None, :] + d['boot_xy'] * sig_xy_n[None, :]
    y_h_boot = [y_h[k][None, :] + d['boot_h'][:, k, :] * e_h[k][None, :] for k in range(4)]
    _solve = solve_nnls_admm_bootstrap_scaled if solver == 'scaled' else solve_nnls_admm_bootstrap
    weights = _solve(A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4],
                                        y_Rzphi_n, y_xy_n, gamma_kin,
                                        y_xy_boot, *y_h_boot,
                                        sig_Rzphi_n, sig_xy_n, *e_h,
                                        lambda_reg=regularization, maxiter=nnls_maxiter)

    dens3d, dens2d, h1m, h2m, h3m, h4m, Vm, sm = compute_model_single_GH_vmap(
        weights, A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4], gamma_kin, v0_all, s_all)

    def chi2(model, y, e):
        return jnp.sum(jnp.where(e < 1e9, ((model - y) / e) ** 2, 0.0), axis=-1)
    chi2_parts = dict(
        rzphi=chi2(dens3d, y_Rzphi_n[None, :], sig_Rzphi_n[None, :]),
        xy=chi2(dens2d, y_xy_boot, sig_xy_n[None, :]),
        **{f'h{k + 1}_{c}': chi2(m[:, sl], yb[:, sl], e_h[k][None, sl])
           for k, (m, yb) in enumerate(zip((h1m, h2m, h3m, h4m), y_h_boot))
           for c, sl in (('los', slice(0, nLOS)), ('pm0', slice(nLOS, nLOS + nPM)), ('pm1', slice(nLOS + nPM, None)))})

    out = dict(weights=weights, density_3d=y_Rzphi_n, density_3d_model=dens3d, sig_3d=sig_Rzphi_n,
               surface_density_pm=dens2d * mean_mass_per_orb / ML,
               surface_density_los=(weights @ sd_los) * mean_mass_per_orb / ML,    # not fitted; for plots
               h1=h1m, h2=h2m, h3=h3m, h4=h4m, V=Vm, sigma=sm,
               chi2=chi2_parts, n_valid=n_valid, valid_fraction=jnp.mean(n_valid > 0),
               mean_mass_per_orb=mean_mass_per_orb, T_circ=T_circ[:, 0], gamma_kin=gamma_kin)
    if return_design:
        out.update(A_Rzphi=A_Rzphi, A_xy=A_xy, A_h0=A_h[0], A_h1=A_h[1], A_h2=A_h[2], A_h3=A_h[3], A_h4=A_h[4],
                   w0=w0, y_Rzphi_n=y_Rzphi_n, sig_Rzphi_n=sig_Rzphi_n, y_xy_n=y_xy_n, sig_xy_n=sig_xy_n,
                   y_h=jnp.stack(y_h), e_h=jnp.stack(e_h))
    return out


def build_model_cluster_pm_star(light_density_func, potential_func, acceleration_func,
                           params_halo, dict_data, rotation_matrix, num_LOSbin, num_PMbin,
                           params_baryon=None,
                           n_orb_batch=None, N_max=4000, n_sub=4, chunk_size=100, N_period=50.0,
                           rtol=1e-6, atol=1e-14, dt_min=1e-14, dt_max=3e-3,
                           mmax=0, nR_f=18, nZ_f=18, log_R=True, log_z=True,
                           R_lo_f=5e-5, R_hi_f=0.05, z_lo_f=5e-5, z_hi_f=0.05, close_inner=True,
                           n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.02, floor_3d_orb=0.05,
                           pm_polar=True, use_pm_h1=False, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0,
                           regularization=1.0, nnls_maxiter=500, solver='scaled', return_design=False,
                                star_data=None, star_fh=(0.1,), star_hmin=1e-6, star_block=100):
    """build_model_cluster_pm with the per-star kernels of a discrete sample, accumulated on the fly in the same
    integration (integrates_star.integrate_adaptive_batch_chunked_fourier_dopri5_pm_star; see that module for
    the definitions). ADDED 2026-10-27. The library, the GH/density fit and every returned key are those of
    build_model_cluster_pm (the fit does NOT use the stars yet); added keys:
      star_a (N, 2, n_fh, n_xi, n_star), star_m (N, 2, n_fh, n_star)   per orbit, per unit weight and pc^2;
      axis 1 = the two halves of the samples (even / odd steps), to be summed for the full estimate.
    P(v_k | x_k) for weights w = (w @ star_a.sum(1)) / (w @ star_m.sum(1)).
    star_data: dict(XY (n_star, 2) kpc, v (n_star, 3) km/s, ivar (n_xi, n_star, 3), lognorm (n_xi, n_star));
    STATIC: star_fh (tuple of kernel widths f_h, h = f_h R + star_hmin), star_block.
    """
    if params_baryon is None:
        params_baryon = {}
    d = dict_data
    S = star_data
    nLOS, nPM = num_LOSbin, num_PMbin
    ML = params_halo['ML']

    # ---------------- initial conditions and timescales
    w0, T_circ = cluster_initial_velocities(d['w0_pos'], d['ic_normal'], potential_func, acceleration_func,
                                            light_density_func, params_baryon, params_halo,
                                            v_max_frac=v_max_frac, pos_jitter=pos_jitter, vel_jitter=vel_jitter)
    T_total = N_period * T_circ
    dt_init = T_circ / 100.0

    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo)

    n_mode = 1 + 2 * (mmax // 2)
    n_3d = nR_f * nZ_f * n_mode
    dummy_Rzphi = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-jnp.pi, jnp.pi]])
    v0_pm = d['v0_pm']; s_pm = d['s_pm']

    def library(integrator, w, T, dt):
        return integrator(
            w, acc_fn, pot_fn, N_max, T, dt, 0.0, atol, rtol, dt_min, dt_max,
            nLOS, d['los_bin_mapping'], d['los_num_per_bin'], dummy_Rzphi, d['XY_minmax'],
            jnp.array([1, 1, 1]), d['nX_nY'], n_3d,
            d['v0_los'], d['s_los'], rotation_matrix, chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, None, None, close_inner, n_sub,
            nPM, d['pm_bin_mapping'], d['pm_num_per_bin'], v0_pm, s_pm, pm_polar,
            S['XY'], S['v'], S['ivar'], S['lognorm'], star_fh, star_hmin, star_block)

    if n_orb_batch is None:          # every orbit at once (GPU)
        lib = library(_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_vmap, w0, T_total, dt_init)
    else:                            # batches one after another (laptop RAM)
        lib = jax.lax.map(lambda a: library(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star, *a),
                          (w0, T_total, dt_init), batch_size=n_orb_batch)
    (Rzphi, sd_los, h0_los, h1_los, h2_los, h3_los, h4_los, n_valid, sd_pm, h_pm, star_a, star_m) = lib

    A_Rzphi = Rzphi.T                                                     # (n_3d, N)
    A_xy = sd_pm.T                                                        # (nPM, N) mass per pc^2 per unit weight
    A_h = [jnp.concatenate([h_los.T, h_pm[:, 0, :, k].T, h_pm[:, 1, :, k].T])
           for k, h_los in enumerate((h0_los, h1_los, h2_los, h3_los, h4_los))]   # each (nLOS + 2 nPM, N)
    n_orb = A_Rzphi.shape[1]

    # ---------------- 3-D target: Fourier modes of M/L x the MGE light in the rings
    modes = target_fourier_modes(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, close_inner=close_inner),
                                 fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, close_inner=close_inner),
                                 _mass_density_Rz_factory(light_density_func), dict(ML=ML), mmax,
                                 -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = modes.ravel()
    sig_Rzphi = fourier_sigma_a0(modes, sigma_frac_3d).ravel()

    # ---------------- 2-D density (PM bins) and kinematic data, stacked LOS | PM0 | PM1
    def clean(v, e):
        bad = ~jnp.isfinite(v) | ~jnp.isfinite(e) | (e <= 0)
        return jnp.where(bad, 0.0, v), jnp.where(bad, 1e10, e)

    y_xy, sig_xy = clean(d['Sigma_pm'] * ML, d['Sigma_pm_err'] * ML)
    v0_all = jnp.concatenate([d['v0_los'], v0_pm[0], v0_pm[1]])
    s_all = jnp.concatenate([d['s_los'], s_pm[0], s_pm[1]])
    zeros = jnp.zeros(nLOS + 2 * nPM)
    y_h = [zeros, zeros,
           jnp.concatenate([d['h3_los'], d['h3_pm'][0], d['h3_pm'][1]]),
           jnp.concatenate([d['h4_los'], d['h4_pm'][0], d['h4_pm'][1]])]
    e_h = [jnp.concatenate([d[f'eh{k}_los'], d[f'eh{k}_pm'][0], d[f'eh{k}_pm'][1]]) for k in (1, 2, 3, 4)]
    if not use_pm_h1:
        e_h[0] = e_h[0].at[nLOS:].set(1e10)
    yh_clean = [clean(y, e) for y, e in zip(y_h, e_h)]
    y_h = [a for a, _ in yh_clean]
    e_h = [b for _, b in yh_clean]

    # ---------------- normalisation and GH normaliser
    mean_mass_per_orb = jnp.sum(modes[:, 0]) / n_orb
    y_Rzphi_n = y_Rzphi / mean_mass_per_orb
    sig_Rzphi_n = jnp.sqrt((sig_Rzphi / mean_mass_per_orb) ** 2 + floor_3d_orb ** 2)   # mean orbit mass = 1 here
    y_xy_n, sig_xy_n = y_xy / mean_mass_per_orb, sig_xy / mean_mass_per_orb
    XY = d['XY_minmax']
    area_pc2 = ((XY[0, 1] - XY[0, 0]) / d['nX_nY'][0]) * ((XY[1, 1] - XY[1, 0]) / d['nX_nY'][1]) * 1e6
    M_los = d['Sigma_los'] * ML / mean_mass_per_orb * d['los_num_per_bin'] * area_pc2
    M_pm = d['Sigma_pm'] * ML / mean_mass_per_orb * d['pm_num_per_bin'] * area_pc2
    M_b = jnp.concatenate([M_los, M_pm, M_pm])
    norm_GH = 1.0 + y_h[3] * jnp.sqrt(6.0) / 4.0
    gamma_kin = jnp.where(jnp.isfinite(M_b), M_b, 0.0) / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s_all + EPSILON)

    # ---------------- bootstrap NNLS
    y_xy_boot = y_xy_n[None, :] + d['boot_xy'] * sig_xy_n[None, :]
    y_h_boot = [y_h[k][None, :] + d['boot_h'][:, k, :] * e_h[k][None, :] for k in range(4)]
    _solve = solve_nnls_admm_bootstrap_scaled if solver == 'scaled' else solve_nnls_admm_bootstrap
    weights = _solve(A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4],
                                        y_Rzphi_n, y_xy_n, gamma_kin,
                                        y_xy_boot, *y_h_boot,
                                        sig_Rzphi_n, sig_xy_n, *e_h,
                                        lambda_reg=regularization, maxiter=nnls_maxiter)

    dens3d, dens2d, h1m, h2m, h3m, h4m, Vm, sm = compute_model_single_GH_vmap(
        weights, A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4], gamma_kin, v0_all, s_all)

    def chi2(model, y, e):
        return jnp.sum(jnp.where(e < 1e9, ((model - y) / e) ** 2, 0.0), axis=-1)
    chi2_parts = dict(
        rzphi=chi2(dens3d, y_Rzphi_n[None, :], sig_Rzphi_n[None, :]),
        xy=chi2(dens2d, y_xy_boot, sig_xy_n[None, :]),
        **{f'h{k + 1}_{c}': chi2(m[:, sl], yb[:, sl], e_h[k][None, sl])
           for k, (m, yb) in enumerate(zip((h1m, h2m, h3m, h4m), y_h_boot))
           for c, sl in (('los', slice(0, nLOS)), ('pm0', slice(nLOS, nLOS + nPM)), ('pm1', slice(nLOS + nPM, None)))})

    out = dict(weights=weights, density_3d=y_Rzphi_n, density_3d_model=dens3d, sig_3d=sig_Rzphi_n,
               surface_density_pm=dens2d * mean_mass_per_orb / ML,
               surface_density_los=(weights @ sd_los) * mean_mass_per_orb / ML,    # not fitted; for plots
               h1=h1m, h2=h2m, h3=h3m, h4=h4m, V=Vm, sigma=sm,
               chi2=chi2_parts, n_valid=n_valid, valid_fraction=jnp.mean(n_valid > 0),
               mean_mass_per_orb=mean_mass_per_orb, T_circ=T_circ[:, 0], gamma_kin=gamma_kin,
               star_a=star_a, star_m=star_m)
    if return_design:
        out.update(A_Rzphi=A_Rzphi, A_xy=A_xy, A_h0=A_h[0], A_h1=A_h[1], A_h2=A_h[2], A_h3=A_h[3], A_h4=A_h[4],
                   w0=w0, y_Rzphi_n=y_Rzphi_n, sig_Rzphi_n=sig_Rzphi_n, y_xy_n=y_xy_n, sig_xy_n=sig_xy_n,
                   y_h=jnp.stack(y_h), e_h=jnp.stack(e_h))
    return out


def sample_cluster_ic_tail(n, n_real=1, r_lo=7.8e-6, r_hi=2.6e-4, seed=20261028):
    """Extra IC positions for the velocity tails of the central stars (ADDED 2026-10-28): r log-uniform over
    [r_lo, r_hi] kpc (default 0.3"-10" at 5.36 kpc) with isotropic directions; standard normals (n, n_real, 6)
    (velocity directions in [..., 3:] of realisation 0, position jitter of realisations k > 0 in [..., :3]) and
    uniforms u (n,) for the speed (cluster_tail_velocities). NumPy, once per library; dict keys tail_pos,
    tail_normal, tail_u of build_model_cluster_pm_star_sym."""
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), n))
    u3 = rng.standard_normal((n, 3))
    u3 /= np.linalg.norm(u3, axis=1)[:, None]
    return r[:, None] * u3, rng.standard_normal((n, n_real, 6)), rng.uniform(size=n)


def cluster_tail_velocities(w0_pos, ic_normal, u, potential_func, acceleration_func, light_density_func,
                            params_baryon, params_halo, f_lo=0.3, f_hi=0.9, pos_jitter=0.02):
    """Velocities and T_circ(E) for sample_cluster_ic_tail (jittable; ADDED 2026-10-28): isotropic directions and
    speed (f_lo + (f_hi - f_lo) u) x the local escape speed, i.e. flat in speed up to cluster_initial_velocities'
    cap of 0.9 v_esc, so that orbits through the black hole's sphere of influence cover the fast stars; it
    rescales with M/L and M_bh. Realisations k > 0 jitter the position as cluster_initial_velocities.
    Returns w0 (N, n_real, 6) [kpc, kpc/Gyr] and T_circ (N, n_real) [Gyr]."""
    r_t, phi_t, g_t, nu_t, sig2_t, Ec_t, Tc_t = _equator_tables(potential_func, acceleration_func,
                                                                light_density_func, params_baryon, params_halo)
    n_real = ic_normal.shape[1]
    first = (jnp.arange(n_real) == 0)[None, :, None]
    pos = w0_pos[:, None, :] * jnp.where(first, 1.0, 1.0 + pos_jitter * ic_normal[..., :3])
    phi = jax.vmap(jax.vmap(lambda q: potential_func(q[0], q[1], q[2], params_baryon, params_halo)))(pos)
    speed = (f_lo + (f_hi - f_lo) * u)[:, None] * jnp.sqrt(-2.0 * phi)
    dirn = ic_normal[:, :1, 3:] / jnp.linalg.norm(ic_normal[:, :1, 3:], axis=-1, keepdims=True)
    v = speed[..., None] * dirn
    E = phi + 0.5 * speed ** 2
    return jnp.concatenate([pos, v], -1), jnp.interp(E, Ec_t, Tc_t)


def tapered_ic_tracer(light_density_func, potential_func, acceleration_func, params_baryon, params_halo,
                      gamma_in=1.5, rb_factor=0.5):
    """The tracer density for the IC velocities near a black hole (ADDED 2026-11-23; jittable).

    WHY: the isotropic Jeans dispersion of cluster_initial_velocities uses the light density as the tracer. The MGE
    light is flat inside its innermost Gaussian (21" for the flat mock), and a flat tracer around a point mass gives
    sigma^2 = G M / r, i.e. <v^2> = 1.5 v_esc^2: on the mock at the truth, 48% of the main ICs inside 1" were drawn
    above v_esc (devlog 2026-11-23). An isotropic steady population around a point mass needs a cusp steeper than
    r^-1/2; the mock's stars have log-slope 1.3-1.5 inside 1".
    The tracer: nu(r) (1 + (r_b / r)^gamma_in), r = |x|, with r_b = rb_factor x G M_bh / sigma_0^2 and sigma_0^2
    the isotropic Jeans dispersion at the centre of the same model without the black hole (equator tables). It is
    the light far outside r_b and a power law r^-gamma_in well inside; without a black hole it is the light.
    rb_factor 0.5 matched the mock's slope (1.50 / 1.40 / 1.06 / 0.58 at 0.12 / 1.15 / 3.85 / 11.5", truth 1.52 /
    1.32 / 0.95 / 0.54) and gave sigma 0.85-0.95 x the mock's from 0.1" to 40".
    Only the IC velocities use it (build_model_cluster_*'s ic_light_density_func); the model's density targets do
    not. Returns (the tracer function (x, y, z, params_baryon) -> density, r_b [kpc])."""
    no_bh = dict(params_halo, M_bh=0.0 * params_halo['M_bh'])
    sig2_0 = _equator_tables(potential_func, acceleration_func, light_density_func, params_baryon, no_bh)[4][0]
    r_b = rb_factor * G_KPC * params_halo['M_bh'] / sig2_0

    def tracer(x, y, z, pb):
        r = jnp.sqrt(x * x + y * y + z * z + 1e-30)
        return light_density_func(x, y, z, pb) * (1.0 + (r_b / r) ** gamma_in)
    return tracer, r_b


def build_model_cluster_pm_star_sym(light_density_func, potential_func, acceleration_func,
                           params_halo, dict_data, rotation_matrix, num_LOSbin, num_PMbin,
                           params_baryon=None,
                           n_orb_batch=None, N_max=4000, n_sub=4, chunk_size=100, N_period=50.0,
                           rtol=1e-6, atol=1e-14, dt_min=1e-14, dt_max=3e-3,
                           mmax=0, nR_f=18, nZ_f=18, log_R=True, log_z=True,
                           R_lo_f=5e-5, R_hi_f=0.05, z_lo_f=5e-5, z_hi_f=0.05, close_inner=True,
                           n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.02, floor_3d_orb=0.05,
                           pm_polar=True, use_pm_h1=False, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0,
                           regularization=1.0, nnls_maxiter=500, solver='scaled', return_design=False,
                                star_data=None, star_fh=(0.1,), star_hmin=1e-6, star_block=100,
                                    tail_f=(0.3, 0.9)):
    """build_model_cluster_pm_star with every exact symmetry copy and optional extra orbits for the velocity tails.
    ADDED 2026-10-28 (integrates_star, SYMMETRY COPIES):
      - each integrated orbit gives two columns, itself and its counter-rotating twin (the reflection y -> -y of
        every sample: v_phi -> -v_phi), with GH/density sums of both from the one integration;
      - the star kernels use the 4 images of each sample (I, M, TP, MTP) instead of 2.
    Extra orbits: if dict_data has 'tail_pos', 'tail_normal', 'tail_u' (sample_cluster_ic_tail), they are
    integrated after the dict's orbits, with cluster_tail_velocities (speed flat in tail_f x v_esc).
    Columns: [main, tail] then their twins in the same order (2 N_int). Added or changed keys:
      star_a (2 N_int, 2 half, 2 flip, n_fh, n_xi, n_star): flip 0 = images I, M, flip 1 = TP, MTP, each dt;
        2 x star_a[:, :, 0] is build_model_cluster_pm_star's estimate, the sum over flips the 4-image one;
      star_m (2 N_int, 2 half, n_fh, n_star);  col_twin, col_tail (2 N_int,) 0/1;  n_valid, T_circ per column.
    P(v_k | x_k) = (w @ star_a.sum((1, 2))) / (w @ star_m.sum(1)). The GH channels of a column use the parent's
    4 images (I, M and their rotation by pi), unchanged; the NNLS fits all 2 N_int columns.
    """
    if params_baryon is None:
        params_baryon = {}
    d = dict_data
    S = star_data
    nLOS, nPM = num_LOSbin, num_PMbin
    ML = params_halo['ML']

    # ---------------- initial conditions and timescales
    w0, T_circ = cluster_initial_velocities(d['w0_pos'], d['ic_normal'], potential_func, acceleration_func,
                                            light_density_func, params_baryon, params_halo,
                                            v_max_frac=v_max_frac, pos_jitter=pos_jitter, vel_jitter=vel_jitter)
    n_main = w0.shape[0]
    if 'tail_pos' in d:                  # extra orbits for the velocity tails (sample_cluster_ic_tail)
        w0_t, T_t = cluster_tail_velocities(d['tail_pos'], d['tail_normal'], d['tail_u'], potential_func,
                                            acceleration_func, light_density_func, params_baryon, params_halo,
                                            f_lo=tail_f[0], f_hi=tail_f[1], pos_jitter=pos_jitter)
        w0, T_circ = jnp.concatenate([w0, w0_t]), jnp.concatenate([T_circ, T_t])
    T_total = N_period * T_circ
    dt_init = T_circ / 100.0

    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo)

    n_mode = 1 + 2 * (mmax // 2)
    n_3d = nR_f * nZ_f * n_mode
    dummy_Rzphi = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-jnp.pi, jnp.pi]])
    v0_pm = d['v0_pm']; s_pm = d['s_pm']

    def library(integrator, w, T, dt):
        return integrator(
            w, acc_fn, pot_fn, N_max, T, dt, 0.0, atol, rtol, dt_min, dt_max,
            nLOS, d['los_bin_mapping'], d['los_num_per_bin'], dummy_Rzphi, d['XY_minmax'],
            jnp.array([1, 1, 1]), d['nX_nY'], n_3d,
            d['v0_los'], d['s_los'], rotation_matrix, chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, None, None, close_inner, n_sub,
            nPM, d['pm_bin_mapping'], d['pm_num_per_bin'], v0_pm, s_pm, pm_polar,
            S['XY'], S['v'], S['ivar'], S['lognorm'], star_fh, star_hmin, star_block)

    if n_orb_batch is None:          # every orbit at once (GPU)
        lib = library(_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_vmap, w0, T_total, dt_init)
    else:                            # batches one after another (laptop RAM)
        lib = jax.lax.map(lambda a: library(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym, *a),
                          (w0, T_total, dt_init), batch_size=n_orb_batch)
    (Rzphi, sd_los, h0_los, h1_los, h2_los, h3_los, h4_los, n_valid, sd_pm, h_pm,
     Rzphi_t, sd_los_t, h0_t, h1_t, h2_t, h3_t, h4_t, sd_pm_t, h_pm_t, star_a, star_m) = lib
    # columns: the integrated orbits (main, then tail), then their counter-rotating twins in the same order
    n_int = Rzphi.shape[0]
    cat = lambda a, b: jnp.concatenate([a, b], axis=0)                   # noqa: E731
    Rzphi, sd_los, sd_pm, h_pm = cat(Rzphi, Rzphi_t), cat(sd_los, sd_los_t), cat(sd_pm, sd_pm_t), cat(h_pm, h_pm_t)
    h0_los, h1_los, h2_los, h3_los, h4_los = (cat(a, b) for a, b in zip((h0_los, h1_los, h2_los, h3_los, h4_los),
                                                                        (h0_t, h1_t, h2_t, h3_t, h4_t)))
    n_valid, T_circ = cat(n_valid, n_valid), cat(T_circ, T_circ)
    star_a = cat(star_a[:, 0], star_a[:, 1])                             # (2 N_int, 2 half, 2 flip, n_fh, n_xi, n_star)
    star_m = cat(star_m, star_m)
    col_twin = jnp.repeat(jnp.arange(2, dtype=jnp.int32), n_int)
    col_tail = jnp.tile((jnp.arange(n_int) >= n_main).astype(jnp.int32), 2)

    A_Rzphi = Rzphi.T                                                     # (n_3d, N)
    A_xy = sd_pm.T                                                        # (nPM, N) mass per pc^2 per unit weight
    A_h = [jnp.concatenate([h_los.T, h_pm[:, 0, :, k].T, h_pm[:, 1, :, k].T])
           for k, h_los in enumerate((h0_los, h1_los, h2_los, h3_los, h4_los))]   # each (nLOS + 2 nPM, N)
    n_orb = A_Rzphi.shape[1]

    # ---------------- 3-D target: Fourier modes of M/L x the MGE light in the rings
    modes = target_fourier_modes(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, close_inner=close_inner),
                                 fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, close_inner=close_inner),
                                 _mass_density_Rz_factory(light_density_func), dict(ML=ML), mmax,
                                 -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = modes.ravel()
    sig_Rzphi = fourier_sigma_a0(modes, sigma_frac_3d).ravel()

    # ---------------- 2-D density (PM bins) and kinematic data, stacked LOS | PM0 | PM1
    def clean(v, e):
        bad = ~jnp.isfinite(v) | ~jnp.isfinite(e) | (e <= 0)
        return jnp.where(bad, 0.0, v), jnp.where(bad, 1e10, e)

    y_xy, sig_xy = clean(d['Sigma_pm'] * ML, d['Sigma_pm_err'] * ML)
    v0_all = jnp.concatenate([d['v0_los'], v0_pm[0], v0_pm[1]])
    s_all = jnp.concatenate([d['s_los'], s_pm[0], s_pm[1]])
    zeros = jnp.zeros(nLOS + 2 * nPM)
    y_h = [zeros, zeros,
           jnp.concatenate([d['h3_los'], d['h3_pm'][0], d['h3_pm'][1]]),
           jnp.concatenate([d['h4_los'], d['h4_pm'][0], d['h4_pm'][1]])]
    e_h = [jnp.concatenate([d[f'eh{k}_los'], d[f'eh{k}_pm'][0], d[f'eh{k}_pm'][1]]) for k in (1, 2, 3, 4)]
    if not use_pm_h1:
        e_h[0] = e_h[0].at[nLOS:].set(1e10)
    yh_clean = [clean(y, e) for y, e in zip(y_h, e_h)]
    y_h = [a for a, _ in yh_clean]
    e_h = [b for _, b in yh_clean]

    # ---------------- normalisation and GH normaliser
    mean_mass_per_orb = jnp.sum(modes[:, 0]) / n_orb
    y_Rzphi_n = y_Rzphi / mean_mass_per_orb
    sig_Rzphi_n = jnp.sqrt((sig_Rzphi / mean_mass_per_orb) ** 2 + floor_3d_orb ** 2)   # mean orbit mass = 1 here
    y_xy_n, sig_xy_n = y_xy / mean_mass_per_orb, sig_xy / mean_mass_per_orb
    XY = d['XY_minmax']
    area_pc2 = ((XY[0, 1] - XY[0, 0]) / d['nX_nY'][0]) * ((XY[1, 1] - XY[1, 0]) / d['nX_nY'][1]) * 1e6
    M_los = d['Sigma_los'] * ML / mean_mass_per_orb * d['los_num_per_bin'] * area_pc2
    M_pm = d['Sigma_pm'] * ML / mean_mass_per_orb * d['pm_num_per_bin'] * area_pc2
    M_b = jnp.concatenate([M_los, M_pm, M_pm])
    norm_GH = 1.0 + y_h[3] * jnp.sqrt(6.0) / 4.0
    gamma_kin = jnp.where(jnp.isfinite(M_b), M_b, 0.0) / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s_all + EPSILON)

    # ---------------- bootstrap NNLS
    y_xy_boot = y_xy_n[None, :] + d['boot_xy'] * sig_xy_n[None, :]
    y_h_boot = [y_h[k][None, :] + d['boot_h'][:, k, :] * e_h[k][None, :] for k in range(4)]
    _solve = solve_nnls_admm_bootstrap_scaled if solver == 'scaled' else solve_nnls_admm_bootstrap
    weights = _solve(A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4],
                                        y_Rzphi_n, y_xy_n, gamma_kin,
                                        y_xy_boot, *y_h_boot,
                                        sig_Rzphi_n, sig_xy_n, *e_h,
                                        lambda_reg=regularization, maxiter=nnls_maxiter)

    dens3d, dens2d, h1m, h2m, h3m, h4m, Vm, sm = compute_model_single_GH_vmap(
        weights, A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4], gamma_kin, v0_all, s_all)

    def chi2(model, y, e):
        return jnp.sum(jnp.where(e < 1e9, ((model - y) / e) ** 2, 0.0), axis=-1)
    chi2_parts = dict(
        rzphi=chi2(dens3d, y_Rzphi_n[None, :], sig_Rzphi_n[None, :]),
        xy=chi2(dens2d, y_xy_boot, sig_xy_n[None, :]),
        **{f'h{k + 1}_{c}': chi2(m[:, sl], yb[:, sl], e_h[k][None, sl])
           for k, (m, yb) in enumerate(zip((h1m, h2m, h3m, h4m), y_h_boot))
           for c, sl in (('los', slice(0, nLOS)), ('pm0', slice(nLOS, nLOS + nPM)), ('pm1', slice(nLOS + nPM, None)))})

    out = dict(weights=weights, density_3d=y_Rzphi_n, density_3d_model=dens3d, sig_3d=sig_Rzphi_n,
               surface_density_pm=dens2d * mean_mass_per_orb / ML,
               surface_density_los=(weights @ sd_los) * mean_mass_per_orb / ML,    # not fitted; for plots
               h1=h1m, h2=h2m, h3=h3m, h4=h4m, V=Vm, sigma=sm,
               chi2=chi2_parts, n_valid=n_valid, valid_fraction=jnp.mean(n_valid > 0),
               mean_mass_per_orb=mean_mass_per_orb, T_circ=T_circ[:, 0], gamma_kin=gamma_kin,
               star_a=star_a, star_m=star_m, col_twin=col_twin, col_tail=col_tail)
    if return_design:
        out.update(A_Rzphi=A_Rzphi, A_xy=A_xy, A_h0=A_h[0], A_h1=A_h[1], A_h2=A_h[2], A_h3=A_h[3], A_h4=A_h[4],
                   w0=w0, y_Rzphi_n=y_Rzphi_n, sig_Rzphi_n=sig_Rzphi_n, y_xy_n=y_xy_n, sig_xy_n=sig_xy_n,
                   y_h=jnp.stack(y_h), e_h=jnp.stack(e_h))
    return out


def build_model_cluster_pm_star_sym_rcut(light_density_func, potential_func, acceleration_func,
                           params_halo, dict_data, rotation_matrix, num_LOSbin, num_PMbin,
                           params_baryon=None,
                           n_orb_batch=None, N_max=4000, n_sub=4, chunk_size=100, N_period=50.0,
                           rtol=1e-6, atol=1e-14, dt_min=1e-14, dt_max=3e-3,
                           mmax=0, nR_f=18, nZ_f=18, log_R=True, log_z=True,
                           R_lo_f=5e-5, R_hi_f=0.05, z_lo_f=5e-5, z_hi_f=0.05, close_inner=True,
                           n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.02, floor_3d_orb=0.05,
                           pm_polar=True, use_pm_h1=False, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0,
                           regularization=1.0, nnls_maxiter=500, solver='scaled', return_design=False,
                                star_data=None, star_fh=(0.1,), star_hmin=1e-6, star_block=100,
                                    tail_f=(0.3, 0.9), ic_light_density_func=None):
    """build_model_cluster_pm_star_sym with a central hole in the binned channels (ADDED 2026-11-04): if dict_data
    has 'gh_rcut' [kpc] (flat_mock/make_dict_data.py RCUT), the model's light at sky radius < gh_rcut is left out of
    the LOS/PM GH sums and of the surface densities (integrates_star.*_sym_rcut), as the data maps leave out the
    discrete stars there; the dict's {pm,los}_num_per_bin are then the bins' fractional pixel areas outside the hole.
    Without 'gh_rcut' it is build_model_cluster_pm_star_sym. Arguments and returned keys as that builder.
    ic_light_density_func (ADDED 2026-11-23): None (default: the IC velocities use light_density_func, as before) or
    the tracer density for the IC velocities only (the isotropic Jeans dispersion and T_circ of the initial
    conditions, e.g. tapered_ic_tracer's); the model's density targets keep light_density_func.
    """
    if params_baryon is None:
        params_baryon = {}
    d = dict_data
    S = star_data
    nLOS, nPM = num_LOSbin, num_PMbin
    ML = params_halo['ML']

    # ---------------- initial conditions and timescales
    _ld_ic = light_density_func if ic_light_density_func is None else ic_light_density_func
    w0, T_circ = cluster_initial_velocities(d['w0_pos'], d['ic_normal'], potential_func, acceleration_func,
                                            _ld_ic, params_baryon, params_halo,
                                            v_max_frac=v_max_frac, pos_jitter=pos_jitter, vel_jitter=vel_jitter)
    n_main = w0.shape[0]
    if 'tail_pos' in d:                  # extra orbits for the velocity tails (sample_cluster_ic_tail)
        w0_t, T_t = cluster_tail_velocities(d['tail_pos'], d['tail_normal'], d['tail_u'], potential_func,
                                            acceleration_func, _ld_ic, params_baryon, params_halo,
                                            f_lo=tail_f[0], f_hi=tail_f[1], pos_jitter=pos_jitter)
        w0, T_circ = jnp.concatenate([w0, w0_t]), jnp.concatenate([T_circ, T_t])
    T_total = N_period * T_circ
    dt_init = T_circ / 100.0

    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo)

    n_mode = 1 + 2 * (mmax // 2)
    n_3d = nR_f * nZ_f * n_mode
    dummy_Rzphi = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-jnp.pi, jnp.pi]])
    v0_pm = d['v0_pm']; s_pm = d['s_pm']
    gh_rcut = d['gh_rcut'] if 'gh_rcut' in d else 0.0

    def library(integrator, w, T, dt):
        return integrator(
            w, acc_fn, pot_fn, N_max, T, dt, 0.0, atol, rtol, dt_min, dt_max,
            nLOS, d['los_bin_mapping'], d['los_num_per_bin'], dummy_Rzphi, d['XY_minmax'],
            jnp.array([1, 1, 1]), d['nX_nY'], n_3d,
            d['v0_los'], d['s_los'], rotation_matrix, chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, None, None, close_inner, n_sub,
            nPM, d['pm_bin_mapping'], d['pm_num_per_bin'], v0_pm, s_pm, pm_polar,
            S['XY'], S['v'], S['ivar'], S['lognorm'], star_fh, star_hmin, star_block, gh_rcut)

    if n_orb_batch is None:          # every orbit at once (GPU)
        lib = library(_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_vmap, w0, T_total, dt_init)
    else:                            # batches one after another (laptop RAM)
        lib = jax.lax.map(lambda a: library(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut, *a),
                          (w0, T_total, dt_init), batch_size=n_orb_batch)
    (Rzphi, sd_los, h0_los, h1_los, h2_los, h3_los, h4_los, n_valid, sd_pm, h_pm,
     Rzphi_t, sd_los_t, h0_t, h1_t, h2_t, h3_t, h4_t, sd_pm_t, h_pm_t, star_a, star_m) = lib
    # columns: the integrated orbits (main, then tail), then their counter-rotating twins in the same order
    n_int = Rzphi.shape[0]
    cat = lambda a, b: jnp.concatenate([a, b], axis=0)                   # noqa: E731
    Rzphi, sd_los, sd_pm, h_pm = cat(Rzphi, Rzphi_t), cat(sd_los, sd_los_t), cat(sd_pm, sd_pm_t), cat(h_pm, h_pm_t)
    h0_los, h1_los, h2_los, h3_los, h4_los = (cat(a, b) for a, b in zip((h0_los, h1_los, h2_los, h3_los, h4_los),
                                                                        (h0_t, h1_t, h2_t, h3_t, h4_t)))
    n_valid, T_circ = cat(n_valid, n_valid), cat(T_circ, T_circ)
    star_a = cat(star_a[:, 0], star_a[:, 1])                             # (2 N_int, 2 half, 2 flip, n_fh, n_xi, n_star)
    star_m = cat(star_m, star_m)
    col_twin = jnp.repeat(jnp.arange(2, dtype=jnp.int32), n_int)
    col_tail = jnp.tile((jnp.arange(n_int) >= n_main).astype(jnp.int32), 2)

    A_Rzphi = Rzphi.T                                                     # (n_3d, N)
    A_xy = sd_pm.T                                                        # (nPM, N) mass per pc^2 per unit weight
    A_h = [jnp.concatenate([h_los.T, h_pm[:, 0, :, k].T, h_pm[:, 1, :, k].T])
           for k, h_los in enumerate((h0_los, h1_los, h2_los, h3_los, h4_los))]   # each (nLOS + 2 nPM, N)
    n_orb = A_Rzphi.shape[1]

    # ---------------- 3-D target: Fourier modes of M/L x the MGE light in the rings
    modes = target_fourier_modes(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, close_inner=close_inner),
                                 fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, close_inner=close_inner),
                                 _mass_density_Rz_factory(light_density_func), dict(ML=ML), mmax,
                                 -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = modes.ravel()
    sig_Rzphi = fourier_sigma_a0(modes, sigma_frac_3d).ravel()

    # ---------------- 2-D density (PM bins) and kinematic data, stacked LOS | PM0 | PM1
    def clean(v, e):
        bad = ~jnp.isfinite(v) | ~jnp.isfinite(e) | (e <= 0)
        return jnp.where(bad, 0.0, v), jnp.where(bad, 1e10, e)

    y_xy, sig_xy = clean(d['Sigma_pm'] * ML, d['Sigma_pm_err'] * ML)
    v0_all = jnp.concatenate([d['v0_los'], v0_pm[0], v0_pm[1]])
    s_all = jnp.concatenate([d['s_los'], s_pm[0], s_pm[1]])
    zeros = jnp.zeros(nLOS + 2 * nPM)
    y_h = [zeros, zeros,
           jnp.concatenate([d['h3_los'], d['h3_pm'][0], d['h3_pm'][1]]),
           jnp.concatenate([d['h4_los'], d['h4_pm'][0], d['h4_pm'][1]])]
    e_h = [jnp.concatenate([d[f'eh{k}_los'], d[f'eh{k}_pm'][0], d[f'eh{k}_pm'][1]]) for k in (1, 2, 3, 4)]
    if not use_pm_h1:
        e_h[0] = e_h[0].at[nLOS:].set(1e10)
    yh_clean = [clean(y, e) for y, e in zip(y_h, e_h)]
    y_h = [a for a, _ in yh_clean]
    e_h = [b for _, b in yh_clean]

    # ---------------- normalisation and GH normaliser
    mean_mass_per_orb = jnp.sum(modes[:, 0]) / n_orb
    y_Rzphi_n = y_Rzphi / mean_mass_per_orb
    sig_Rzphi_n = jnp.sqrt((sig_Rzphi / mean_mass_per_orb) ** 2 + floor_3d_orb ** 2)   # mean orbit mass = 1 here
    y_xy_n, sig_xy_n = y_xy / mean_mass_per_orb, sig_xy / mean_mass_per_orb
    XY = d['XY_minmax']
    area_pc2 = ((XY[0, 1] - XY[0, 0]) / d['nX_nY'][0]) * ((XY[1, 1] - XY[1, 0]) / d['nX_nY'][1]) * 1e6
    M_los = d['Sigma_los'] * ML / mean_mass_per_orb * d['los_num_per_bin'] * area_pc2
    M_pm = d['Sigma_pm'] * ML / mean_mass_per_orb * d['pm_num_per_bin'] * area_pc2
    M_b = jnp.concatenate([M_los, M_pm, M_pm])
    norm_GH = 1.0 + y_h[3] * jnp.sqrt(6.0) / 4.0
    gamma_kin = jnp.where(jnp.isfinite(M_b), M_b, 0.0) / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s_all + EPSILON)

    # ---------------- bootstrap NNLS
    y_xy_boot = y_xy_n[None, :] + d['boot_xy'] * sig_xy_n[None, :]
    y_h_boot = [y_h[k][None, :] + d['boot_h'][:, k, :] * e_h[k][None, :] for k in range(4)]
    _solve = solve_nnls_admm_bootstrap_scaled if solver == 'scaled' else solve_nnls_admm_bootstrap
    weights = _solve(A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4],
                                        y_Rzphi_n, y_xy_n, gamma_kin,
                                        y_xy_boot, *y_h_boot,
                                        sig_Rzphi_n, sig_xy_n, *e_h,
                                        lambda_reg=regularization, maxiter=nnls_maxiter)

    dens3d, dens2d, h1m, h2m, h3m, h4m, Vm, sm = compute_model_single_GH_vmap(
        weights, A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4], gamma_kin, v0_all, s_all)

    def chi2(model, y, e):
        return jnp.sum(jnp.where(e < 1e9, ((model - y) / e) ** 2, 0.0), axis=-1)
    chi2_parts = dict(
        rzphi=chi2(dens3d, y_Rzphi_n[None, :], sig_Rzphi_n[None, :]),
        xy=chi2(dens2d, y_xy_boot, sig_xy_n[None, :]),
        **{f'h{k + 1}_{c}': chi2(m[:, sl], yb[:, sl], e_h[k][None, sl])
           for k, (m, yb) in enumerate(zip((h1m, h2m, h3m, h4m), y_h_boot))
           for c, sl in (('los', slice(0, nLOS)), ('pm0', slice(nLOS, nLOS + nPM)), ('pm1', slice(nLOS + nPM, None)))})

    out = dict(weights=weights, density_3d=y_Rzphi_n, density_3d_model=dens3d, sig_3d=sig_Rzphi_n,
               surface_density_pm=dens2d * mean_mass_per_orb / ML,
               surface_density_los=(weights @ sd_los) * mean_mass_per_orb / ML,    # not fitted; for plots
               h1=h1m, h2=h2m, h3=h3m, h4=h4m, V=Vm, sigma=sm,
               chi2=chi2_parts, n_valid=n_valid, valid_fraction=jnp.mean(n_valid > 0),
               mean_mass_per_orb=mean_mass_per_orb, T_circ=T_circ[:, 0], gamma_kin=gamma_kin,
               star_a=star_a, star_m=star_m, col_twin=col_twin, col_tail=col_tail)
    if return_design:
        out.update(A_Rzphi=A_Rzphi, A_xy=A_xy, A_h0=A_h[0], A_h1=A_h[1], A_h2=A_h[2], A_h3=A_h[3], A_h4=A_h[4],
                   w0=w0, y_Rzphi_n=y_Rzphi_n, sig_Rzphi_n=sig_Rzphi_n, y_xy_n=y_xy_n, sig_xy_n=sig_xy_n,
                   y_h=jnp.stack(y_h), e_h=jnp.stack(e_h))
    return out


def build_model_cluster_pm_star_sym_rcut_fused(light_density_func, potential_func, acceleration_func,
                           params_halo, dict_data, rotation_matrix, num_LOSbin, num_PMbin,
                           params_baryon=None,
                           n_orb_batch=None, N_max=4000, n_sub=4, chunk_size=100, N_period=50.0,
                           rtol=1e-6, atol=1e-14, dt_min=1e-14, dt_max=3e-3,
                           mmax=0, nR_f=18, nZ_f=18, log_R=True, log_z=True,
                           R_lo_f=5e-5, R_hi_f=0.05, z_lo_f=5e-5, z_hi_f=0.05, close_inner=True,
                           n_phi_t=32, n_sub_t=8, sigma_frac_3d=0.02, floor_3d_orb=0.05,
                           pm_polar=True, use_pm_h1=False, v_max_frac=0.9, pos_jitter=0.02, vel_jitter=0.0,
                           regularization=1.0, nnls_maxiter=500, solver='scaled', return_design=False,
                                star_data=None, star_fh=(0.1,), star_hmin=1e-6, star_block=100,
                                    tail_f=(0.3, 0.9), star_skip=True, star_interpret=False,
                                    ic_light_density_func=None):
    """build_model_cluster_pm_star_sym_rcut with the fused Pallas star kernel (integrates_star_fused; ADDED
    2026-11-04): the same library and outputs, without the (samples x stars) temporaries of the XLA kernel, so the
    GPU can integrate every orbit in one vmap. star_skip, star_interpret: see star_kernel_pallas (interpret=True
    for CPU tests only). Arguments and returned keys as build_model_cluster_pm_star_sym_rcut.
    ic_light_density_func (ADDED 2026-11-23): None (default: the IC velocities use light_density_func, as before) or
    the tracer density for the IC velocities only (the isotropic Jeans dispersion and T_circ of the initial
    conditions, e.g. tapered_ic_tracer's); the model's density targets keep light_density_func.
    """
    from integrates_star_fused import (integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused,
                                       _integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused_vmap)
    if params_baryon is None:
        params_baryon = {}
    d = dict_data
    S = star_data
    nLOS, nPM = num_LOSbin, num_PMbin
    ML = params_halo['ML']

    # ---------------- initial conditions and timescales
    _ld_ic = light_density_func if ic_light_density_func is None else ic_light_density_func
    w0, T_circ = cluster_initial_velocities(d['w0_pos'], d['ic_normal'], potential_func, acceleration_func,
                                            _ld_ic, params_baryon, params_halo,
                                            v_max_frac=v_max_frac, pos_jitter=pos_jitter, vel_jitter=vel_jitter)
    n_main = w0.shape[0]
    if 'tail_pos' in d:                  # extra orbits for the velocity tails (sample_cluster_ic_tail)
        w0_t, T_t = cluster_tail_velocities(d['tail_pos'], d['tail_normal'], d['tail_u'], potential_func,
                                            acceleration_func, _ld_ic, params_baryon, params_halo,
                                            f_lo=tail_f[0], f_hi=tail_f[1], pos_jitter=pos_jitter)
        w0, T_circ = jnp.concatenate([w0, w0_t]), jnp.concatenate([T_circ, T_t])
    T_total = N_period * T_circ
    dt_init = T_circ / 100.0

    @jax.jit
    def acc_fn(x, y, z):
        return acceleration_func(x, y, z, params_baryon, params_halo)

    @jax.jit
    def pot_fn(x, y, z):
        return potential_func(x, y, z, params_baryon, params_halo)

    n_mode = 1 + 2 * (mmax // 2)
    n_3d = nR_f * nZ_f * n_mode
    dummy_Rzphi = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-jnp.pi, jnp.pi]])
    v0_pm = d['v0_pm']; s_pm = d['s_pm']
    gh_rcut = d['gh_rcut'] if 'gh_rcut' in d else 0.0

    def library(integrator, w, T, dt):
        return integrator(
            w, acc_fn, pot_fn, N_max, T, dt, 0.0, atol, rtol, dt_min, dt_max,
            nLOS, d['los_bin_mapping'], d['los_num_per_bin'], dummy_Rzphi, d['XY_minmax'],
            jnp.array([1, 1, 1]), d['nX_nY'], n_3d,
            d['v0_los'], d['s_los'], rotation_matrix, chunk_size,
            mmax, nR_f, nZ_f, log_R, log_z, R_lo_f, R_hi_f, z_lo_f, z_hi_f, None, None, close_inner, n_sub,
            nPM, d['pm_bin_mapping'], d['pm_num_per_bin'], v0_pm, s_pm, pm_polar,
            S['XY'], S['v'], S['ivar'], S['lognorm'], star_fh, star_hmin, star_block, gh_rcut, star_skip,
            star_interpret)

    if n_orb_batch is None:          # every orbit at once (GPU)
        lib = library(_integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused_vmap, w0, T_total, dt_init)
    else:                            # batches one after another (laptop RAM)
        lib = jax.lax.map(lambda a: library(integrate_adaptive_batch_chunked_fourier_dopri5_pm_star_sym_rcut_fused, *a),
                          (w0, T_total, dt_init), batch_size=n_orb_batch)
    (Rzphi, sd_los, h0_los, h1_los, h2_los, h3_los, h4_los, n_valid, sd_pm, h_pm,
     Rzphi_t, sd_los_t, h0_t, h1_t, h2_t, h3_t, h4_t, sd_pm_t, h_pm_t, star_a, star_m) = lib
    # columns: the integrated orbits (main, then tail), then their counter-rotating twins in the same order
    n_int = Rzphi.shape[0]
    cat = lambda a, b: jnp.concatenate([a, b], axis=0)                   # noqa: E731
    Rzphi, sd_los, sd_pm, h_pm = cat(Rzphi, Rzphi_t), cat(sd_los, sd_los_t), cat(sd_pm, sd_pm_t), cat(h_pm, h_pm_t)
    h0_los, h1_los, h2_los, h3_los, h4_los = (cat(a, b) for a, b in zip((h0_los, h1_los, h2_los, h3_los, h4_los),
                                                                        (h0_t, h1_t, h2_t, h3_t, h4_t)))
    n_valid, T_circ = cat(n_valid, n_valid), cat(T_circ, T_circ)
    star_a = cat(star_a[:, 0], star_a[:, 1])                             # (2 N_int, 2 half, 2 flip, n_fh, n_xi, n_star)
    star_m = cat(star_m, star_m)
    col_twin = jnp.repeat(jnp.arange(2, dtype=jnp.int32), n_int)
    col_tail = jnp.tile((jnp.arange(n_int) >= n_main).astype(jnp.int32), 2)

    A_Rzphi = Rzphi.T                                                     # (n_3d, N)
    A_xy = sd_pm.T                                                        # (nPM, N) mass per pc^2 per unit weight
    A_h = [jnp.concatenate([h_los.T, h_pm[:, 0, :, k].T, h_pm[:, 1, :, k].T])
           for k, h_los in enumerate((h0_los, h1_los, h2_los, h3_los, h4_los))]   # each (nLOS + 2 nPM, N)
    n_orb = A_Rzphi.shape[1]

    # ---------------- 3-D target: Fourier modes of M/L x the MGE light in the rings
    modes = target_fourier_modes(fourier_edges(R_lo_f, R_hi_f, nR_f, log=log_R, close_inner=close_inner),
                                 fourier_edges(z_lo_f, z_hi_f, nZ_f, log=log_z, close_inner=close_inner),
                                 _mass_density_Rz_factory(light_density_func), dict(ML=ML), mmax,
                                 -jnp.pi, jnp.pi, n_phi=n_phi_t, n_sub=n_sub_t)
    y_Rzphi = modes.ravel()
    sig_Rzphi = fourier_sigma_a0(modes, sigma_frac_3d).ravel()

    # ---------------- 2-D density (PM bins) and kinematic data, stacked LOS | PM0 | PM1
    def clean(v, e):
        bad = ~jnp.isfinite(v) | ~jnp.isfinite(e) | (e <= 0)
        return jnp.where(bad, 0.0, v), jnp.where(bad, 1e10, e)

    y_xy, sig_xy = clean(d['Sigma_pm'] * ML, d['Sigma_pm_err'] * ML)
    v0_all = jnp.concatenate([d['v0_los'], v0_pm[0], v0_pm[1]])
    s_all = jnp.concatenate([d['s_los'], s_pm[0], s_pm[1]])
    zeros = jnp.zeros(nLOS + 2 * nPM)
    y_h = [zeros, zeros,
           jnp.concatenate([d['h3_los'], d['h3_pm'][0], d['h3_pm'][1]]),
           jnp.concatenate([d['h4_los'], d['h4_pm'][0], d['h4_pm'][1]])]
    e_h = [jnp.concatenate([d[f'eh{k}_los'], d[f'eh{k}_pm'][0], d[f'eh{k}_pm'][1]]) for k in (1, 2, 3, 4)]
    if not use_pm_h1:
        e_h[0] = e_h[0].at[nLOS:].set(1e10)
    yh_clean = [clean(y, e) for y, e in zip(y_h, e_h)]
    y_h = [a for a, _ in yh_clean]
    e_h = [b for _, b in yh_clean]

    # ---------------- normalisation and GH normaliser
    mean_mass_per_orb = jnp.sum(modes[:, 0]) / n_orb
    y_Rzphi_n = y_Rzphi / mean_mass_per_orb
    sig_Rzphi_n = jnp.sqrt((sig_Rzphi / mean_mass_per_orb) ** 2 + floor_3d_orb ** 2)   # mean orbit mass = 1 here
    y_xy_n, sig_xy_n = y_xy / mean_mass_per_orb, sig_xy / mean_mass_per_orb
    XY = d['XY_minmax']
    area_pc2 = ((XY[0, 1] - XY[0, 0]) / d['nX_nY'][0]) * ((XY[1, 1] - XY[1, 0]) / d['nX_nY'][1]) * 1e6
    M_los = d['Sigma_los'] * ML / mean_mass_per_orb * d['los_num_per_bin'] * area_pc2
    M_pm = d['Sigma_pm'] * ML / mean_mass_per_orb * d['pm_num_per_bin'] * area_pc2
    M_b = jnp.concatenate([M_los, M_pm, M_pm])
    norm_GH = 1.0 + y_h[3] * jnp.sqrt(6.0) / 4.0
    gamma_kin = jnp.where(jnp.isfinite(M_b), M_b, 0.0) / (norm_GH * 2.0 * jnp.sqrt(jnp.pi) * s_all + EPSILON)

    # ---------------- bootstrap NNLS
    y_xy_boot = y_xy_n[None, :] + d['boot_xy'] * sig_xy_n[None, :]
    y_h_boot = [y_h[k][None, :] + d['boot_h'][:, k, :] * e_h[k][None, :] for k in range(4)]
    _solve = solve_nnls_admm_bootstrap_scaled if solver == 'scaled' else solve_nnls_admm_bootstrap
    weights = _solve(A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4],
                                        y_Rzphi_n, y_xy_n, gamma_kin,
                                        y_xy_boot, *y_h_boot,
                                        sig_Rzphi_n, sig_xy_n, *e_h,
                                        lambda_reg=regularization, maxiter=nnls_maxiter)

    dens3d, dens2d, h1m, h2m, h3m, h4m, Vm, sm = compute_model_single_GH_vmap(
        weights, A_Rzphi, A_xy, A_h[1], A_h[2], A_h[3], A_h[4], gamma_kin, v0_all, s_all)

    def chi2(model, y, e):
        return jnp.sum(jnp.where(e < 1e9, ((model - y) / e) ** 2, 0.0), axis=-1)
    chi2_parts = dict(
        rzphi=chi2(dens3d, y_Rzphi_n[None, :], sig_Rzphi_n[None, :]),
        xy=chi2(dens2d, y_xy_boot, sig_xy_n[None, :]),
        **{f'h{k + 1}_{c}': chi2(m[:, sl], yb[:, sl], e_h[k][None, sl])
           for k, (m, yb) in enumerate(zip((h1m, h2m, h3m, h4m), y_h_boot))
           for c, sl in (('los', slice(0, nLOS)), ('pm0', slice(nLOS, nLOS + nPM)), ('pm1', slice(nLOS + nPM, None)))})

    out = dict(weights=weights, density_3d=y_Rzphi_n, density_3d_model=dens3d, sig_3d=sig_Rzphi_n,
               surface_density_pm=dens2d * mean_mass_per_orb / ML,
               surface_density_los=(weights @ sd_los) * mean_mass_per_orb / ML,    # not fitted; for plots
               h1=h1m, h2=h2m, h3=h3m, h4=h4m, V=Vm, sigma=sm,
               chi2=chi2_parts, n_valid=n_valid, valid_fraction=jnp.mean(n_valid > 0),
               mean_mass_per_orb=mean_mass_per_orb, T_circ=T_circ[:, 0], gamma_kin=gamma_kin,
               star_a=star_a, star_m=star_m, col_twin=col_twin, col_tail=col_tail)
    if return_design:
        out.update(A_Rzphi=A_Rzphi, A_xy=A_xy, A_h0=A_h[0], A_h1=A_h[1], A_h2=A_h[2], A_h3=A_h[3], A_h4=A_h[4],
                   w0=w0, y_Rzphi_n=y_Rzphi_n, sig_Rzphi_n=sig_Rzphi_n, y_xy_n=y_xy_n, sig_xy_n=sig_xy_n,
                   y_h=jnp.stack(y_h), e_h=jnp.stack(e_h))
    return out
