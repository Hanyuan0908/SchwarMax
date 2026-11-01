#!/usr/bin/env python
"""Build example_schwarmax_aic.ipynb: the demonstration notebook of the AIC pipeline on the N-body mock.

The configuration is the best model of 2026-10-22 (docs/devlog_projected.md): exponential disc with a
CylSpline potential, stellar mass tied to the light in the IFU field, surface density at 1% in the
orbit-weight fit and 3% in the likelihood, the Dormand-Prince integrator with 2 samples per step, and
the temperature S2 = the mean pairwise sigma_dAIC of the best minimiser models.

The code is that of SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb (cells 4, 6, 8,
15, 17, 18) and SchwarMAX_Nbody_AIC_expdisc_field_den3.ipynb (cells 10, 13), with the development
notes removed; test_regression_projected.py checks that its likelihood is the same.  Cells 0-10 are
laid out as in those notebooks, so the analysis scripts address the same cells 4, 6, 8 and 10.  Then
(2026-10-23, user request) a one-parameter scan of Omega at the ground truth (cells 11-12, the
published example_schwarmax.ipynb's cell 7 reduced to Omega), and a timing cell (14) at the head of
the optimisation section, before the minimiser: 22 cells.  The tests locate the later cells by
their content, not by number.

    python build_demo_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'example_schwarmax_aic.ipynb')

C0 = r'''# SchwarMAX: Schwarzschild modelling of a barred N-body galaxy

This notebook fits a mock IFU observation of a barred N-body galaxy with SchwarMAX's
orbit-superposition model, and samples the posterior with MCMC.

**The model** has 12 parameters: an NFW halo (mass inside 10 kpc, concentration); a
double-exponential disc (scale length and height), whose potential is computed with a cylindrical
spline; a T3 bar (length) and a V4 bulge, with the bar's share of the stellar mass $f_{\rm bar}$;
the viewing angles $\alpha$, $\beta$ (inclination) and $\gamma$; the bar pattern speed $\Omega$; the
stellar mass-to-light ratio $M/L$; and the orbit-weight regularisation $\lambda$. The stellar mass
is not a free parameter: it follows from $M/L$ and the light observed inside the IFU field.

**The likelihood** is an Akaike information criterion (Lipka & Thomas 2021; Thomas & Lipka 2022):
$$\ln L = -\frac{\chi^2_{\rm kin} + 2\,m_{\rm eff} + \chi^2_{\Sigma}}{2\,S^2},$$
where $\chi^2_{\rm kin}$ fits the Gauss–Hermite moments $h_1$–$h_4$, $m_{\rm eff}$ is the effective
number of free orbit weights, $\chi^2_{\Sigma}$ fits the surface density, and the temperature
$S^2=\sigma_{\Delta\rm AIC}$ is measured from the noise in the AIC difference between equally good models.

**Steps:** set-up → model → data → likelihood → check at the ground truth → scan in $\Omega$ →
timing → minimiser → $\sigma_{\Delta\rm AIC}$ → MCMC → corner plot.

**Running it:** upload the SchwarMAX repository folder to `My Drive/SchwarMAX` and run the cells in
order on a GPU runtime. Every output file is written to `example/` and carries `RUN_TAG` (cell 8).'''

C1 = r'''# Import functions'''

C2 = r'''import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]  = "true"      # must be set before jax is imported
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

from google.colab import drive
drive.mount('/content/drive')

# SchwarMAX needs jax 0.7.2 with its matching CUDA-12 plugin.  Colab ships a newer jax, and a CUDA
# plugin of another version breaks the first jitted call, so it is removed before jax is imported.
TARGET = '0.7.2'
import sys, subprocess, shutil, glob, importlib.metadata as _md


def _v(p):
    try:
        return _md.version(p)
    except Exception:
        return None


def _stray_cuda_plugins():
    return sorted({d.metadata['Name'] for d in _md.distributions()
                   if (d.metadata['Name'] or '').lower().startswith('jax-cuda') and d.version != TARGET})


_already = ('jax' in sys.modules) or ('jaxlib' in sys.modules)
_stray = _stray_cuda_plugins()
if _stray:
    if _already:
        raise SystemExit('Mismatched CUDA plugins %s are loaded: Runtime > Restart session, then run '
                         'this cell first.' % _stray)
    print('removing mismatched CUDA plugins:', _stray)
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', *_stray], capture_output=True, text=True)
    assert not _stray_cuda_plugins(), 'could not remove the mismatched CUDA plugins: uninstall them and restart'
    for _sp in sys.path:
        for _p in glob.glob(os.path.join(_sp, 'jax_plugins', 'xla_cuda*')):
            if not _p.endswith('xla_cuda12'):
                shutil.rmtree(_p, ignore_errors=True)

if not (_v('jax') == TARGET and _v('jaxlib') == TARGET):
    print('installing jax %s (~2 min) ...' % TARGET)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--timeout', '120', '--retries', '10',
                        'jax[cuda12]==%s' % TARGET], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit('pip could not install jax %s: re-run this cell.' % TARGET)
    if _already:
        raise SystemExit('jax was already imported: Runtime > Restart session, then re-run this cell.')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'corner', 'emcee'], check=False)

# The SchwarMAX folder on Drive: the one that holds model.py and example/.
DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX'
path = None
for _c in (DRIVE_FOLDER, os.getcwd(), os.path.dirname(os.getcwd())):
    _c = _c.rstrip('/') + '/'
    if os.path.isfile(_c + 'model.py') and os.path.isdir(_c + 'example'):
        path = _c
        break
assert path is not None, 'set DRIVE_FOLDER to the uploaded SchwarMAX folder (it contains model.py and example/)'
sys.path.insert(0, path)

import jax, jax.numpy as jnp
import numpy as np, pickle, time, corner
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from functools import partial

from utils import logMenc_logc_to_logM_logRs, load_data_bootstrap, makeRotationMatrix
from constants import EPSILON, KPCGYR_TO_KMS
from model import build_model_acc_meff_fourier
from potentials import NFW_potential, T3_density, T3_potential, V4_density, V4_potential
from CylindricalSpline import get_phi_m, evaluate_phi, evaluate_phi_axisymmetric, get_acc

import model as _m
_miss = [f for f in ('fourier3d', 'meff_fourier', 'sigma_scheme', 'pow_spacing', 'dopri5_dense',
                     'integrator_fourier') if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, 'the SchwarMAX folder on Drive is older than this notebook (missing %s): re-upload it' % _miss
print('jax %s | %s | SchwarMAX: %s' % (jax.__version__, jax.devices(), path))
assert jax.__version__ == TARGET, 'jax is %s, not %s: Runtime > Restart session' % (jax.__version__, TARGET)'''

C3 = r'''# The model

The density, potential and acceleration of the galaxy at one parameter vector. The disc potential is
computed with a cylindrical spline; the bar, bulge and halo are analytic. The Jeans initial conditions
of the orbits use the axisymmetric ($m=0$) part of the density and potential.'''

C4 = r'''# Fixed shapes of the V4 bulge and the T3 bar
V4_A, V4_B, V4_L, V4_GAMMA = 0.5, 0.5, 0.1, 0.0
GAMMA_BAR = 1.0


def rho_expdisc(x, y, z, p):
    """Double-exponential disc, p = {'logM', 'Rd', 'hz'}."""
    R = jnp.sqrt(x**2 + y**2)
    return (10**p['logM']/(4*jnp.pi*p['Rd']**2*p['hz']))*jnp.exp(-R/p['Rd'])*jnp.exp(-jnp.abs(z)/p['hz'])


# Cylindrical-spline grid for the disc potential (the disc is axisymmetric: Mmax = 0)
CYL_NR, CYL_NZ = 50, 30
CYL_RMIN, CYL_RMAX, CYL_ZMIN, CYL_ZMAX = 1e-3, 50., 1e-3, 20.
CYL_MMAX, CYL_NPHI = 0, 1
CYL_NINT = 10000       # quadrature points: the accuracy knob


def disc_spline(p_disc):
    """The disc potential as spline coefficients."""
    return get_phi_m(rho_expdisc, p_disc, CYL_NR, CYL_NZ, CYL_RMIN, CYL_RMAX,
                     CYL_ZMIN, CYL_ZMAX, CYL_MMAX, CYL_NPHI, CYL_NINT)


def _flat(f):
    """Evaluate f on broadcast, flattened coordinates (the 3-D density quadrature passes grids)."""
    @jax.jit
    def g(x, y, z, *a):
        x, y, z = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(y), jnp.asarray(z))
        return jnp.reshape(f(x.ravel(), y.ravel(), z.ravel(), *a), x.shape)
    return g


# (R, |z|) grid for the bar's azimuthally averaged density and potential
M0_NR, M0_NZ, M0_RMAX, M0_ZMAX = 64, 33, 30.0, 10.0
M0_NPHI = 16


def make_model_funcs(params_baryon, params_halo):
    """The five functions SchwarMAX needs at one parameter vector: the density, potential and
    acceleration, and the axisymmetric potential and density."""
    p_disc = {'logM': params_baryon['logM_disc'], 'Rd': params_baryon['Rd_disc'],
              'hz': params_baryon['hz_disc']}
    dphi = disc_spline(p_disc)
    M_bar = 10.0 ** params_baryon['logM_bar']
    BAR = (M_bar, params_baryon['a_bar'], params_baryon['b_bar'], params_baryon['L_bar'], GAMMA_BAR)
    BUL = (M_bar, V4_A, V4_B, V4_L, V4_GAMMA)          # the bulge has the bar's mass

    def density(x, y, z, pb):
        return rho_expdisc(x, y, z, p_disc) + T3_density(x, y, z, *BAR) + V4_density(x, y, z, *BUL)

    def _analytic(x, y, z, ph):                         # bar + bulge + halo
        return NFW_potential(x, y, z, ph) + T3_potential(x, y, z, *BAR) + V4_potential(x, y, z, *BUL)

    def potential(x, y, z, pb, ph):
        return evaluate_phi(x, y, z, dphi) + _analytic(x, y, z, ph)

    def acceleration(x, y, z, pb, ph):
        # disc: the spline's analytic gradient; bar, bulge and halo: automatic differentiation
        g = jax.grad(lambda q: _analytic(q[0], q[1], q[2], ph))(jnp.array([x, y, z]))
        return get_acc(x, y, z, dphi) - g

    # the bar's azimuthal average, tabulated once and interpolated
    Rt = jnp.linspace(0.0, M0_RMAX, M0_NR)
    zt = jnp.linspace(0.0, M0_ZMAX, M0_NZ)
    at = jnp.linspace(0.0, 2 * jnp.pi, M0_NPHI, endpoint=False)
    RR, ZZ = jnp.meshgrid(Rt, zt, indexing='ij')
    rho_tab = jnp.mean(jax.vmap(lambda a: T3_density(RR * jnp.cos(a), RR * jnp.sin(a), ZZ, *BAR))(at), 0)
    pot_tab = jnp.mean(jax.vmap(lambda a: T3_potential(RR * jnp.cos(a), RR * jnp.sin(a), ZZ, *BAR))(at), 0)
    dR, dz = M0_RMAX / (M0_NR - 1), M0_ZMAX / (M0_NZ - 1)

    def look(T, R, z):
        fR = jnp.clip(jnp.asarray(R) / dR, 0.0, M0_NR - 1.0)
        fz = jnp.clip(jnp.abs(jnp.asarray(z)) / dz, 0.0, M0_NZ - 1.0)
        return jax.scipy.ndimage.map_coordinates(
            T, [fR.ravel(), fz.ravel()], order=1, mode='nearest').reshape(jnp.shape(fR))

    def density_axi(x, y, z, pb):
        R = jnp.sqrt(x ** 2 + y ** 2)
        return rho_expdisc(x, y, z, p_disc) + look(rho_tab, R, z) + V4_density(x, y, z, *BUL)

    def potential_axi(x, y, z, pb, ph):
        R = jnp.sqrt(x ** 2 + y ** 2)
        return (NFW_potential(x, y, z, ph) + evaluate_phi_axisymmetric(x, y, z, dphi)
                + look(pot_tab, R, z) + V4_potential(x, y, z, *BUL))

    return _flat(density), _flat(potential), acceleration, potential_axi, density_axi'''

C5 = r'''# Load data

The mock IFU observation: the surface density and the Gauss–Hermite moments in 609 Voronoi bins.
The orbit library rotates anticlockwise and this mock clockwise, so its line-of-sight velocities are
mirrored: every quantity odd in velocity changes sign.'''

C6 = r'''filename = '/example/mock_Nbody_galaxy_beta65_gamma45_D50.pkl'

N_ORBIT = 7_500
dict_data = load_data_bootstrap(path, filename, n_samples=N_ORBIT)
NUM_VBIN = int(dict_data['total_bins'])

FLIP_HANDEDNESS = True
if FLIP_HANDEDNESS:
    for _k in ('v0', 'V_data', 'h1_data', 'h3_data'):
        dict_data[_k] = -dict_data[_k]
print('%d Voronoi bins, %d orbits; line-of-sight velocities %s'
      % (NUM_VBIN, N_ORBIT, 'mirrored' if FLIP_HANDEDNESS else 'as given'))'''

C7 = r'''# The likelihood

The configuration of the orbit library, the 3-D density constraint and the errors, then the forward
model `run_model` and the likelihood `model_likelihood`. The orbit weights are fitted to the
kinematics, the surface density (at 1%) and the Fourier moments of the model's 3-D density; the
likelihood scores the kinematics and the surface density (at 3%).'''

C8 = r'''# ---- the 3-D density constraint: Fourier moments of the model density in (R, |z|) rings ----
F3D_MMAX   = 6                  # even azimuthal harmonics up to m = 6
F3D_R      = (0.2, 10.0, 15)    # R range [kpc] and number of rings
F3D_Z      = (0.05, 5.0, 6)     # |z| range [kpc] and number of layers
F3D_POW_R  = 0.5                # rings uniform in sqrt(R) and sqrt(|z|)
F3D_POW_Z  = 0.5
F3D_LOG    = False
F3D_CLOSE_INNER = True          # the first ring and layer start at 0
F3D_NPHI_T = 32                 # azimuthal quadrature of the target moments
F3D_NSUB_T = 8                  # sub-cells per (R, z) cell of the target moments
F3D_FLOOR  = 0.06
F3D_SCHEME = 'a0'               # the errors scale with the ring mass, not the mode amplitude
F3D_NMODE  = 1 + 2 * (F3D_MMAX // 2)
RZ_TOT     = F3D_R[2] * F3D_Z[2] * F3D_NMODE
SIG_FRAC_A0 = 0.02              # sigma(A0) = 2% of the ring mass
SIG_FRAC_An = 0.04              # sigma(c_m) = sigma(s_m) = 4% of the ring mass

# ---- the surface-density errors ----
ERR_DEN_NNLS = 0.01             # in the orbit-weight fit (set in utils.load_data_bootstrap)
ERR_DEN_LOGL = 0.03             # in the likelihood
ERR_DEN_MEFF = 0.0              # the surface density is a hard constraint in m_eff

# ---- the orbit library ----
N_REALIZATIONS = 4              # jittered copies averaged into each orbit
ANISO_B        = 1.0            # sigma_R^2 / sigma_z^2 of the Jeans initial conditions
N_BOOT_MEFF    = 9              # noise realisations for m_eff
INTEGRATOR     = 'dopri5'       # Dormand-Prince 5(4): rtol 2e-5, 1800 steps
N_SUB_DENSE    = 2              # samples per integration step

# ---- the temperature: sqrt(2 N_kin) until the sigma_dAIC cell measures it ----
N_BIN_FIT = NUM_VBIN
N_KIN     = 4 * N_BIN_FIT
S2        = float(np.sqrt(2.0 * N_KIN))
print('N_kin %d, sqrt(2 N_kin) = %.2f | 3-D constraint: %d rings x %d modes = %d'
      % (N_KIN, S2, F3D_R[2] * F3D_Z[2], F3D_NMODE, RZ_TOT))

RUN_TAG = 'aic_exp_demo'        # every output file carries this tag

# ---- the stellar mass: M_star * p(theta) = M/L * L, with L the light in the IFU field ----
# and p the fraction of the model's stellar mass that projects into it.
_Xmm = np.asarray(dict_data['X_minmax'], float)
_Ymm = np.asarray(dict_data['Y_minmax'], float)
assert abs(_Xmm.sum()) < 1e-3 and abs(_Ymm.sum()) < 1e-3, 'the IFU field must be centred on the galaxy'
BOX_HALF_X, BOX_HALF_Y = 0.5 * (_Xmm[1] - _Xmm[0]), 0.5 * (_Ymm[1] - _Ymm[0])
_nXY  = [int(v) for v in np.asarray(dict_data['nX_nY'])]
_bmap = np.asarray(dict_data['bin_mapping'])[:_nXY[0] * _nXY[1]]
assert np.all((_bmap >= 0) & (_bmap < NUM_VBIN)), 'every pixel of the field must be binned'
_PIX_PC2 = (2 * BOX_HALF_X / _nXY[0]) * (2 * BOX_HALF_Y / _nXY[1]) * 1e6
L_BOX = float(np.sum(np.asarray(dict_data['XY_density_data'])
                     * np.asarray(dict_data['num_per_bin'])) * _PIX_PC2)
BOX_NX, BOX_NY, BOX_NLOS, BOX_SMAX = 128, 96, 256, 200.0   # quadrature of p
print('IFU field |X| < %.3f, |Y| < %.3f kpc: L = %.4e Lsun' % (BOX_HALF_X, BOX_HALF_Y, L_BOX))


def _sinh_nodes(half, a, n):
    """Midpoint nodes of x = half*sinh(a*u)/sinh(a), u uniform in (-1, 1), and their widths."""
    u = (jnp.arange(n) + 0.5) / n * 2.0 - 1.0
    return (half * jnp.sinh(a * u) / jnp.sinh(a),
            half * a * jnp.cosh(a * u) / jnp.sinh(a) * (2.0 / n))


_BX, _BW   = _sinh_nodes(BOX_HALF_X, 2.0, BOX_NX)    # sky X
_BYn, _BYW = _sinh_nodes(BOX_HALF_Y, 2.0, BOX_NY)    # sky Y
_BS, _BSW  = _sinh_nodes(BOX_SMAX, 7.0, BOX_NLOS)    # line of sight
_BY  = jnp.broadcast_to(_BYn[:, None], (BOX_NY, BOX_NLOS)).ravel()
_BSS = jnp.broadcast_to(_BS[None, :], (BOX_NY, BOX_NLOS)).ravel()
_BWT = (_BYW[:, None] * _BSW[None, :]).ravel()


def box_fractions(Rd_disc, hz_disc, L_bar, a_bar, b_bar, alpha, beta, gamma):
    """(p_disc, p_bar): the fractions of a unit-mass disc, and of the unit-mass bar + bulge, that
    project into the IFU field.  Angles in degrees."""
    R    = makeRotationMatrix(alpha, beta, gamma)
    unit = {'logM': 0.0, 'Rd': Rd_disc, 'hz': hz_disc}

    def column(X):
        x, y, z = R.T @ jnp.stack([jnp.full_like(_BY, X), _BY, _BSS])
        rd = rho_expdisc(x, y, z, unit)
        rb = 0.5 * (T3_density(x, y, z, 1.0, a_bar, b_bar, L_bar, GAMMA_BAR)
                    + V4_density(x, y, z, 1.0, V4_A, V4_B, V4_L, V4_GAMMA))
        return jnp.stack([jnp.sum(rd * _BWT), jnp.sum(rb * _BWT)])

    p = jnp.sum(jax.lax.map(column, _BX) * _BW[:, None], axis=0)
    return p[0], p[1]


def stellar_masses(f_bar, log_mass_to_light_ratio, Rd_disc, hz_disc, L_bar, a_bar, b_bar,
                   alpha, beta, gamma):
    """-> (logM_disc, logM_bar, M_star, p_box): M_disc = (1 - f_bar) M_star, and the bar and the
    bulge each carry M_bar = f_bar M_star / 2."""
    p_disc, p_bar = box_fractions(Rd_disc, hz_disc, L_bar, a_bar, b_bar, alpha, beta, gamma)
    p_box  = (1.0 - f_bar) * p_disc + f_bar * p_bar
    M_star = 10.0 ** log_mass_to_light_ratio * L_BOX / p_box
    return (jnp.log10((1.0 - f_bar) * M_star), jnp.log10(0.5 * f_bar * M_star), M_star, p_box)


# ---- the 12 parameters ----
param_names = ['logM_10kpc', 'f_bar', 'logC_halo', 'logRd_disk',
               'loghz_disk', 'logL_bar', 'alpha', 'beta', 'gamma',
               'log_mass_to_light_ratio', 'log_Omega', 'log10_lambda']
NDIM  = len(param_names)
J_LAM = param_names.index('log10_lambda')


@partial(jax.jit, static_argnames=('num_Vbin', 'Rzphi_n_tot', 'n_boot'))
def run_model(theta, dict_data, num_Vbin, Rzphi_n_tot, n_boot=N_BOOT_MEFF):
    """The forward model at theta: orbit library, orbit-weight fit, model maps and m_eff."""
    logM_enc, log_c = theta[0], theta[2]
    logM_halo, logRs_halo = logMenc_logc_to_logM_logRs(logM_enc, log_c, r_enc=10.0,
                                                       Delta=200., rho_crit=277.54)
    f_bar = theta[1]
    logRd_disk, loghz_disk, logL_bar = theta[3], theta[4], theta[5]
    alpha = theta[6] * 180 / jnp.pi
    beta  = theta[7] * 180 / jnp.pi
    gamma = theta[8] * 180 / jnp.pi
    log_mass_to_light_ratio, log_Omega_bar = theta[9], theta[10]

    L_bar   = 10.0 ** logL_bar
    a_bar   = L_bar / 5.0
    Rd_disc = 10.0 ** logRd_disk
    hz_disc = 10.0 ** loghz_disk
    b_bar   = hz_disc                   # the bar is as thick as the disc

    logM_disc, logM_bar, M_star, p_box = stellar_masses(
        f_bar, log_mass_to_light_ratio, Rd_disc, hz_disc, L_bar, a_bar, b_bar,
        alpha, beta, gamma)

    params_halo_pot = {'logM': logM_halo, 'Rs': 10 ** logRs_halo, 'a': 1.0, 'b': 1.0, 'c': 1.0,
                       'x_origin': 0.0, 'y_origin': 0.0, 'z_origin': 0.0,
                       'dirx': 0.0, 'diry': 0.0, 'dirz': 1.0}
    params_baryon_rho = {'logM_disc': logM_disc, 'Rd_disc': Rd_disc, 'hz_disc': hz_disc,
                         'logM_bar': logM_bar, 'L_bar': L_bar,
                         'a_bar': a_bar, 'b_bar': b_bar,
                         'mass_to_light_ratio': 10 ** log_mass_to_light_ratio,
                         'Omega_bar': 10 ** log_Omega_bar,
                         'x_origin': 0.0, 'y_origin': 0.0, 'z_origin': 0.0,
                         'dirx': 0.0, 'diry': 0.0, 'dirz': 1.0,
                         'alpha': alpha, 'beta': beta, 'gamma': gamma}

    dens, pot, acc, pot_axi, dens_axi = make_model_funcs(params_baryon_rho, params_halo_pot)

    X_minmax, Y_minmax = dict_data['X_minmax'], dict_data['Y_minmax']
    nX, nY = dict_data['nX_nY']

    out = build_model_acc_meff_fourier(
        dens, pot, acc, pot_axi, dens_axi,
        params_halo_pot, params_baryon_rho, dict_data, num_Vbin,
        anisotropy_b=ANISO_B, n_realizations=N_REALIZATIONS,
        sigma_frac_3d=SIG_FRAC_An, sigma_frac_m0=SIG_FRAC_A0, sigma_scheme=F3D_SCHEME,
        floor_frac_3d=F3D_FLOOR, v_sys=0.0,
        mmax=F3D_MMAX, nR_f=F3D_R[2], nZ_f=F3D_Z[2], log_R=F3D_LOG, log_z=F3D_LOG,
        R_lo_f=F3D_R[0], R_hi_f=F3D_R[1], z_lo_f=F3D_Z[0], z_hi_f=F3D_Z[1],
        n_phi_t=F3D_NPHI_T, n_sub_t=F3D_NSUB_T,
        pow_R=F3D_POW_R, pow_z=F3D_POW_Z, close_inner=F3D_CLOSE_INNER,
        Rzphi_n_tot=Rzphi_n_tot, Rzphi_n_grid=dict_data['Rzphi_n_grid'],
        Rzphi_lim_grid=jnp.array([dict_data['R_minmax'], dict_data['z_minmax'],
                                  dict_data['phi_minmax']]),
        xy_lim_grid=jnp.array([X_minmax, Y_minmax]), xy_n_grid=jnp.array([nX, nY]),
        nnls_maxiter=200, regularization=10.0 ** theta[J_LAM],
        err_den_meff=ERR_DEN_MEFF, n_boot_meff=n_boot,
        integrator=INTEGRATOR, n_sub_dense=N_SUB_DENSE)
    return dict(out, M_star=M_star, p_box=p_box, logM_disc=logM_disc, logM_bar=logM_bar)


@partial(jax.jit, static_argnames=('num_Vbin', 'Rzphi_n_tot'))
def model_likelihood(theta, dict_data, num_Vbin, Rzphi_n_tot, sigma_amplify=1.0):
    """logL = -0.5 * (chi2_kin + 2 m_eff_kin + chi2_den) / sigma_amplify**2."""
    res = run_model(theta, dict_data, num_Vbin, Rzphi_n_tot)

    O_den = dict_data['XY_density_data']
    sig_l = (ERR_DEN_LOGL * O_den) / (O_den * jnp.log(10) + EPSILON)
    mden  = res['surface_density'][0]
    chi2_den = jnp.nansum(((jnp.log10(mden + EPSILON) - jnp.log10(O_den + EPSILON)) / sig_l) ** 2)

    chi2_kin = 0.0
    for k in (1, 2, 3, 4):
        chi2_kin = chi2_kin + jnp.nansum(
            ((res['h%d' % k][0] - dict_data['h%d_data' % k])
             / (dict_data['h%d_data_err' % k] + EPSILON)) ** 2)

    aic = chi2_kin + 2.0 * res['m_eff_kin']
    return -0.5 * (aic + chi2_den) / sigma_amplify ** 2


def chi2_report(theta):
    """chi2 per bin of each channel, the AIC terms and the derived stellar masses."""
    res = run_model(jnp.asarray(theta), dict_data, NUM_VBIN, RZ_TOT)
    O = np.asarray(dict_data['XY_density_data'])
    d0 = np.asarray(res['surface_density'])[0]
    sl = (ERR_DEN_LOGL * O) / (O * np.log(10) + 1e-30)
    out = {'logSig': float(np.nanmean(((np.log10(d0 + 1e-30) - np.log10(O + 1e-30)) / sl) ** 2))}
    kin = 0.0
    for k in (1, 2, 3, 4):
        r = ((np.asarray(res['h%d' % k])[0] - np.asarray(dict_data['h%d_data' % k]))
             / np.asarray(dict_data['h%d_data_err' % k])) ** 2
        out['h%d' % k] = float(np.nanmean(r)); kin += float(np.nansum(r))
    out['SUM']        = sum(out[k] for k in ('logSig', 'h1', 'h2', 'h3', 'h4'))
    out['m_eff_kin']  = float(res['m_eff_kin'])
    out['AIC']        = kin + 2 * out['m_eff_kin']
    out['flux_d/m']   = float(O.sum() / d0.sum())
    out['logM_star']  = float(np.log10(res['M_star']))
    out['logM_disc']  = float(res['logM_disc'])
    out['logM_bar']   = float(res['logM_bar'])
    out['p_box']      = float(res['p_box'])
    return out'''

C9 = r'''# The likelihood at the ground truth

The mock's generating parameters. The halo, viewing angles, $\Omega$ and $M/L$ are those of the
N-body model; the disc and bar shapes come from a direct fit of this model family to the N-body
particles.'''

C10 = r'''_Md, _Mb = 5.37301e10, 1.60154e10    # disc and bar masses [Msun]
ground_truth = [
  10.76,                       # logM_10kpc
  2 * _Mb / (_Md + 2 * _Mb),   # f_bar
  np.log10(7.76),              # logC_halo
  np.log10(6.466),             # logRd_disk  [kpc]
  np.log10(0.7477),            # loghz_disk  [kpc]
  np.log10(4.87),              # logL_bar    [kpc]
  np.radians(25.0),            # alpha
  np.radians(65.0),            # beta (inclination)
  np.radians(45.0),            # gamma
  0.0,                         # log_mass_to_light_ratio
  1.40,                        # log_Omega
]
theta_true = jnp.asarray(ground_truth + [0.0])      # log10(lambda) = 0

t0 = time.time()
rep = chi2_report(theta_true)
print('at the ground truth (%.0f s):' % (time.time() - t0))
for k, v in rep.items():
    print('   %-12s %10.4f' % (k, v))
print('\nlogL at the ground truth (S2 = %.2f): %.4f'
      % (S2, float(model_likelihood(theta_true, dict_data, NUM_VBIN, RZ_TOT, jnp.sqrt(S2)))))'''

C_SCAN_MD = r'''# A scan in the bar pattern speed

$\Omega$ on a grid, with every other parameter held at the ground truth. The temperature is still
the provisional $S^2=\sqrt{2N_{\rm kin}}$ of the likelihood cell.'''

C_SCAN = r'''J_OM   = param_names.index('log_Omega')
LOG_OM = np.round(np.arange(1.10, 1.7001, 0.05), 2)     # log10 Omega: 12-49 km/s/kpc, truth 1.40
OMEGA_SCAN = os.path.join(path, 'example/omega_scan_%s.npz' % RUN_TAG)

ll_scan = []
for x in tqdm(LOG_OM, desc='Omega scan'):
    th = np.asarray(theta_true).copy()
    th[J_OM] = x
    ll_scan.append(float(model_likelihood(jnp.asarray(th), dict_data, NUM_VBIN, RZ_TOT, jnp.sqrt(S2))))
ll_scan = np.asarray(ll_scan)
np.savez(OMEGA_SCAN, log_Omega=LOG_OM, logL=ll_scan, S2=S2, theta=np.asarray(theta_true))

om_scan = 10 ** LOG_OM * KPCGYR_TO_KMS                  # km/s/kpc
om_true = 10 ** float(theta_true[J_OM]) * KPCGYR_TO_KMS
for o, l in zip(om_scan, ll_scan):
    print('Omega = %5.1f km/s/kpc   logL = %10.3f' % (o, l))

# the peak: the best grid point, refined by a parabola through it and its two neighbours
k = int(np.nanargmax(ll_scan))
x_pk = LOG_OM[k]
if 0 < k < len(LOG_OM) - 1 and np.all(np.isfinite(ll_scan[k - 1:k + 2])):
    y0, y1, y2 = ll_scan[k - 1:k + 2]
    x_pk = LOG_OM[k] + 0.5 * (LOG_OM[1] - LOG_OM[0]) * (y0 - y2) / (y0 - 2 * y1 + y2)
print('\npeak at Omega = %.1f km/s/kpc (truth %.1f)' % (10 ** x_pk * KPCGYR_TO_KMS, om_true))

fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.plot(om_scan, ll_scan - np.nanmax(ll_scan), 'o-')
ax.axvline(om_true, color='tab:red', ls='--', label='truth')
ax.set(xlabel=r'$\Omega$ [km s$^{-1}$ kpc$^{-1}$]', ylabel=r'$\ln L - \max$')
ax.legend()
plt.show()'''

C11 = r'''# Optimisation'''

C_TIME = r'''# The wall time of one batched likelihood call: N_TIME models evaluated together with jax.vmap, as
# the minimiser and the MCMC evaluate them.  The first call compiles the batched function and is not
# timed.
N_TIME   = 6
N_REPEAT = 2            # timed calls after the warm-up
_th_time = jnp.asarray(np.asarray(theta_true)[None, :]
                       + 0.01 * np.random.default_rng(1).standard_normal((N_TIME, NDIM)))
_lp_time = jax.vmap(lambda th: model_likelihood(th, dict_data, NUM_VBIN, RZ_TOT, jnp.sqrt(S2)))

t0 = time.time()
_lp_time(_th_time).block_until_ready()
print('warm-up call (compile + run): %.1f s' % (time.time() - t0))

_dt = []
for _ in range(N_REPEAT):
    t0 = time.time()
    ll_time = _lp_time(_th_time).block_until_ready()
    _dt.append(time.time() - t0)
print('logL of the %d models: %s' % (N_TIME, np.round(np.asarray(ll_time), 3)))
print('one batched call of %d models: %.2f s (mean of %d calls after the warm-up)'
      % (N_TIME, np.mean(_dt), N_REPEAT))
print('average time per model evaluation: %.2f s' % (np.mean(_dt) / N_TIME))'''

C12 = r'''A multi-start minimiser: 8 particles climb the likelihood together, each iteration evaluating all of
them in one batched call. The whole ensemble is saved; the next cell measures $\sigma_{\Delta\rm AIC}$
between its best models, and the MCMC starts from the best one.'''

C13 = r'''RUN_MINIMISER = True    # False: load the ensemble saved by an earlier run of this cell
N_PART     = 8          # particles
N_ITER     = 120        # iterations; the step shrinks as 0.97**iteration
VMAP_BATCH = 8          # evaluations per batched call: lower it if the GPU runs out of memory
MINIMISER_RESULT = os.path.join(path, 'example/minimisation_result_%s.npy' % RUN_TAG)
MINIMISER_POS    = os.path.join(path, 'example/minimiser_pos_%s.npy' % RUN_TAG)
MINIMISER_VAL    = os.path.join(path, 'example/minimiser_val_%s.npy' % RUN_TAG)

# Step size per parameter, and a search box centred on the generating parameters (for real data:
# on an initial guess).  f_bar stays inside (0, 1).
OPT_SPREAD = np.array([0.05, 0.02, 0.02, 0.02, 0.02, 0.02,
                       0.02, 0.02, 0.07, 0.02, 0.02, 0.20])
_t = np.asarray(theta_true, float)
OPT_LO = np.array([_t[0] - 3, 0.01, _t[2] - 1, _t[3] - 1, _t[4] - 1,
                   max(0.0, _t[5] - 1), 0., 0., 0., -2., 0., -1.])
OPT_HI = np.array([_t[0] + 3, 0.99, _t[2] + 1, _t[3] + 1, _t[4] + 1,
                   min(1.0, _t[5] + 1), np.pi, np.pi / 2, np.pi, 2., 2., 4.])

_lp      = lambda th: model_likelihood(th, dict_data, NUM_VBIN, RZ_TOT, jnp.sqrt(S2))
_lp_vmap = jax.vmap(_lp)


def parallel_minimize(x0s, spread, n_iter, lo, hi, vmap_batch=VMAP_BATCH, seed=0):
    """A cooled random-walk hill climb, all particles evaluated in batched calls."""
    lo, hi = jnp.asarray(lo), jnp.asarray(hi)

    def ev(p):
        return jnp.concatenate([_lp_vmap(p[i:i + vmap_batch])
                                for i in range(0, p.shape[0], vmap_batch)])
    key = jax.random.PRNGKey(seed)
    pos = jnp.clip(jnp.asarray(x0s), lo, hi)
    val = ev(pos)
    sp  = jnp.asarray(spread)
    bar = tqdm(range(n_iter), desc='minimiser', unit='iter')
    for it in bar:
        key, k1 = jax.random.split(key)
        cand   = jnp.clip(pos + jax.random.normal(k1, pos.shape) * sp * (0.97 ** it), lo, hi)
        cv     = ev(cand)
        better = cv > val
        pos    = jnp.where(better[:, None], cand, pos)
        val    = jnp.where(better, cv, val)
        bar.set_postfix(best='%.2f' % float(jnp.max(val)),
                        moved='%d/%d' % (int(better.sum()), pos.shape[0]))
    return np.asarray(pos), np.asarray(val)


if RUN_MINIMISER:
    rng   = np.random.default_rng(0)
    start = _t[None, :] + OPT_SPREAD[None, :] * rng.standard_normal((N_PART, NDIM))
    t0    = time.time()
    pos, val = parallel_minimize(start, OPT_SPREAD, N_ITER, OPT_LO, OPT_HI)
    print('%d evaluations in %.0f s' % (N_PART * (N_ITER + 1), time.time() - t0))
    np.save(MINIMISER_POS, pos); np.save(MINIMISER_VAL, val)
    np.save(MINIMISER_RESULT, pos[int(np.argmax(val))])
else:
    pos = np.load(MINIMISER_POS); val = np.load(MINIMISER_VAL)

best = pos[int(np.argmax(val))]
print('best logL %.4f  (spread over the ensemble %.4f)' % (val.max(), float(np.std(val))))
print('%-26s %11s %11s %11s' % ('parameter', 'truth', 'best fit', 'offset'))
for j, n in enumerate(param_names):
    t = float(np.asarray(theta_true)[j])
    print('%-26s %11.4f %11.4f %+11.4f' % (n, t, best[j], best[j] - t))'''

C14 = r'''# The temperature $S^2$

Two models fitted to the same noise realisation of the data share most of that noise, so the scale of
a significant AIC difference is the paired scatter
$$\sigma_{\Delta\rm AIC}=\sigma_{\rm AIC}\sqrt{2(1-\rho)},$$
where $\sigma_{\rm AIC}$ is the scatter of one model's AIC over noise realisations and $\rho$ the
correlation between the two models. It is measured here between the five best minimiser models, each
refitted to the same 24 noise realisations, and the mean over the ten pairs is adopted as $S^2$.'''

C15 = r'''N_CAL  = 24                            # noise realisations per model
N_TOP  = 5                             # the best N_TOP distinct minimiser models: N_TOP(N_TOP-1)/2 pairs
ADOPT  = 'pairwise'                    # 'pairwise': S2 = the mean pairwise sigma_dAIC; 'gaussian': sqrt(2 N_kin)

_NROW = int(np.asarray(dict_data['XY_standard_normal']).shape[0]) - 1
assert N_CAL <= _NROW, 'only %d stored noise realisations' % _NROW


def _realisations(th):
    """(chi2_kin per noise realisation, m_eff_kin) of the model at th."""
    r = run_model(jnp.asarray(th), dict_data, NUM_VBIN, RZ_TOT, n_boot=N_CAL)
    return np.asarray(r['chi2_boot_kin'], float), float(r['m_eff_kin'])


# the best N_TOP distinct models of the minimiser ensemble
_val = np.asarray(val, float)
DAIC_TOP = []
for _k in np.argsort(_val)[::-1]:
    if np.all(np.isfinite(pos[_k])) and not any(np.allclose(pos[_k], pos[_j]) for _j in DAIC_TOP):
        DAIC_TOP.append(int(_k))
    if len(DAIC_TOP) == N_TOP:
        break
assert len(DAIC_TOP) >= 2, 'need two distinct minimiser models; the ensemble has %d' % len(DAIC_TOP)
spread = np.std(pos, axis=0) + 1e-6

t0 = time.time()
DAIC_AIC = {}
for _k in DAIC_TOP:
    _c2, _me = _realisations(pos[_k])
    _a = _c2 + 2.0 * _me
    if np.all(np.isfinite(_a)):
        DAIC_AIC[_k] = (_c2, _me, _a)
    else:
        print('   minimiser model %d: non-finite AIC in %d of %d realisations -- left out'
              % (_k, int(np.sum(~np.isfinite(_a))), N_CAL))
_ks = [k for k in DAIC_TOP if k in DAIC_AIC]
assert len(_ks) >= 2, 'fewer than two minimiser models gave a finite AIC'
print('%d models x %d realisations in %.0f s' % (len(DAIC_TOP), N_CAL, time.time() - t0))

c2A, meA, aA = DAIC_AIC[_ks[0]]
SIG_AIC = float(aA.std(ddof=1))
FLOOR   = float(np.sqrt(2.0 * c2A.mean()))
print('\nthe best model: sigma_AIC %.2f, Gaussian floor sqrt(2 chi2_kin) %.2f, ratio %.2f'
      % (SIG_AIC, FLOOR, SIG_AIC / FLOOR))

print('\n   %9s %8s %9s %10s %10s %10s %7s' % ('pair', 'sep', 'dlogL', 'dAIC', 'sig_dAIC', 'rho', 'ratio'))
DAIC_PAIRS = []
for _i in range(len(_ks)):
    for _j in range(_i + 1, len(_ks)):
        ki, kj = _ks[_i], _ks[_j]
        ai, aj = DAIC_AIC[ki][2], DAIC_AIC[kj][2]
        d   = float(ai.mean() - aj.mean())
        sd  = float((ai - aj).std(ddof=1))
        rho = float(np.corrcoef(ai, aj)[0, 1])
        sep = float(np.sqrt(np.mean(((pos[ki] - pos[kj]) / spread) ** 2)))
        DAIC_PAIRS.append((ki, kj, sep, float(_val[ki] - _val[kj]), d, sd, rho))
        print('   %4d-%-4d %8.3f %9.3f %+10.2f %10.2f %10.6f %7.3f'
              % (ki, kj, sep, _val[ki] - _val[kj], d, sd, rho, abs(d) / max(sd, 1e-12)))
DAIC_PAIRS = np.asarray(DAIC_PAIRS)
print('   sep: rms parameter difference in units of the ensemble spread')
S2_PAIRWISE = float(np.mean(DAIC_PAIRS[:, 5]))
print('\nmean pairwise sigma_dAIC = %.2f  (range %.2f-%.2f over %d pairs)'
      % (S2_PAIRWISE, DAIC_PAIRS[:, 5].min(), DAIC_PAIRS[:, 5].max(), len(DAIC_PAIRS)))
if ADOPT == 'pairwise' and np.isfinite(S2_PAIRWISE) and S2_PAIRWISE > 0:
    S2_ADOPTED = S2_PAIRWISE
else:
    S2_ADOPTED = S2
SIGMA_AMPLIFY = jnp.sqrt(S2_ADOPTED)
print('S2 for the chain: %.2f' % S2_ADOPTED)'''

C16 = r'''# MCMC

emcee with 32 walkers, evaluated in batched chunks on the GPU. The chain is saved at every step: with
`RESUME = True` an interrupted run continues where it stopped. A chain is only ever resumed at the
temperature it was started with.'''

C17 = r'''import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'emcee'], check=False)
import emcee, json

EMCEE_WALKERS = 32        # at least 2 x NDIM; a multiple of 4 x EMCEE_CHUNK
EMCEE_STEPS   = 700       # total chain length
EMCEE_CHUNK   = 8         # evaluations per batched call: lower it if the GPU runs out of memory
EMCEE_FILE    = os.path.join(path, 'example/emcee_%s.h5' % RUN_TAG)
OUTPUT_FILE   = os.path.join(path, 'example/emcee_results_%s.pkl' % RUN_TAG)
RESUME        = True      # True: continue the chain in EMCEE_FILE; False: start again (deletes it)

res = np.load(MINIMISER_RESULT)

# Uniform priors
BOUNDS_LO = jnp.array([res[0] - 3, 0.01, res[2] - 1, res[3] - 1,
                       res[4] - 1, max(0, res[5] - 1),
                       0., 0., 0., -2., 0., -1.])
BOUNDS_HI = jnp.array([res[0] + 3, 0.99, res[2] + 1, res[3] + 1,
                       res[4] + 1, min(1, res[5] + 1),
                       float(jnp.pi), float(jnp.pi / 2), float(jnp.pi), 2., 2., 4.])


def logdensity_fn(theta):
    in_bounds = jnp.all((theta >= BOUNDS_LO) & (theta <= BOUNDS_HI))
    log_vol   = jnp.sum(jnp.log(BOUNDS_HI - BOUNDS_LO))
    logprior  = jnp.where(in_bounds, -log_vol, -jnp.inf)
    ll = model_likelihood(theta, dict_data, NUM_VBIN, RZ_TOT, sigma_amplify=SIGMA_AMPLIFY)
    ll = jnp.where(jnp.isfinite(ll), ll, -1e30)
    return logprior + ll


_lik = jax.jit(jax.vmap(logdensity_fn))


def log_prob_vec(P):
    """Log-probabilities of the walkers P (n, NDIM), in batches of EMCEE_CHUNK."""
    P = np.atleast_2d(np.asarray(P, dtype=np.float32))
    out = np.empty(P.shape[0], dtype=np.float64)
    for a in range(0, P.shape[0], EMCEE_CHUNK):
        blk = P[a:a + EMCEE_CHUNK]
        n = blk.shape[0]
        if n < EMCEE_CHUNK:
            blk = np.concatenate([blk, np.repeat(blk[-1:], EMCEE_CHUNK - n, axis=0)])
        out[a:a + n] = np.asarray(_lik(jnp.asarray(blk)), dtype=np.float64)[:n]
    return np.where(np.isfinite(out) & (out > -1e29), out, -np.inf)


_lo, _hi = np.asarray(BOUNDS_LO, float), np.asarray(BOUNDS_HI, float)
_moves   = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
_backend = emcee.backends.HDFBackend(EMCEE_FILE)


def _stored_steps(b):
    try:
        return b.iteration
    except (OSError, KeyError):
        return 0


if RESUME and _stored_steps(_backend) > 0:
    _done = _backend.iteration
    EMCEE_WALKERS = _backend.shape[0]
    _p0 = _backend.get_last_sample()
    _s2file = EMCEE_FILE + '.S2.json'
    assert os.path.isfile(_s2file), (
        'no record of the S2 this chain was run at (%s): set RESUME = False to start a fresh chain.' % _s2file)
    _s2_run = float(json.load(open(_s2file))['S2'])
    assert abs(_s2_run / float(S2_ADOPTED) - 1.0) < 1e-6, (
        'this chain was run at S2 = %.4f, but the sigma_dAIC cell now gives S2 = %.4f. A different temperature is a '
        'different posterior: set RESUME = False (or a new RUN_TAG) to start a fresh chain.'
        % (_s2_run, float(S2_ADOPTED)))
    print('resuming: %d steps stored (%d walkers), continuing to %d' % (_done, EMCEE_WALKERS, EMCEE_STEPS))
else:
    _done = 0
    # walkers in a ball around the minimiser result, reflected off the prior bounds
    EMCEE_BALL = np.array([0.05, 0.03, 0.02, 0.02, 0.02, 0.02,
                           0.02, 0.02, 0.10, 0.05, 0.10, 0.30])
    _start = np.asarray(res, dtype=np.float64)
    _eps = 1e-4 * (_hi - _lo)
    _oob = np.where((_start <= _lo) | (_start >= _hi))[0]
    assert _oob.size == 0, 'the start point is outside the prior in ' + ', '.join(param_names[k] for k in _oob)

    def _reflect(x, lo, hi):
        w = hi - lo
        y = np.mod(x - lo, 2.0 * w)
        return lo + np.where(y > w, 2.0 * w - y, y)

    _rng = np.random.default_rng(0)
    _p0  = np.clip(_reflect(_start[None, :] + EMCEE_BALL[None, :]
                            * _rng.standard_normal((EMCEE_WALKERS, NDIM)), _lo, _hi),
                   _lo + _eps, _hi - _eps)
    _chk = log_prob_vec(_p0)
    for _try in range(1, 21):          # re-draw any walker whose model fails, from a shrinking ball
        _bad = ~np.isfinite(_chk)
        if not _bad.any():
            break
        _cand = np.clip(_reflect(_start[None, :] + (0.5 ** _try * EMCEE_BALL)[None, :]
                                 * _rng.standard_normal((int(_bad.sum()), NDIM)), _lo, _hi),
                        _lo + _eps, _hi - _eps)
        _p0[_bad] = _cand
        _chk[_bad] = log_prob_vec(_cand)
    assert np.isfinite(_chk).all(), 'walkers still failing after 20 re-draws'
    print('initial ensemble: %d walkers, logP %.2f .. %.2f' % (EMCEE_WALKERS, _chk.min(), _chk.max()))
    _backend.reset(EMCEE_WALKERS, NDIM)
    json.dump({'S2': float(S2_ADOPTED)}, open(EMCEE_FILE + '.S2.json', 'w'))

_sampler = emcee.EnsembleSampler(EMCEE_WALKERS, NDIM, log_prob_vec,
                                 vectorize=True, moves=_moves, backend=_backend)

t0 = time.time()
_todo = max(0, EMCEE_STEPS - _done)
_pbar = tqdm(initial=_done, total=EMCEE_STEPS)
for _ in (_sampler.sample(_p0, iterations=_todo, progress=False) if _todo else []):
    _pbar.update(1)
    if _sampler.iteration % 100:
        continue
    try:
        _tau = _sampler.get_autocorr_time(tol=0)
        _msg = 'tau %.0f-%.0f' % (np.nanmin(_tau), np.nanmax(_tau))
    except Exception:
        _msg = 'tau not yet estimable'
    tqdm.write('  step %5d | acceptance %.3f | logP max %.2f | %s'
               % (_sampler.iteration, np.mean(_sampler.acceptance_fraction),
                  np.max(_sampler.get_log_prob()[-1]), _msg))
_pbar.close()
print('done in %.0f s' % (time.time() - t0))

_tau = _sampler.get_autocorr_time(tol=0)
_tau_ok = bool(np.all(np.isfinite(_tau)))
BURNIN = int(3 * np.nanmax(_tau)) if _tau_ok else max(1, _sampler.iteration // 5)
BURNIN = min(BURNIN, _sampler.iteration - 1)
_thin  = max(1, int(0.5 * np.nanmin(_tau))) if _tau_ok else 1
chain   = _sampler.get_chain()
logprob = _sampler.get_log_prob()
flat_samples = _sampler.get_chain(discard=BURNIN, thin=_thin, flat=True)
print('autocorrelation time %.0f-%.0f steps | burn-in %d | %d samples | acceptance %.3f'
      % (np.nanmin(_tau), np.nanmax(_tau), BURNIN, len(flat_samples), np.mean(_sampler.acceptance_fraction)))

pickle.dump({'chain': chain, 'logprob': logprob, 'flat_samples': flat_samples,
             'param_names': param_names, 'tau': _tau, 'burnin': BURNIN, 'thin': _thin,
             'acceptance': _sampler.acceptance_fraction, 'S2': float(S2_ADOPTED)}, open(OUTPUT_FILE, 'wb'))
print('saved -> %s' % OUTPUT_FILE)'''

C18 = r'''flat = chain[BURNIN:].reshape(-1, NDIM)
truths = list(np.asarray(theta_true))
truths[J_LAM] = None          # lambda is a setting of the fit: it has no true value

fig = corner.corner(flat, labels=param_names, truths=truths, truth_color='tab:red',
                    quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3f',
                    title_kwargs={'fontsize': 8}, label_kwargs={'fontsize': 8})
fig.suptitle('posterior (black) and the generating parameters (red), $S^2$ = %.2f' % S2_ADOPTED, fontsize=13)
plt.show()

print('%-26s %10s %10s %10s %8s' % ('parameter', 'truth', 'median', '+/-', 'pull'))
for j, n in enumerate(param_names):
    q16, q50, q84 = np.percentile(flat[:, j], [16, 50, 84])
    s = 0.5 * (q84 - q16)
    if j == J_LAM:
        print('%-26s %10s %10.4f %10.4f %8s' % (n, '--', q50, s, '--'))
    else:
        t = float(np.asarray(theta_true)[j])
        print('%-26s %10.4f %10.4f %10.4f %8.2f' % (n, t, q50, s, (q50 - t) / s if s > 0 else np.nan))
_q = np.percentile(10 ** flat[:, param_names.index('log_Omega')] * KPCGYR_TO_KMS, [16, 50, 84])
print('\nOmega = %.2f +%.2f / -%.2f km/s/kpc' % (_q[1], _q[2] - _q[1], _q[1] - _q[0]))'''

CELLS = [('markdown', C0), ('markdown', C1), ('code', C2), ('markdown', C3), ('code', C4),
         ('markdown', C5), ('code', C6), ('markdown', C7), ('code', C8), ('markdown', C9),
         ('code', C10), ('markdown', C_SCAN_MD), ('code', C_SCAN), ('markdown', C11), ('code', C_TIME),
         ('markdown', C12), ('code', C13), ('markdown', C14),
         ('code', C15), ('markdown', C16), ('code', C17), ('code', C18)]
assert len(CELLS) == 22

cells = []
for t, s in CELLS:
    lines = s.split('\n')
    c = {'cell_type': t, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
    if t == 'code':
        c['execution_count'] = None
        c['outputs'] = []
    cells.append(c)
nb = {'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(OUT, 'w'), indent=1)
print('wrote %s (22 cells, RUN_TAG aic_exp_demo)' % OUT)
