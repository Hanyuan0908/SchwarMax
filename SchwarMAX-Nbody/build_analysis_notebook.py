#!/usr/bin/env python
"""Build example_analysis_aic.ipynb: the analysis companion of example_schwarmax_aic.ipynb.

Cell for cell the structure of example/example_analysis.ipynb -- imports, model, parameter convention,
paths, data; 1. corner plot; 2. data vs model (5x3 panel); 3. rotation curve and dark-matter mass;
4. orbital structure (circularity) -- with the AIC pipeline's model and posterior, plus one cell for
the bar strength A2/A0.  The model is the demonstration notebook's own (its cells are executed), so
the analysis cannot drift from the fit.

The best-fit forward model and the orbit samples of section 4 are cached in example/ and re-used when
the cache matches the parameters; otherwise the notebook computes them.

    python build_analysis_notebook.py
    jupyter nbconvert --to notebook --execute --inplace example_analysis_aic.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'example_analysis_aic.ipynb')

CELLS = []
md = lambda s: CELLS.append(('markdown', s))
code = lambda s: CELLS.append(('code', s))

md(r'''# SchwarMAX — analysing an MCMC run of the AIC pipeline

This notebook walks through everything you do **after** the MCMC run of `example_schwarmax_aic.ipynb`
has finished:

1. **Posterior corner plot**
2. **Data vs model** — compare the best-fit forward model to the IFU
   maps (Σ\_★, V_los, σ_v, h₃, h₄)
3. **Rotation curve + DM enclosed mass** — recover v_c(R) and the dark
   matter mass profile from the posterior, and compare to the N-body
   ground truth; and the bar strength A₂/A₀(R).
4. **Orbital structure** — sample orbits from the best-fit model and
   compare their circularity distribution P(λ_z | R) to the N-body one.''')

md(r'''## Imports

Imports, file paths, the forward-model definition (density + potential),
and a couple of helpers that turn a 12-D parameter vector into the dicts
that `SchwarMAX` expects.''')

code(r'''# --- standard libs ---
import os, sys, json, time
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from tqdm import tqdm
import emcee

# --- SchwarMAX (run this notebook from SchwarMAX-Nbody/) ---
PKG_DIR = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)
path = PKG_DIR + '/'

from utils import (
    load_data_bootstrap, logMenc_logc_to_logM_logRs,
    build_Lcirc_of_E, makeRotationMatrix,
)
from model import build_model_acc_meff_fourier
from orbit_traj import get_model_with_orbit_acc_fourier_dopri5, sample_orbit_particles
from potentials import NFW_potential, T3_density, T3_potential, V4_density, V4_potential
from CylindricalSpline import get_phi_m, evaluate_phi, evaluate_phi_axisymmetric, get_acc
from constants import KPCGYR_TO_KMS, EPSILON
KPCGYR_TO_KMS = float(KPCGYR_TO_KMS)

# --- plot defaults ---
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12

print('SchwarMAX loaded from', PKG_DIR)
print('JAX devices:', jax.devices())''')

code(r'''# --- the forward model: density, potential and acceleration of example_schwarmax_aic.ipynb ---
# (exponential disc with a cylindrical-spline potential, T3 bar, V4 bulge; the NFW halo is added in run_model)
DEMO = os.path.join(PKG_DIR, 'SchwarMAX-Nbody', 'example_schwarmax_aic.ipynb')
_demo = [''.join(c['source']) for c in json.load(open(DEMO))['cells']]
exec(_demo[4])            # rho_expdisc, disc_spline, make_model_funcs''')

code(r'''# --- parameter convention (12-D, as in example_schwarmax_aic.ipynb) ---
PARAM_NAMES_RAW = [
    'logM_10kpc', 'f_bar', 'logC_halo', 'logRd_disk', 'loghz_disk', 'logL_bar',
    'alpha', 'beta', 'gamma',
    'log_mass_to_light_ratio', 'log_Omega', 'log10_lambda',
]
PARAM_NAMES_PLOT = [
    r'$\log M_{\rm DM, <10}$', r'$f_{\rm bar}$', r'$\log c_{\rm halo}$', r'$\log R_{d}$',
    r'$\log h_{z}$', r'$\log L_{\rm bar}$',
    r'$\alpha$ (deg)', r'$\beta$ (deg)', r'$\gamma$ (deg)',
    r'$\log_{10}\Upsilon$', r'$\Omega$ (km/s/kpc)', r'$\log_{10}\lambda$',
]

# --- ground truth: the mock's generating parameters (example_schwarmax_aic.ipynb) ---
exec(_demo[10][:_demo[10].index('theta_true')])          # ground_truth, _Md, _Mb
# Vector in PLOT units (rad->deg, log(Omega)->Omega); lambda is a setting of the fit, with no truth
GROUND_TRUTH = np.array(list(ground_truth) + [np.nan], dtype=float)
GROUND_TRUTH[6:9] = np.degrees(GROUND_TRUTH[6:9])
GROUND_TRUTH[10] = 10 ** GROUND_TRUTH[10] * KPCGYR_TO_KMS


def unpack_params(theta):
    """12-D vector (raw MCMC units, angles in rad) -> halo/baryon dicts.  The disc and bar masses
    follow from M/L and the light in the IFU field (stellar_masses, cell 6)."""
    th = [float(x) for x in theta]
    logM_halo, logRs_halo = logMenc_logc_to_logM_logRs(
        th[0], th[2], r_enc=10.0, Delta=200., rho_crit=277.54)
    Rd, hz, L_bar = 10.0 ** th[3], 10.0 ** th[4], 10.0 ** th[5]
    alpha, beta, gamma = (np.degrees(th[k]) for k in (6, 7, 8))
    logM_disc, logM_bar, _, _ = [float(v) for v in stellar_masses(
        th[1], th[9], Rd, hz, L_bar, L_bar / 5.0, hz, alpha, beta, gamma)]
    params_halo_pot = dict(
        logM=float(logM_halo), Rs=10.0 ** float(logRs_halo),
        a=1.0, b=1.0, c=1.0,
        x_origin=0.0, y_origin=0.0, z_origin=0.0,
        dirx=0.0, diry=0.0, dirz=1.0,
    )
    params_baryon_rho = dict(
        logM_disc=logM_disc, Rd_disc=Rd, hz_disc=hz,
        logM_bar=logM_bar, L_bar=L_bar, a_bar=L_bar / 5.0, b_bar=hz,
        mass_to_light_ratio=10.0 ** th[9],
        Omega_bar=10.0 ** th[10],
        x_origin=0.0, y_origin=0.0, z_origin=0.0,
        dirx=0.0, diry=0.0, dirz=1.0,
        alpha=alpha, beta=beta, gamma=gamma,           # degrees
    )
    return params_halo_pot, params_baryon_rho''')

code(r'''# --- file paths ---
EXAMPLE_DIR    = os.path.join(PKG_DIR, 'example')
CHAIN_FILE     = os.path.join(EXAMPLE_DIR, 'emcee_aic_exp_field_den3_dp5_nsub2.h5')
DATA_GH        = 'mock_Nbody_galaxy_beta65_gamma45_D50_GH.pkl'    # V, sigma in the model's Gauss-Hermite basis
NBODY_DIR      = os.path.join(EXAMPLE_DIR, 'Bar_model_TG21', 'model')
NBODY_SNAPSHOT = os.path.join(NBODY_DIR, 't_t0_7')
NBODY_POT_INI  = os.path.join(NBODY_DIR, 't_t0_7.ini')
RUN = os.path.basename(CHAIN_FILE)[len('emcee_'):-len('.h5')]

# --- load the chain (emcee HDF5 backend) ---
backend = emcee.backends.HDFBackend(CHAIN_FILE, read_only=True)
all_samples = backend.get_chain()             # (steps, chains, ndim)
all_logprob = backend.get_log_prob()
tau = backend.get_autocorr_time(tol=0)
BURNIN = int(3 * np.nanmax(tau))              # 3 autocorrelation times

print(f'Chain shape: {all_samples.shape}  (steps, chains, ndim)')
print(f'Autocorrelation time {np.nanmin(tau):.0f}-{np.nanmax(tau):.0f} steps -> burn-in {BURNIN}')
print(f'Last-step logP: max={all_logprob[-1].max():.2f}, '
      f'min={all_logprob[-1].min():.2f}')''')

code(r'''# --- load the mock data once, and the parts of the forward model that depend on it ---
exec(_demo[6])            # dict_data: 7500 orbits; velocities mirrored to the library's sense of rotation
exec(_demo[8])            # the stellar-mass normalisation and run_model
print(f"Voronoi bins: {dict_data['total_bins']}")
print(f"IC particles: {dict_data['w0'].shape[0]}")''')

md(r'''## 1. Posterior corner plot

We filter the chains to drop any that didn't converge (last-step
logP < max − 1000), discard the burn-in (three autocorrelation times),
and convert angles to degrees and `log Ω` to `Ω` in km/s/kpc before
calling `corner.corner`.''')

code(r'''import corner

DISCARD_CORNER = BURNIN
THIN_CORNER    = 1
FILTER_LOGP_GAP = 1000.0   # keep chains within this of best last-step logP

n_steps, n_chains, ndim = all_samples.shape

# Filter divergent chains
last_lp = all_logprob[-1, :]
keep = last_lp > (last_lp.max() - FILTER_LOGP_GAP)
posterior = all_samples[:, keep, :].copy()
logprob   = all_logprob[:, keep].copy()
print(f'Kept {keep.sum()}/{n_chains} chains')

# Unit conversion to PLOT units: angles in slots 6,7,8 are RAD; log(Omega) in slot 10 -> Omega in km/s/kpc
posterior_plot = posterior.copy()
posterior_plot[..., 6:9] = posterior_plot[..., 6:9] * 180/np.pi
posterior_plot[..., 10]  = 10**posterior_plot[..., 10] * KPCGYR_TO_KMS

flat_samples = posterior_plot[DISCARD_CORNER::THIN_CORNER, :, :].reshape(-1, ndim)
print(f'Flat sample shape after discard+thin: {flat_samples.shape}')

# Best fit (in PLOT units)
flat_lp = logprob[DISCARD_CORNER::THIN_CORNER, :].reshape(-1)
best_idx = int(np.argmax(flat_lp))
best_param_plot = flat_samples[best_idx]
best_logP = float(flat_lp[best_idx])

print(f'\nBest log-posterior: {best_logP:.3f}')
print(f"{'Parameter':>24s} {'best-fit':>10s} {'truth':>10s} {'median':>10s}")
for i, name in enumerate(PARAM_NAMES_RAW):
    print(f"{name:>24s} {best_param_plot[i]:10.4f} {GROUND_TRUTH[i]:10.4f} "
          f"{np.median(flat_samples[:, i]):10.4f}")''')

code(r'''# Plot
fig = plt.figure(figsize=(2.5*ndim, 2.5*ndim))

# Percentile ranges padded to include the truth
ranges = []
for i in range(ndim):
    lo, hi = flat_samples[:, i].min(), flat_samples[:, i].max()
    if np.isfinite(GROUND_TRUTH[i]):
        lo, hi = min(lo, GROUND_TRUTH[i] - 0.02), max(hi, GROUND_TRUTH[i] + 0.02)
    ranges.append((lo, hi))

corner.corner(
    flat_samples,
    range=ranges,
    labels=PARAM_NAMES_PLOT,
    truths=[t if np.isfinite(t) else None for t in GROUND_TRUTH],
    show_titles=True,
    title_fmt='.2f',
    title_kwargs={'fontsize': 14},
    label_kwargs={'fontsize': 16},
    color='black',
    truth_color='red',
    smooth=1.2,
    quantiles=[0.16, 0.5, 0.84],
    fig=fig,
    plot_datapoints=False,
    fill_contours=True,
    plot_density=False,
    bins=30,
    hist_kwargs={'density': True, 'lw': 2},
)
for ax in fig.get_axes():
    ax.tick_params(axis='both', which='major', labelsize=11)

plt.show()''')

md(r'''## 2. Data vs Model

We pick the maximum-a-posteriori parameter vector from the chain
(after the burn-in), evaluate the forward model with `run_model`, then
compare the model maps to the IFU data in the **disc-aligned frame** —
each Voronoi pixel is rotated in the figure so that the projected
disc's line of nodes lies along the horizontal axis.

Per-channel \chi^2 stamps quantify the goodness of fit on each map.''')

code(r'''# --- pick best-fit parameters (after the burn-in, no extra logP filter) ---
DISCARD_FIT = BURNIN
samp2 = all_samples[DISCARD_FIT:, :, :]
lp2   = all_logprob[DISCARD_FIT:, :]
flat2 = samp2.reshape(-1, samp2.shape[-1])
flat2_lp = lp2.reshape(-1)
best_idx2 = int(np.argmax(flat2_lp))
best_theta2 = flat2[best_idx2]
print(f'Best logP (DISCARD={DISCARD_FIT}): {float(flat2_lp[best_idx2]):.3f}')
print('Best theta:', np.round(best_theta2, 4))

params_halo_pot, params_baryon_rho = unpack_params(best_theta2)
print('\nHalo dict:',   {k: round(v,3) if isinstance(v,float) else v
                          for k,v in params_halo_pot.items()})
print('Baryon dict:', {k: (round(v,4) if isinstance(v,float) else v)
                       for k,v in params_baryon_rho.items()})''')

code(r'''# --- run the forward model on the best-fit theta (or load it, if this fit was run before) ---
CACHE = os.path.join(EXAMPLE_DIR, 'datavsmodel_bestfit_%s.npz' % RUN)
if os.path.isfile(CACHE) and np.allclose(np.load(CACHE)['theta'], best_theta2):
    _c = np.load(CACHE)
    MOD = {k: _c['m_' + k] for k in ('Sigma', 'V', 'sigma', 'h1', 'h2', 'h3', 'h4')}
    print('Model maps loaded from', os.path.basename(CACHE))
else:
    print('Running run_model -- this triggers a JIT compile + orbit integration...')
    t0 = time.time()
    model_dict = run_model(jnp.asarray(best_theta2), dict_data, NUM_VBIN, RZ_TOT)
    # Unperturbed slice (row 0 has bootstrap-noise = 0)
    MOD = {'Sigma': np.asarray(model_dict['surface_density'][0]), 'V': np.asarray(model_dict['V'][0]),
           'sigma': np.asarray(model_dict['sigma'][0])}
    MOD.update({'h%d' % k: np.asarray(model_dict['h%d' % k][0]) for k in (1, 2, 3, 4)})
    print(f'  done in {time.time()-t0:.1f} s')
    np.savez(CACHE, theta=best_theta2, **{'m_' + k: v for k, v in MOD.items()})

# The fit mirrored the line-of-sight velocities (cell 6); show everything in the mock's own sense
SGN = -1.0 if FLIP_HANDEDNESS else 1.0
density_model = MOD['Sigma']
V_model       = SGN * MOD['V']
sigma_model   = MOD['sigma']
h1_model      = SGN * MOD['h1']
h2_model      = MOD['h2']
h3_model      = SGN * MOD['h3']
h4_model      = MOD['h4']

# Data vectors (V and sigma in the model's Gauss-Hermite basis; they are not fitted)
_gh = load_data_bootstrap(path, '/example/' + DATA_GH, n_samples=100)
y_xy  = np.asarray(dict_data['XY_density_data']);  sig_xy = np.asarray(dict_data['XY_density_data'] * 0.01)
y_V   = np.asarray(_gh['V_data']);                 sig_V  = 5.0
y_sig = np.asarray(_gh['sigma_data']);             sig_s  = 5.0
y_h1  = SGN * np.asarray(dict_data['h1_data']);    sig_h1 = np.asarray(dict_data['h1_data_err'])
y_h2  = np.asarray(dict_data['h2_data']);          sig_h2 = np.asarray(dict_data['h2_data_err'])
y_h3  = SGN * np.asarray(dict_data['h3_data']);    sig_h3 = np.asarray(dict_data['h3_data_err'])
y_h4  = np.asarray(dict_data['h4_data']);          sig_h4 = np.asarray(dict_data['h4_data_err'])

def _chi2(d, m, e): return float(np.sum(((d - m) / (e + 1e-12))**2))

chi2_dict = {
    'Sigma': _chi2(y_xy,  density_model, sig_xy),
    'V':     _chi2(y_V,   V_model,       sig_V),
    'sigma': _chi2(y_sig, sigma_model,   sig_s),
    'h1':    _chi2(y_h1,  h1_model,      sig_h1),
    'h2':    _chi2(y_h2,  h2_model,      sig_h2),
    'h3':    _chi2(y_h3,  h3_model,      sig_h3),
    'h4':    _chi2(y_h4,  h4_model,      sig_h4),
}
print('\nPer-channel chi^2 (sum over {} bins):'.format(len(y_xy)))
for k, v in chi2_dict.items():
    print(f'  {k:6s}: {v:10.2f}')''')

code(r'''# --- helpers to render in the disc-aligned frame ---
import scipy.ndimage
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
import matplotlib.gridspec as gridspec

try:
    import cmasher as cmr
    cmap_Sigma = cmr.sepia
    cmap_V     = cmr.iceburn
    cmap_sig   = cmr.amber
except ImportError:
    cmap_Sigma = 'magma'
    cmap_V     = 'RdBu_r'
    cmap_sig   = 'inferno'

import agama
from astropy.constants import G
import astropy.units as u

ALPHA_SIGN = +1.0
CONTOUR_HALF_X_KPC = 14.0
CONTOUR_HALF_Y_KPC = 14.0
CONTOUR_NBIN = 200
CONTOUR_SIGMA = 1.0

def _Rz(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
def _Rx(t):
    c, s = np.cos(t), np.sin(t); return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
def make_rotation_matrix_deg(alpha, beta, gamma):
    a, b, g = np.radians(alpha), np.radians(beta), np.radians(gamma)
    return (_Rz(g) @ _Rx(b) @ _Rz(a)).T

def rot2d(angle_deg):
    a = np.radians(angle_deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])

def bar_angle_bar_strength(x, y, R_annulus=np.arange(1, 5, 0.25)):
    R = np.sqrt(x*x + y*y); phi = np.arctan2(y, x)
    angles = []
    for i in range(len(R_annulus) - 1):
        sel = (R > R_annulus[i]) & (R < R_annulus[i+1])
        if sel.sum() == 0: angles.append(0.0); continue
        A2 = np.sum(np.cos(2*phi[sel])) / sel.sum()
        B2 = np.sum(np.sin(2*phi[sel])) / sel.sum()
        angles.append(0.5 * np.arctan2(B2, A2))
    return 0.5 * (R_annulus[:-1] + R_annulus[1:]), np.array(angles)

def prepare_nbody(snap):
    """Load N-body snapshot, centre on disc COM, flip x convention, bar-align."""
    agama.setUnits(length=1, velocity=1, mass=1)
    mass_unit = 1 / ((G * u.Msun).to(u.kpc * (u.km / u.s)**2))
    w0, mass = agama.readSnapshot(snap)
    mass = mass * mass_unit.value
    mask = (mass != np.unique(mass)[-1])
    for r_ap in [10.0, 5.0, 3.0, 2.0]:
        R = np.sqrt(w0[:, 0]**2 + w0[:, 1]**2)
        mc = mask & (R < r_ap)
        m_c = mass[mc]
        for col in range(6):
            w0[:, col] -= np.sum(w0[mc, col] * m_c) / np.sum(m_c)
    w0   = w0[mask]; mass = mass[mask]
    w0[:, 0] = -w0[:, 0]; w0[:, 3] = -w0[:, 3]
    R_mid, bar_angles = bar_angle_bar_strength(w0[:, 0], w0[:, 1])
    bar_angle = float(np.mean(bar_angles[R_mid < 4]))
    c, s = np.cos(-bar_angle), np.sin(-bar_angle)
    x, y, z, vx, vy, vz = w0.T
    w0 = np.array([x*c - y*s, x*s + y*c, z,
                   vx*c - vy*s, vx*s + vy*c, vz]).T
    return w0, mass

def build_pixel_polygons(X_pix, Y_pix, dX_sky, dY_sky, R2):
    corner_offsets_sky = 0.5 * np.array([[-dX_sky, -dY_sky],[+dX_sky, -dY_sky],
                                         [+dX_sky, +dY_sky],[-dX_sky, +dY_sky]])
    corner_offsets_fig = (R2 @ corner_offsets_sky.T).T
    polys = np.empty((X_pix.size, 4, 2))
    polys[:, :, 0] = X_pix[:, None] + corner_offsets_fig[None, :, 0]
    polys[:, :, 1] = Y_pix[:, None] + corner_offsets_fig[None, :, 1]
    return polys

def build_contour(w0_intrinsic, mass, alpha, beta, gamma, R2):
    Rproj = make_rotation_matrix_deg(alpha, beta, gamma)
    xyz_sky = (Rproj @ w0_intrinsic[:, :3].T).T
    xy_fig  = (R2 @ xyz_sky[:, :2].T).T
    H, xe, ye = np.histogram2d(
        xy_fig[:, 0], xy_fig[:, 1], bins=CONTOUR_NBIN,
        range=[(-CONTOUR_HALF_X_KPC, CONTOUR_HALF_X_KPC),
               (-CONTOUR_HALF_Y_KPC, CONTOUR_HALF_Y_KPC)],
        weights=mass,
    )
    H = scipy.ndimage.gaussian_filter(H, sigma=CONTOUR_SIGMA)
    H = np.maximum(H, 1e-30)
    log10H = np.log10(H)
    Hmax = H.max()
    levels = np.linspace(np.log10(Hmax) - 2.6, np.log10(Hmax) - 0.2, 6).tolist()
    return 0.5*(xe[1:]+xe[:-1]), 0.5*(ye[1:]+ye[:-1]), log10H, levels''')

code(r'''# --- disc-aligned coordinates derived from the best-fit alpha/beta/gamma ---
alpha_rad_fit = float(best_theta2[6])
beta_rad_fit  = float(best_theta2[7])
gamma_rad_fit = float(best_theta2[8])
alpha_deg_fit = alpha_rad_fit * 180/np.pi
beta_deg_fit  = beta_rad_fit  * 180/np.pi
gamma_deg_fit = gamma_rad_fit * 180/np.pi

angle_align = ALPHA_SIGN * alpha_deg_fit
R2 = rot2d(angle_align)
print(f'In-plane rotation applied: {angle_align:.2f} deg')

bin_mapping = np.asarray(dict_data['bin_mapping'])[:-1]   # drop sentinel
X_reg = np.asarray(dict_data['X_regular_grid'])
Y_reg = np.asarray(dict_data['Y_regular_grid'])
def to_pix(per_bin):
    return per_bin[bin_mapping]

xy_sky = np.stack([X_reg, Y_reg], axis=0)
xy_fig = R2 @ xy_sky
X_pix, Y_pix = xy_fig[0], xy_fig[1]

X_min, X_max = float(dict_data['X_minmax'][0]), float(dict_data['X_minmax'][1])
Y_min, Y_max = float(dict_data['Y_minmax'][0]), float(dict_data['Y_minmax'][1])
nX, nY = int(dict_data['nX_nY'][0]), int(dict_data['nX_nY'][1])
dX_sky = (X_max - X_min) / nX
dY_sky = (Y_max - Y_min) / nY
pix_polys = build_pixel_polygons(X_pix, Y_pix, dX_sky, dY_sky, R2)

corners_sky = np.array([[X_min, Y_min], [X_max, Y_min],
                        [X_max, Y_max], [X_min, Y_max],
                        [X_min, Y_min]]).T
corners_fig = R2 @ corners_sky

# Load N-body for contour overlay
print('Loading N-body snapshot for contour overlay...')
w0_nb, mass_nb = prepare_nbody(NBODY_SNAPSHOT)
contour = build_contour(w0_nb, mass_nb, alpha_deg_fit, beta_deg_fit, gamma_deg_fit, R2)
print(f'  N-body disc particles: {w0_nb.shape[0]}')''')

code(r'''# --- 5x3 panel: rows (Sigma, V, sigma, h3, h4) x cols (Model, Data, Residual) ---
xlim = (-7.5, 7.5); ylim = (-5.5, 5.5)

panels = [
    (r'$\Sigma_*$ [M$_\odot$/pc$^2$]', y_xy,  density_model, cmap_Sigma, None,   1e1, 1e4,  0.30, chi2_dict['Sigma']),
    (r'$V_{\rm los}$ [km/s]',           y_V,   V_model,       cmap_V,     5.0,   -200, 200,  5.0,  chi2_dict['V']),
    (r'$\sigma_v$ [km/s]',              y_sig, sigma_model,   cmap_sig,   5.0,    20, 200,  5.0,  chi2_dict['sigma']),
    (r'$h_3$',                           y_h3,  h3_model,      cmap_V,     sig_h3,-0.2, 0.2,  5.0,  chi2_dict['h3']),
    (r'$h_4$',                           y_h4,  h4_model,      cmap_V,     sig_h4,-0.2, 0.2,  5.0,  chi2_dict['h4']),
]
n_rows = len(panels)
panel_h = (ylim[1] - ylim[0])
panel_w = (xlim[1] - xlim[0])
asp = panel_h / panel_w

fig_w = 12.0
panel_axis_w = (fig_w * 0.88) / (3.0 + 2 * 0.05 + 0.18)
fig_h = panel_axis_w * asp * n_rows / 0.92
fig = plt.figure(figsize=(fig_w, fig_h))
gs = gridspec.GridSpec(
    n_rows, 6, width_ratios=[1, 1, 0.05, 0.32, 1, 0.05],
    hspace=0.0, wspace=0.05,
    left=0.06, right=0.96, top=0.96, bottom=0.05,
)

def _make_pc(vals_pix, cmap, vmin, vmax, log_norm=False):
    if log_norm:
        pc = PolyCollection(pix_polys, array=vals_pix, cmap=cmap,
                            edgecolors='face', linewidths=0.5,
                            antialiased=True, rasterized=True,
                            norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        pc = PolyCollection(pix_polys, array=vals_pix, cmap=cmap,
                            edgecolors='face', linewidths=0.5,
                            antialiased=True, rasterized=True)
        pc.set_clim(vmin, vmax)
    return pc

def _draw_contour(ax):
    xm, ym, log10H, levels = contour
    ax.contour(xm, ym, log10H.T, levels=levels,
               colors='dimgrey', linewidths=1, alpha=0.75)

def _style_axes(ax, is_last_row, is_first_col):
    ax.set_xlim(xlim[1], xlim[0]); ax.set_ylim(ylim); ax.set_aspect('equal')
    if is_last_row:
        ax.set_xlabel('X [kpc]', fontsize=14)
    else:
        ax.set_xticklabels([])
    if is_first_col:
        ax.set_ylabel('Y [kpc]', fontsize=14)
    else:
        ax.set_yticklabels([])

for i, (label, data_b, model_b, cmap, err_b, vmin, vmax, res_scale, chi2_val) in enumerate(panels):
    data_pix  = to_pix(np.asarray(data_b))
    model_pix = to_pix(np.asarray(model_b))
    if err_b is None:
        res = (data_pix - model_pix) / np.maximum(np.abs(data_pix), 1e-12)
        res_label = r'$\frac{\Sigma_{\rm data} - \Sigma_{\rm model}}{\Sigma_{\rm data}}$'
    elif np.isscalar(err_b):
        res = (data_pix - model_pix) / err_b
        res_label = 'difference / error'
    else:
        res = (data_pix - model_pix) / (to_pix(np.asarray(err_b)) + 1e-12)
        res_label = 'difference / error'

    is_log = (i == 0); is_last = (i == n_rows - 1)
    ax_M  = fig.add_subplot(gs[i, 0]); ax_D = fig.add_subplot(gs[i, 1])
    cax_M = fig.add_subplot(gs[i, 2])
    ax_R  = fig.add_subplot(gs[i, 4]); cax_R = fig.add_subplot(gs[i, 5])

    pc_M = _make_pc(model_pix, cmap, vmin, vmax, log_norm=is_log)
    pc_D = _make_pc(data_pix,  cmap, vmin, vmax, log_norm=is_log)
    ax_M.add_collection(pc_M); ax_D.add_collection(pc_D)
    cb = fig.colorbar(pc_D, cax=cax_M); cb.set_label(label, fontsize=14)
    cb.ax.tick_params(labelsize=10)

    pc_R = _make_pc(res, 'coolwarm', -res_scale, res_scale, log_norm=False)
    ax_R.add_collection(pc_R)
    cb = fig.colorbar(pc_R, cax=cax_R)
    cb.set_label(res_label, fontsize=(16 if i==0 else 11))
    cb.ax.tick_params(labelsize=10)

    for ax in (ax_M, ax_D, ax_R):
        _draw_contour(ax)
        ax.plot(corners_fig[0], corners_fig[1], color='k', lw=0.4, alpha=0.25)
    if i == 0:
        ax_M.set_title('Model', fontsize=14)
        ax_D.set_title('Data',  fontsize=14)
        ax_R.set_title('Residuals', fontsize=14)

    _style_axes(ax_M, is_last, is_first_col=True)
    _style_axes(ax_D, is_last, is_first_col=False)
    _style_axes(ax_R, is_last, is_first_col=False)

    if i != 0:
        ax_R.text(0.03, 0.95, rf'$\chi^2 = {chi2_val:.0f}$',
                  transform=ax_R.transAxes, fontsize=12, va='top', ha='left',
                  bbox=dict(boxstyle='round,pad=0.2',
                            facecolor='white', edgecolor='black', alpha=0.7))

plt.show()''')

md(r'''## 3. Rotation curve + DM enclosed mass''')

code(r'''# --- posterior sweep for the rotation-curve band ---
DISCARD_ROT = BURNIN
THIN_ROT    = 120
FILTER_LOGP_GAP_ROT = 100.0

last_lp = all_logprob[-1, :]
keep_rot = last_lp > (last_lp.max() - FILTER_LOGP_GAP_ROT)
posterior_rot = all_samples[:, keep_rot, :][DISCARD_ROT::THIN_ROT, :, :].reshape(-1, ndim)
print(f'Kept {keep_rot.sum()}/{all_samples.shape[1]} chains, '
      f'posterior shape after discard+thin: {posterior_rot.shape}')

r_plot = np.linspace(0.01, 20.0, 100)
n_phi = 10
phi_grid = np.linspace(0.0, 2*np.pi, n_phi)
_X = jnp.asarray((r_plot[None, :] * np.cos(phi_grid)[:, None]).ravel())
_Y = jnp.asarray((r_plot[None, :] * np.sin(phi_grid)[:, None]).ravel())


@jax.jit
def vc_of_params(p_baryon, p_halo):
    """Circular speed at z = 0, averaged over phi_grid, from the model's own acceleration (the disc
    spline's analytic gradient + autodiff of bar, bulge and halo -- the force the orbits feel)."""
    _, _, acc, _, _ = make_model_funcs(p_baryon, p_halo)
    a = jax.vmap(lambda x, y: acc(x, y, 0.0, p_baryon, p_halo))(_X, _Y)
    aR = (a[:, 0] * _X + a[:, 1] * _Y) / jnp.hypot(_X, _Y)
    vc = jnp.sqrt(jnp.maximum(-jnp.hypot(_X, _Y) * aR, 0.0)) * KPCGYR_TO_KMS
    return vc.reshape(n_phi, len(r_plot)).mean(axis=0)


def vc_curve_for_theta(theta):
    p_halo, p_baryon = unpack_params(theta)
    return np.asarray(vc_of_params(p_baryon, p_halo))


Vc_model = np.zeros((posterior_rot.shape[0], len(r_plot)))
for i in tqdm(range(posterior_rot.shape[0]), desc='v_c band'):
    Vc_model[i] = vc_curve_for_theta(posterior_rot[i])

vc16, vc50, vc84 = np.percentile(Vc_model, [16, 50, 84], axis=0)''')

code(r'''# --- ground-truth v_c from the AGAMA CylSpline potential ---
agama.setUnits(mass=1, length=1, velocity=1)
pot_nbody = agama.Potential(NBODY_POT_INI)
print('Loaded AGAMA potential from', NBODY_POT_INI)

def vc_agama(R):
    pos = np.column_stack([R, R*0, R*0])
    f = pot_nbody.force(pos)
    return np.sqrt(np.maximum(-R * f[:, 0], 0.0))

vc_truth = vc_agama(r_plot)
R_DATA = 0.5 * (X_max - X_min)          # the IFU field's major-axis half-width''')

code(r'''# --- rotation-curve figure ---
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(r_plot, vc_truth, lw=3, color='royalblue', label='N-body (ground truth)')
ax.fill_between(r_plot, vc16, vc84, color='tomato', alpha=0.2,
                label=r'Posterior 1$\sigma$')
ax.plot(r_plot, vc50, lw=2, ls='--', color='tomato', label='Posterior median')
ax.axvline(R_DATA, color='grey', ls='--', lw=1, alpha=0.7, label='Data extent')
ax.set_xlim(0., 20.); ax.set_ylim(50, None)
ax.set_xlabel('R [kpc]'); ax.set_ylabel(r'$V_c$ [km/s]')
ax.legend(frameon=False, fontsize=9, loc='lower right')
plt.tight_layout()
plt.show()''')

code(r'''# --- DM enclosed mass: NFW analytic from the posterior ---
DISCARD_ENC = BURNIN
THIN_ENC    = 30
posterior_enc = all_samples[:, keep_rot, :][DISCARD_ENC::THIN_ENC, :, :].reshape(-1, ndim)
print(f'M(<r) posterior shape after discard+thin: {posterior_enc.shape}')

r_enc = np.logspace(np.log10(0.3), np.log10(30), 500)

def nfw_M_enclosed(r, logM, Rs):
    M = 10.0 ** logM
    x = r / Rs
    return M * (np.log(1 + x) - x / (1 + x))

M_dm = np.zeros((posterior_enc.shape[0], len(r_enc)))
for i in tqdm(range(posterior_enc.shape[0]), desc='M_DM band'):
    logM_h, logRs_h = logMenc_logc_to_logM_logRs(posterior_enc[i, 0], posterior_enc[i, 2],
                                                 r_enc=10.0, Delta=200., rho_crit=277.54)
    M_dm[i] = nfw_M_enclosed(r_enc, float(logM_h), 10.0 ** float(logRs_h))

M16, M50, M84 = np.percentile(M_dm, [16, 50, 84], axis=0)''')

code(r'''# --- N-body halo M(<r) ---
# Load the snapshot, centre it the same way as Section 2, but keep only
# halo-tagged particles (the heaviest-mass tag).
agama.setUnits(length=1, velocity=1, mass=1)
mass_unit = 1 / ((G * u.Msun).to(u.kpc * (u.km / u.s)**2))
w0_full, mass_full = agama.readSnapshot(NBODY_SNAPSHOT)
mass_full = mass_full * mass_unit.value
mask_halo = (mass_full == np.unique(mass_full)[-1])
mask_disc_full = ~mask_halo
# Centre on disc particles (shrinking aperture) so the halo is in the
# same frame as the disc-aligned plot in Section 2.
for r_ap in [5.0, 5.0]:
    R = np.sqrt(w0_full[:, 0]**2 + w0_full[:, 1]**2)
    mc = mask_disc_full & (R < r_ap)
    m_c = mass_full[mc]
    for col in range(6):
        w0_full[:, col] -= np.sum(w0_full[mc, col] * m_c) / np.sum(m_c)

w0_halo = w0_full[mask_halo]; m_halo = mass_full[mask_halo]
r_halo = np.sqrt(np.sum(w0_halo[:, :3]**2, axis=1))
order = np.argsort(r_halo)
cum_halo = np.cumsum(m_halo[order])
M_dm_truth = np.interp(r_enc, r_halo[order], cum_halo)
print(f'Total halo particles: {mask_halo.sum()}, total halo mass: {m_halo.sum():.3e} Msun')''')

code(r'''# --- M_DM enclosed figure ---
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(r_enc, M_dm_truth, lw=3, color='royalblue', label='N-body (ground truth)')
ax.fill_between(r_enc, M16, M84, color='tomato', alpha=0.25,
                label=r'Posterior 1$\sigma$')
ax.plot(r_enc, M50, lw=2, ls='--', color='tomato', label='Posterior median')
ax.axvline(R_DATA, color='grey', ls='--', lw=1, alpha=0.7, label='Data extent')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(r_enc[0], r_enc[-1])
ax.set_ylim(1e8, 1e12)
ax.set_xlabel('r [kpc]'); ax.set_ylabel(r'$M_{\rm DM}(<r)$  [$M_\odot$]')
ax.set_title('Dark matter halo')
ax.legend(frameon=False, fontsize=9, loc='lower right')
plt.tight_layout()
plt.show()''')

code(r'''# --- bar strength: the m = 2 Fourier amplitude A2/A0 of the face-on stellar surface density ---
EDGES_A2 = np.concatenate([[0.0], np.geomspace(0.1, 15.0, 41)])
R_A2 = 0.5 * (EDGES_A2[1:] + EDGES_A2[:-1])
_NSUB, _NPHI = 6, 32
_RSUB = np.sqrt(EDGES_A2[:-1, None]**2 + ((np.arange(_NSUB) + 0.5) / _NSUB)[None, :]
                * (EDGES_A2[1:, None]**2 - EDGES_A2[:-1, None]**2))
_PHI = np.arange(_NPHI) * 2 * np.pi / _NPHI
_ZS = 40.0 * np.sinh(np.linspace(-7, 7, 241)) / np.sinh(7)          # vertical integration nodes [kpc]
_RR, _PP, _ZZ = np.meshgrid(_RSUB.ravel(), _PHI, _ZS, indexing='ij')
_XA, _YA, _ZA = (jnp.asarray(v.ravel()) for v in (_RR * np.cos(_PP), _RR * np.sin(_PP), _ZZ))


@jax.jit
def _sigma_faceon(logM_disc, Rd, hz, M_bar, L_bar):
    rho = (rho_expdisc(_XA, _YA, _ZA, {'logM': logM_disc, 'Rd': Rd, 'hz': hz})
           + T3_density(_XA, _YA, _ZA, M_bar, L_bar / 5.0, hz, L_bar, GAMMA_BAR)
           + V4_density(_XA, _YA, _ZA, M_bar, V4_A, V4_B, V4_L, V4_GAMMA))
    return jnp.trapezoid(rho.reshape(_RSUB.size, _NPHI, _ZS.size), jnp.asarray(_ZS), axis=2)


def a2_profile(theta):
    _, pb = unpack_params(theta)
    S = np.asarray(_sigma_faceon(pb['logM_disc'], pb['Rd_disc'], pb['hz_disc'], 10 ** pb['logM_bar'],
                                 pb['L_bar'])).reshape(len(R_A2), _NSUB, _NPHI).mean(axis=1)
    return np.abs(np.mean(S * np.exp(2j * _PHI)[None, :], axis=1)) / S.mean(axis=1)


A2_model = np.array([a2_profile(th) for th in tqdm(posterior_rot, desc='A2 band')])
a16, a50, a84 = np.percentile(A2_model, [16, 50, 84], axis=0)

# N-body stars, centred as above
_st = mask_disc_full
_R, _ph = np.hypot(w0_full[_st, 0], w0_full[_st, 1]), np.arctan2(w0_full[_st, 1], w0_full[_st, 0])
_ib = np.digitize(_R, EDGES_A2) - 1
_ok = (_ib >= 0) & (_ib < len(R_A2))
_m = mass_full[_st][_ok]
A0_nb = np.bincount(_ib[_ok], weights=_m, minlength=len(R_A2))
A2_nb = np.abs(np.bincount(_ib[_ok], weights=_m * np.cos(2 * _ph[_ok]), minlength=len(R_A2))
               + 1j * np.bincount(_ib[_ok], weights=_m * np.sin(2 * _ph[_ok]), minlength=len(R_A2)))
A2_truth = A2_nb / np.maximum(A0_nb, 1e-30)

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(R_A2, A2_truth, lw=3, color='royalblue', label='N-body (ground truth)')
ax.fill_between(R_A2, a16, a84, color='tomato', alpha=0.2, label=r'Posterior 1$\sigma$')
ax.plot(R_A2, a50, lw=2, ls='--', color='tomato', label='Posterior median')
ax.axvline(R_DATA, color='grey', ls='--', lw=1, alpha=0.7, label='Data extent')
ax.set_xlim(0., 12.); ax.set_ylim(0, None)
ax.set_xlabel('R [kpc]'); ax.set_ylabel(r'$A_2/A_0$')
ax.set_title('Bar strength')
ax.legend(frameon=False, fontsize=9, loc='upper right')
plt.tight_layout()
plt.show()''')

md(r'''## 4. Orbital structure

Re-integrate the orbit library with `get_model_with_orbit_acc_fourier_dopri5` (the fit's
integrator, also storing the trajectories), draw particles from the weighted orbits with
`sample_orbit_particles` as for a digital twin, then compute the circularity
\lambda_z = L_z / L_{\rm circ}(E) of every particle.

The figure compares P(\lambda_z | log R) for the N-body disc, the
best-fit orbital library, and their difference.''')

code(r'''# --- best-fit parameters for orbital library (after the burn-in, median of the filtered chain) ---
DISCARD_ORB = BURNIN
posterior_orb = all_samples[:, keep_rot, :][DISCARD_ORB:, :, :].reshape(-1, ndim)
best_theta_orb = np.median(posterior_orb, axis=0)
print(f'Orbital posterior samples after DISCARD={DISCARD_ORB}: {posterior_orb.shape[0]}')
print('Median theta:', np.round(best_theta_orb, 4))

p_halo_orb, p_baryon_orb = unpack_params(best_theta_orb)''')

code(r'''# --- re-integrate the library with trajectory storage, and draw particles as for a digital twin ---
# get_model_with_orbit_acc_fourier_dopri5 is the fit's integrator (Dormand-Prince 5(4), N_SUB_DENSE
# samples per step in the binning), one realisation per orbit, and it stores N_TRAJ states per step
# from the step's own dense output.  sample_orbit_particles gives each orbit particles in proportion to
# its weight, draws their times uniformly over the orbit, interpolates the 6-D state with a cubic
# spline through the stored states, and applies one of the 4 bar-symmetry images to each particle.
N_ORBIT_TRAJ = N_ORBIT          # orbits to re-integrate
N_TRAJ       = 4                # stored states per integration step
N_STAR       = 2_000_000        # particles drawn from the weighted orbits
ORBIT_CACHE = os.path.join(EXAMPLE_DIR, 'orbit_particles_%s.npz' % RUN)
dens_orb, potential_orb, acc_orb, pax_orb, dax_orb = make_model_funcs(p_baryon_orb, p_halo_orb)

if os.path.isfile(ORBIT_CACHE) and np.allclose(np.load(ORBIT_CACHE)['theta'], best_theta_orb):
    _c = np.load(ORBIT_CACHE)
    xv_star, m_star = _c['xv'].astype(np.float64), _c['mass'].astype(np.float64)
    print(f"Particles loaded from {os.path.basename(ORBIT_CACHE)} ({int(_c['n_orbit'])} orbits re-integrated)")
else:
    if N_ORBIT_TRAJ == N_ORBIT:
        dd_traj = dict_data
    else:                       # a smaller library, mirrored like the fitted data (cell 6)
        dd_traj = load_data_bootstrap(path, filename, n_samples=N_ORBIT_TRAJ)
        for _k in ('v0', 'V_data', 'h1_data', 'h3_data'):
            dd_traj[_k] = -dd_traj[_k] if FLIP_HANDEDNESS else dd_traj[_k]
    print('Running get_model_with_orbit_acc_fourier_dopri5 (JIT compile + integration)...')
    t0 = time.time()
    orb_dict = get_model_with_orbit_acc_fourier_dopri5(
        dens_orb, potential_orb, acc_orb, pax_orb, dax_orb,
        p_halo_orb, p_baryon_orb, dd_traj, NUM_VBIN,
        anisotropy_b=ANISO_B, n_sub_dense=N_SUB_DENSE, n_traj=N_TRAJ,
        mmax=F3D_MMAX, nR_f=F3D_R[2], nZ_f=F3D_Z[2], log_R=F3D_LOG, log_z=F3D_LOG,
        R_lo_f=F3D_R[0], R_hi_f=F3D_R[1], z_lo_f=F3D_Z[0], z_hi_f=F3D_Z[1],
        n_phi_t=F3D_NPHI_T, n_sub_t=F3D_NSUB_T, sigma_frac_3d=SIG_FRAC_An, floor_frac_3d=F3D_FLOOR,
        v_sys=0.0, pow_R=F3D_POW_R, pow_z=F3D_POW_Z, sigma_scheme=F3D_SCHEME, sigma_frac_m0=SIG_FRAC_A0,
        close_inner=F3D_CLOSE_INNER, Rzphi_n_tot=RZ_TOT, Rzphi_n_grid=dd_traj['Rzphi_n_grid'],
        Rzphi_lim_grid=jnp.array([dd_traj['R_minmax'], dd_traj['z_minmax'], dd_traj['phi_minmax']]),
        xy_lim_grid=jnp.array([dd_traj['X_minmax'], dd_traj['Y_minmax']]), xy_n_grid=jnp.array(dd_traj['nX_nY']),
        nnls_maxiter=200, regularization=10.0 ** best_theta_orb[J_LAM],
    )
    jax.block_until_ready(orb_dict['weights'])
    print(f"  done in {time.time()-t0:.1f} s; trajectories {orb_dict['y_traj'].shape}, "
          f"{int(np.sum(orb_dict['valid']))} of {N_ORBIT_TRAJ} orbits valid")
    print(f"sum of weights: {float(np.sum(orb_dict['weights'])):.3e}")

    twin = sample_orbit_particles(orb_dict['y_traj'], orb_dict['t_traj'], orb_dict['weights'], N_STAR,
                                  seed=2024, mass_per_orbit=orb_dict['mass_per_orbit'])
    xv_star, m_star = twin['xv'], twin['mass']
    del orb_dict, twin
    np.savez(ORBIT_CACHE, theta=best_theta_orb, n_orbit=N_ORBIT_TRAJ,
             xv=xv_star.astype(np.float32), mass=m_star.astype(np.float32))
print(f'Particles: {xv_star.shape[0]:,}  (x, y, z in kpc; vx, vy, vz in km/s; bar frame)')''')

code(r'''# --- particle (x, y, z, vx, vy, vz); the sampler has already applied the 4-fold bar symmetry ---
x_m, y_m, z_m = xv_star[:, :3].T
vx_m_kpcgyr, vy_m_kpcgyr, vz_m_kpcgyr = (xv_star[:, 3:] / KPCGYR_TO_KMS).T     # km/s -> kpc/Gyr
w_sym = m_star                                                                  # equal masses

# Visualisation jitter: ~0.1 kpc on positions, ~10% of the local v_c (clipped to [1, 15] km/s) on
# velocities.  This smooths the histogram in regions where samples are sparse.
_R_for_vc = np.sqrt(x_m**2 + y_m**2)
_Vc_local = np.interp(_R_for_vc, r_plot, vc_curve_for_theta(best_theta_orb))
d_scale = 0.1 * np.ones_like(_R_for_vc)
v_scale_kms = np.clip(0.1 * _Vc_local, 1.0, 15.0)
v_scale_kpcgyr = v_scale_kms / KPCGYR_TO_KMS

rng_jit = np.random.default_rng(2024)
x_m  = x_m  + rng_jit.standard_normal(x_m.size)  * d_scale
y_m  = y_m  + rng_jit.standard_normal(y_m.size)  * d_scale
z_m  = z_m  + rng_jit.standard_normal(z_m.size)  * d_scale
vx_m_kpcgyr = vx_m_kpcgyr + rng_jit.standard_normal(vx_m_kpcgyr.size) * v_scale_kpcgyr
vy_m_kpcgyr = vy_m_kpcgyr + rng_jit.standard_normal(vy_m_kpcgyr.size) * v_scale_kpcgyr
vz_m_kpcgyr = vz_m_kpcgyr + rng_jit.standard_normal(vz_m_kpcgyr.size) * v_scale_kpcgyr

R_model = np.sqrt(x_m**2 + y_m**2)''')

code(r'''# --- model-side circularity ---
Lcirc_interp, _, _ = build_Lcirc_of_E(potential_orb, (p_baryon_orb, p_halo_orb))

# Energy of each sample (model potential, internal units kpc^2/Gyr^2)
Phi_chunks = []
chunk = 200_000
for i in range(0, x_m.size, chunk):
    Phi_chunks.append(np.asarray(potential_orb(
        jnp.asarray(x_m[i:i+chunk]),
        jnp.asarray(y_m[i:i+chunk]),
        jnp.asarray(z_m[i:i+chunk]),
        p_baryon_orb, p_halo_orb,
    )))
Phi_model = np.concatenate(Phi_chunks)
print('Potential eval done')

v2_internal = vx_m_kpcgyr**2 + vy_m_kpcgyr**2 + vz_m_kpcgyr**2     # kpc^2/Gyr^2
E_model     = 0.5 * v2_internal + Phi_model
Lz_model_internal = x_m * vy_m_kpcgyr - y_m * vx_m_kpcgyr           # kpc^2/Gyr
Lz_model_internal *= np.sign(np.sum(w_sym * Lz_model_internal))     # positive in the disc's sense of rotation

Lcirc_model = np.asarray(Lcirc_interp(E_model))
lam_model = Lz_model_internal / (Lcirc_model + 1e-10)''')

code(r'''# --- N-body circularity from the AGAMA potential ---
mask_disc_pure = (mass_full != np.unique(mass_full)[-1])
w0_disc = w0_full[mask_disc_pure]
mass_disc = mass_full[mask_disc_pure]

# Bar-align (same as Section 2 does for the contour overlay)
w0_disc[:, 0] = -w0_disc[:, 0]; w0_disc[:, 3] = -w0_disc[:, 3]
R_mid_ba, bar_angles_ba = bar_angle_bar_strength(
    w0_disc[:, 0], w0_disc[:, 1], R_annulus=np.arange(1, 5, 0.1))
bar_angle_disc = float(np.mean(bar_angles_ba[R_mid_ba < 4]))
c_ba, s_ba = np.cos(-bar_angle_disc), np.sin(-bar_angle_disc)
xx, yy, zz, vxx, vyy, vzz = w0_disc.T
w0_disc = np.array([xx*c_ba - yy*s_ba, xx*s_ba + yy*c_ba, zz,
                    vxx*c_ba - vyy*s_ba, vxx*s_ba + vyy*c_ba, vzz]).T

pos_disc = w0_disc[:, :3]; vel_disc = w0_disc[:, 3:]
R_disc = np.sqrt(pos_disc[:, 0]**2 + pos_disc[:, 1]**2)
Lz_disc = pos_disc[:, 0] * vel_disc[:, 1] - pos_disc[:, 1] * vel_disc[:, 0]
Lz_disc *= np.sign(np.sum(mass_disc * Lz_disc))                    # positive in the disc's sense of rotation
v2_disc = np.sum(vel_disc**2, axis=1)
Phi_disc = pot_nbody.potential(pos_disc)
E_disc = 0.5 * v2_disc + Phi_disc

R_circ_disc = pot_nbody.Rcirc(E=E_disc)
pos_circ = np.column_stack([R_circ_disc, np.zeros_like(R_circ_disc),
                            np.zeros_like(R_circ_disc)])
force_circ = pot_nbody.force(pos_circ)
Vc_circ = np.sqrt(np.maximum(R_circ_disc * (-force_circ[:, 0]), 0.0))
Lcirc_disc = R_circ_disc * Vc_circ
lam_disc = Lz_disc / (Lcirc_disc + 1e-10)
print(f'N-body disc particles for circularity: {pos_disc.shape[0]:,}')''')

code(r'''# --- 3-panel (N-body | Model | Difference) ---
try:
    import cmasher as cmr
    cmap_lam = cmr.lavender
except ImportError:
    cmap_lam = 'magma'

import scipy.ndimage

R_cut_n = R_disc < 10
R_cut_m = R_model < 10
bins_R   = 50
bins_lam = 70
R_range = (-1., 1.)   # log10(R/kpc)
lam_range = (-1., 1.)

# N-body histogram
H_n, xe, ye = np.histogram2d(
    np.log10(R_disc[R_cut_n]), lam_disc[R_cut_n],
    bins=[bins_R, bins_lam], range=[R_range, lam_range],
    weights=mass_disc[R_cut_n],
)
H_n = scipy.ndimage.gaussian_filter(H_n, sigma=1.0)
col_norm = H_n / np.maximum(np.sum(H_n, axis=1, keepdims=True), 1e-30)
P_n = col_norm / np.maximum(np.amax(col_norm, axis=1, keepdims=True), 1e-30)

# Model histogram
H_m, _, _ = np.histogram2d(
    np.log10(R_model[R_cut_m]), lam_model[R_cut_m],
    bins=[bins_R, bins_lam], range=[R_range, lam_range],
    weights=w_sym[R_cut_m],
)
H_m = scipy.ndimage.gaussian_filter(H_m, sigma=1.0)
col_norm = H_m / np.maximum(np.sum(H_m, axis=1, keepdims=True), 1e-30)
P_m = col_norm / np.maximum(np.amax(col_norm, axis=1, keepdims=True), 1e-30)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

ax = axes[0]
ax.pcolormesh(xe, ye, P_n.T, cmap=cmap_lam, rasterized=True)
ax.set_xlabel(r'$\log_{10}(R \, [{\rm kpc}])$')
ax.set_ylabel(r'Circularity $\lambda_z = L_z / L_{\rm circ}(E)$')
ax.set_title('N-body')
for y in (0, 1, -1):
    ax.axhline(y, color='white', ls='--' if y==0 else ':', lw=0.5)

ax = axes[1]
ax.pcolormesh(xe, ye, P_m.T, cmap=cmap_lam, rasterized=True)
ax.set_xlabel(r'$\log_{10}(R \, [{\rm kpc}])$')
ax.set_title('Best-fit model')
for y in (0, 1, -1):
    ax.axhline(y, color='white', ls='--' if y==0 else ':', lw=0.5)

ax = axes[2]
ax.pcolormesh(xe, ye, (P_n - P_m).T, cmap='coolwarm', vmin=-0.5, vmax=0.5, rasterized=True)
ax.set_xlabel(r'$\log_{10}(R \, [{\rm kpc}])$')
ax.set_title('Difference (N-body $-$ Model)')
for y in (0, 1, -1):
    ax.axhline(y, color='white', ls='--' if y==0 else ':', lw=0.5)

plt.tight_layout()
plt.show()

mean_abs_diff = float(np.mean(np.abs(P_n - P_m)))
print(f'\nMean |P_nbody - P_model| across all (logR, lambda) bins: {mean_abs_diff:.4f}')''')

cells = []
for t, s in CELLS:
    lines = s.split('\n')
    c = {'cell_type': t, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
    if t == 'code':
        c['execution_count'] = None
        c['outputs'] = []
    cells.append(c)
nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(OUT, 'w'), indent=1)
print('wrote %s (%d cells)' % (OUT, len(cells)))
