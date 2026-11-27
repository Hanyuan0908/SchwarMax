#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_meff_bootstrap.ipynb: m_eff by weight-based (nonparametric) bootstraps,
which need no new orbit kernels, against the estimates in use, on the same 40 models of the Sobol run as
SchwarMAX_OmegaCen_meff_compare.ipynb (lambda 100, REPEATS repeats each):
  GH maps: a Poisson(1) weight per sky bin (all its GH rows), refitted; m_eff = mean over draws of
     sum_bins (mu_b - 1) (-1/2) [chi2_b(refit) - chi2_b(fit)]; against Thomas & Lipka (the reference on the GH maps);
  stars, plain: a Poisson(1) weight per star, refitted; m_eff = mean sum_k (mu_k - 1) [ln P_k(refit) - ln P_k(fit)];
  stars, centred on the best-fit model (two weights): omega_k = P_k(best fit) / p_ring(v_k), with p_ring a kernel density
     estimate of the observed proper motions of the stars in the same ring (0-2", 2-5", 5-10"), normalised to mean 1
     per ring (stars with a LOS velocity keep omega = 1); the base fit uses multiplicities omega, the replicas
     Poisson(omega); m_eff = mean sum_k (mu_k - omega_k) [ln P_k(replica) - ln P_k(base)];
  stars, 10-fold cross-validation (as in the AIC).

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_meff_bootstrap_nb.py [--out SchwarMAX_OmegaCen_meff_bootstrap.ipynb]
CPU smoke test: python test_meff_bootstrap_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_meff_bootstrap.ipynb'))
A.add_argument('--setup-from', default=os.path.join(
    PKG, 'SchwarMAX-Nbody', 'SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb'))
A = A.parse_args()

_src = ''.join(json.load(open(A.setup_from))['cells'][2]['source'])
_CUT = "\nimport os, sys\n# This folder IS the package"
_PIP = ("    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',\n"
        "                    'blackjax', 'fastprogress', 'jaxopt', 'typing-extensions', 'corner', 'emcee'], check=False)\n")
assert _src.count(_CUT) == 1, 'the N-body set-up cell no longer has its package-path section where expected'
assert _src.startswith('# ====') and "TARGET = '0.7.2'" in _src, 'the N-body set-up cell is not the jax 0.7.2 one'
INSTALL = _src[:_src.index(_CUT)]
assert INSTALL.count(_PIP) == 1, 'the blackjax pip line changed'
INSTALL = INSTALL.replace(_PIP, '')

CELL0 = r'''# Hybrid $\omega$ Cen model: $m_{\rm eff}$ by weight-based bootstraps

The previous test (`SchwarMAX_OmegaCen_meff_compare.ipynb`) showed that on the GH maps cross-validation does not track
the Thomas & Lipka bootstrap from model to model (it couples to the misfit), while centring the bootstrap on the data
or on the model hardly matters. For the stars only weights can change (a new velocity needs new orbit kernels), so
the candidate is a **nonparametric bootstrap**: replicas of the data set as random multiplicities, refitted.

On the same 40 models (λ = 100), `REPEATS` repeats of:

- **GH maps, per-bin bootstrap:** a Poisson(1) weight per sky bin (all its GH rows), refitted;
  $m_{\rm eff}=\langle\sum_b(\mu_b-1)\,(-\tfrac12)[\chi^2_b({\rm refit})-\chi^2_b({\rm fit})]\rangle$.
  Compared with **Thomas & Lipka** on the same libraries: does a weight-based bootstrap track the reference?
- **Stars, plain bootstrap:** a Poisson(1) weight per star; $m_{\rm eff}=\langle\sum_k(\mu_k-1)[\ln P_k({\rm refit})-\ln P_k({\rm fit})]\rangle$.
- **Stars, centred on the best-fit model (two weights):** first $\omega_k = P_k({\rm best\ fit}) / \hat p_{\rm ring}(v_k)$, with
  $\hat p_{\rm ring}$ a kernel density estimate (Scott's rule) of the observed proper motions in the star's ring
  (0–2″, 2–5″, 5–10″), normalised to mean 1 per ring; stars with a LOS velocity keep $\omega=1$. The base fit uses
  multiplicities $\omega$, the replicas Poisson($\omega$); $m_{\rm eff}=\langle\sum_k(\mu_k-\omega_k)[\ln P_k({\rm replica})-\ln P_k({\rm base})]\rangle$.
- **Stars, 10-fold cross-validation**, as in the AIC.

The summary gives each estimate's noise and spread across models, the GH agreement with Thomas & Lipka, the star
estimates against each other, and each one's slope against its own misfit (the coupling found last time: GH
cross-validation +0.115, Thomas & Lipka −0.048, star cross-validation −0.377 in 2 m_eff per unit of −2 ln L).
One JSON line per model goes to `results/grid/<RUN_TAG>/meff_bootstrap.jsonl` on Drive (resumable).

Time on the L4: about 2.5 minutes per model (an estimate), so about 100 minutes for 40 models. **Paste back the
printed summary.** Nothing new to upload besides this notebook.'''

CELL1 = '''# Set-up'''

CELL2 = INSTALL + '''
import os, sys
# Two Drive layouts work:
#   (a) the SchwarMAX-OmegaCen folder with the package source copied into its top level, next to data/;
#   (b) the package root (model.py ... at its top level) with the SchwarMAX-OmegaCen/ folder inside it.
DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'
path = None
for _c in (DRIVE_FOLDER, '/content/drive/MyDrive/SchwarMAX-OmegaCen', '/content/drive/MyDrive/SchwarMAX',
           os.getcwd(), os.path.dirname(os.getcwd()), os.path.dirname(os.path.dirname(os.getcwd()))):
    _c = _c.rstrip('/') + '/'
    if os.path.isfile(_c + 'model.py') and os.path.isfile(_c + 'model_cluster_hybrid.py'):
        path = _c
        break
assert path is not None, ('could not find the SchwarMAX package (the folder with model.py AND '
                          'model_cluster_hybrid.py). Set DRIVE_FOLDER to it.  Looked first in: %s' % DRIVE_FOLDER)
print('SchwarMAX source:', path)
sys.path.insert(0, path)
WS = next((w for w in (path, path + 'SchwarMAX-OmegaCen/') if os.path.isdir(w + 'data/mocks_flat')), None)
assert WS is not None, 'no data/mocks_flat/ in %s or %sSchwarMAX-OmegaCen/' % (path, path)
print('workstream folder:', WS)

import jax, jax.numpy as jnp
import numpy as np, json, time, itertools

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas', 'cluster_hybrid_sigma')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload the package .py files '
                   '(model.py, nnls_star.py, model_cluster_hybrid.py, star_kernel_pallas.py, ...) to %s' % (_miss, path))
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws, solve_logsplit_realisations, solve_logsplit_aic_lin, aic_terms

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64)


def mem_now():
    """(in use, peak so far, limit) of the first device in GB; zeros where the backend gives no statistics."""
    s = dev.memory_stats() or {}
    g = lambda k: s.get(k, 0) / 1024 ** 3                                       # noqa: E731
    return g('bytes_in_use'), g('peak_bytes_in_use'), g('bytes_limit')


def mem_estimate(compiled):
    """XLA's memory estimate of a compiled function [GB]: temporaries + arguments + outputs (None if unknown)."""
    try:
        m = compiled.memory_analysis()
        return (m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes) / 1024 ** 3
    except Exception:
        return None
'''

CELL3 = '''# Data (as in the grid notebook)'''

CELL4 = '''DICT_NAME = 'dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz'
MGE_NAME = 'mge_counts_v2_cz1.2_k0.85_j70.json'
STARS_NAME = 'stars_v2_cz1.2_k0.85_j70_R10.npz'

_f = np.load(WS + 'data/mocks_flat/' + DICT_NAME)
meta = json.loads(str(_f['meta']))
d = {k: _f[k] for k in _f.files if k != 'meta'}
_mge = json.load(open(WS + 'data/mocks_flat/' + MGE_NAME))
mge_obs = dict(L=_mge['L'], sigma_arcsec=_mge['sigma_arcsec'], q_obs=_mge['q_obs'], distance_kpc=meta['distance_kpc'])
st = dict(np.load(WS + 'data/discrete_test/' + STARS_NAME))

# star kernel inputs for ONE velocity smoothing xi = 0 (discrete_test/star_data.kernel_inputs)
_var, _msk = st['e'][None] ** 2, st['mask'][None].astype(float)
star_inputs = dict(XY=st['XY_kpc'].astype(np.float32), v=st['v'].astype(np.float32),
                   ivar=(_msk / _var).astype(np.float32),
                   lognorm=(-0.5 * np.sum(_msk * np.log(2 * np.pi * _var), axis=2)).astype(np.float32))
# outlier floor: 1.4e-3 x a uniform density over |v| < 100 km/s in the measured components
_nd = st['mask'].sum(1)
eps_star = 1.4e-3 * np.where(_nd == 3, 1 / (4 / 3 * np.pi * 100. ** 3), 1 / (np.pi * 100. ** 2))

N_STAR, N_KIN = len(eps_star), meta['nLOS'] + 2 * meta['nPM']
fold, fold_mu = cv_folds(N_STAR, 10)
noise_h = meff_draws(N_KIN, N_STAR, 10, 0)[0]
p = meta['truth_params']
theta_true = {k: jnp.float32(v) for k, v in dict(ML=p['ML'], M_bh=p['M_bh'], M_rem=p['M_rem'], a_rem=p['a_rem'],
                                                 inc_deg=meta['inclination_deg'], log10_lambda=2.0).items()}
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los), %d dict orbits'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()), len(d['w0_pos'])))'''

CELL5 = '''# 1. The models, the settings and the estimators'''

CELL6 = '''RUN_TAG = 'sobol_v1'
N_MODELS = 40             # models from the plausible region of the Sobol run
REPEATS = 3               # independent repeats of each scheme per model
K = 10                    # folds (sky bins for the GH maps, stars for the discrete term)
N_GH = 10                 # Thomas & Lipka mock data sets per repeat
N_DRAW_GH = 10            # per-bin bootstrap replicas per repeat (each a separate refit)
N_DRAW_STAR = 20          # per-star bootstrap replicas per repeat (one batched refit)
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))    # arcsec: the rings of the centring weights
LOG10_LAMBDA = 2.0        # every model at this lambda (no lambda switching between models)
DAIC_CUT = 340.0          # the plausible region: AIC_best within this of the minimum
SEED = 20261107
N_MAIN, N_TAIL = 5000, 500
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')

GRID_OUT = WS + 'results/grid/%s/' % RUN_TAG
res = [json.loads(l) for l in open(GRID_OUT + 'results.jsonl') if l.strip()]
a_min = min(r['AIC_best'] for r in res)
pool = sorted([r for r in res if r['AIC_best'] - a_min < DAIC_CUT], key=lambda r: r['index'])
pick = np.random.default_rng(SEED).choice(len(pool), min(N_MODELS, len(pool)), replace=False)
MODELS = [pool[i] for i in sorted(pick)]
print('%d models in the plausible region (dAIC < %g); %d picked at random' % (len(pool), DAIC_CUT, len(MODELS)))

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, **FAST)
EPS = jnp.asarray(eps_star, jnp.float32)
nL, nP = meta['nLOS'], meta['nPM']
N_BINS = nL + nP
BIN_ROWS = [[b] for b in range(nL)] + [[nL + b, nL + nP + b] for b in range(nP)]   # GH columns of each sky bin


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@jax.jit
def bootstrap_and_star_cv(lib, fmu, fold_of_star, nh):
    \"\"\"One repeat: the two-stage solve with these star folds and these bootstrap draws -> (m_eff_kin by the
    Thomas & Lipka bootstrap, m_eff_star by cross-validation, the data-fit weights).\"\"\"
    out = solve_logsplit_aic_lin(*lib_args(lib), fmu, nh, lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA,
                                 n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], n_outer_b=FAST['n_outer_b'],
                                 n_inner_b=FAST['n_inner_b'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    A_h = [lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4']]
    with jax.default_matmul_precision('highest'):
        t = aic_terms(out, fold_of_star, nh, A_h, lib['gamma_kin'], lib['e_h'], lib['y_h'], lib['aF'].T, lib['mF'].T, EPS)
    return t['m_eff_kin'], t['m_eff_star'], out['w_fit']


@jax.jit
def bootstrap_around_data(lib, nh):
    """m_eff_GH by the bootstrap around the DATA: the data fit (row 0) and refits to y + e nh (stars all in, 2-D and
    3-D targets as in the fit); m_eff = mean over draws of sum_i [(f_b - f_0) / e]_i nh_bi (the definition of
    aic_terms' m_eff_kin, centred on the data instead of the fitted model)."""
    nh0 = jnp.concatenate([jnp.zeros((1,) + nh.shape[1:], nh.dtype), nh])
    r = solve_logsplit_realisations(*lib_args(lib), nh0, jnp.ones((nh0.shape[0], N_STAR), jnp.float32),
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        A_h = jnp.stack([lib['A_h%d' % k] for k in (1, 2, 3, 4)])                       # (4, n_kin, N)
        g = jnp.where(jnp.abs(lib['gamma_kin']) > 1e-8, lib['gamma_kin'], 1.0)
        f = jnp.einsum('kin,bn->bki', A_h, r['w']) / g                                    # (1 + n_draw, 4, n_kin)
    e = lib['e_h']
    ok = e < 1e9
    dfe = jnp.where(ok[None], (f[1:] - f[0][None]) / jnp.where(ok, e, 1.0)[None] * nh, 0.0)
    return jnp.mean(jnp.sum(dfe, axis=(1, 2)))


@jax.jit
def refit_without(lib, held):
    \"\"\"The data fit with the GH rows where held (4, n_kin) is True left out (their errors set to 1e10).\"\"\"
    a = list(lib_args(lib))
    for k in range(4):
        a[10 + k] = jnp.where(held[k], 1e10, a[10 + k])
    r = solve_logsplit_realisations(*a, jnp.zeros((1, 4, N_KIN), jnp.float32), jnp.ones((1, N_STAR), jnp.float32),
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    return r['w'][0]


def chi2_rows(lib, w):
    \"\"\"Per-row chi2 (4, n_kin) of the GH rows at weights w (0 where the row is not fitted).\"\"\"
    A_h = np.stack([np.asarray(lib['A_h%d' % k]) for k in (1, 2, 3, 4)])
    g = np.asarray(lib['gamma_kin'], float)
    f = np.einsum('kin,n->ki', A_h, np.asarray(w, float)) / np.where(np.abs(g) > 1e-8, g, 1.0)
    e, y = np.asarray(lib['e_h'], float), np.asarray(lib['y_h'], float)
    ok = e < 1e9
    return np.where(ok, ((f - y) / np.where(ok, e, 1.0)) ** 2, 0.0)


def gh_cv(lib, w_fit, seed):
    \"\"\"m_eff_GH by K-fold cross-validation over the sky bins.\"\"\"
    assign = np.random.default_rng(seed).permutation(N_BINS) % K
    c_full = chi2_rows(lib, w_fit)
    m = 0.0
    for f in range(K):
        held = np.zeros((4, N_KIN), bool)
        for b in np.where(assign == f)[0]:
            held[:, BIN_ROWS[b]] = True
        w_cv = refit_without(lib, jnp.asarray(held))
        m += 0.5 * float(np.sum((chi2_rows(lib, w_cv) - c_full)[held]))
    return m
print('settings: lambda 10^%g, K = %d, %d repeats, %d bootstrap draws per repeat; %d sky bins (%d LOS + %d PM)'
      % (LOG10_LAMBDA, K, REPEATS, N_GH, N_BINS, nL, nP))


# ---- star geometry for the centring weights (fixed data)
XA, YA = st['X_as'], st['Y_as']
RA = np.hypot(XA, YA)
VR_OBS = (XA * st['v'][:, 0] + YA * st['v'][:, 1]) / RA
VT_OBS = (XA * st['v'][:, 1] - YA * st['v'][:, 0]) / RA
HAS_LOS = st['mask'][:, 2].astype(bool)


def ring_density():
    \"\"\"Kernel density estimate (Gaussian, Scott's rule, full covariance) of the observed (v_R, v_T) of all the stars in
    each ring, evaluated at every PM-only star of that ring [(km/s)^-2]; NaN for the stars with a LOS velocity.\"\"\"
    p = np.full(N_STAR, np.nan)
    for r0, r1 in RINGS:
        ring = (RA >= r0) & (RA < r1)
        V = np.column_stack([VR_OBS[ring], VT_OBS[ring]])
        C = np.cov(V.T) * len(V) ** (-2.0 / 6.0)
        Ci = np.linalg.inv(C)
        at = np.where(ring & ~HAS_LOS)[0]
        Q = np.column_stack([VR_OBS[at], VT_OBS[at]])
        dv = Q[:, None, :] - V[None, :, :]
        p[at] = np.mean(np.exp(-0.5 * np.einsum('ijk,kl,ijl->ij', dv, Ci, dv)), axis=1) / (2 * np.pi * np.sqrt(np.linalg.det(C)))
    return p
P_RING = ring_density()
RING_OF = np.searchsorted([r[1] for r in RINGS], RA, side='right')


def centring_weights(lib, w_fit):
    \"\"\"omega_k = P_k(best fit) / p_ring(v_k), normalised to mean 1 over the PM-only stars of each ring; 1 for LOS stars.\"\"\"
    A = np.asarray(lib['aF'], float).T @ np.asarray(w_fit, float)
    M = np.asarray(lib['mF'], float).T @ np.asarray(w_fit, float)
    om = np.ones(N_STAR)
    pm = ~HAS_LOS
    om[pm] = (A[pm] / np.maximum(M[pm], 1e-300)) / P_RING[pm]
    for r in range(len(RINGS)):
        s = pm & (RING_OF == r)
        om[s] *= s.sum() / om[s].sum()
    return om


@jax.jit
def star_bootstrap(lib, base_mu, draws_mu):
    \"\"\"Base fit with multiplicities base_mu (row 0) and refits with draws_mu (n_draw rows), in one batch; returns
    m_eff = mean over draws of sum_k (mu_k - base_k) [ln P_k(draw) - ln P_k(base)], and the base fit's ln L_star.\"\"\"
    mu = jnp.concatenate([base_mu[None], draws_mu])
    r = solve_logsplit_realisations(*lib_args(lib), jnp.zeros((mu.shape[0], 4, N_KIN), jnp.float32), mu,
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        B = lib['aF'].T + EPS[:, None] * lib['mF'].T
        lnP = jnp.log(jnp.maximum(r['w'] @ B.T, 1e-30)) - jnp.log(jnp.maximum(r['w'] @ lib['mF'], 1e-30))
    return jnp.mean(jnp.sum((draws_mu - base_mu[None]) * (lnP[1:] - lnP[0][None]), axis=1)), jnp.sum(lnP[0])


@jax.jit
def refit_rowweights(lib, rw):
    \"\"\"The data fit with GH row weights rw (4, n_kin): a row's chi2 counts rw times (0 = left out).\"\"\"
    a = list(lib_args(lib))
    for k in range(4):
        a[10 + k] = jnp.where(rw[k] > 0, a[10 + k] / jnp.sqrt(jnp.maximum(rw[k], 1e-30)), 1e10)
    r = solve_logsplit_realisations(*a, jnp.zeros((1, 4, N_KIN), jnp.float32), jnp.ones((1, N_STAR), jnp.float32),
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    return r['w'][0]


def gh_bin_bootstrap(lib, w_fit, seed):
    \"\"\"m_eff_GH by a Poisson(1) weight per sky bin, refitted (N_DRAW_GH refits).\"\"\"
    rng = np.random.default_rng(seed)
    c_full = chi2_rows(lib, w_fit)
    m = 0.0
    for _ in range(N_DRAW_GH):
        mu = rng.poisson(1.0, N_BINS).astype(float)
        rw = np.ones((4, N_KIN))
        for b, cols in enumerate(BIN_ROWS):
            rw[:, cols] = mu[b]
        dc = chi2_rows(lib, refit_rowweights(lib, jnp.asarray(rw, jnp.float32))) - c_full
        m += float(np.sum([(mu[b] - 1.0) * (-0.5) * dc[:, cols].sum() for b, cols in enumerate(BIN_ROWS)]))
    return m / N_DRAW_GH
print('ring density: %d PM-only stars; the observed (v_R, v_T) density spans %.2e - %.2e (km/s)^-2'
      % (np.isfinite(P_RING).sum(), np.nanmin(P_RING), np.nanmax(P_RING)))'''

CELL7 = '''# 2. Run (resumable)'''

CELL8 = '''OUTF = GRID_OUT + 'meff_bootstrap.jsonl'
done = {json.loads(l)['index'] for l in open(OUTF) if l.strip()} if os.path.exists(OUTF) else set()
todo = [x for x in MODELS if x['index'] not in done]
print('%d of %d models done; %d to go' % (len(done), len(MODELS), len(todo)))
t_start = time.time()
for n, x in enumerate(todo):
    t0 = time.time()
    th = {k: jnp.float32(x['theta'][k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA)
    lib = stages['pass2'](th, stages['pass1'](th))
    row = dict(index=x['index'], theta=x['theta'], tl=[], gh_bin=[], star_cv=[], star_boot=[], star_boot_centred=[])
    for r in range(REPEATS):
        fo, fmu = cv_folds(N_STAR, K, seed=SEED + 100 + r)
        nh = meff_draws(N_KIN, N_STAR, N_GH, 0, seed=SEED + 200 + r)[0]
        mk, ms, w_fit = bootstrap_and_star_cv(lib, jnp.asarray(fmu, jnp.float32), jnp.asarray(fo), jnp.asarray(nh, jnp.float32))
        row['tl'].append(float(mk))
        row['star_cv'].append(float(ms))
        row['gh_bin'].append(gh_bin_bootstrap(lib, w_fit, SEED + 400 + r))
        rng = np.random.default_rng(SEED + 500 + r)
        ones = np.ones(N_STAR)
        m1, lnl = star_bootstrap(lib, jnp.asarray(ones, jnp.float32), jnp.asarray(rng.poisson(1.0, (N_DRAW_STAR, N_STAR)), jnp.float32))
        row['star_boot'].append(float(m1))
        if r == 0:
            om = centring_weights(lib, w_fit)
            row['omega'] = dict(max=float(om.max()), min=float(om.min()), ess_fraction=float(om.sum() ** 2 / (om ** 2).sum() / N_STAR))
            row['chi2_kin'] = float(chi2_rows(lib, w_fit).sum())
            row['lnL_star'] = float(lnl)
        m2, _ = star_bootstrap(lib, jnp.asarray(om, jnp.float32), jnp.asarray(rng.poisson(om, (N_DRAW_STAR, N_STAR)), jnp.float32))
        row['star_boot_centred'].append(float(m2))
    row['sec'] = time.time() - t0
    with open(OUTF, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    rate = (time.time() - t_start) / (n + 1)
    print('#%4d (%3.0f s, ETA %.0f min): GH Thomas & Lipka %s, per-bin bootstrap %s | stars: CV %s, bootstrap %s, '
          'centred bootstrap %s (omega max %.1f, ESS %.2f)'
          % (x['index'], row['sec'], rate * (len(todo) - n - 1) / 60, np.round(row['tl'], 1), np.round(row['gh_bin'], 1),
             np.round(row['star_cv'], 1), np.round(row['star_boot'], 1), np.round(row['star_boot_centred'], 1),
             row['omega']['max'], row['omega']['ess_fraction']), flush=True)
    del lib'''

CELL9 = '''# 3. Summary'''

CELL10 = '''import matplotlib.pyplot as plt
rows = [json.loads(l) for l in open(OUTF) if l.strip()]
KEYS = ('tl', 'gh_bin', 'star_cv', 'star_boot', 'star_boot_centred')
names = dict(tl='GH Thomas & Lipka', gh_bin='GH per-bin bootstrap', star_cv='stars cross-validation',
             star_boot='stars bootstrap', star_boot_centred='stars bootstrap, model-centred')
S = {k: np.array([r[k] for r in rows], float) for k in KEYS}
c2 = np.array([r['chi2_kin'] for r in rows])
l2 = np.array([-2 * r['lnL_star'] for r in rows])
summary = {}
print('%d models x %d repeats, lambda 10^%g' % (len(rows), REPEATS, LOG10_LAMBDA))
print('%-32s %8s %8s %10s %10s' % ('', 'mean', 'noise', 'spread', 'slope'))
for k in KEYS:
    v = S[k]
    m = v.mean(1)
    noise = np.sqrt(np.mean(v.var(1, ddof=1)))
    spread = np.sqrt(max(m.var(ddof=1) - noise ** 2 / v.shape[1], 0.0))
    mis = c2 if k in ('tl', 'gh_bin') else l2
    slope = float(np.polyfit(mis, 2 * m, 1)[0])
    summary[k] = dict(mean=float(m.mean()), noise_one_estimate=float(noise), spread_across_models=float(spread),
                      slope_2meff_per_unit_misfit=slope)
    print('%-32s %8.1f %8.1f %10.1f %+10.3f' % (names[k], m.mean(), noise, spread, slope))
print('(noise = scatter of one estimate over repeats; spread = across models, noise removed; slope = 2 m_eff per unit of '
      'chi2_kin for GH, of -2 ln L_star for the stars)')
for a, b in (('gh_bin', 'tl'), ('star_boot', 'star_cv'), ('star_boot_centred', 'star_cv'), ('star_boot_centred', 'star_boot')):
    ma, mb = S[a].mean(1), S[b].mean(1)
    d = S[a] - S[b]
    nz = np.sqrt(np.mean(d.var(1, ddof=1)))
    sd = np.sqrt(max(d.mean(1).var(ddof=1) - nz ** 2 / d.shape[1], 0.0))
    summary[a + '_vs_' + b] = dict(ratio=float(np.mean(ma / mb)), corr=float(np.corrcoef(ma, mb)[0, 1]),
                                   spread_of_difference=float(sd))
    print('%-32s vs %-30s ratio %.2f, correlation across models %+.2f, spread of the difference %.1f'
          % (names[a], names[b], np.mean(ma / mb), np.corrcoef(ma, mb)[0, 1], sd))
om = np.array([[r['omega']['max'], r['omega']['ess_fraction']] for r in rows])
print('centring weights: max omega median %.1f (largest %.1f); effective sample fraction median %.2f (smallest %.2f)'
      % (np.median(om[:, 0]), om[:, 0].max(), np.median(om[:, 1]), om[:, 1].min()))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
axs[0].errorbar(S['tl'].mean(1), S['gh_bin'].mean(1), xerr=S['tl'].std(1, ddof=1), yerr=S['gh_bin'].std(1, ddof=1), fmt='o', ms=4)
axs[0].set_xlabel('m_eff_GH, Thomas & Lipka')
axs[0].set_ylabel('m_eff_GH, per-bin bootstrap')
for k, c in (('star_cv', 'C2'), ('star_boot', 'C0'), ('star_boot_centred', 'C3')):
    axs[1].errorbar(l2, S[k].mean(1), yerr=S[k].std(1, ddof=1), fmt='o', ms=4, color=c, label=names[k])
axs[1].set_xlabel('-2 ln L_star of the fit')
axs[1].set_ylabel('m_eff_star')
axs[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(GRID_OUT + 'meff_bootstrap.png', dpi=110)
plt.show()
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in summary.items()}, indent=1))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10)]
cells = []
for t, s in CELLS:
    lines = s.split('\n')
    c = {'cell_type': t, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
    if t == 'code':
        c['execution_count'] = None
        c['outputs'] = []
    cells.append(c)
nb = {'cells': cells, 'metadata': {'colab': {'provenance': []},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(A.out, 'w'), indent=1)
print('wrote %s (%d cells)' % (A.out, len(cells)))
