#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_hm2.ipynb (2026-11-21): history matching zoomed in at the new
temperature, seeded with the hm_v1 run.
  - the temperature S2 by the near-twin method: each of the best seed models and its near-twin (M_bh x 1.001) refitted
    to 32 paired data realisations; S2 = the mean twin sigma_dAIC (the model's own noise for a negligible change),
    with the variance-to-mean check T = (sigma^2 - sigma_twin^2) / (4 |dAIC|) on the anchored no-BH pairs
    (devlog 2026-11-21: T 1.4-3.4 for M_bh-only pairs, <= 8 for BH / no-BH pairs with the other parameters free);
  - the prior uniform in M/L and in the remnant fraction f_rem = M_rem / M_star (the log-uniform M_rem prior pushed
    M/L up along the M/L - M_rem degeneracy: reweighting hm_v1 moved M/L 9.81 -> 9.37, truth 9.32), and a wider M/L
    range (0.7-1.3 x the truth);
  - the 1280 hm_v1 models seed the emulator (the same pipeline, checked); new waves are drawn where the emulator still
    allows a plausible fit at T = 15 S2;
  - progress bars (tqdm) for the model runs, the temperature section and emcee.
The emulator code of emulator_hm.py is embedded. Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body
DOPRI5 notebook, as build_hybrid_grid_nb.py does.
    python build_hybrid_hm2_nb.py [--out SchwarMAX_OmegaCen_hybrid_hm2.ipynb]
CPU smoke test: python test_hybrid_hm2_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm2.ipynb'))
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

_em = open(os.path.join(HERE, 'emulator_hm.py')).read()
EMULATOR_SRC = _em[_em.index('"""'):] if _em.startswith('#!') else _em

CELL0 = r'''# Hybrid $\omega$ Cen model: history matching at the new temperature (seeded with hm_v1)

The flattened mock (truth $M_\bullet = 2\times10^4\,M_\odot$, $i = 132°$), the pipeline of hm_v1 (bootstrap
$m_{\rm eff,star}$, 6 × 100 iterations, the AIC terms in full float32), and three changes:

1. **The temperature.** $S^2$ = the near-twin floor: each of the `CAL_N` best seed models and its near-twin
   ($M_\bullet$ × 1.001) are refitted to the same 32 data realisations (GH maps + errors × normals, a Poisson bootstrap
   of the stars); $S^2$ = the mean $\sigma_{\Delta\rm AIC}$ of the twins, the model's own noise for a negligible change
   (8–9 on 2026-11-21). The check: for a proper likelihood, ${\rm Var}(\Delta) = 4\,|\Delta|$ against the truth, so
   $T = (\sigma^2 - \sigma^2_{\rm twin})/4|\Delta{\rm AIC}|$ on the anchored no-BH pairs estimates the AIC's inflation
   (2026-11-21: 1.4–3.4 for $M_\bullet$-only pairs, ≤ 8 for BH/no-BH pairs with the other parameters free). The mean pairwise
   σ of the 8 best models (26.9) was not a temperature: σ grows with the separation of the pair.
2. **The prior.** Uniform in M/L and in the remnant fraction $f_{\rm rem} = M_{\rm rem}/M_\star$ ($M_\star$ = M/L × the MGE light),
   instead of log-uniform in $M_{\rm rem}$. Along the M/L–$M_{\rm rem}$ degeneracy the log-uniform prior pushed M/L up;
   reweighting hm_v1 to this prior moved M/L from 9.81 to 9.37 (truth 9.32) and log $M_{\rm rem}$ from 5.50 to 5.62 (5.61).
   The M/L range is widened to 0.7–1.3 × the truth so the posterior is not cut by the box. `PRIOR = 'design'` restores
   the old prior (both are printed). The posterior after wave 0 (the seed alone) is restricted to the seed's box: the
   widened M/L range has no models until wave 1, and the emulator only extrapolates there (it predicts AICs ~30 below
   the best seed model, with an uncertainty of ~40).
3. **Zoomed sampling.** The 1280 hm_v1 models seed the emulator (their pipeline settings are checked against this one);
   new waves of 256 models go where a plausible fit (ΔAIC < 15 $S^2$ ≈ 120) cannot be ruled out, plus 10% anywhere in
   the box. After every wave: the posterior three ways (emulator on 2¹⁸ Sobol points, emcee on it, the models weighted
   by exp(−ΔAIC/2$S^2$) × prior / design density) and the stopping rule (CV error ≤ 2 $S^2$ for ΔAIC < 10 $S^2$, medians
   moved ≤ 0.2 σ).

**Time on the L4** (estimates): the temperature section ~4 min; each wave ~2.8 h (256 × 39 s); up to 3 waves.
Resumable. **Files on Drive:** no new upload (the hm_v1 package files; `results/grid/hm_v1/` must be there).
**Paste back** the printed output of sections 4–7.'''

CELL1 = '''# Set-up'''

CELL2 = INSTALL + '''
import os, sys, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'emcee', 'corner'], check=False)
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
import numpy as np, json, time, pickle
from tqdm.auto import tqdm

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas', 'cluster_hybrid_sigma', 'cluster_hybrid_meff_boot',
         'cluster_hybrid_aic_precision')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster_hybrid.py and nnls_star.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_realisations

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
'''

CELL3 = '''# Data (as in the hm notebook)'''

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
p_true = dict(meta['truth_params'], inc_deg=meta['inclination_deg'])
L_TOT = float(np.sum(mge_obs['L']))                  # the MGE light: M_star = M/L x L_TOT
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los); truth M_star %.4g, f_rem = M_rem / M_star %.3f'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()),
         p_true['ML'] * L_TOT, p_true['M_rem'] / (p_true['ML'] * L_TOT)))'''

CELL5 = '''# 1. The emulator and the history matching (`discrete_test/emulator_hm.py`)'''

CELL6 = EMULATOR_SRC

CELL7 = '''# 2. The model (hm_v1's pipeline)

`model_batch` evaluates `N_PER_CALL` models per call; the stage functions serve the temperature section.'''

CELL8 = '''N_MAIN, N_TAIL = 5000, 500
MEFF_STAR = 'boot_centred'
N_DRAW_STAR = 20
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
BOOT_SEED = 20261120
AIC_PRECISION = 'highest'
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
LOG10_LAMBDA_REF = 2.0
N_PER_CALL = 4
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC_control', 'm_eff_kin_control', 'chi2_3d',
        'chi2_2d', 'omega_max')
PARAMS = HM_PARAMS

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, lambdas=LAMBDAS,
                                    meff_star=MEFF_STAR, star_rings=RINGS, n_draw_star=N_DRAW_STAR,
                                    boot_seed=BOOT_SEED, aic_precision=AIC_PRECISION, **FAST)


def batch_theta(rows):
    # a list of parameter dicts -> the dict of (N_PER_CALL,) arrays model_batch takes (padded with the last row)
    rows = list(rows) + [rows[-1]] * (N_PER_CALL - len(rows))
    th = {k: jnp.asarray([r[k] for r in rows], jnp.float32) for k in PARAMS}
    th['log10_lambda'] = jnp.full(N_PER_CALL, LOG10_LAMBDA_REF, jnp.float32)
    return th


t0 = time.time()
batch_c = stages['model_batch'].lower(batch_theta([p_true])).compile()
print('model_batch (%d models x %d lambdas) compiled in %.0f s' % (N_PER_CALL, len(LAMBDAS), time.time() - t0))

# for the temperature section: one library, the pipeline's solve with the AIC terms, and refits to realisations
EPS, NOISE = jnp.asarray(eps_star, jnp.float32), jnp.asarray(noise_h, jnp.float32)
_has_los = star_inputs['ivar'][0, :, 2] > 0
_p, _c, _r = _ring_density(star_inputs['XY'] / (meta['distance_kpc'] / 206264.80624709636), star_inputs['v'],
                           _has_los, RINGS)
P_RING, CENTRE, RING_OF = jnp.asarray(_p, jnp.float32), jnp.asarray(_c), jnp.asarray(_r, jnp.int32)
BOOT_KEY = jax.random.PRNGKey(BOOT_SEED)
_rng = np.random.default_rng(20261106)                # the realisations of the sigma_dAIC notebooks
N_CAL = 32
NH = jnp.asarray(np.concatenate([np.zeros((1, 4, N_KIN)), _rng.standard_normal((N_CAL, 4, N_KIN))]), jnp.float32)
MU = jnp.asarray(np.concatenate([np.ones((1, N_STAR)), _rng.poisson(1.0, (N_CAL, N_STAR))]), jnp.float32)


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@jax.jit
def solve_aic(lib, log10_lam):
    # the pipeline's AIC of one library at one lambda (solve_logsplit_aic_boot + aic_terms_boot in full float32)
    A_st, M_st = lib['aF'].T, lib['mF'].T
    out = solve_logsplit_aic_boot(*lib_args(lib), NOISE, lib['weights'][0], A_st, P_RING, CENTRE, RING_OF, BOOT_KEY,
                                  lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'],
                                  n_outer_b=FAST['n_outer_b'], n_inner_b=FAST['n_inner_b'], linsolve=FAST['linsolve'],
                                  precision=FAST['solve_precision'], n_rings=len(RINGS), n_draw=N_DRAW_STAR)
    with jax.default_matmul_precision('highest'):
        t = aic_terms_boot(out, NOISE, [lib['A_h%d' % k] for k in (1, 2, 3, 4)], lib['gamma_kin'], lib['e_h'],
                           lib['y_h'], A_st, M_st, EPS)
    return t['AIC_TL']


@jax.jit
def refit(lib, log10_lam):
    # the data fit refitted to every realisation (row 0 = the data): chi2_kin and sum mu_k ln P_k per realisation
    r = solve_logsplit_realisations(*lib_args(lib), NH, MU, lib['weights'][0], lambda_reg=10.0 ** log10_lam,
                                    n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
                                    precision=FAST['solve_precision'])
    return r['chi2_kin'], r['lnL_star']


def library(p):
    th = {k: jnp.float32(p[k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    return jax.block_until_ready(stages['pass2'](th, stages['pass1'](th)))'''

CELL9 = '''# 3. Settings (edit this cell)

`SEED_TAG` is the run whose models seed this one; `RUN_TAG` names this run's folder. A changed setting (except
`N_WAVES`, the stopping rule, `N_Q` and the emcee settings) is refused for an existing `RUN_TAG`.'''

CELL10 = '''SEED_TAG = 'hm_v1'
RUN_TAG = 'hm2_v1'
RANGES = dict(M_bh=(1e2, 1e5), ML=(0.7 * p_true['ML'], 1.3 * p_true['ML']), M_rem=(10 ** 4.5, 10 ** 6.2),
              a_rem=(0.5 * p_true['a_rem'], 2.0 * p_true['a_rem']), inc_deg=(95.0, 154.0))
LOG = dict(M_bh=True, M_rem=True, a_rem=True)
PRIOR = 'uniform_frem'    # 'uniform_frem': uniform in M/L and f_rem = M_rem / M_star (up to F_REM_MAX); 'design': uniform in the cube
F_REM_MAX = 0.7
S2_SOURCE = 'twin'        # 'twin': the near-twin floor measured in section 4; or a number, e.g. 8.0
T_FACTOR = 15             # plausibility threshold T = T_FACTOR x S2 on AIC - AIC_min
CAP_FACTOR = 3            # the emulator's targets capped at CAP_FACTOR x T
I_CUT = 3.0
N_WAVE, FRAC_OUT, N_WAVES = 256, 0.1, 3
NOISE_FLOOR, LS_MIN, ROTATE, CV_K = 5.0, 0.05, True, 10
STOP_CV_FACTOR, STOP_SHIFT = 2.0, 0.2    # stop when the CV rms (dAIC < 10 S2) <= STOP_CV_FACTOR x S2 and the medians moved <= STOP_SHIFT
N_Q = 2 ** 18
EMCEE_MAX_STEPS, EMCEE_BLOCK = 20000, 2000
BOX_SEED, STREAM_SEED, Q_SEED = 20261125, 20261126, 20261127
CAL_N, CAL_TWIN = 4, 1.001                # the temperature: the CAL_N best seed models and their near-twins (M_bh x CAL_TWIN)
SEC_PER_MODEL = 39.0                      # measured in hm_v1
_q_min = min(mge_obs['q_obs'])
_lo = {k: (np.log10(RANGES[k][0]) if LOG.get(k) else RANGES[k][0]) for k in PARAMS}
_span = {k: ((np.log10(RANGES[k][1]) if LOG.get(k) else RANGES[k][1]) - _lo[k]) for k in PARAMS}


def physical(U):
    i = RANGES['inc_deg'][0] + np.atleast_2d(U)[:, 4] * (RANGES['inc_deg'][1] - RANGES['inc_deg'][0])
    return np.abs(np.cos(np.radians(i))) < _q_min


def f_rem_of(U):
    U = np.atleast_2d(U)
    ml = _lo['ML'] + U[:, 1] * _span['ML']
    return 10 ** (_lo['M_rem'] + U[:, 2] * _span['M_rem']) / (ml * L_TOT)


def log_prior(U):
    # log prior density in the unit cube (up to a constant): 'uniform_frem' = the Jacobian of log10 M_rem -> f_rem
    if PRIOR == 'design':
        return np.zeros(len(np.atleast_2d(U)))
    f = f_rem_of(U)
    return np.where(f <= F_REM_MAX, np.log(np.maximum(f, 1e-300)), -np.inf)


TRUTH_PLOT = [np.log10(p_true[k]) if LOG.get(k) else p_true[k] for k in PARAMS]
OUT = WS + 'results/grid/%s/' % RUN_TAG
SEED_DIR = WS + 'results/grid/%s/' % SEED_TAG
os.makedirs(OUT, exist_ok=True)
print('prior %s; M/L range %.2f-%.2f; up to %d waves of %d models (~%.1f h per wave, an estimate)'
      % (PRIOR, *RANGES['ML'], N_WAVES, N_WAVE, N_WAVE * SEC_PER_MODEL / 3600))'''

CELL11 = '''# 4. The seed run and the temperature

The seed models are re-expressed in this run's box (their pipeline settings must equal this notebook's). The
temperature: the `CAL_N` best seed models, each with its near-twin and its no-BH version (other parameters fixed),
rebuilt and refitted to the 32 realisations (saved to `calibration.json`; read back on a re-run).'''

CELL12 = '''_sdes = json.load(open(SEED_DIR + 'design.json'))
SEED_SET = _sdes['settings']
_pipe = dict(lambdas=LAMBDAS, log10_lambda_ref=LOG10_LAMBDA_REF, fast={k: str(v) for k, v in FAST.items()},
             meff_star=MEFF_STAR, n_draw_star=N_DRAW_STAR, rings=RINGS, boot_seed=BOOT_SEED, aic_precision=AIC_PRECISION,
             n_main=N_MAIN, n_tail=N_TAIL, dict=DICT_NAME)
_pipe = json.loads(json.dumps(_pipe))
_bad = [k for k in _pipe if SEED_SET.get(k) != _pipe[k]]
assert not _bad, 'the seed run %s used a different pipeline (%s): it cannot seed this one' % (SEED_TAG, _bad)
for k in PARAMS:
    assert RANGES[k][0] <= SEED_SET['ranges'][k][0] * (1 + 1e-9) and RANGES[k][1] >= SEED_SET['ranges'][k][1] * (1 - 1e-9), \\
        'the seed box is not inside this box in %s' % k
SEED_RES = [json.loads(l) for l in open(SEED_DIR + 'results.jsonl') if l.strip()]
SEED_RANGES, SEED_LOG = SEED_SET['ranges'], SEED_SET['log']
_vol = np.prod([((np.log10(RANGES[k][1] / RANGES[k][0]) if LOG.get(k) else RANGES[k][1] - RANGES[k][0])
                 / (np.log10(SEED_RANGES[k][1] / SEED_RANGES[k][0]) if SEED_LOG.get(k) else SEED_RANGES[k][1] - SEED_RANGES[k][0]))
                for k in PARAMS])
_SEED_EMS = {}
_slo = {k: (np.log10(SEED_RANGES[k][0]) if SEED_LOG.get(k) else SEED_RANGES[k][0]) for k in PARAMS}
_shi = {k: (np.log10(SEED_RANGES[k][1]) if SEED_LOG.get(k) else SEED_RANGES[k][1]) for k in PARAMS}


def in_seed_box(U):
    # points of THIS box that lie inside the seed run's box (the wave-0 posterior is restricted to it: the widened
    # M/L range has no models until wave 1, and the emulator only extrapolates there)
    U = np.atleast_2d(U)
    v = np.stack([_lo[k] + U[:, j] * _span[k] for j, k in enumerate(PARAMS)], axis=1)
    return np.all((v >= np.array([_slo[k] for k in PARAMS]) - 1e-9) & (v <= np.array([_shi[k] for k in PARAMS]) + 1e-9), axis=1)


def seed_density(U):
    # the seed design's density at points U of THIS box, relative to this box's uniform density
    th = unit_to_theta(U, RANGES, LOG)
    Uo = theta_to_unit(th, SEED_RANGES, SEED_LOG)
    inside = np.all((Uo >= -1e-9) & (Uo <= 1 + 1e-9), axis=1)
    regs = []
    for w in _sdes['waves'][1:]:
        k = w['wave'] - 1
        if k not in _SEED_EMS:
            _SEED_EMS[k] = Emulator.from_state(pickle.load(open(SEED_DIR + 'emulator_after_wave%d.pkl' % k, 'rb'))[0])
        regs.append((w['n_in'], w['region_fraction'], in_region(_SEED_EMS[k], Uo, w['I_cut'], physical)))
    q = design_density(Uo, sum(r['source'] == 'box' for r in SEED_RES), regs)
    return np.where(inside, q * _vol, 0.0)


print('seed %s: %d models, AIC min %.1f; box volume ratio (this / seed) %.2f' % (SEED_TAG, len(SEED_RES),
      min(r['AIC_best'] for r in SEED_RES), _vol))

_fc = OUT + 'calibration.json'
if os.path.isfile(_fc):
    CAL = json.load(open(_fc))
else:
    anchors = sorted(SEED_RES, key=lambda r: r['AIC_best'])[:CAL_N]
    CAL = dict(anchors=[])
    for a in tqdm(anchors, desc='temperature: anchors', unit='anchor'):
        lam = jnp.float32(a['log10_lambda_best'])
        rec = dict(index=a['index'], theta=a['theta'], lam=a['log10_lambda_best'], seed_AIC=a['AIC_best'])
        for lab, th in (('ref', a['theta']), ('twin', dict(a['theta'], M_bh=a['theta']['M_bh'] * CAL_TWIN)),
                        ('noBH', dict(a['theta'], M_bh=1e2))):
            lib = library(th)
            aic = float(solve_aic(lib, lam))
            c2, ll = (np.asarray(v, float) for v in jax.block_until_ready(refit(lib, lam)))
            rec[lab] = dict(AIC=aic, chi2=c2.tolist(), lnL=ll.tolist())
            del lib
        real = {lab: np.asarray(rec[lab]['chi2'])[1:] - 2 * np.asarray(rec[lab]['lnL'])[1:] for lab in ('ref', 'twin', 'noBH')}
        rec['sigma_twin'] = float((real['twin'] - real['ref']).std(ddof=1))
        rec['sigma_twin_gh'] = float((np.asarray(rec['twin']['chi2'])[1:] - np.asarray(rec['ref']['chi2'])[1:]).std(ddof=1))
        rec['d_noBH'] = rec['noBH']['AIC'] - rec['ref']['AIC']
        rec['sigma_noBH'] = float((real['noBH'] - real['ref']).std(ddof=1))
        rec['T_noBH'] = (rec['sigma_noBH'] ** 2 - rec['sigma_twin'] ** 2) / (4 * abs(rec['d_noBH']))
        CAL['anchors'].append(rec)
    json.dump(CAL, open(_fc, 'w'), indent=1)
for rec in CAL['anchors']:
    print('   anchor #%-5d (M_bh %.3g): AIC rebuilt %.1f (seed %.1f) | twin: dAIC %+.1f, sigma %.1f (GH part %.1f) | '
          'no BH: dAIC %+.1f, sigma %.1f, z %.2f, T = (sigma^2 - sigma_twin^2) / 4|dAIC| %.2f'
          % (rec['index'], rec['theta']['M_bh'], rec['ref']['AIC'], rec['seed_AIC'], rec['twin']['AIC'] - rec['ref']['AIC'],
             rec['sigma_twin'], rec['sigma_twin_gh'], rec['d_noBH'], rec['sigma_noBH'], rec['d_noBH'] / rec['sigma_noBH'],
             rec['T_noBH']))
S2_TWIN = float(np.mean([r['sigma_twin'] for r in CAL['anchors']]))
T_CHECK = [r['T_noBH'] for r in CAL['anchors']]
S2 = S2_TWIN if S2_SOURCE == 'twin' else float(S2_SOURCE)
T_PLAUS, CAP = T_FACTOR * S2, CAP_FACTOR * T_FACTOR * S2
print('TEMPERATURE: near-twin floor S2_twin = %.2f (mean over %d anchors; range %.1f-%.1f); variance-to-mean check T on the '
      'no-BH pairs: %s (median %.2f); ADOPTED S2 = %.2f (%s) -> plausibility threshold T = %.0f, cap %.0f'
      % (S2_TWIN, len(CAL['anchors']), min(r['sigma_twin'] for r in CAL['anchors']), max(r['sigma_twin'] for r in CAL['anchors']),
         np.round(T_CHECK, 2).tolist(), np.median(T_CHECK), S2, S2_SOURCE, T_PLAUS, CAP))'''

CELL13 = '''# 5. Run the waves (resumable)

Wave 0 is the seed (no models run). Per later wave: its design (saved before it runs), its models (`results.jsonl`,
progress bar), the emulator on every model so far, the posterior three ways and the stopping rule.'''

CELL14 = '''import matplotlib.pyplot as plt
import corner

SETTINGS = json.loads(json.dumps(dict(
    seed_tag=SEED_TAG, pipeline=_pipe, ranges=RANGES, log=LOG, prior=PRIOR, f_rem_max=F_REM_MAX, S2=round(S2, 4),
    T=round(T_PLAUS, 4), cap=round(CAP, 4), I_cut=I_CUT, n_wave=N_WAVE, frac_out=FRAC_OUT, noise_floor=NOISE_FLOOR,
    ls_min=LS_MIN, rotate=ROTATE, cv_k=CV_K, seeds=[BOX_SEED, STREAM_SEED, Q_SEED])))
_df, _resf = OUT + 'design.json', OUT + 'results.jsonl'
if os.path.isfile(_df):
    DES = json.load(open(_df))
    assert DES['settings'] == SETTINGS, 'results/grid/%s was run with DIFFERENT settings: use a new RUN_TAG' % RUN_TAG
else:
    DES = dict(settings=SETTINGS, waves=[], n_box=0)
if not DES['waves']:                                  # wave 0 = the seed models, re-expressed in this box
    _U0 = theta_to_unit([r['theta'] for r in SEED_RES], RANGES, LOG)
    with open(_resf, 'w') as f:
        for r, u in zip(SEED_RES, _U0):
            f.write(json.dumps(dict(r, u=[float(x) for x in u], wave=0, source='seed', seed_index=r['index'])) + '\\n')
    DES['waves'].append(dict(wave=0, points=[dict(index=r['index']) for r in SEED_RES], n_in=0, n_box_new=0, I_cut=None,
                             region_fraction=1.0))
    json.dump(DES, open(_df, 'w'), indent=1)
Q = box_sobol(N_Q, Q_SEED)
Q_PLOT = unit_to_plot(Q, RANGES, LOG)
Q_LP = log_prior(Q)
Q_F = f_rem_of(Q)


def load_results():
    return [json.loads(l) for l in open(_resf) if l.strip()]


def design_density_all(U, res):
    # the density of every design point so far at U, relative to this box's uniform density
    n_seed = sum(r['source'] == 'seed' for r in res)
    n_box = sum(r['source'] == 'box' for r in res)
    q = n_seed * seed_density(U) + n_box
    for w in DES['waves'][1:]:
        if any(r['wave'] == w['wave'] for r in res):
            e = emulator_after(w['wave'] - 1)[0]
            q = q + w['n_in'] * in_region(e, U, w['I_cut'], physical) / max(w['region_fraction'], 1e-12)
    return q / len(res)


def plan_wave(k):
    if k < len(DES['waves']):
        return DES['waves'][k]
    em, stats = emulator_after(k - 1)[:2]
    post = json.load(open(OUT + 'posterior_wave%d.json' % (k - 1)))
    n_out = int(round(FRAC_OUT * N_WAVE))
    u_in, frac = select_region(em, N_WAVE - n_out, STREAM_SEED + k, stats['I_cut'], physical)
    nb = DES['n_box']
    u_out = box_sobol(nb + n_out, BOX_SEED)[nb:]
    ok = physical(u_out)
    U = np.vstack([u_in, u_out[ok]])
    src = ['region'] * len(u_in) + ['box'] * int(ok.sum())
    start = max(max(r['index'] for r in SEED_RES) + 1, 1 + max(p['index'] for w in DES['waves'] for p in w['points']))
    pts = [dict(index=start + j, wave=k, source=s, u=[float(x) for x in u], theta=th)
           for j, (u, s, th) in enumerate(zip(U, src, unit_to_theta(U, RANGES, LOG)))]
    plan = dict(wave=k, points=pts, n_in=len(u_in), n_box_new=len(pts) - len(u_in), I_cut=stats['I_cut'],
                region_fraction=post['region_fraction'], accepted_fraction=frac)
    DES['waves'].append(plan)
    DES['n_box'] = nb + n_out
    json.dump(DES, open(_df, 'w'), indent=1)
    print('wave %d planned: %d models (%d in the region, %.3f of the box; %d anywhere)'
          % (k, len(pts), len(u_in), post['region_fraction'], len(pts) - len(u_in)), flush=True)
    return plan


def run_points(plan):
    if plan['wave'] == 0:
        return
    done = {r['index'] for r in load_results()}
    todo = [p for p in plan['points'] if p['index'] not in done]
    if not todo:
        return
    bar = tqdm(total=len(plan['points']), initial=len(plan['points']) - len(todo), desc='wave %d' % plan['wave'],
               unit='model')
    for b in range(0, len(todo), N_PER_CALL):
        rows = todo[b:b + N_PER_CALL]
        t0 = time.time()
        r = jax.block_until_ready(batch_c(batch_theta([p['theta'] for p in rows])))
        dt = time.time() - t0
        n = len(rows)
        kb = np.argmin(np.asarray(r['AIC'])[:n], axis=1)
        np.savez(OUT + 'weights_%06d.npz' % rows[0]['index'], index=np.array([q['index'] for q in rows]),
                 weights=np.asarray(r['weights'])[np.arange(n), kb].astype(np.float32),
                 log10_lambda=np.asarray(LAMBDAS)[kb])
        m2l = np.asarray(r['chi2_kin'], float) - 2 * np.asarray(r['lnL_star'], float)
        with open(_resf, 'a') as f:
            for j, p in enumerate(rows):
                line = dict(index=p['index'], wave=p['wave'], source=p['source'], u=p['u'], theta=p['theta'],
                            log10_lambdas=list(LAMBDAS), **{k: np.asarray(r[k][j], float).tolist() for k in KEYS},
                            AIC_best=float(r['AIC_best'][j]), log10_lambda_best=float(r['log10_lambda_best'][j]),
                            m2lnL=m2l[j].tolist(), m2lnL_best=float(m2l[j].min()),
                            valid_fraction=float(r['valid_fraction'][j]), sec_per_model=dt / n)
                f.write(json.dumps(line) + '\\n')
        bar.update(n)
        bar.set_postfix(s_per_model='%.1f' % (dt / n), best_AIC='%.1f' % float(np.min(np.asarray(r['AIC_best'])[:n])))
    bar.close()


_EM = {}


def emulator_after(k):
    res = [r for r in load_results() if r['wave'] <= k]
    if k in _EM and _EM[k][0].n_train == len(res):
        return _EM[k]
    f = OUT + 'emulator_after_wave%d.pkl' % k
    if os.path.isfile(f):
        es, stats = pickle.load(open(f, 'rb'))
        if len(es['y']) == len(res):
            _EM[k] = (Emulator.from_state(es), stats, res)
            return _EM[k]
    U, y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    t0 = time.time()
    em = Emulator(U, y, T_PLAUS, CAP, noise_floor=NOISE_FLOOR, ls_min=LS_MIN, rotate=ROTATE)
    stats, _ = calibrate(em, U, y, k=CV_K, I_cut=I_CUT, post_cut=10 * S2)
    stats['sec'] = time.time() - t0
    pickle.dump((em.state(), stats), open(f, 'wb'))
    _EM[k] = (em, stats, res)
    return _EM[k]


METHODS = (('emulator', 'emulator on 2^%d Sobol points' % int(np.log2(N_Q)), 'C0'), ('emcee', 'emcee on the emulator', 'C2'),
           ('design', 'models x prior / design density', 'C1'))


def posterior_after(k):
    f = OUT + 'posterior_wave%d.json' % k
    if os.path.isfile(f):
        return json.load(open(f))
    em, stats, res = emulator_after(k)
    U, y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    t0 = time.time()
    mu, sd = em.predict(Q)
    Iq = (mu - em.T) / np.sqrt(sd ** 2 + em.noise_var)
    V = float(np.mean((Iq < stats['I_cut']) & physical(Q)))
    box = physical(Q) & (in_seed_box(Q) if k == 0 else True)
    lw = np.where(box, -mu / (2 * S2), -np.inf)
    w_q = np.exp(lw + Q_LP - np.max(lw + Q_LP))
    w_q /= w_q.sum()
    w_qd = np.exp(lw - lw.max())                                    # the design prior, for comparison
    w_qd /= w_qd.sum()
    rng = np.random.default_rng(20261128 + k)
    start = np.clip(Q[rng.choice(len(Q), 64, p=w_q)] + 1e-4 * rng.standard_normal((64, 5)), 1e-4, 1 - 1e-4)
    lpk = log_prior if k > 0 else (lambda u: np.where(in_seed_box(u), log_prior(u), -np.inf))
    ch, tau, steps, acc = emcee_posterior(em, S2, start, physical, block=EMCEE_BLOCK, max_steps=EMCEE_MAX_STEPS,
                                          log_prior=lpk, progress=True)
    dA = y - y.min()
    wd = np.exp(-dA / (2 * S2) + log_prior(U) - np.max(log_prior(U))) / np.maximum(design_density_all(U, res), 1e-300)
    Zc, Zd = unit_to_plot(ch, RANGES, LOG), unit_to_plot(U, RANGES, LOG)
    samples = dict(emulator=(Q_PLOT, w_q, Q_F), emcee=(Zc, np.full(len(Zc), 1.0 / len(Zc)), f_rem_of(ch)),
                   design=(Zd, wd / wd.sum(), f_rem_of(U)))
    summ = {m: summarize(Z, w) for m, (Z, w, _) in samples.items()}
    summ['emulator_design_prior'] = summarize(Q_PLOT, w_qd)
    frem = {m: [float(x) for x in wquantile(fr, w, [0.16, 0.5, 0.84])] for m, (Z, w, fr) in samples.items()}
    pbh = {m: [float(np.sum(w[Z[:, 0] < 3.0])), float(np.sum(w[Z[:, 0] > 4.0]))] for m, (Z, w, _) in samples.items()}
    pbh['emulator_design_prior'] = [float(np.sum(w_qd[Q_PLOT[:, 0] < 3.0])), float(np.sum(w_qd[Q_PLOT[:, 0] > 4.0]))]
    best = sorted(res, key=lambda r: r['AIC_best'])[:10]
    post = dict(wave=k, n_models=len(res), AIC_min=float(y.min()), S2=S2, prior=PRIOR, cv=stats, region_fraction=V,
                summary=summ, f_rem=frem, p_Mbh_lt_1e3_gt_1e4=pbh,
                emulator_sd_at_posterior_p50_p90=[float(x) for x in wquantile(sd, w_q, [0.5, 0.9])],
                ess_design=ess(wd), ess_emulator=ess(w_q), n_within_2S2=int((dA < 2 * S2).sum()),
                n_within_10S2=int((dA < 10 * S2).sum()),
                emcee=dict(steps=steps, tau=[float(t) for t in tau], acceptance=acc),
                best=[dict(index=r['index'], wave=r['wave'], dAIC=r['AIC_best'] - float(y.min()),
                           log10_lambda=r['log10_lambda_best'], theta=r['theta']) for r in best], sec=time.time() - t0)
    json.dump(post, open(f, 'w'), indent=1)
    fig = None
    rng_box = [(np.log10(RANGES[k_][0]), np.log10(RANGES[k_][1])) if LOG.get(k_) else RANGES[k_] for k_ in PARAMS]
    for m, name, col in METHODS:
        Z, w, _ = samples[m]
        fig = corner.corner(Z, weights=w, fig=fig, labels=list(PARAMS), range=rng_box, bins=30 if m != 'design' else 15,
                            smooth=1.0, color=col, levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False,
                            plot_density=False, fill_contours=False, hist_kwargs=dict(density=True),
                            contour_kwargs=dict(linewidths=1.3))
    corner.overplot_lines(fig, TRUTH_PLOT, color='k', lw=1, ls='--')
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=n) for _, n, c in METHODS]
               + [plt.Line2D([], [], color='k', ls='--', label="the mock's truth")], loc='upper right', fontsize=12,
               frameon=False)
    fig.suptitle('after wave %d: %d models, S$^2$ = %.1f, prior %s; 1 and 2 sigma contours' % (k, len(res), S2, PRIOR),
                 fontsize=12)
    fig.savefig(OUT + 'corner_wave%d.png' % k, dpi=100)
    plt.show()
    return post


def report(post):
    c = post['cv']
    print('after wave %d: %d models (%d within 2 S2, %d within 10 S2 of the minimum), AIC min %.1f | emulator: CV rms %.1f '
          '(dAIC < 10 S2; stop at <= %.1f), bias %+.1f, z rms %.2f, noise sd %.1f; sd at the posterior %.1f / %.1f '
          '(2 S2 = %.1f) | region %.3f | ESS emulator %.0f, models %.1f'
          % (post['wave'], post['n_models'], post['n_within_2S2'], post['n_within_10S2'], post['AIC_min'],
             c['cv_rms_post'], STOP_CV_FACTOR * S2, c['cv_bias_T'], c['z_rms_T'], c['noise_sd'],
             *post['emulator_sd_at_posterior_p50_p90'], 2 * S2, post['region_fraction'], post['ess_emulator'],
             post['ess_design']))
    label = dict(emulator='emulator', emcee='emcee', design='models', emulator_design_prior='emulator, old prior')
    for j, k in enumerate(PARAMS):
        print('   %-14s truth %8.4g | ' % (('log10 ' if LOG.get(k) else '') + k, TRUTH_PLOT[j])
              + ' | '.join('%s %.4g [%.4g, %.4g]' % (label[m], post['summary'][m][k][1], post['summary'][m][k][0],
                                                       post['summary'][m][k][2])
                           for m in ('emulator', 'emcee', 'design', 'emulator_design_prior')))
    print('   %-14s truth %8.3f | ' % ('f_rem', p_true['M_rem'] / (p_true['ML'] * L_TOT))
          + ' | '.join('%s %.3f [%.3f, %.3f]' % (label[m], v[1], v[0], v[2]) for m, v in post['f_rem'].items()))
    print('   P(M_bh < 1e3), P(M_bh > 1e4) [prior 0.33, 0.33]: '
          + ', '.join('%s %.2f, %.2f' % (label[m], *v) for m, v in post['p_Mbh_lt_1e3_gt_1e4'].items()))
    print('   best models: ' + '; '.join('#%d (wave %d) +%.1f' % (b['index'], b['wave'], b['dAIC']) for b in post['best'][:5]),
          flush=True)


def stop_after(post, prev):
    if prev is None:
        return False, 'the seed'
    s, sp = post['summary']['emulator'], prev['summary']['emulator']
    shift = max(abs(s[k_][1] - sp[k_][1]) / max(0.5 * (s[k_][2] - s[k_][0]), 1e-12) for k_ in PARAMS)
    cv = post['cv']['cv_rms_post']
    ok = cv <= STOP_CV_FACTOR * S2 and shift <= STOP_SHIFT
    return ok, 'emulator CV rms %.1f (stop at <= %.1f); largest median shift %.2f of the half width (stop at <= %g)' % (
        cv, STOP_CV_FACTOR * S2, shift, STOP_SHIFT)


prev = None
for k in range(N_WAVES + 1):
    plan = plan_wave(k)
    run_points(plan)
    post = posterior_after(k)
    report(post)
    stop, why = stop_after(post, prev)
    print('   stopping rule after wave %d: %s -> %s' % (k, why, 'STOP' if stop else 'continue'), flush=True)
    prev = post
    if stop:
        DES['stopped_after'] = k
        json.dump(DES, open(_df, 'w'), indent=1)
        break
print('done: %d models in %s' % (len(load_results()), _resf))'''

CELL15 = '''# 6. The waves so far'''

CELL16 = '''for k in range(len(DES['waves'])):
    f = OUT + 'posterior_wave%d.json' % k
    if not os.path.isfile(f):
        continue
    po = json.load(open(f))
    print('wave %d: %4d models (%d within 2 S2), region %.3f, CV rms %.1f, ESS models %.1f | ' % (
        k, po['n_models'], po['n_within_2S2'], po['region_fraction'], po['cv']['cv_rms_post'], po['ess_design'])
        + ', '.join('%s %.3g' % (('log ' if LOG.get(p_) else '') + p_, po['summary']['emulator'][p_][1]) for p_ in PARAMS)
        + ' | P(M_bh > 1e4) %.2f (models %.2f)' % (po['p_Mbh_lt_1e3_gt_1e4']['emulator'][1],
                                                  po['p_Mbh_lt_1e3_gt_1e4']['design'][1]))
res_all = load_results()
fig, axs = plt.subplots(1, len(PARAMS), figsize=(3.2 * len(PARAMS), 2.8), sharey=True)
a_all = np.array([r['AIC_best'] for r in res_all])
wv = np.array([r['wave'] for r in res_all])
for ax, k_ in zip(axs, PARAMS):
    v = np.array([r['theta'][k_] for r in res_all])
    for w_ in np.unique(wv):
        ax.scatter(v[wv == w_], (a_all - a_all.min())[wv == w_], s=5, alpha=0.6, label='seed' if w_ == 0 else 'wave %d' % w_)
    if LOG.get(k_):
        ax.set_xscale('log')
    ax.axvline(p_true[k_], color='0.5', lw=1, ls='--')
    ax.set_xlabel(k_)
axs[0].set_ylim(-2, 2 * T_PLAUS)
axs[0].set_ylabel('AIC - min')
axs[-1].legend(fontsize=8, markerscale=2)
fig.tight_layout()
fig.savefig(OUT + 'profiles.png', dpi=110)
plt.show()'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13), ('code', CELL14),
         ('markdown', CELL15), ('code', CELL16)]
cells = []
for t, s in CELLS:
    c = {'cell_type': t, 'metadata': {}, 'source': s.splitlines(keepends=True)}
    if t == 'code':
        c.update(execution_count=None, outputs=[])
    cells.append(c)
nb = {'cells': cells, 'metadata': {'colab': {'provenance': []},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(A.out, 'w'), indent=1)
print('wrote %s (%d cells)' % (A.out, len(cells)))
