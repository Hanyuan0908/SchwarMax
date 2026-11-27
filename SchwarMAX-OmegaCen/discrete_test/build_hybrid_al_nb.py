#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_al.ipynb (2026-11-22): the whole inference from zero models, as
a test of the method on the mock (no models of earlier runs are used), with the temperature and the library noise
measured on this run's own models and a record of what the posterior cost.
  - section 4, stage 0: N0 Sobol points of the box;
  - section 5: the temperature (the near-twin floor of the CAL_N best stage-0 models, refitted to 32 data
    realisations; the no-BH versions for the variance-to-mean check) and the library noise (the LIB_N best stage-0
    models with new initial conditions, and with the original ones in another batch grouping);
  - section 6, active learning with the local emulator (discrete_test/emulator_local.py): per batch, BATCH - N_EXPLORE
    models where the posterior is most uncertain (the IQR rule, kriging believer, inside a trust region) and N_EXPLORE
    more Sobol points of the whole box (so a better region elsewhere would still be found); the emulator's training
    window widened to N_TRAIN_MIN models while few lie near the minimum; the stopping rule, then CONFIRM_BATCHES more
    batches to test it;
  - section 7: the final posterior (importance sampling and emcee on the emulator), the convergence with the number of
    models, and the cost;
  - section 8: the temperature and the library noise re-measured at the final best models (self-consistency), and the
    posterior at the re-measured temperature.
The emulator code of emulator_hm.py and emulator_local.py is embedded. Cell 2 reuses the jax 0.7.2 + CUDA 12 install
block of the N-body DOPRI5 notebook, as build_hybrid_grid_nb.py does.
    python build_hybrid_al_nb.py [--out SchwarMAX_OmegaCen_hybrid_al.ipynb]
CPU smoke test: python test_hybrid_al_nb.py; dry run of sections 4, 6 and 7 on a synthetic AIC: test_al_synthetic.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_al.ipynb'))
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
_el = open(os.path.join(HERE, 'emulator_local.py')).read()
_el = _el[_el.index('"""'):] if _el.startswith('#!') else _el
_IMP = 'from emulator_hm import quad_features, quad_hessian\n'
assert _el.count(_IMP) == 1, 'emulator_local.py no longer imports from emulator_hm as expected'
LOCAL_SRC = _el.replace(_IMP, '# (quad_features, quad_hessian: defined by the emulator_hm cell above)\n')

CELL0 = r'''# Hybrid $\omega$ Cen model: the inference from zero models (active learning with the local emulator)

A test of the method on the mock: no models of earlier runs are used. **al_v3** (2026-11-26) is al_v2 (twice al_v1's
orbits, 10000 + 1000; noise_v2: the near-twin floor 9.0 → 6.5; the new initial-condition generator `IC_OPTIONS`: Jeans
speeds with a tracer cusp near the BH, the tail orbits sampled the same way, the cap at 0.99 $v_{\rm esc}$) with the
**regularisation a free parameter of the model**, as in the SchwarMAX paper's N-body example: log10 λ uniform on
[0, 3], emulated with the five physical parameters and marginalised in the posterior. Each model is solved once, at its
own λ; passes 1–2 (v0_pm, the start weights) stay at log10 λ = 2, so the library does not change with λ
(`make_cluster_hybrid_aic(lambda_build=2)`). al_v1–v2 took the minimum of the AIC over 6 fixed λ (136 s per model
with 2× orbits). Section 7 compares the posterior with al_v1's.
The temperature and the library noise are measured on this run's own models, and the run records how many models the
posterior needed, as a guide for the real data. The pipeline, the box and the prior (uniform in M/L and in the remnant fraction) are those of hm2_v1.

- **Section 4, stage 0:** `N0` Sobol points of the box.
- **Section 5, the temperature and the library noise,** at the best stage-0 models:
  - $S^2$ = the near-twin floor: the sd over 32 data realisations of the AIC difference between a model and its twin
    (M_bh × 1.001), both refitted to every realisation; the no-BH versions give the variance-to-mean check
    T = (σ² − σ²_twin) / 4|ΔAIC| (≈ 1 when $S^2$ describes the noise of large differences too);
  - the library noise: the `LIB_N` best models with new initial conditions (positions, velocity draws, tail orbits);
    each realisation's common offset removed. The emulator's noise is bounded around it.
- **Section 6, active learning** (the local emulator, `discrete_test/emulator_local.py`; devlog 2026-11-22). Per batch
  of `BATCH`:
  - `BATCH − N_EXPLORE` models where the posterior is most uncertain: the interquantile range of the unnormalised
    posterior, exp(f) sinh(0.6745 s) × prior (Järvenpää et al. 2021; VBMC's imiqr), one at a time with the kriging
    believer, within `TRUST_ACQ` spreads of the models (the posterior: within `TRUST`; in the synthetic dry runs a
    trust radius of 1 spread cut the posterior's tails, widths 0.73-0.96 of the truth, and 2 spreads did not);
  - `N_EXPLORE` more Sobol points of the whole box, so a better region elsewhere would still be found;
  - the emulator trains on the models within `T_TRAIN` $S^2$ of the minimum, widened to at least `N_TRAIN_MIN` models
    while few lie near it (early on);
  - stopping: the emulator's sd where the posterior is ≤ `SD_STOP` $S^2$, the medians moved ≤ `SHIFT_STOP` σ, the
    emulator calibrated (cross-validation z rms within `Z_OK`), at least `MIN_BATCHES` batches; then `CONFIRM_BATCHES`
    more batches to test the rule; or `N_NEW` models.
- **Section 7:** the final posterior, its convergence with the number of models, and the cost.
- **Section 8:** the temperature and the library noise re-measured at the final best models, and the posterior at the
  re-measured temperature.

**Time on the L4** (estimates: ~44 s per model = the 26.9 s library + one 17.2 s solve, from the λ benchmark v3 at
22000 columns): stage 0 ~3 h; section 5 ~1 h; section 6 ≤ 12.5 h for `N_NEW` = 1024 (al_v1 used all of its 512 in
5-D; the stopping rule usually ends it earlier); section 8 ~1 h. It resumes from where it stopped (every model is saved
as it finishes), so run it over several Colab sessions if needed. **Files on Drive:** re-upload `model.py` and
`model_cluster_hybrid.py` (2026-11-26, `lambda_build`). **Paste back** the printed output of sections 4–8 and the two
figures.'''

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
         'cluster_hybrid_aic_precision', 'cluster_hybrid_ic_jeans', 'cluster_hybrid_ic_taper',
         'cluster_hybrid_lambda_build')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster_hybrid.py and nnls_star.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail, sample_cluster_ic_positions
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_realisations

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
# the fused star kernel (Pallas, compiled by Triton) needs compute capability >= 8.0: an L4 is 8.9, a T4 7.5
_cc = getattr(dev, 'compute_capability', None)
print('GPU: %s, compute capability %s' % (getattr(dev, 'device_kind', '?'), _cc))
assert dev.platform != 'gpu' or (_cc is not None and float(_cc) >= 8.0), (
    'this runtime is a %s (compute capability %s): the fused star kernel needs 8.0 or higher. In Colab: Runtime -> '
    'Change runtime type -> L4 GPU' % (getattr(dev, 'device_kind', '?'), _cc))
'''

CELL3 = '''# Data (as in the hm notebooks)'''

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
L_TOT = float(np.sum(mge_obs['L']))
print('%d LOS + %d PM bins outside %.0f", %d discrete stars; truth f_rem = M_rem / M_star %.3f'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, p_true['M_rem'] / (p_true['ML'] * L_TOT)))'''

CELL5 = '''# 1. The emulators (`discrete_test/emulator_hm.py`, then `discrete_test/emulator_local.py`)'''

CELL6 = EMULATOR_SRC

CELL6b = LOCAL_SRC

CELL7 = '''# 2. The model (hm2_v1's pipeline) and the temperature tools'''

CELL8 = '''N_MAIN, N_TAIL = 10000, 1000         # al_v2: twice al_v1's orbits (noise_v2: S2 9.0 -> 6.5)
MEFF_STAR = 'boot_centred'
N_DRAW_STAR = 20
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
BOOT_SEED = 20261120
AIC_PRECISION = 'highest'
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LOG10_LAMBDA_REF = 2.0                 # passes 1-2 (v0_pm, the start weights) at this fixed lambda; the solve at the model's
                                       # own log10_lambda (al_v3: a free parameter; al_v1-v2: the minimum over 6 lambdas)
# the IC generator (devlog 2026-11-23): Jeans speeds with a tracer cusp near the BH, the tail orbits sampled the same
# way, the cap at 0.99 v_esc. al_v1's: dict(v_max_frac=0.9, tail_mode='shoot', ic_taper=None)
IC_OPTIONS = dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=dict(gamma_in=1.5, rb_factor=0.5))
N_PER_CALL = 2                         # al_v1: 4 with half the orbits (the same GPU memory per call)
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC_control', 'm_eff_kin_control', 'chi2_3d',
        'chi2_2d', 'omega_max')
PARAMS = HM_PARAMS + ('log10_lambda',)   # al_v3: the regularisation emulated with the physical parameters
PIPELINE = json.loads(json.dumps(dict(lambdas='free', log10_lambda_ref=LOG10_LAMBDA_REF,
                                      fast={k: str(v) for k, v in FAST.items()}, meff_star=MEFF_STAR,
                                      n_draw_star=N_DRAW_STAR, rings=RINGS, boot_seed=BOOT_SEED,
                                      aic_precision=AIC_PRECISION, n_main=N_MAIN, n_tail=N_TAIL, dict=DICT_NAME,
                                      ic=IC_OPTIONS)))


def batch_theta(rows):
    # a list of parameter dicts -> the dict of (N_PER_CALL,) arrays model_batch takes (padded with the last row)
    rows = list(rows) + [rows[-1]] * (N_PER_CALL - len(rows))
    return {k: jnp.asarray([r[k] for r in rows], jnp.float32) for k in PARAMS}     # log10_lambda: each model's own


def build_stages(ic_offset=0):
    # the pipeline for one set of initial conditions: ic_offset 0 = the run's (the dict's if N_MAIN <= its 5000;
    # otherwise new draws with ic_offset 0's seeds, as noise_v2's 2x variants); k > 0 = new IC positions
    # (seed 20261022 + 1000 k), velocity draws (+1) and tail orbits (20261028 + 1000 k), for the library noise
    if ic_offset == 0 and N_MAIN <= d['w0_pos'].shape[0]:
        dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
        tl = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
    else:
        pos = sample_cluster_ic_positions(d['mge_L'], d['mge_S'], d['mge_P'], d['mge_Q'], N_MAIN,
                                          seed=20261022 + 1000 * ic_offset)
        nrm = np.random.default_rng(20261022 + 1000 * ic_offset + 1).standard_normal((N_MAIN, d['ic_normal'].shape[1], 6))
        dd = dict(d, w0_pos=pos, ic_normal=nrm)
        tl = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028 + 1000 * ic_offset)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tl, fold, fold_mu, noise_h, eps_star, meta['nLOS'],
                                   meta['nPM'], return_stages=True, lambda_build=LOG10_LAMBDA_REF, meff_star=MEFF_STAR,
                                   star_rings=RINGS, n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED,
                                   aic_precision=AIC_PRECISION, **IC_OPTIONS, **FAST)[1]


def compile_batch(stg):
    return stg['model_batch'].lower(batch_theta([dict(p_true, log10_lambda=LOG10_LAMBDA_REF)])).compile()


t0 = time.time()
STAGES = build_stages(0)
batch_c = compile_batch(STAGES)
print('model_batch (%d models, one lambda each) compiled in %.0f s' % (N_PER_CALL, time.time() - t0))

# for the temperature: one library, the pipeline's solve with the AIC terms, and refits to data realisations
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
    # the model's library (passes 1-2 at LOG10_LAMBDA_REF, as in the run: lambda_build)
    th = {k: jnp.float32(p[k]) for k in HM_PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    return jax.block_until_ready(STAGES['pass2'](th, STAGES['pass1'](th)))'''

CELL9 = '''# 3. Settings (edit this cell)

`RUN_TAG` names this run's folder. A changed setting (except `N_NEW`, the stopping rule, `CONFIRM_BATCHES`, `N_POST`
and `FINAL_CHECKS`) is refused for an existing `RUN_TAG`.'''

CELL10 = '''RUN_TAG = 'al_v3'
OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
RANGES = dict(M_bh=(1e2, 1e5), ML=(0.7 * p_true['ML'], 1.3 * p_true['ML']), M_rem=(10 ** 4.5, 10 ** 6.2),
              a_rem=(0.5 * p_true['a_rem'], 2.0 * p_true['a_rem']), inc_deg=(95.0, 154.0),
              log10_lambda=(0.0, 3.0))   # uniform in log10 lambda (al_v1's good models: 1.5-2; the paper's example: [-1, 4])
LOG = dict(M_bh=True, M_rem=True, a_rem=True)
PRIOR, F_REM_MAX = 'uniform_frem', 0.7   # uniform in M/L and f_rem = M_rem / M_star (up to F_REM_MAX); 'design': uniform in the cube
N0 = 256                  # stage 0: Sobol points of the box
S2_SOURCE = 'twin'        # 'twin': the near-twin floor measured in section 5 at this run's best models; or a number
CAL_N, CAL_TWIN = 4, 1.001    # the temperature: the CAL_N best models, their near-twins (M_bh x CAL_TWIN) and no-BH versions
LIB_N, LIB_IC = 8, (1, 2)     # the library noise: the LIB_N best models with these new initial-condition sets
NOISE_FROM = 'measured'   # 'measured': the emulator's noise sd within [0.7, 1.5] x the library noise; 'fitted': 3-40
T_TRAIN, N_TRAIN_MIN = 15, 40   # the emulator trains within T_TRAIN S2 of the minimum, widened to >= N_TRAIN_MIN models
LS_MIN = 0.5              # its length scales >= LS_MIN x the spread of the good models along each axis
TRUST, TRUST_ACQ = 2.0, 2.5   # the posterior / the new models within these distances (in spreads) of a model
BATCH, N_EXPLORE = 32, 4  # per batch: BATCH - N_EXPLORE models chosen by the emulator, N_EXPLORE Sobol points of the box
N_NEW = 1024              # new models after stage 0, at most (raise it to continue; al_v1 used all of its 512 in 5-D)
SD_STOP, SHIFT_STOP, MIN_BATCHES, Z_OK = 0.5, 0.2, 4, (0.7, 1.5)
CONFIRM_BATCHES = 2       # batches run after the stopping rule fires, to test it
N_POST = 2 ** 17
FINAL_CHECKS = True       # section 8
BOX_SEED, STREAM_SEED = 20261201, 20261202
SEC_PER_MODEL = 44.0      # estimate: the 26.9 s library + one 17.2 s solve (lambda benchmark v3, 22000 columns)
SETTINGS = json.loads(json.dumps(dict(
    pipeline=PIPELINE, ranges=RANGES, log=LOG, prior=PRIOR, f_rem_max=F_REM_MAX, n0=N0, s2_source=S2_SOURCE,
    cal=[CAL_N, CAL_TWIN], lib=[LIB_N, list(LIB_IC)], noise_from=NOISE_FROM, t_train=[T_TRAIN, N_TRAIN_MIN],
    ls_min=LS_MIN, trust=[TRUST, TRUST_ACQ], batch=[BATCH, N_EXPLORE], seeds=[BOX_SEED, STREAM_SEED])))
_q_min = min(mge_obs['q_obs'])
_lo = {k: (np.log10(RANGES[k][0]) if LOG.get(k) else RANGES[k][0]) for k in PARAMS}
_span = {k: ((np.log10(RANGES[k][1]) if LOG.get(k) else RANGES[k][1]) - _lo[k]) for k in PARAMS}


def physical(U):
    i = RANGES['inc_deg'][0] + np.atleast_2d(U)[:, 4] * (RANGES['inc_deg'][1] - RANGES['inc_deg'][0])
    return np.abs(np.cos(np.radians(i))) < _q_min


def f_rem_of(U):
    U = np.atleast_2d(U)
    return 10 ** (_lo['M_rem'] + U[:, 2] * _span['M_rem']) / ((_lo['ML'] + U[:, 1] * _span['ML']) * L_TOT)


def log_prior(U):
    # log prior density in the unit cube (up to a constant): 'uniform_frem' = the Jacobian of log10 M_rem -> f_rem
    if PRIOR == 'design':
        return np.zeros(len(np.atleast_2d(U)))
    f = f_rem_of(U)
    return np.where(f <= F_REM_MAX, np.log(np.maximum(f, 1e-300)), -np.inf)


_BOX = box_sobol(2 ** 14, BOX_SEED, d=len(PARAMS))
BOX_STREAM = _BOX[physical(_BOX) & np.isfinite(log_prior(_BOX))]   # stage 0 = its first N0 points; exploration the next
TRUTH_PLOT = [((np.log10(p_true[k]) if LOG.get(k) else p_true[k]) if k in p_true else np.nan) for k in PARAMS]   # no true lambda
print('%s: box %s; prior %s; stage 0 = %d Sobol points, then up to %d models in batches of %d (%d of them Sobol); '
      'at most %d models, ~%.1f h on the L4 (an estimate at %.0f s per model)'
      % (RUN_TAG, {k: [round(v, 4) for v in RANGES[k]] for k in PARAMS}, PRIOR, N0, N_NEW, BATCH, N_EXPLORE, N0 + N_NEW,
         (N0 + N_NEW) * SEC_PER_MODEL / 3600, SEC_PER_MODEL))'''

CELL11 = '''# 4. Stage 0: Sobol points of the box (resumable)'''

CELL12 = '''import matplotlib.pyplot as plt
import corner

_df, _resf = OUT + 'design.json', OUT + 'results.jsonl'
if os.path.isfile(_df):
    DES = json.load(open(_df))
    assert DES['settings'] == SETTINGS, 'results/grid/%s was run with DIFFERENT settings: use a new RUN_TAG' % RUN_TAG
else:
    DES = dict(settings=SETTINGS, batches=[], n_box=0)
    open(_resf, 'w').close()
    json.dump(DES, open(_df, 'w'), indent=1)


def load_results():
    return [json.loads(l) for l in open(_resf) if l.strip()]


def box_points(n):
    # the next n points of the box's Sobol stream
    nb = DES['n_box']
    DES['n_box'] = nb + n
    return BOX_STREAM[nb:nb + n]


def new_plan(k, U, kinds):
    # batch k's models, saved to design.json before they run
    start = 1 + max([p['index'] for bt in DES['batches'] for p in bt['points']], default=-1)
    pts = [dict(index=start + j, kind=s, u=[float(x) for x in u], theta=th)
           for j, (u, s, th) in enumerate(zip(U, kinds, unit_to_theta(U, RANGES, LOG, PARAMS)))]
    DES['batches'].append(dict(batch=k, points=pts))
    json.dump(DES, open(_df, 'w'), indent=1)
    return DES['batches'][-1]


def run_points(plan, bar):
    done = {r['index'] for r in load_results()}
    todo = [p for p in plan['points'] if p['index'] not in done]
    for b in range(0, len(todo), N_PER_CALL):
        rows = todo[b:b + N_PER_CALL]
        t0 = time.time()
        r = jax.block_until_ready(batch_c(batch_theta([p['theta'] for p in rows])))
        dt = time.time() - t0
        n = len(rows)
        lam = np.array([q['theta']['log10_lambda'] for q in rows])
        np.savez(OUT + 'weights_%06d.npz' % rows[0]['index'], index=np.array([q['index'] for q in rows]),
                 weights=np.asarray(r['weights'])[:n].astype(np.float32), log10_lambda=lam)
        m2l = np.asarray(r['chi2_kin'], float) - 2 * np.asarray(r['lnL_star'], float)
        with open(_resf, 'a') as f:
            for j, p in enumerate(rows):
                # one lambda per model: AIC_best is the model's AIC at its own lambda (the name kept for the code below)
                f.write(json.dumps(dict(index=p['index'], batch=plan['batch'], kind=p['kind'], u=p['u'], theta=p['theta'],
                                        **{k: float(np.asarray(r[k][j], float)) for k in KEYS},
                                        AIC_best=float(r['AIC'][j]), log10_lambda_best=float(lam[j]),
                                        m2lnL=float(m2l[j]), m2lnL_best=float(m2l[j]),
                                        valid_fraction=float(r['valid_fraction'][j]), sec_per_model=dt / n)) + '\\n')
        bar.update(n)
        bar.set_postfix(s_per_model='%.1f' % (dt / n), best_AIC='%.1f' % float(np.min(np.asarray(r['AIC'])[:n])))


def show_theta(th):
    return ', '.join('%s %.4g' % (k, th[k]) for k in PARAMS if k in th)


if not DES['batches']:
    new_plan(0, box_points(N0), ['box'] * N0)
_n0 = sum(r['batch'] == 0 for r in load_results())
bar = tqdm(total=N0, initial=_n0, desc='stage 0 (Sobol)', unit='model')
run_points(DES['batches'][0], bar)
bar.close()
RES0 = sorted([r for r in load_results() if r['batch'] == 0], key=lambda r: r['AIC_best'])
_y0 = np.array([r['AIC_best'] for r in RES0])
print('STAGE 0: %d models; AIC min %.1f; models within 100 / 300 / 1000 of it: %d / %d / %d; %.1f s per model'
      % (len(RES0), _y0[0], (_y0 - _y0[0] < 100).sum(), (_y0 - _y0[0] < 300).sum(), (_y0 - _y0[0] < 1000).sum(),
         np.median([r['sec_per_model'] for r in RES0])))
print('   truth: ' + show_theta(p_true))
for r in RES0[:5]:
    print('   #%-4d AIC %+7.1f: %s' % (r['index'], r['AIC_best'] - _y0[0], show_theta(r['theta'])))'''

CELL13 = '''# 5. The temperature and the library noise, measured at the best stage-0 models

Saved to `calibration_stage0.json` and `library_noise_stage0.json` (read back on a re-run). The same functions
re-measure both at the final best models in section 8.'''

CELL14 = '''def temperature(anchors):
    # per anchor: the model, its near-twin and its no-BH version rebuilt, the AIC and the refits to the realisations
    out = []
    for a in tqdm(anchors, desc='temperature: anchors', unit='anchor'):
        lam = jnp.float32(a['log10_lambda_best'])
        rec = dict(index=a['index'], theta=a['theta'], lam=a['log10_lambda_best'], run_AIC=a['AIC_best'])
        for lab, th in (('ref', a['theta']), ('twin', dict(a['theta'], M_bh=a['theta']['M_bh'] * CAL_TWIN)),
                        ('noBH', dict(a['theta'], M_bh=RANGES['M_bh'][0]))):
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
        rec['T_noBH'] = (rec['sigma_noBH'] ** 2 - rec['sigma_twin'] ** 2) / (4 * max(abs(rec['d_noBH']), 1e-9))
        out.append(rec)
    return out


def print_temperature(cal, label):
    for rec in cal:
        print('   anchor #%-4d (M_bh %.3g): AIC rebuilt %.1f (run %.1f) | twin: dAIC %+.1f, sigma %.1f (GH part %.1f) | '
              'no BH: dAIC %+.1f, sigma %.1f, T %.2f'
              % (rec['index'], rec['theta']['M_bh'], rec['ref']['AIC'], rec['run_AIC'], rec['twin']['AIC'] - rec['ref']['AIC'],
                 rec['sigma_twin'], rec['sigma_twin_gh'], rec['d_noBH'], rec['sigma_noBH'], rec['T_noBH']))
    s2 = float(np.mean([r['sigma_twin'] for r in cal]))
    print('TEMPERATURE (%s): near-twin floor S2_twin = %.2f (mean over %d anchors; range %.1f-%.1f); variance-to-mean '
          'check T on the no-BH pairs %s' % (label, s2, len(cal), min(r['sigma_twin'] for r in cal),
                                             max(r['sigma_twin'] for r in cal), np.round([r['T_noBH'] for r in cal], 2).tolist()))
    return s2


def library_noise(rows):
    # the models re-evaluated with the original initial conditions in another batch grouping ('regroup') and with
    # every new initial-condition set of LIB_IC
    lib = dict(index=[r['index'] for r in rows], theta=[r['theta'] for r in rows], AIC={'run': [r['AIC_best'] for r in rows]})
    for tag in tqdm(['regroup'] + ['ic%d' % k for k in LIB_IC], desc='library noise', unit='set'):
        fn = batch_c if tag == 'regroup' else compile_batch(build_stages(int(tag[2:])))
        order = list(range(len(rows)))
        if tag == 'regroup':                                         # different companions in every call
            order = order[::-1][1:] + order[::-1][:1]
        a = np.empty(len(rows))
        for b in range(0, len(order), N_PER_CALL):
            idx = order[b:b + N_PER_CALL]
            r = jax.block_until_ready(fn(batch_theta([rows[i]['theta'] for i in idx])))
            a[idx] = np.asarray(r['AIC'])[:len(idx)]
        lib['AIC'][tag] = a.tolist()
        del fn
    return lib


def print_library_noise(lib, label):
    A_ = {k: np.asarray(v) for k, v in lib['AIC'].items()}
    M = len(lib['index'])

    def scatter(tags):
        X = np.stack([A_[t] for t in tags])                         # (n_realisations, n_models)
        off = X.mean(1, keepdims=True)
        return float(np.sqrt(np.mean((X - off).var(0, ddof=1)) / (1 - 1.0 / M))), (off.ravel() - off.ravel()[0])[1:]
    s_eval = scatter(['run', 'regroup'])[0]
    ics = ['run'] + [t for t in A_ if t.startswith('ic')]
    s_lib, offs = scatter(ics)
    for j in range(M):
        print('   #%-4d M_bh %8.4g | AIC: run %.1f, regrouped %+.1f, %s'
              % (lib['index'][j], lib['theta'][j]['M_bh'], A_['run'][j], A_['regroup'][j] - A_['run'][j],
                 ', '.join('%s %+.1f' % (t, A_[t][j] - A_['run'][j]) for t in ics[1:])))
    rk = [np.corrcoef(np.argsort(np.argsort(A_['run'])), np.argsort(np.argsort(A_[t])))[0, 1] for t in ics[1:]]
    print('LIBRARY NOISE (%s): evaluation (regrouped batches) %.1f per model; library realisations (%d new IC sets) %.1f '
          'per model; common offsets of the IC sets %s; rank correlation of the %d models with the run %s'
          % (label, s_eval, len(ics) - 1, s_lib, np.round(offs, 1).tolist(), M, np.round(rk, 2).tolist()))
    return s_eval, s_lib


_f = OUT + 'calibration_stage0.json'
if os.path.isfile(_f):
    CAL0 = json.load(open(_f))
else:
    CAL0 = dict(anchors=temperature(RES0[:CAL_N]))
    json.dump(CAL0, open(_f, 'w'), indent=1)
S2_STAGE0 = print_temperature(CAL0['anchors'], 'stage 0')
_f = OUT + 'library_noise_stage0.json'
if os.path.isfile(_f):
    LIB0 = json.load(open(_f))
else:
    LIB0 = library_noise(RES0[:LIB_N])
    json.dump(LIB0, open(_f, 'w'), indent=1)
SIG_EVAL0, SIG_LIB0 = print_library_noise(LIB0, 'stage 0')
S2 = S2_STAGE0 if S2_SOURCE == 'twin' else float(S2_SOURCE)
NOISE_BOUNDS = (0.7 * SIG_LIB0, 1.5 * SIG_LIB0) if NOISE_FROM == 'measured' else (3.0, 40.0)
print('ADOPTED: S2 = %.2f (%s); the emulator noise sd within %s' % (S2, S2_SOURCE, np.round(NOISE_BOUNDS, 1).tolist()))'''

CELL15 = '''# 6. Active learning (resumable)

Per batch: the emulator on every model so far (`emulator_after_batch<k>.pkl`), its cross-validation, the posterior
(`posterior_batch<k>.json`), the stopping rule, and the next batch (saved to `design.json` before it runs).'''

CELL16 = '''_EM = {}


def train_window(y):
    # T_TRAIN (in S2), widened to include at least N_TRAIN_MIN models (early on, few models lie near the minimum)
    dA = np.sort(y - y.min())
    return max(float(T_TRAIN), dA[min(N_TRAIN_MIN, len(dA)) - 1] / S2 * (1 + 1e-6) + 1e-6)


def emulator_after(k):
    if k in _EM:
        return _EM[k]
    res = [r for r in load_results() if r['batch'] <= k]
    f = OUT + 'emulator_after_batch%d.pkl' % k
    if os.path.isfile(f):
        es, cvr, tw, sec = pickle.load(open(f, 'rb'))
        _EM[k] = (LocalEmulator.from_state(es), cvr, res, tw, sec)
        return _EM[k]
    t0 = time.time()
    U, y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    tw = train_window(y)
    prev = _EM.get(k - 1)
    em = LocalEmulator(U, y, S2, t_train=tw, ls_min=LS_MIN, noise_bounds=NOISE_BOUNDS,
                       n_restarts=6 if prev is None else 2,
                       hyper_init=None if prev is None else (prev[0].amp, prev[0].ls, prev[0].noise))
    cvr = cv_report(*cross_validate(em, U, y), S2)
    sec = time.time() - t0
    pickle.dump((em.state(), cvr, tw, sec), open(f, 'wb'))
    _EM[k] = (em, cvr, res, tw, sec)
    return _EM[k]


def posterior_after(k):
    f = OUT + 'posterior_batch%d.json' % k
    em, cvr, res, tw, sec = emulator_after(k)
    if os.path.isfile(f):
        return json.load(open(f))
    t0 = time.time()
    Up, w, mu, sd = em.posterior(N_POST, log_prior=log_prior, inside=physical, trust=TRUST, seed=k)
    Z = unit_to_plot(Up, RANGES, LOG, PARAMS)
    y = np.array([r['AIC_best'] for r in res])
    dA = y - y.min()
    mp = em.predict_mean(np.array([r['u'] for r in res]))          # the emulator at the models (noise averaged)
    U2, w2, _, _ = em.posterior(N_POST, log_prior=log_prior, inside=physical, trust=1.5 * TRUST, seed=k)
    s1, s2_ = summarize(Z, w, PARAMS), summarize(unit_to_plot(U2, RANGES, LOG, PARAMS), w2, PARAMS)
    # trust sensitivity: the largest change of a median (in sigma) or of a 16-84% width (fractional) when the trust region
    # is widened 1.5x (a posterior truncated by the trust region moves or widens)
    tsens = max(max(abs(s2_[q][1] - s1[q][1]) / max(0.5 * (s1[q][2] - s1[q][0]), 1e-12),
                    abs((s2_[q][2] - s2_[q][0]) / max(s1[q][2] - s1[q][0], 1e-12) - 1)) for q in PARAMS)
    post = dict(batch=k, n_models=len(res), n_new=sum(r['batch'] > 0 for r in res),
                n_box=sum(r['kind'] == 'box' for r in res), AIC_min=float(y.min()),
                n_within={str(c): int((dA < c * S2).sum()) for c in (2, 5, 10)},
                n_within_pred={str(c): int((mp - mp.min() < c * S2).sum()) for c in (2, 5, 10)},
                trust_sensitivity=float(tsens), cv=cvr, t_train=tw,
                emulator=dict(n_train=em.n_train, noise=em.noise, amp=em.amp, ls=em.ls.tolist()),
                summary=s1, f_rem=[float(v) for v in wquantile(f_rem_of(Up), w, [0.16, 0.5, 0.84])],
                p_lt_1e3=float(w[Z[:, 0] < 3].sum()), p_gt_1e4=float(w[Z[:, 0] > 4].sum()), ess=ess(w),
                sd_at_posterior=[float(v) for v in wquantile(sd, w, [0.5, 0.9])], sec_emulator=sec + time.time() - t0)
    json.dump(post, open(f, 'w'), indent=1)
    return post


def report(p):
    c = p['cv']['by prediction']
    s = p['summary']
    print('batch %d: %d models (%d new, %d Sobol in all; %d / %d / %d within 2 / 5 / 10 S2 of the emulator minimum; '
          'best AIC %.1f) | emulator on %d (window %.0f S2): noise %.1f, CV within 10 S2 rms %.1f bias %+.1f z %.2f | sd at '
          'the posterior %.1f / %.1f (stop at <= %.1f) | trust region x1.5 changes medians / widths by %.2f | ESS %.0f | emulator %.0f s'
          % (p['batch'], p['n_models'], p['n_new'], p['n_box'], p['n_within_pred']['2'], p['n_within_pred']['5'],
             p['n_within_pred']['10'], p['AIC_min'], p['emulator']['n_train'], p['t_train'], p['emulator']['noise'],
             c['rms'], c['bias'], c['z_rms'], *p['sd_at_posterior'], SD_STOP * S2, p['trust_sensitivity'], p['ess'],
             p['sec_emulator']))
    print('   ' + ' | '.join('%s %.3g [%.3g, %.3g]' % (('log ' if LOG.get(k) else '') + k, s[k][1], s[k][0], s[k][2])
                             for k in PARAMS)
          + ' | f_rem %.3f [%.3f, %.3f] | P(M_bh < 1e3) %.2f, P(> 1e4) %.2f'
          % (p['f_rem'][1], p['f_rem'][0], p['f_rem'][2], p['p_lt_1e3'], p['p_gt_1e4']), flush=True)


def shift(p, q):
    # the largest move of a median from q to p, in units of p's half 16-84% width
    return max(abs(p['summary'][k][1] - q['summary'][k][1]) / max(0.5 * (p['summary'][k][2] - p['summary'][k][0]), 1e-12)
               for k in PARAMS)


def plan_batch(k):
    if k < len(DES['batches']):
        return DES['batches'][k]
    em = emulator_after(k - 1)[0]
    C = em.acquire(BATCH - N_EXPLORE, log_prior=log_prior, inside=physical, seed=STREAM_SEED + k, trust=TRUST_ACQ)
    E = box_points(N_EXPLORE)
    return new_plan(k, np.vstack([C, E]), ['acquired'] * len(C) + ['box'] * len(E))


bar = tqdm(total=N_NEW, initial=sum(r['batch'] > 0 for r in load_results()), desc='active learning', unit='model')
POSTS = [posterior_after(0)]
report(POSTS[0])
K_RULE = DES.get('rule_fired_at')
k = 1
while True:
    if k >= len(DES['batches']):                                     # batch k not planned yet
        if K_RULE is not None and k > K_RULE + CONFIRM_BATCHES:
            print('the stopping rule fired after batch %d; %d confirmation batches done' % (K_RULE, CONFIRM_BATCHES))
            break
        if sum(r['batch'] > 0 for r in load_results()) + BATCH > N_NEW:
            print('budget of %d new models reached' % N_NEW)
            break
    run_points(plan_batch(k), bar)
    POSTS.append(posterior_after(k))
    report(POSTS[-1])
    sh, zr = shift(POSTS[-1], POSTS[-2]), POSTS[-1]['cv']['by prediction']['z_rms']
    fired = (k >= MIN_BATCHES and POSTS[-1]['sd_at_posterior'][0] <= SD_STOP * S2 and sh <= SHIFT_STOP
             and Z_OK[0] <= zr <= Z_OK[1])
    print('   stopping rule: sd at the posterior %.1f (<= %.1f), median shift %.2f sigma (<= %g), CV z rms %.2f (in %s), '
          'batch %d (>= %d) -> %s' % (POSTS[-1]['sd_at_posterior'][0], SD_STOP * S2, sh, SHIFT_STOP, zr, Z_OK, k,
                                      MIN_BATCHES, 'FIRES' if fired else 'continue'), flush=True)
    if fired and K_RULE is None:
        K_RULE = DES['rule_fired_at'] = k
        json.dump(DES, open(_df, 'w'), indent=1)
        print('   -> the stopping rule fired after batch %d (%d models); %d more batches test it'
              % (k, POSTS[-1]['n_models'], CONFIRM_BATCHES), flush=True)
    k += 1
bar.close()
if K_RULE is not None and K_RULE < len(POSTS) - 1:
    print('posterior when the rule fired (batch %d) vs the last (batch %d): the medians moved by at most %.2f sigma'
          % (K_RULE, len(POSTS) - 1, shift(POSTS[-1], POSTS[K_RULE])))'''

CELL17 = '''# 7. The final posterior, its convergence, and the cost

The last emulator: importance sampling inside the trust region (blue) and emcee on it (green, with the trust region in
its prior), against the truth. Then every batch's posterior against the number of models.'''

CELL18 = '''import glob
kf = len(POSTS) - 1
em, cvr, res, tw, _ = emulator_after(kf)
Up, w, mu, sd = em.posterior(N_POST, log_prior=log_prior, inside=physical, trust=TRUST, seed=kf)
Z = unit_to_plot(Up, RANGES, LOG, PARAMS)
_lp_t = lambda u: np.where(em.near_data(u, TRUST), log_prior(u), -np.inf)                     # noqa: E731
_rng = np.random.default_rng(7)
_start = np.clip(Up[_rng.choice(len(Up), 64, p=w)] + 1e-4 * _rng.standard_normal((64, len(PARAMS))), 1e-4, 1 - 1e-4)
ch, tau, steps, acc = emcee_posterior(em, S2, _start, physical, log_prior=_lp_t, progress=True)
Zc = unit_to_plot(ch, RANGES, LOG, PARAMS)
sc, s = summarize(Zc, None, PARAMS), summarize(Z, w, PARAMS)
COMPARE_TAG = 'al_v1'                                  # the run to compare with (its last posterior)
_pc = sorted(glob.glob(WS + 'results/grid/%s/posterior_batch*.json' % COMPARE_TAG),
             key=lambda f: int(f.split('batch')[-1].split('.')[0]))
h2 = json.load(open(_pc[-1]))['summary'] if _pc else None
print('final (batch %d, %d models): emcee %d steps, tau max %.0f, acceptance %.2f' % (kf, len(res), steps, max(tau), acc))
for j, k_ in enumerate(PARAMS):
    print('   %-14s truth %8.4g | emulator %.4g [%.4g, %.4g] | emcee %.4g [%.4g, %.4g]%s'
          % (('log10 ' if LOG.get(k_) else '') + k_, TRUTH_PLOT[j], s[k_][1], s[k_][0], s[k_][2], sc[k_][1], sc[k_][0],
             sc[k_][2], '' if h2 is None or k_ not in h2 else ' | %s %.4g [%.4g, %.4g]' % (COMPARE_TAG, h2[k_][1], h2[k_][0],
                                                                                         h2[k_][2])))
print('   f_rem          truth %8.3f | emulator %.3f [%.3f, %.3f]' % (p_true['M_rem'] / (p_true['ML'] * L_TOT),
      *[wquantile(f_rem_of(Up), w, [q])[0] for q in (0.5, 0.16, 0.84)]))
print('   P(M_bh < 1e3), P(M_bh > 1e4) [prior 0.33, 0.33]: emulator %.2f, %.2f; emcee %.2f, %.2f'
      % (w[Z[:, 0] < 3].sum(), w[Z[:, 0] > 4].sum(), np.mean(Zc[:, 0] < 3), np.mean(Zc[:, 0] > 4)))
rng_box = [(np.log10(RANGES[k_][0]), np.log10(RANGES[k_][1])) if LOG.get(k_) else tuple(RANGES[k_]) for k_ in PARAMS]
fig = corner.corner(Z, weights=w, labels=list(PARAMS), range=rng_box, bins=30, smooth=1.0, color='C0',
                    levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False, plot_density=False,
                    fill_contours=False, hist_kwargs=dict(density=True))
corner.corner(Zc, fig=fig, range=rng_box, bins=30, smooth=1.0, color='C2', levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)),
              plot_datapoints=False, plot_density=False, fill_contours=False, hist_kwargs=dict(density=True))
corner.overplot_lines(fig, [v if np.isfinite(v) else None for v in TRUTH_PLOT], color='k', lw=1, ls='--')
fig.legend(handles=[plt.Line2D([], [], color='C0', lw=2, label='local emulator (importance sampling)'),
                    plt.Line2D([], [], color='C2', lw=2, label='emcee on the local emulator'),
                    plt.Line2D([], [], color='k', ls='--', label="the mock's truth")], loc='upper right', fontsize=12,
           frameon=False)
fig.suptitle('%s after batch %d: %d models, S$^2$ = %.2f, prior %s' % (RUN_TAG, kf, len(res), S2, PRIOR), fontsize=12)
fig.savefig(OUT + 'corner_final.png', dpi=100)
plt.show()

# convergence: every batch's posterior against the number of models
nm = np.array([p['n_models'] for p in POSTS])
fig, ax = plt.subplots(3, 3, figsize=(14, 10))
for j, k_ in enumerate(PARAMS):
    q = np.array([p['summary'][k_] for p in POSTS])
    a = ax.flat[j]
    a.fill_between(nm, q[:, 0], q[:, 2], color='C0', alpha=0.25, lw=0)
    a.plot(nm, q[:, 1], 'C0-o', ms=3)
    if np.isfinite(TRUTH_PLOT[j]):
        a.axhline(TRUTH_PLOT[j], color='k', ls='--', lw=1)
    a.set_ylabel(('log10 ' if LOG.get(k_) else '') + k_)
a = ax.flat[len(PARAMS)]
for c, ls in (('2', '-'), ('5', '--'), ('10', ':')):
    a.plot(nm, [p['n_within_pred'][c] for p in POSTS], 'k' + ls, label='within %s S$^2$' % c)
a.set_ylabel("models near the emulator's minimum")
a.legend(frameon=False, fontsize=9)
a = ax.flat[len(PARAMS) + 1]
a.plot(nm, [p['sd_at_posterior'][0] / S2 for p in POSTS], 'C3-o', ms=3)
a.axhline(SD_STOP, color='C3', ls=':', lw=1)
a.set_ylabel('emulator sd at the posterior / S$^2$')
a = ax.flat[len(PARAMS) + 2]
a.plot(nm, [p['cv']['by prediction']['rms'] / S2 for p in POSTS], 'C1-o', ms=3)
a.set_ylabel('CV rms within 10 S$^2$ / S$^2$')
for a in ax.flat:
    a.set_xlabel('models')
    if K_RULE is not None:
        a.axvline(POSTS[K_RULE]['n_models'], color='0.6', lw=1)
fig.suptitle('%s: the posterior (median, 16-84%%) against the number of models; grey = the stopping rule fired' % RUN_TAG)
fig.tight_layout()
fig.savefig(OUT + 'convergence.png', dpi=100)
plt.show()

_sec = np.array([r['sec_per_model'] for r in res])
COST = dict(n_models=len(res), n_stage0=sum(r['batch'] == 0 for r in res), n_acquired=sum(r['kind'] == 'acquired' for r in res),
            n_box_later=sum(r['kind'] == 'box' and r['batch'] > 0 for r in res),
            rule_fired_at_models=None if K_RULE is None else POSTS[K_RULE]['n_models'], gpu_hours=float(_sec.sum() / 3600),
            emulator_hours=float(sum(p['sec_emulator'] for p in POSTS) / 3600), S2=S2, sigma_lib=SIG_LIB0,
            per_batch=[dict(n_models=p['n_models'], n_within=p['n_within_pred'], sd=p['sd_at_posterior'][0],
                            trust_sensitivity=p['trust_sensitivity'],
                            cv_rms=p['cv']['by prediction']['rms'], summary=p['summary']) for p in POSTS])
json.dump(COST, open(OUT + 'cost.json', 'w'), indent=1)
print('COST: %d models (%d Sobol at stage 0, %d chosen by the emulator, %d more Sobol); the stopping rule fired at %s '
      'models; model time %.1f h on the GPU, emulator time %.2f h'
      % (COST['n_models'], COST['n_stage0'], COST['n_acquired'], COST['n_box_later'], COST['rule_fired_at_models'],
         COST['gpu_hours'], COST['emulator_hours']))'''

CELL19 = '''# 8. Self-consistency: the temperature and the library noise at the final best models

The `CAL_N` best models of the whole run (the anchors) and the `LIB_N` best ones, measured as in section 5; then the
posterior with the emulator refitted at the re-measured temperature and noise.'''

CELL20 = '''if FINAL_CHECKS:
    best = sorted(res, key=lambda r: r['AIC_best'])
    _f = OUT + 'calibration_final.json'
    if os.path.isfile(_f):
        CALF = json.load(open(_f))
    else:
        CALF = dict(anchors=temperature(best[:CAL_N]))
        json.dump(CALF, open(_f, 'w'), indent=1)
    S2_FINAL = print_temperature(CALF['anchors'], 'final')
    _f = OUT + 'library_noise_final.json'
    if os.path.isfile(_f):
        LIBF = json.load(open(_f))
    else:
        LIBF = library_noise(best[:LIB_N])
        json.dump(LIBF, open(_f, 'w'), indent=1)
    SIG_EVALF, SIG_LIBF = print_library_noise(LIBF, 'final')
    print('SELF-CONSISTENCY: S2 %.2f at stage 0 -> %.2f at the final best models; library noise %.1f -> %.1f; the final '
          "emulator's fitted noise %.1f (bounds %s)" % (S2_STAGE0, S2_FINAL, SIG_LIB0, SIG_LIBF, em.noise,
                                                         np.round(NOISE_BOUNDS, 1).tolist()))
    _U, _y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    _nb = (0.7 * SIG_LIBF, 1.5 * SIG_LIBF) if NOISE_FROM == 'measured' else NOISE_BOUNDS
    _dA = np.sort(_y - _y.min())
    em2 = LocalEmulator(_U, _y, S2_FINAL, t_train=max(float(T_TRAIN), _dA[min(N_TRAIN_MIN, len(_dA)) - 1] / S2_FINAL + 1e-6),
                        ls_min=LS_MIN, noise_bounds=_nb, hyper_init=(em.amp, em.ls, em.noise))
    Up2, w2, _, sd2 = em2.posterior(N_POST, log_prior=log_prior, inside=physical, trust=TRUST, seed=kf)
    s2_ = summarize(unit_to_plot(Up2, RANGES, LOG, PARAMS), w2, PARAMS)
    print('posterior at the final S2 = %.2f (emulator noise %.1f; sd at the posterior %.1f):' % (S2_FINAL, em2.noise,
          wquantile(sd2, w2, [0.5])[0]))
    for j, k_ in enumerate(PARAMS):
        print('   %-14s truth %8.4g | at S2 %.2f: %.4g [%.4g, %.4g] | at S2 %.2f: %.4g [%.4g, %.4g]'
              % (('log10 ' if LOG.get(k_) else '') + k_, TRUTH_PLOT[j], S2, s[k_][1], s[k_][0], s[k_][2], S2_FINAL,
                 s2_[k_][1], s2_[k_][0], s2_[k_][2]))
    json.dump(dict(S2_stage0=S2_STAGE0, S2_final=S2_FINAL, sigma_lib_stage0=SIG_LIB0, sigma_lib_final=SIG_LIBF,
                   sigma_eval_stage0=SIG_EVAL0, sigma_eval_final=SIG_EVALF, summary_at_S2_final=s2_),
              open(OUT + 'self_consistency.json', 'w'), indent=1)'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('code', CELL6b), ('markdown', CELL7), ('code', CELL8),
         ('markdown', CELL9), ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13),
         ('code', CELL14), ('markdown', CELL15), ('code', CELL16), ('markdown', CELL17), ('code', CELL18),
         ('markdown', CELL19), ('code', CELL20)]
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
