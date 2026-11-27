#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_hm3.ipynb (2026-11-22): the posterior at S2 ~ 8 with the local
emulator (emulator_local.LocalEmulator) and active learning, seeded with the hm2_v1 run.
  - section 4: the library noise of one AIC, measured: the best seed models re-evaluated with new initial conditions
    (new IC positions, velocity draws and tail orbits) and, as a second check, with the original ICs in a different
    batch grouping; the per-model scatter (the common offset of each realisation removed) is the noise the emulator
    should treat as noise;
  - section 5: active learning: after every batch of BATCH models, the local emulator (trained within T_TRAIN S2 of
    the minimum, spread mean, length scales >= LS_MIN spreads, noise from section 4) is refitted and the next batch is
    chosen where the posterior is most uncertain (the interquantile-range rule with the kriging believer), inside a
    trust region around the models; after every batch, the posterior (importance sampling inside the trust region) and
    the stopping rule (emulator sd at the posterior <= SD_STOP S2 and medians moved <= SHIFT_STOP sigma);
  - section 6: the final posterior, emcee on the emulator as a check, and the hm2 numbers for comparison.
The emulator code of emulator_hm.py and emulator_local.py is embedded. Cell 2 reuses the jax 0.7.2 + CUDA 12 install
block of the N-body DOPRI5 notebook, as build_hybrid_grid_nb.py does.
    python build_hybrid_hm3_nb.py [--out SchwarMAX_OmegaCen_hybrid_hm3.ipynb]
CPU smoke test: python test_hybrid_hm3_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm3.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the local emulator with active learning (seeded with hm2_v1)

The pipeline, box, prior (uniform in M/L and in the remnant fraction) and temperature ($S^2$ = 7.84, the near-twin
floor) of hm2_v1, whose 2048 models seed this run. What changes is the emulator and how new models are chosen
(devlog 2026-11-22):

- **Why the old emulator failed.** Trained on every model with capped targets, it took its scales from the large-scale
  walls of the AIC surface and called the structure near the minimum "noise" (31): cross-validation error 64 within
  10 $S^2$ of the minimum, against 2 $S^2$ = 16. Its uncertainty kept the plausible region at 30% of the box, so of 768
  new models only one landed within 2 $S^2$ of the minimum.
- **The local emulator** (`discrete_test/emulator_local.py`; the approach of GP surrogates for expensive, noisy
  log-likelihoods: Acerbi 2018, 2020 (VBMC); El Gammal et al. 2022 (GPry); Järvenpää et al. 2021; Kandasamy et al. 2017):
  trained only within `T_TRAIN` $S^2$ of the minimum; a weak bowl as the mean (centre and axes from the good models,
  only an offset and a curvature fitted); length scales of at least `LS_MIN` × the spread of the good models, so
  roughness on shorter scales counts as noise; a trust region around the models. On the 2048 hm2 models its
  cross-validation error near the minimum is 19–21 (against 64), unbiased when the held-out models are selected by the
  prediction (+2.7), with z rms 1.03–1.10 and a fitted noise of 14.5.
- **The library noise** (section 4). A model's AIC changes by ~4.6 for a negligible change of the parameters (the
  near-twins), but the emulator needs a noise of ~15 near the minimum: different libraries at nearby parameters scatter.
  Section 4 measures it directly with new initial conditions for the best seed models; the emulator's noise is then
  bounded around it (`NOISE_FROM = 'measured'`).
- **Active learning** (section 5). After every batch of `BATCH` models the emulator is refitted and the next batch is
  chosen where the posterior is most uncertain: the interquantile range of the unnormalised posterior,
  exp(f) sinh(0.6745 s) × prior (Järvenpää et al. 2021; VBMC's imiqr), one point at a time with the kriging believer.
  On the hm2 models the first batch it chooses lies 0.5–1.4 posterior widths from the centre, predicted 2–30 above the
  minimum.
- **Stopping:** the emulator's sd where the posterior is ≤ `SD_STOP` × $S^2$, the medians moved ≤ `SHIFT_STOP` σ in
  the last batch, the emulator calibrated (cross-validation z rms within `Z_OK`) and at least `MIN_BATCHES` batches; or
  `N_NEW` models. (The calibration check matters: with too large a noise the GP's own sd collapses to 0, which alone
  would stop the run.)

**Time on the L4** (estimates): section 4 ~8 min (two new initial-condition sets, each compiled once); section 5 ~39 s
per model, ~5.5 h for 512. Resumable. **Files on Drive:** nothing new to upload; `results/grid/hm2_v1/` must be there.
**Paste back** the printed output of sections 4–6.'''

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
from model_cluster import sample_cluster_ic_tail, sample_cluster_ic_positions
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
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

CELL7 = '''# 2. The model (hm2_v1's pipeline)'''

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
_MODEL_KW = dict(return_stages=True, lambdas=LAMBDAS, meff_star=MEFF_STAR, star_rings=RINGS, n_draw_star=N_DRAW_STAR,
                 boot_seed=BOOT_SEED, aic_precision=AIC_PRECISION, **FAST)


def batch_theta(rows):
    # a list of parameter dicts -> the dict of (N_PER_CALL,) arrays model_batch takes (padded with the last row)
    rows = list(rows) + [rows[-1]] * (N_PER_CALL - len(rows))
    th = {k: jnp.asarray([r[k] for r in rows], jnp.float32) for k in PARAMS}
    th['log10_lambda'] = jnp.full(N_PER_CALL, LOG10_LAMBDA_REF, jnp.float32)
    return th


def compiled_batch(ic_offset=0):
    # model_batch compiled for one set of initial conditions: ic_offset 0 = the dict's (the seed runs'); k > 0 = new IC
    # positions (seed 20261022 + 1000 k), velocity draws (+1) and tail orbits (20261028 + 1000 k)
    if ic_offset == 0:
        dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
        tl = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
    else:
        pos = sample_cluster_ic_positions(d['mge_L'], d['mge_S'], d['mge_P'], d['mge_Q'], N_MAIN,
                                          seed=20261022 + 1000 * ic_offset)
        nrm = np.random.default_rng(20261022 + 1000 * ic_offset + 1).standard_normal((N_MAIN, d['ic_normal'].shape[1], 6))
        dd = dict(d, w0_pos=pos, ic_normal=nrm)
        tl = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028 + 1000 * ic_offset)
    _, stg = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tl, fold, fold_mu, noise_h, eps_star, meta['nLOS'],
                                     meta['nPM'], **_MODEL_KW)
    return stg['model_batch'].lower(batch_theta([p_true])).compile()


t0 = time.time()
batch_c = compiled_batch(0)
print('model_batch (%d models x %d lambdas) compiled in %.0f s' % (N_PER_CALL, len(LAMBDAS), time.time() - t0))'''

CELL9 = '''# 3. Settings (edit this cell)

The box, prior and pipeline are the seed run's (checked). `RUN_TAG` names this run's folder; a changed setting (except
`N_NEW`, the stopping rule and the posterior sample size) is refused for an existing `RUN_TAG`.'''

CELL10 = '''SEED_TAG = 'hm2_v1'
RUN_TAG = 'hm3_v1'
SEED_DIR = WS + 'results/grid/%s/' % SEED_TAG
OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
_sdes = json.load(open(SEED_DIR + 'design.json'))
SEED_SET = _sdes['settings']
RANGES, LOG = SEED_SET['ranges'], SEED_SET['log']
PRIOR, F_REM_MAX = SEED_SET['prior'], SEED_SET['f_rem_max']
S2_SOURCE = 'seed'        # 'seed': the seed run's S2 (its near-twin floor); or a number
T_TRAIN = 15              # the emulator trains on the models within T_TRAIN x S2 of the minimum
LS_MIN = 0.5              # its length scales >= LS_MIN x the spread of the good models along each axis
NOISE_FROM = 'measured'   # 'measured': its noise sd within [0.7, 1.5] x the library noise of section 4; 'fitted': 3-40
TRUST, TRUST_ACQ = 1.0, 1.5   # the posterior / the new models within these distances (in spreads) of a model
N_NEW = 512               # new models at most (raise it to continue)
BATCH = 32                # models per acquisition; the emulator is refitted after each batch
SD_STOP, SHIFT_STOP = 0.5, 0.2
MIN_BATCHES, Z_OK = 4, (0.7, 1.5)   # and only after MIN_BATCHES batches, with the emulator calibrated (CV z rms in Z_OK)
N_POST = 2 ** 17
LIB_N, LIB_IC = 8, (1, 2)     # section 4: the LIB_N best seed models with these new initial-condition sets
STREAM_SEED = 20261130
SEC_PER_MODEL = 39.0
_pipe = json.loads(json.dumps(dict(lambdas=LAMBDAS, log10_lambda_ref=LOG10_LAMBDA_REF, fast={k: str(v) for k, v in FAST.items()},
             meff_star=MEFF_STAR, n_draw_star=N_DRAW_STAR, rings=RINGS, boot_seed=BOOT_SEED, aic_precision=AIC_PRECISION,
             n_main=N_MAIN, n_tail=N_TAIL, dict=DICT_NAME)))
_bad = [k for k in _pipe if SEED_SET['pipeline'].get(k) != _pipe[k]]
assert not _bad, 'the seed run %s used a different pipeline (%s)' % (SEED_TAG, _bad)
S2 = SEED_SET['S2'] if S2_SOURCE == 'seed' else float(S2_SOURCE)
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
    if PRIOR == 'design':
        return np.zeros(len(np.atleast_2d(U)))
    f = f_rem_of(U)
    return np.where(f <= F_REM_MAX, np.log(np.maximum(f, 1e-300)), -np.inf)


TRUTH_PLOT = [np.log10(p_true[k]) if LOG.get(k) else p_true[k] for k in PARAMS]
SEED_RES = [json.loads(l) for l in open(SEED_DIR + 'results.jsonl') if l.strip()]
print('seed %s: %d models, AIC min %.1f; S2 = %.2f (%s); prior %s; up to %d new models in batches of %d (~%.1f h, an estimate)'
      % (SEED_TAG, len(SEED_RES), min(r['AIC_best'] for r in SEED_RES), S2, S2_SOURCE, PRIOR, N_NEW, BATCH,
         N_NEW * SEC_PER_MODEL / 3600))'''

CELL11 = '''# 4. The library noise

The `LIB_N` best seed models re-evaluated (1) with the original initial conditions in a different batch grouping
(the evaluation noise: rounding chaos), (2) with each new initial-condition set of `LIB_IC` (library realisations).
Each realisation's common offset (the mean over the models) is removed before the scatter is taken. Saved to
`library_noise.json` (read back on a re-run).'''

CELL12 = '''_fl = OUT + 'library_noise.json'
if os.path.isfile(_fl):
    LIB = json.load(open(_fl))
else:
    best = sorted(SEED_RES, key=lambda r: r['AIC_best'])[:LIB_N]
    LIB = dict(index=[r['index'] for r in best], theta=[r['theta'] for r in best], AIC={'seed': [r['AIC_best'] for r in best]})
    for tag in tqdm(['regroup'] + ['ic%d' % k for k in LIB_IC], desc='library noise', unit='set'):
        fn = batch_c if tag == 'regroup' else compiled_batch(int(tag[2:]))
        order = list(range(len(best)))[::-1] if tag == 'regroup' else list(range(len(best)))
        if tag == 'regroup':                                         # different companions in every call
            order = order[1:] + order[:1]
        a = np.empty(len(best))
        for b in range(0, len(order), N_PER_CALL):
            idx = order[b:b + N_PER_CALL]
            r = jax.block_until_ready(fn(batch_theta([best[i]['theta'] for i in idx])))
            a[idx] = np.asarray(r['AIC_best'])[:len(idx)]
        LIB['AIC'][tag] = a.tolist()
        del fn
    json.dump(LIB, open(_fl, 'w'), indent=1)
_A = {k: np.asarray(v) for k, v in LIB['AIC'].items()}
_M = len(LIB['index'])


def _scatter(tags):
    X = np.stack([_A[t] for t in tags])                             # (n_real, n_models)
    off = X.mean(1, keepdims=True)
    res = X - off
    return float(np.sqrt(np.mean(res.var(0, ddof=1)) / (1 - 1.0 / _M))), off.ravel() - off.ravel()[0]


SIG_EVAL, _ = _scatter(['seed', 'regroup'])
_ics = ['seed'] + ['ic%d' % k for k in LIB_IC if 'ic%d' % k in _A]
SIG_LIB, _offs = _scatter(_ics)
for j in range(_M):
    print('   #%-5d M_bh %8.4g | AIC: seed %.1f, regrouped %+.1f, %s'
          % (LIB['index'][j], LIB['theta'][j]['M_bh'], _A['seed'][j], _A['regroup'][j] - _A['seed'][j],
             ', '.join('%s %+.1f' % (t, _A[t][j] - _A['seed'][j]) for t in _ics[1:])))
_rk = [np.corrcoef(np.argsort(np.argsort(_A['seed'])), np.argsort(np.argsort(_A[t])))[0, 1] for t in _ics[1:]]
NOISE_BOUNDS = ((0.7 * SIG_LIB, 1.5 * SIG_LIB) if NOISE_FROM == 'measured' else (3.0, 40.0))
print('LIBRARY NOISE: evaluation (regrouped batches) %.1f per model; library realisations (%d new IC sets) %.1f per model; '
      'common offsets of the IC sets %s; rank correlation of the %d models with the seed %s -> emulator noise bounds %s'
      % (SIG_EVAL, len(_ics) - 1, SIG_LIB, np.round(_offs[1:], 1).tolist(), _M, np.round(_rk, 2).tolist(),
         np.round(NOISE_BOUNDS, 1).tolist()))'''

CELL13 = '''# 5. Active learning (resumable)

Per batch: the emulator on every model so far (`emulator_after_batch<k>.pkl`), its cross-validation, the posterior
(`posterior_batch<k>.json`), the stopping rule, and the next batch (saved to `design.json` before it runs).'''

CELL14 = '''import matplotlib.pyplot as plt
import corner

SETTINGS = json.loads(json.dumps(dict(seed_tag=SEED_TAG, pipeline=_pipe, ranges=RANGES, log=LOG, prior=PRIOR,
                                      f_rem_max=F_REM_MAX, S2=S2, t_train=T_TRAIN, ls_min=LS_MIN,
                                      noise_bounds=[round(v, 3) for v in NOISE_BOUNDS], trust=TRUST, trust_acq=TRUST_ACQ,
                                      batch=BATCH, stream_seed=STREAM_SEED)))
_df, _resf = OUT + 'design.json', OUT + 'results.jsonl'
if os.path.isfile(_df):
    DES = json.load(open(_df))
    assert DES['settings'] == SETTINGS, 'results/grid/%s was run with DIFFERENT settings: use a new RUN_TAG' % RUN_TAG
else:
    DES = dict(settings=SETTINGS, batches=[])
    with open(_resf, 'w') as f:                                       # batch 0 = the seed models
        for r in SEED_RES:
            f.write(json.dumps(dict(r, batch=0, source='seed', seed_index=r['index'])) + '\\n')
    DES['batches'].append(dict(batch=0, points=[dict(index=r['index']) for r in SEED_RES]))
    json.dump(DES, open(_df, 'w'), indent=1)


def load_results():
    return [json.loads(l) for l in open(_resf) if l.strip()]


_EM = {}


def emulator_after(k):
    res = [r for r in load_results() if r['batch'] <= k]
    f = OUT + 'emulator_after_batch%d.pkl' % k
    if k in _EM:
        return _EM[k]
    if os.path.isfile(f):
        es, cvr = pickle.load(open(f, 'rb'))
        _EM[k] = (LocalEmulator.from_state(es), cvr, res)
        return _EM[k]
    U, y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    prev = _EM.get(k - 1)
    em = LocalEmulator(U, y, S2, t_train=T_TRAIN, ls_min=LS_MIN, noise_bounds=NOISE_BOUNDS,
                       n_restarts=6 if prev is None else 2,
                       hyper_init=None if prev is None else (prev[0].amp, prev[0].ls, prev[0].noise))
    cvr = cv_report(*cross_validate(em, U, y), S2)
    pickle.dump((em.state(), cvr), open(f, 'wb'))
    _EM[k] = (em, cvr, res)
    return _EM[k]


def posterior_after(k):
    f = OUT + 'posterior_batch%d.json' % k
    em, cvr, res = emulator_after(k)
    if os.path.isfile(f):
        return json.load(open(f))
    Up, w, mu, sd = em.posterior(N_POST, log_prior=log_prior, inside=physical, trust=TRUST, seed=k)
    Z = unit_to_plot(Up, RANGES, LOG)
    y = np.array([r['AIC_best'] for r in res])
    post = dict(batch=k, n_models=len(res), n_new=sum(r['source'] != 'seed' for r in res), AIC_min=float(y.min()),
                n_within_2S2=int(((y - y.min()) < 2 * S2).sum()), n_within_10S2=int(((y - y.min()) < 10 * S2).sum()),
                cv=cvr, emulator=dict(n_train=em.n_train, noise=em.noise, amp=em.amp, ls=em.ls.tolist()),
                summary=summarize(Z, w), f_rem=[float(v) for v in wquantile(f_rem_of(Up), w, [0.16, 0.5, 0.84])],
                p_lt_1e3=float(w[Z[:, 0] < 3].sum()), p_gt_1e4=float(w[Z[:, 0] > 4].sum()), ess=ess(w),
                sd_at_posterior=[float(v) for v in wquantile(sd, w, [0.5, 0.9])])
    json.dump(post, open(f, 'w'), indent=1)
    return post


def report(p):
    c = p['cv']['by prediction']
    s = p['summary']
    print('batch %d: %d models (%d new; %d within 2 S2, %d within 10 S2 of the minimum %.1f) | emulator on %d: noise %.1f, '
          'CV within 10 S2 rms %.1f bias %+.1f z %.2f | sd at the posterior %.1f / %.1f (stop at <= %.1f) | ESS %.0f'
          % (p['batch'], p['n_models'], p['n_new'], p['n_within_2S2'], p['n_within_10S2'], p['AIC_min'],
             p['emulator']['n_train'], p['emulator']['noise'], c['rms'], c['bias'], c['z_rms'], *p['sd_at_posterior'],
             SD_STOP * S2, p['ess']))
    print('   ' + ' | '.join('%s %.3g [%.3g, %.3g]' % (('log ' if LOG.get(k) else '') + k, s[k][1], s[k][0], s[k][2])
                             for k in PARAMS)
          + ' | f_rem %.3f [%.3f, %.3f] | P(M_bh < 1e3) %.2f, P(> 1e4) %.2f'
          % (p['f_rem'][1], p['f_rem'][0], p['f_rem'][2], p['p_lt_1e3'], p['p_gt_1e4']), flush=True)


def shift(p, q):
    return max(abs(p['summary'][k][1] - q['summary'][k][1]) / max(0.5 * (p['summary'][k][2] - p['summary'][k][0]), 1e-12)
               for k in PARAMS)


def run_points(plan, bar):
    done = {r['index'] for r in load_results()}
    todo = [p for p in plan['points'] if p['index'] not in done]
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
                f.write(json.dumps(dict(index=p['index'], batch=plan['batch'], source='acquired', u=p['u'], theta=p['theta'],
                                        log10_lambdas=list(LAMBDAS), **{k: np.asarray(r[k][j], float).tolist() for k in KEYS},
                                        AIC_best=float(r['AIC_best'][j]), log10_lambda_best=float(r['log10_lambda_best'][j]),
                                        m2lnL=m2l[j].tolist(), m2lnL_best=float(m2l[j].min()),
                                        valid_fraction=float(r['valid_fraction'][j]), sec_per_model=dt / n)) + '\\n')
        bar.update(n)
        bar.set_postfix(s_per_model='%.1f' % (dt / n), best_AIC='%.1f' % float(np.min(np.asarray(r['AIC_best'])[:n])))


def plan_batch(k):
    if k < len(DES['batches']):
        return DES['batches'][k]
    em = emulator_after(k - 1)[0]
    C = em.acquire(BATCH, log_prior=log_prior, inside=physical, seed=STREAM_SEED + k, trust=TRUST_ACQ)
    start = 1 + max(p['index'] for bt in DES['batches'] for p in bt['points'])
    pts = [dict(index=start + j, u=[float(x) for x in u], theta=th)
           for j, (u, th) in enumerate(zip(C, unit_to_theta(C, RANGES, LOG)))]
    plan = dict(batch=k, points=pts)
    DES['batches'].append(plan)
    json.dump(DES, open(_df, 'w'), indent=1)
    return plan


n_new_done = sum(r['source'] != 'seed' for r in load_results())
bar = tqdm(total=N_NEW, initial=n_new_done, desc='new models', unit='model')
POSTS = [posterior_after(0)]
report(POSTS[0])
k = 1
while True:
    n_new_done = sum(r['source'] != 'seed' for r in load_results())
    if n_new_done >= N_NEW and k >= len(DES['batches']):
        print('budget of %d new models reached' % N_NEW)
        break
    plan = plan_batch(k)
    run_points(plan, bar)
    POSTS.append(posterior_after(k))
    report(POSTS[-1])
    sh = shift(POSTS[-1], POSTS[-2])
    zr = POSTS[-1]['cv']['by prediction']['z_rms']
    stop = (k >= MIN_BATCHES and POSTS[-1]['sd_at_posterior'][0] <= SD_STOP * S2 and sh <= SHIFT_STOP
            and Z_OK[0] <= zr <= Z_OK[1])
    print('   stopping rule: sd at the posterior %.1f (<= %.1f), median shift %.2f sigma (<= %g), CV z rms %.2f (in %s), '
          'batch %d (>= %d) -> %s' % (POSTS[-1]['sd_at_posterior'][0], SD_STOP * S2, sh, SHIFT_STOP, zr, Z_OK, k,
                                      MIN_BATCHES, 'STOP' if stop else 'continue'), flush=True)
    if stop:
        DES['stopped_after'] = k
        json.dump(DES, open(_df, 'w'), indent=1)
        break
    k += 1
bar.close()'''

CELL15 = '''# 6. The final posterior

The last emulator: importance sampling inside the trust region (blue) and emcee on it (green, with the trust region in
its prior), against the truth; the hm2_v1 numbers (the models weighted by design density, no emulator) for comparison.'''

CELL16 = '''kf = len(POSTS) - 1
em, cvr, res = emulator_after(kf)
Up, w, mu, sd = em.posterior(N_POST, log_prior=log_prior, inside=physical, trust=TRUST, seed=kf)
Z = unit_to_plot(Up, RANGES, LOG)
_lp_t = lambda u: np.where(em.near_data(u, TRUST), log_prior(u), -np.inf)                     # noqa: E731
_rng = np.random.default_rng(7)
start = np.clip(Up[_rng.choice(len(Up), 64, p=w)] + 1e-4 * _rng.standard_normal((64, 5)), 1e-4, 1 - 1e-4)
ch, tau, steps, acc = emcee_posterior(em, S2, start, physical, log_prior=_lp_t, progress=True)
Zc = unit_to_plot(ch, RANGES, LOG)
sc = summarize(Zc)
s = summarize(Z, w)
_h2 = SEED_DIR + 'posterior_wave%d.json' % (len(_sdes['waves']) - 1)
h2 = json.load(open(_h2))['summary']['design'] if os.path.isfile(_h2) else None
print('final (batch %d, %d models): emcee %d steps, tau max %.0f, acceptance %.2f' % (kf, len(res), steps, max(tau), acc))
for j, k_ in enumerate(PARAMS):
    print('   %-14s truth %8.4g | emulator %.4g [%.4g, %.4g] | emcee %.4g [%.4g, %.4g]%s'
          % (('log10 ' if LOG.get(k_) else '') + k_, TRUTH_PLOT[j], s[k_][1], s[k_][0], s[k_][2], sc[k_][1], sc[k_][0],
             sc[k_][2], '' if h2 is None else ' | hm2 models %.4g [%.4g, %.4g]' % (h2[k_][1], h2[k_][0], h2[k_][2])))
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
corner.overplot_lines(fig, TRUTH_PLOT, color='k', lw=1, ls='--')
fig.legend(handles=[plt.Line2D([], [], color='C0', lw=2, label='local emulator (importance sampling)'),
                    plt.Line2D([], [], color='C2', lw=2, label='emcee on the local emulator'),
                    plt.Line2D([], [], color='k', ls='--', label="the mock's truth")], loc='upper right', fontsize=12,
           frameon=False)
fig.suptitle('%s after batch %d: %d models, S$^2$ = %.2f, prior %s' % (RUN_TAG, kf, len(res), S2, PRIOR), fontsize=12)
fig.savefig(OUT + 'corner_final.png', dpi=100)
plt.show()
for p in POSTS:
    print('batch %2d: %4d models (%3d new, %2d within 2 S2) | CV rms %.1f | sd at posterior %.1f | log M_bh %.2f, M/L %.2f, '
          'log M_rem %.2f, f_rem %.3f | P(M_bh > 1e4) %.2f'
          % (p['batch'], p['n_models'], p['n_new'], p['n_within_2S2'], p['cv']['by prediction']['rms'],
             p['sd_at_posterior'][0], p['summary']['M_bh'][1], p['summary']['ML'][1], p['summary']['M_rem'][1],
             p['f_rem'][1], p['p_gt_1e4']))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('code', CELL6b), ('markdown', CELL7), ('code', CELL8),
         ('markdown', CELL9), ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13),
         ('code', CELL14), ('markdown', CELL15), ('code', CELL16)]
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
