#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_hm.ipynb: the hybrid model of the flattened mock with the
pipeline of 2026-11-20 (m_eff_star by the model-centred star bootstrap, 6 x 100 stage-B iterations, the AIC terms in
full float32) and the posterior p ~ exp(-AIC / 2 S2) by history matching with a Gaussian-process emulator
(emulator_hm.py, embedded in a cell; synthetic test test_emulator_hm.py). Results go to Drive (one JSON line per
model, the design and the emulators per wave), so a disconnected run resumes where it stopped.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_grid_nb.py does.
    python build_hybrid_hm_nb.py [--out SchwarMAX_OmegaCen_hybrid_hm.ipynb]
CPU smoke test: python test_hybrid_hm_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: history matching with a Gaussian-process emulator

The flattened, rotating mock (`v2_cz1.2_k0.85_j70`; truth $M_\bullet = 2\times10^4\,M_\odot$, $i = 132°$) fitted by the
hybrid model (`model_cluster_hybrid.make_cluster_hybrid_aic`: GH maps outside 10″ + the 2431 individual stars inside),
with the posterior $p(\theta) \propto \exp(-{\rm AIC}/2S^2)$, $S^2 = \sigma_{\Delta\rm AIC} = 34.3$, found by history
matching instead of one fixed design.

**The pipeline** (changes against the `sobol_v1` run of 2026-11-06):
- $m_{\rm eff,star}$ by the model-centred star bootstrap (`meff_star='boot_centred'`, 20 Poisson replicas, fixed seed),
  instead of 10-fold cross-validation (decided 2026-11-20);
- 6 × 100 stage-B iterations instead of 3 × 100 (on a 55-orbit test library the bootstrap was low by 1.27 at 3 × 100
  and by 0.07 at 6 × 100);
- the AIC terms in full float32 (`aic_precision='highest'`; they were TF32 on the L4);
- otherwise the `sobol_v1` settings: 'inv' solve in full float32, 6 × 100 stage-A iterations, tile skip 8, pass 1
  at 500 steps, λ chosen per model from log10 λ ∈ {0, 1, 1.5, 2, 2.5, 3}, Thomas & Lipka $m_{\rm eff,kin}$.
- **Not yet checked on the full library:** the bootstrap's convergence at 6 × 100 and its values. Section 5 compares
  wave 0 with `sobol_v1` on the same 256 models (χ²_kin, ln L_star and $m_{\rm eff,kin}$ should agree within the
  rebuild noise of ~5 if the Drive `nnls.py` is unchanged; $m_{\rm eff,star}$ should be ~0.7 × the cross-validation's).

**The waves** (section 1 has the code, `discrete_test/emulator_hm.py`; its synthetic test is `test_emulator_hm.py`):
- wave 0: the first 256 points of the `sobol_v1` Sobol design (the same θ as its models 0–255);
- wave k ≥ 1: an emulator of the AIC is trained on every model so far, and the box is cut to the region where a
  plausible fit (ΔAIC < T = 15 S²) cannot be ruled out at 3 × the emulator's uncertainty plus the evaluation noise;
  230 new models fall in that region (a fresh Sobol sequence) and 26 more anywhere in the box (the `sobol_v1`
  sequence continued: a guard against a wrongly cut region);
- the emulator: every model used (targets capped at 3 T), a quadratic mean, axes rotated along the quadratic's valleys,
  noise ≥ 5, length scales ≥ 0.05, its uncertainty calibrated by 10-fold cross-validation (and the cut loosened until no
  held-out plausible model would have been cut);
- after every wave, the posterior three ways: the emulator on 2¹⁸ Sobol points of the whole box (a global sum, which
  cannot get stuck in a local minimum); emcee on the emulator, started from that; and the evaluated models weighted by
  exp(−ΔAIC/2S²)/(design density), with no emulator. Corner plot and medians of each.
- stop: after `N_WAVES` waves, or earlier when the emulator's cross-validation error is ≤ 10 for the models with
  ΔAIC < 10 S² and the medians moved by < 0.2 σ since the previous wave.
- Why T = 15 S²: for a Gaussian posterior in 5 parameters ΔAIC/S² follows χ²₅, so ΔAIC > 10 S² still holds 7.5% of
  the mass and > 15 S² 1.0%.

**Time on the L4:** ~37 s per model (an estimate: `sobol_v1` measured 33.0 s with cross-validation; the bootstrap's
stage B solves 32 right-hand sides at 6 × 100, stage A 1 instead of 11), so ~2.6 h per wave of 256 and up to ~13 h for
5 waves. Resumable: re-run the cells and section 4 continues.

**Upload first:** `model.py`, `model_cluster_hybrid.py`, `nnls_star.py` (keep the Drive `nnls.py` as it is; cell 2
prints which one it is). **Paste back** the printed output of sections 4–6.'''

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

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas', 'cluster_hybrid_meff_boot', 'cluster_hybrid_aic_precision')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster_hybrid.py and nnls_star.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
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
p_true = dict(meta['truth_params'], inc_deg=meta['inclination_deg'])
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los), %d dict orbits'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()), len(d['w0_pos'])))'''

CELL5 = '''# 1. The emulator and the history matching (`discrete_test/emulator_hm.py`)'''

CELL6 = EMULATOR_SRC

CELL7 = '''# 2. The model

The pipeline of 2026-11-20. `model_batch` evaluates `N_PER_CALL` models per call (pass 1 and 2 vmapped over the
models, the solves one model and one λ at a time); it is compiled once here.'''

CELL8 = '''N_MAIN, N_TAIL = 5000, 500
MEFF_STAR = 'boot_centred'           # m_eff_star: the model-centred star bootstrap ('cv': 10-fold cross-validation)
N_DRAW_STAR = 20                     # its Poisson replicas
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))      # arcsec: the rings of its centring weights
BOOT_SEED = 20261120                 # its fixed key (the same draws' generator for every model)
AIC_PRECISION = 'highest'            # the AIC terms in full float32
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)      # log10 lambda solved on every library
LOG10_LAMBDA_REF = 2.0               # pass 1 (PM GH centres) and pass 2's start weights use this one
N_PER_CALL = 4                       # 4 fit the L4 in sobol_v1 (17.3 GB measured); lower it if this compile says more
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC_control', 'm_eff_kin_control', 'chi2_3d',
        'chi2_2d') + (('omega_max',) if MEFF_STAR == 'boot_centred' else ())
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
try:
    _ma = batch_c.memory_analysis()
    _est = (_ma.temp_size_in_bytes + _ma.argument_size_in_bytes + _ma.output_size_in_bytes) / 1024 ** 3
except Exception:
    _est = None
print('model_batch (%d models x %d lambdas, m_eff_star %s) compiled in %.0f s; memory estimate %s GB'
      % (N_PER_CALL, len(LAMBDAS), MEFF_STAR, time.time() - t0, 'n/a' if _est is None else '%.1f' % _est))'''

CELL9 = '''# 3. The history-matching settings (edit this cell)

The box is the `sobol_v1` box. `RUN_TAG` names the results folder on Drive; a changed setting (except `N_WAVES`, the
stopping rule, `N_Q` and the emcee settings) is refused for an existing `RUN_TAG`.'''

CELL10 = '''RUN_TAG = 'hm_v1'
RANGES = dict(M_bh=(1e2, 1e5), ML=(0.85 * p_true['ML'], 1.15 * p_true['ML']), M_rem=(10 ** 4.5, 10 ** 6.2),
              a_rem=(0.5 * p_true['a_rem'], 2.0 * p_true['a_rem']), inc_deg=(95.0, 154.0))
LOG = dict(M_bh=True, M_rem=True, a_rem=True)
S2 = 34.3                 # sigma_dAIC (SchwarMAX_OmegaCen_sigma_daic.ipynb, 2026-11-06)
T_PLAUS = 15 * S2         # plausibility threshold on AIC - AIC_min
CAP = 3 * T_PLAUS         # the emulator's targets are capped here
I_CUT = 3.0               # a point is cut when (emulator mean - T) > I_CUT x (emulator sd + noise, in quadrature)
N0 = 256                  # wave 0: the first N0 points of the sobol_v1 design
N_WAVE = 256              # models per later wave ...
FRAC_OUT = 0.1            # ... of which this fraction anywhere in the box
N_WAVES = 4               # later waves at most (raise it to continue)
NOISE_FLOOR = 5.0         # the emulator's noise sd is at least this (AIC units)
LS_MIN = 0.05             # the emulator's length scales at least this (unit cube)
ROTATE = True             # the emulator's axes along the quadratic's valleys
CV_K = 10
POST_CUT = 10 * S2        # the stopping rule judges the emulator's error on the models with dAIC below this
STOP_CV_RMS = 10.0        # stop when that error is at most this ...
STOP_SHIFT = 0.2          # ... and the medians moved by at most this x (half the 16-84% width) since the last wave
N_Q = 2 ** 18             # Sobol points of the box for the emulator posterior
EMCEE_MAX_STEPS, EMCEE_BLOCK = 20000, 2000
BOX_SEED, STREAM_SEED, Q_SEED = 20261105, 20261121, 20261122
SEC_PER_MODEL = 37.0      # an estimate (sobol_v1: 33.0 s measured, with cross-validation)
_q_min = min(mge_obs['q_obs'])


def physical(U):
    # deprojectable: |cos i| below the flattest observed Gaussian's q
    i = RANGES['inc_deg'][0] + np.atleast_2d(U)[:, 4] * (RANGES['inc_deg'][1] - RANGES['inc_deg'][0])
    return np.abs(np.cos(np.radians(i))) < _q_min


TRUTH_PLOT = [np.log10(p_true[k]) if LOG.get(k) else p_true[k] for k in PARAMS]
print('wave 0: %d models; then up to %d waves of %d (%d in the region, %d anywhere); at most %d models, ~%.1f h at %.0f s'
      ' per model (an estimate)' % (N0, N_WAVES, N_WAVE, N_WAVE - round(FRAC_OUT * N_WAVE), round(FRAC_OUT * N_WAVE),
                                    N0 + N_WAVES * N_WAVE, (N0 + N_WAVES * N_WAVE) * SEC_PER_MODEL / 3600, SEC_PER_MODEL))'''

CELL11 = '''# 4. Run the waves (resumable)

Per wave: its design (saved to `design.json` before anything runs), its models (`results.jsonl`, written as each call
returns, `weights_<index>.npz` at each model's best λ), the emulator on every model so far (`emulator_after_wave<k>.pkl`)
with its cross-validation, the posterior three ways (`posterior_wave<k>.json`, `corner_wave<k>.png`) and the stopping
rule. After a disconnect, re-run cells 2–10 and this one: finished steps are read back, not redone.

The printed "emulator+sd" posterior weights each point by the emulator's likelihood averaged over its own uncertainty,
exp(−μ/2S² + sd²/8S⁴). It is a diagnostic only: where the sd is large (early waves, unexplored corners) it is pulled
to the most uncertain corner (the CPU smoke test showed this), and when it agrees with the plain emulator posterior
the emulator's uncertainty no longer matters.'''

CELL12 = '''import matplotlib.pyplot as plt
import corner

OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
SETTINGS = json.loads(json.dumps(dict(
    ranges=RANGES, log=LOG, lambdas=LAMBDAS, log10_lambda_ref=LOG10_LAMBDA_REF, fast={k: str(v) for k, v in FAST.items()},
    meff_star=MEFF_STAR, n_draw_star=N_DRAW_STAR, rings=RINGS, boot_seed=BOOT_SEED, aic_precision=AIC_PRECISION,
    n_main=N_MAIN, n_tail=N_TAIL, dict=DICT_NAME, S2=S2, T=T_PLAUS, cap=CAP, I_cut=I_CUT, n0=N0, n_wave=N_WAVE,
    frac_out=FRAC_OUT, noise_floor=NOISE_FLOOR, ls_min=LS_MIN, rotate=ROTATE, cv_k=CV_K,
    seeds=[BOX_SEED, STREAM_SEED, Q_SEED])))
_df, _resf = OUT + 'design.json', OUT + 'results.jsonl'
if os.path.isfile(_df):
    DES = json.load(open(_df))
    assert DES['settings'] == SETTINGS, 'results/grid/%s was run with DIFFERENT settings: use a new RUN_TAG' % RUN_TAG
else:
    DES = dict(settings=SETTINGS, waves=[], n_box=0)
    json.dump(DES, open(_df, 'w'), indent=1)
Q = box_sobol(N_Q, Q_SEED)
Q_PLOT = unit_to_plot(Q, RANGES, LOG)


def load_results():
    return [json.loads(l) for l in open(_resf) if l.strip()] if os.path.isfile(_resf) else []


def plan_wave(k):
    # wave k's models: read back from design.json, or chosen now (wave 0: the box; later: the region of the emulator
    # after wave k-1) and saved before any of them runs
    if k < len(DES['waves']):
        return DES['waves'][k]
    assert k == len(DES['waves'])
    if k == 0:
        U, src, box_idx = box_sobol(N0, BOX_SEED), ['box'] * N0, list(range(N0))
        n_in, I_cut, V, frac = 0, None, 1.0, 1.0
    else:
        em, stats = emulator_after(k - 1)[:2]
        post = json.load(open(OUT + 'posterior_wave%d.json' % (k - 1)))
        n_out = int(round(FRAC_OUT * N_WAVE))
        I_cut, V = stats['I_cut'], post['region_fraction']
        u_in, frac = select_region(em, N_WAVE - n_out, STREAM_SEED + k, I_cut, physical)
        nb = DES['n_box']
        u_out = box_sobol(nb + n_out, BOX_SEED)[nb:]
        ok = physical(u_out)
        U = np.vstack([u_in, u_out[ok]])
        src = ['region'] * len(u_in) + ['box'] * int(ok.sum())
        box_idx = [None] * len(u_in) + [int(nb + j) for j in np.where(ok)[0]]
        n_in = len(u_in)
    start = sum(len(w['points']) for w in DES['waves'])
    ths = unit_to_theta(U, RANGES, LOG)
    pts = [dict(index=start + j, wave=k, source=s, box_index=b, u=[float(x) for x in u], theta=th)
           for j, (u, s, b, th) in enumerate(zip(U, src, box_idx, ths))]
    plan = dict(wave=k, points=pts, n_in=n_in, n_box_new=len(pts) - n_in, I_cut=I_cut, region_fraction=V,
                stream_seed=STREAM_SEED + k if k else None, accepted_fraction=frac)
    DES['waves'].append(plan)
    DES['n_box'] = (N0 if k == 0 else DES['n_box'] + int(round(FRAC_OUT * N_WAVE)))
    json.dump(DES, open(_df, 'w'), indent=1)
    print('wave %d planned: %d models (%d in the region, fraction %.3f of the box; %d anywhere)'
          % (k, len(pts), n_in, V, len(pts) - n_in), flush=True)
    return plan


def run_points(plan):
    done = {r['index'] for r in load_results()}
    todo = [p for p in plan['points'] if p['index'] not in done]
    print('wave %d: %d of %d models done; %d to go (~%.1f h, an estimate)'
          % (plan['wave'], len(plan['points']) - len(todo), len(plan['points']), len(todo),
             len(todo) * SEC_PER_MODEL / 3600), flush=True)
    t_start = time.time()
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
                line = dict(index=p['index'], wave=p['wave'], source=p['source'], box_index=p['box_index'], u=p['u'],
                            theta=p['theta'], log10_lambdas=list(LAMBDAS),
                            **{k: np.asarray(r[k][j], float).tolist() for k in KEYS},
                            AIC_best=float(r['AIC_best'][j]), log10_lambda_best=float(r['log10_lambda_best'][j]),
                            m2lnL=m2l[j].tolist(), m2lnL_best=float(m2l[j].min()),
                            valid_fraction=float(r['valid_fraction'][j]), sec_per_model=dt / n)
                f.write(json.dumps(line) + '\\n')
        n_done = b + n
        rate = (time.time() - t_start) / n_done
        print('   %4d / %d  %.1f s per model  ETA %.1f h  | best of this call: AIC %.1f'
              % (len(plan['points']) - len(todo) + n_done, len(plan['points']), dt / n,
                 rate * (len(todo) - n_done) / 3600, float(np.min(np.asarray(r['AIC_best'])[:n]))), flush=True)


_EM = {}


def emulator_after(k):
    # the emulator on every model of waves 0..k with its cross-validation (pickled; refitted only if missing)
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
    stats, _ = calibrate(em, U, y, k=CV_K, I_cut=I_CUT, post_cut=POST_CUT)
    stats['sec'] = time.time() - t0
    pickle.dump((em.state(), stats), open(f, 'wb'))                  # plain data: rebuilt by Emulator.from_state
    _EM[k] = (em, stats, res)
    return _EM[k]


METHODS = (('emulator', 'emulator on 2^%d Sobol points' % int(np.log2(N_Q)), 'C0'),
           ('emcee', 'emcee on the emulator', 'C2'),
           ('design', 'models / design density (no emulator)', 'C1'))


def posterior_after(k):
    f = OUT + 'posterior_wave%d.json' % k
    if os.path.isfile(f):
        return json.load(open(f))
    em, stats, res = emulator_after(k)
    U, y = np.array([r['u'] for r in res]), np.array([r['AIC_best'] for r in res])
    t0 = time.time()
    p = qmc_posterior(em, Q, S2, physical)
    Iq = (p['mu'] - em.T) / np.sqrt(p['sd'] ** 2 + em.noise_var)
    V = float(np.mean((Iq < stats['I_cut']) & physical(Q)))
    rng = np.random.default_rng(20261123 + k)
    start = np.clip(Q[rng.choice(len(Q), 64, p=p['w'])] + 1e-4 * rng.standard_normal((64, 5)), 1e-4, 1 - 1e-4)
    ch, tau, steps, acc = emcee_posterior(em, S2, start, physical, block=EMCEE_BLOCK, max_steps=EMCEE_MAX_STEPS)
    regions = []
    for w in DES['waves'][1:k + 1]:
        e_prev = emulator_after(w['wave'] - 1)[0]
        regions.append((w['n_in'], w['region_fraction'], in_region(e_prev, U, w['I_cut'], physical)))
    n_box = sum(r['source'] == 'box' for r in res)
    wd = np.exp(-(y - y.min()) / (2 * S2)) / design_density(U, n_box, regions)
    Zc, Zd = unit_to_plot(ch, RANGES, LOG), unit_to_plot(U, RANGES, LOG)
    samples = dict(emulator=(Q_PLOT, p['w']), emcee=(Zc, np.full(len(Zc), 1.0 / len(Zc))), design=(Zd, wd / wd.sum()))
    summ = {m: summarize(Z, w) for m, (Z, w) in samples.items()}
    summ['emulator_marg'] = summarize(Q_PLOT, p['w_marg'])
    pbh = {m: [float(np.sum(w[Z[:, 0] < 3.0])), float(np.sum(w[Z[:, 0] > 4.0]))] for m, (Z, w) in samples.items()}
    sd_post = [float(x) for x in wquantile(p['sd'], p['w'], [0.5, 0.9])]
    best = sorted(res, key=lambda r: r['AIC_best'])[:10]
    post = dict(wave=k, n_models=len(res), AIC_min=float(y.min()), cv=stats, region_fraction=V, summary=summ,
                p_Mbh_lt_1e3_gt_1e4=pbh, emulator_sd_at_posterior_p50_p90=sd_post, ess_design=ess(wd),
                ess_emulator=ess(p['w']), emcee=dict(steps=steps, tau=[float(t) for t in tau], acceptance=acc),
                best=[dict(index=r['index'], wave=r['wave'], dAIC=r['AIC_best'] - float(y.min()),
                           log10_lambda=r['log10_lambda_best'], theta=r['theta']) for r in best],
                sec=time.time() - t0)
    json.dump(post, open(f, 'w'), indent=1)
    fig = None
    rng_box = [(np.log10(RANGES[k_][0]), np.log10(RANGES[k_][1])) if LOG.get(k_) else RANGES[k_] for k_ in PARAMS]
    for m, name, col in METHODS:
        Z, w = samples[m]
        fig = corner.corner(Z, weights=w, fig=fig, labels=list(PARAMS), range=rng_box, bins=30 if m != 'design' else 15,
                            smooth=1.0, color=col, levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False,
                            plot_density=False, fill_contours=False, hist_kwargs=dict(density=True),
                            contour_kwargs=dict(linewidths=1.3))
    corner.overplot_lines(fig, TRUTH_PLOT, color='k', lw=1, ls='--')
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=n) for _, n, c in METHODS]
               + [plt.Line2D([], [], color='k', ls='--', label="the mock's truth")],
               loc='upper right', fontsize=12, frameon=False)
    fig.suptitle('after wave %d: %d models, S$^2$ = %.1f; 1 and 2 sigma contours (log10 for M_bh, M_rem, a_rem)'
                 % (k, len(res), S2), fontsize=12)
    fig.savefig(OUT + 'corner_wave%d.png' % k, dpi=100)
    plt.show()
    return post


def report(post):
    c = post['cv']
    print('after wave %d: %d models, AIC min %.1f | emulator (%s mean, noise sd %.1f, sd x%.2f): CV rms %.1f '
          '(dAIC < 100), %.1f (< POST_CUT), %.1f (< T), bias %+.1f (< T), z rms %.2f; held-out plausible models '
          'that would have been cut: %d -> I_cut %.1f | region %.3f of the box'
          % (post['wave'], post['n_models'], post['AIC_min'], 'quadratic' if c['quadratic'] else 'constant',
             c['noise_sd'], c['calib'], c['cv_rms_100'], c['cv_rms_post'], c['cv_rms_T'], c['cv_bias_T'], c['z_rms_T'],
             c['n_missed'], c['I_cut'], post['region_fraction']))
    print('   emulator sd where the posterior is: median %.1f, 90%% %.1f (2 S2 = %.1f); ESS: emulator %.0f, design %.0f;'
          ' emcee %d steps, tau max %.0f, acceptance %.2f' % (*post['emulator_sd_at_posterior_p50_p90'], 2 * S2,
                                                              post['ess_emulator'], post['ess_design'],
                                                              post['emcee']['steps'], max(post['emcee']['tau']),
                                                              post['emcee']['acceptance']))
    label = dict(emulator='emulator', emulator_marg='emulator+sd (diagnostic)', emcee='emcee', design='design')
    for j, k in enumerate(PARAMS):
        print('   %-14s truth %8.4g | ' % (('log10 ' if LOG.get(k) else '') + k, TRUTH_PLOT[j])
              + ' | '.join('%s %.4g [%.4g, %.4g]' % (label[m], post['summary'][m][k][1], post['summary'][m][k][0],
                                                       post['summary'][m][k][2])
                           for m in ('emulator', 'emcee', 'design', 'emulator_marg')))
    print('   P(M_bh < 1e3), P(M_bh > 1e4) [prior 0.33, 0.33]: '
          + ', '.join('%s %.2f, %.2f' % (m, *v) for m, v in post['p_Mbh_lt_1e3_gt_1e4'].items()))
    print('   best models: ' + '; '.join('#%d (wave %d) +%.1f' % (b['index'], b['wave'], b['dAIC'])
                                         for b in post['best'][:5]), flush=True)


def stop_after(k, post, prev):
    if prev is None:
        return False, 'wave 0'
    s, sp = post['summary']['emulator'], prev['summary']['emulator']
    shift = max(abs(s[k_][1] - sp[k_][1]) / max(0.5 * (s[k_][2] - s[k_][0]), 1e-12) for k_ in PARAMS)
    cv = post['cv']['cv_rms_post']
    ok = cv <= STOP_CV_RMS and shift <= STOP_SHIFT
    return ok, 'emulator CV rms %.1f (stop at <= %g); largest median shift %.2f of the half width (stop at <= %g)' % (
        cv, STOP_CV_RMS, shift, STOP_SHIFT)


prev = None
for k in range(N_WAVES + 1):
    plan = plan_wave(k)
    run_points(plan)
    post = posterior_after(k)
    report(post)
    stop, why = stop_after(k, post, prev)
    print('   stopping rule after wave %d: %s -> %s' % (k, why, 'STOP' if stop else 'continue'), flush=True)
    prev = post
    if stop:
        DES['stopped_after'] = k
        json.dump(DES, open(_df, 'w'), indent=1)
        break
print('done: %d models in %s' % (len(load_results()), _resf))'''

CELL13 = '''# 5. Wave 0 against the `sobol_v1` run (the same 256 models)

The same θ, the same λ list and solver settings, except $m_{\\rm eff,star}$ (bootstrap here, cross-validation there),
6 × 100 stage-B iterations (3 × 100 there) and the AIC terms in full float32 (TF32 there). So χ²_kin, ln L_star and
$m_{\\rm eff,kin}$ should agree within the rebuild noise (an AIC rms of ~5, 2026-11-06), unless the Drive `nnls.py` has
changed since (cell 2 prints it).'''

CELL14 = '''OLD_F = WS + 'results/grid/sobol_v1/results.jsonl'
if not os.path.isfile(OLD_F):
    print('no %s on Drive: skipped' % OLD_F)
else:
    old = {r['index']: r for r in (json.loads(l) for l in open(OLD_F) if l.strip())}
    new0 = [r for r in load_results() if r['wave'] == 0 and r['box_index'] in old]
    pairs = [(r, old[r['box_index']]) for r in new0
             if all(abs(r['theta'][k] / old[r['box_index']]['theta'][k] - 1) < 1e-9 for k in PARAMS)]
    print('%d wave-0 models matched to sobol_v1 (same theta); nnls.py with EPS_REL: %s' % (len(pairs), hasattr(_nnls, 'EPS_REL')))
    if pairs and list(pairs[0][1]['log10_lambdas']) == list(LAMBDAS):
        j = list(LAMBDAS).index(2.0)
        for key in ('chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC'):
            dk = np.array([a[key][j] - b[key][j] for a, b in pairs])
            print('   lambda 100, %-10s new - old: mean %+8.2f, rms %7.2f, max |d| %7.2f' % (key, dk.mean(),
                                                                                       np.sqrt(np.mean(dk ** 2)),
                                                                                       np.abs(dk).max()))
        mb, mc = np.array([a['m_eff_star'][j] for a, b in pairs]), np.array([b['m_eff_star'][j] for a, b in pairs])
        print('   m_eff_star at lambda 100: bootstrap mean %.1f, cross-validation mean %.1f, ratio %.2f, correlation %+.2f'
              % (mb.mean(), mc.mean(), mb.mean() / mc.mean(), np.corrcoef(mb, mc)[0, 1] if len(mb) > 2 else np.nan))
    an, ao = np.array([a['AIC_best'] for a, b in pairs]), np.array([b['AIC_best'] for a, b in pairs])
    if len(an) > 2:
        from scipy.stats import spearmanr
        dA = (an - an.min()) - (ao - ao.min())
        good = (ao - ao.min()) < 10 * S2
        print('   AIC_best: Spearman %.3f over all; dAIC (each run against its own minimum) new - old: rms %.1f over the '
              '%d models with old dAIC < 10 S2 (mean %+.1f)' % (spearmanr(an, ao)[0], np.sqrt(np.mean(dA[good] ** 2)),
                                                                 good.sum(), dA[good].mean()))
        same_lam = np.mean([a['log10_lambda_best'] == b['log10_lambda_best'] for a, b in pairs])
        print('   the same best lambda in %.0f%% of the models; best model new #%d, old #%d'
              % (100 * same_lam, pairs[int(np.argmin(an))][0]['index'], pairs[int(np.argmin(ao))][1]['index']))
    st0 = [r['sec_per_model'] for r in new0]
    print('   time per model: median %.1f s (sobol_v1: %.1f s)' % (np.median(st0), np.median([b['sec_per_model']
                                                                                          for a, b in pairs])))'''

CELL15 = '''# 6. The waves so far'''

CELL16 = '''for k in range(len(DES['waves'])):
    f = OUT + 'posterior_wave%d.json' % k
    if not os.path.isfile(f):
        continue
    po = json.load(open(f))
    print('wave %d: %4d models, AIC min %.1f, region %.3f, CV rms %.1f (< POST_CUT), ESS design %.0f | ' % (
        k, po['n_models'], po['AIC_min'], po['region_fraction'], po['cv']['cv_rms_post'], po['ess_design'])
        + ', '.join('%s %.3g' % (('log ' if LOG.get(p_) else '') + p_, po['summary']['emulator'][p_][1]) for p_ in PARAMS))
res_all = load_results()
fig, axs = plt.subplots(1, len(PARAMS), figsize=(3.2 * len(PARAMS), 2.8), sharey=True)
a_all = np.array([r['AIC_best'] for r in res_all])
wv = np.array([r['wave'] for r in res_all])
for ax, k_ in zip(axs, PARAMS):
    v = np.array([r['theta'][k_] for r in res_all])
    for w_ in np.unique(wv):
        ax.scatter(v[wv == w_], (a_all - a_all.min())[wv == w_], s=5, alpha=0.6, label='wave %d' % w_)
    if LOG.get(k_):
        ax.set_xscale('log')
    ax.axvline(p_true[k_], color='0.5', lw=1, ls='--')
    ax.set_xlabel(k_)
axs[0].set_ylim(-5, 2 * T_PLAUS)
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
