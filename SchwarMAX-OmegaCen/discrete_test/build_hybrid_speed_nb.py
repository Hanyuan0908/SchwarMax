#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_speed.ipynb: GPU (L4) tests of the numerical speed-ups of the
hybrid model (model_cluster_hybrid.make_cluster_hybrid_aic), each against the baseline of
SchwarMAX_OmegaCen_hybrid_timing.ipynb (L4, 2026-11-04: 45.9 s per model; results/discrete_test/
l4_hybrid_timing_v2_fused_kernel.txt):
  A. baseline stage timing;  B. the solver: K^-1 once (linsolve='inv') and fewer ADMM iterations;
  C. the star kernel: stars in compact sky tiles and the skip threshold;  D. fewer steps in pass 1;
  E. the stages under a vmap over models;  F. the combined settings, one model and several per call.
Every test prints its time AND how far the AIC pieces move from the baseline.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_hybrid_speed_nb.py [--out SchwarMAX_OmegaCen_hybrid_speed.ipynb]
CPU smoke test: python test_hybrid_speed_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_speed.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: speed tests

The model of `SchwarMAX_OmegaCen_hybrid_timing.ipynb` (5000 + 500 orbits with twins = 11000 columns, 2431 stars
inside 10″, GH maps outside), now with the numerical speed-ups as options. On the L4 that notebook measured
**45.9 s per model**: solve 22.5 s, star term 9.4 s, pass 2 without the stars 8.8 s, pass 1 6.4 s.

Each section times one change and prints how far the AIC pieces move from the baseline (the run-to-run scatter
between orbit libraries is ~10–15 in AIC):

- **A. Baseline:** the stage timing of the earlier notebook (reference library and AIC for the rest).
- **B. Solver:** every ADMM iteration solves $K x = r$ with the same $K$. The baseline does two triangular solves
  against the Cholesky factor per iteration (slow on a GPU for ~11 right-hand sides). `linsolve='inv'` forms
  $K^{-1}$ once per solve and makes each iteration one matrix product. Then fewer iterations.
- **C. Star kernel:** the kernel skips a sample's velocity work (not its radial work) when all 128 stars of a tile
  are outside its radial band. Counted on the laptop (`skip_fraction.py`, 330 orbits): 33% of (sample, tile) pairs
  skipped now; 41% with the stars in compact sky tiles (`star_sort`); 61% with that and a threshold of 12.5 on the
  radial exponent (`star_skip`; 30 = baseline). The times here show what that buys.
- **D. Pass 1** (it only sets the PM GH centres `v0_pm`) with fewer integration steps.
- **E. The stages under a vmap** over models: which ones get cheaper per model and which do not.
- **F. All together:** one model, and several per call (`model_batch`: integration vmapped, solve one model at a
  time, to save memory).

It writes nothing to Drive. **Paste back the printed output** (the last cell prints a summary).

**Files on Drive** (`SchwarMAX-OmegaCen` by default): the package source at its top level (re-upload
`nnls_star.py`, `model_cluster_hybrid.py`, `star_kernel_pallas.py`, `model.py` for this notebook) and the data files
of the earlier notebook.'''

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
import numpy as np, json, time

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload the package .py files '
                   '(model.py, nnls_star.py, model_cluster_hybrid.py, star_kernel_pallas.py, ...) to %s' % (_miss, path))
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws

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

CELL3 = '''# Data (as in the timing notebook)'''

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

CELL5 = '''# Settings and helpers

`build(**changes)` makes the model with the baseline settings (`BASE`) changed as given; `timed` compiles a
function, runs it once to warm up and times a second call; `compare` prints the AIC pieces against the baseline.
`SUMMARY` collects every number for the last cell.'''

CELL6 = '''N_MAIN, N_TAIL = 5000, 500
ITERS = {'default': dict(n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200),     # 3000 ADMM iterations
         '900': dict(n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100),
         '600': dict(n_outer=4, n_inner=100, n_outer_b=2, n_inner_b=100),
         '500': dict(n_outer=4, n_inner=80, n_outer_b=2, n_inner_b=90),
         '300': dict(n_outer=4, n_inner=50, n_outer_b=2, n_inner_b=50),
         '200': dict(n_outer=4, n_inner=30, n_outer_b=2, n_inner_b=40),
         '150': dict(n_outer=3, n_inner=30, n_outer_b=2, n_inner_b=30)}
BASE = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='chol', star_sort=False, star_skip=True,
            pass1_N_max=None, **ITERS['default'])
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star')
SUMMARY = {}


def build(**changes):
    o = dict(BASE, **changes)
    dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
    tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                   meta['nLOS'], meta['nPM'], return_stages=True, **o)


def timed(fn, *args, n_rep=1):
    """(seconds per call after a warm-up, result, XLA memory estimate [GB]) of jax.jit(fn)(*args)."""
    c = jax.jit(fn).lower(*args).compile()
    est = mem_estimate(c)
    if est is not None and LIMIT and est > 0.9 * LIMIT:
        return None, None, est
    jax.block_until_ready(c(*args))
    t0 = time.time()
    for _ in range(n_rep):
        r = jax.block_until_ready(c(*args))
    return (time.time() - t0) / n_rep, r, est


def compare(res, ref, label=''):
    """The AIC pieces of res minus those of ref, as one line (and returned as a dict)."""
    dd = {k: float(res[k]) - float(ref[k]) for k in KEYS}
    print('   %s' % label + ', '.join('d%s %+.2f' % (k, v) for k, v in dd.items()))
    return dd


fmt = lambda m: 'n/a' if m is None else '%.2f GB' % m                     # noqa: E731
_, _, LIMIT = mem_now()
model0, stg0 = build()
print('device memory limit %.1f GB; star kernel %s' % (LIMIT, 'fused' if jax.default_backend() == 'gpu' else 'xla'))'''

CELL7 = '''# A. Baseline

The timing notebook's stage split, with the baseline settings: the reference library `lib0`, PM centres `v0_0` and
AIC `res0` for the comparisons below.'''

CELL8 = '''t_p1, v0_0, m_p1 = timed(stg0['pass1'], theta_true)
t_p2, lib0, m_p2 = timed(stg0['pass2'], theta_true, v0_0)
t_p2s, _, _ = timed(stg0['pass2_one_star'], theta_true, v0_0)
t_sv, res0, m_sv = timed(stg0['solve'], theta_true, lib0)
print('pass 1 %.2f s (%s) | pass 2 %.2f s (%s), of which the star term %.2f s | solve %.2f s (%s) | sum %.2f s'
      % (t_p1, fmt(m_p1), t_p2, fmt(m_p2), t_p2 - t_p2s, t_sv, fmt(m_sv), t_p1 + t_p2 + t_sv))
print('   ' + ', '.join('%s %.2f' % (k, float(res0[k])) for k in KEYS))
SUMMARY['A_baseline'] = dict(pass1=t_p1, pass2=t_p2, star=t_p2 - t_p2s, pass2_one_star=t_p2s, solve=t_sv,
                             **{k: float(res0[k]) for k in KEYS})'''

CELL9 = '''# B. Solver

Same library `lib0`. First `linsolve='inv'` at the default 3000 iterations (it should reproduce the baseline to
float32 round-off), then fewer iterations. On the laptop (full library, lambda 100; `solver_speed_test.py`) the AIC
moved by -0.04 (900), +0.4 (600), -2.1 (300) and -3.2 (150) from 3000 iterations, ln L by -1.0, -2.1, -6.3, -5.9.'''

CELL10 = '''SUMMARY['B_solver'] = {}
for lin, it in (('inv', 'default'), ('chol', '900'), ('inv', '900'), ('inv', '600'), ('inv', '500'), ('inv', '300'),
                ('inv', '200'), ('inv', '150')):
    _, stg = build(linsolve=lin, **ITERS[it])
    t, r, m = timed(stg['solve'], theta_true, lib0)
    if t is None:
        print('%s, %s iterations: memory estimate %s > 90%% of the GPU, skipped' % (lin, it, fmt(m)))
        continue
    print('%-4s %-7s iterations: %6.2f s (baseline %.2f s), memory est. %s' % (lin, it, t, t_sv, fmt(m)))
    SUMMARY['B_solver']['%s_%s' % (lin, it)] = dict(time=t, mem=m, **compare(r, res0))'''

CELL11 = '''# C. Star kernel

Pass 2 with the stars in compact sky tiles (`star_sort=True`) and the skip threshold on the radial exponent
(`star_skip`: 30 = baseline, i.e. contributions below e$^{-30}$ of the peak dropped; 12.5 drops below 4e-6, 8 below
3e-4), then the baseline solve on each library. "dP" is the largest change of any star's ln P at the baseline weights.'''

CELL12 = '''def ln_p(lib, w):
    A, M = lib['aF'].T @ w, lib['mF'].T @ w
    return jnp.log(A / jnp.maximum(M, 1e-30) + eps_star)


lp0 = ln_p(lib0, res0['weights'])
SUMMARY['C_star'] = {}
for label, ch in (('skip off', dict(star_skip=False)), ('tiled, skip 30', dict(star_sort=True)),
                  ('tiled, skip 12.5', dict(star_sort=True, star_skip=12.5)),
                  ('tiled, skip 8', dict(star_sort=True, star_skip=8.0))):
    _, stg = build(**ch)
    t, lib, m = timed(stg['pass2'], theta_true, v0_0)
    rel = float(jnp.sum(jnp.abs(lib['aF'] - lib0['aF'])) / jnp.sum(jnp.abs(lib0['aF'])))
    dlp = float(jnp.max(jnp.abs(ln_p(lib, res0['weights']) - lp0)))
    r = stg0['solve'](theta_true, lib)
    print('%-17s pass 2 %6.2f s, star term %6.2f s (baseline %.2f s); star columns rel. L1 %.1e, dP %.1e'
          % (label, t, t - t_p2s, t_p2 - t_p2s, rel, dlp))
    SUMMARY['C_star'][label] = dict(pass2=t, star=t - t_p2s, rel_L1=rel, dlnP=dlp, **compare(r, res0))
    del lib'''

CELL13 = '''# D. Pass 1 with fewer steps

Pass 1 only gives the PM GH centres `v0_pm` (the model's mean proper motion in each bin). Fewer steps = shorter
orbits there; pass 2 and the solve stay at the baseline. "dv0" is the largest change of `v0_pm` [km/s].'''

CELL14 = '''SUMMARY['D_pass1'] = {}
for n_max in (2000, 1000, 500):
    _, stg = build(pass1_N_max=n_max)
    t, v0, m = timed(stg['pass1'], theta_true)
    dv0 = np.asarray(v0 - v0_0)
    r = stg0['solve'](theta_true, stg0['pass2'](theta_true, v0))
    print('pass 1 with %4d steps: %5.2f s (baseline %.2f s); dv0 max %.2f, rms %.2f km/s'
          % (n_max, t, t_p1, np.abs(dv0).max(), np.sqrt(np.mean(dv0 ** 2))))
    SUMMARY['D_pass1'][n_max] = dict(time=t, dv0_max=float(np.abs(dv0).max()), dv0_rms=float(np.sqrt(np.mean(dv0 ** 2))),
                                     **compare(r, res0))'''

CELL15 = '''# E. The stages under a vmap over models

`N` models per call (as the minimiser and the MCMC evaluate them). Time per model of each stage; a stage that is
bound by latency (few parallel threads) gets cheaper per model, one that already fills the GPU does not.'''

CELL16 = '''def thetas(n, seed=1):
    rng = np.random.default_rng(seed)
    th = {k: jnp.asarray(np.float32(v) * (1 + 0.01 * rng.standard_normal(n)), jnp.float32) for k, v in theta_true.items()}
    th['inc_deg'] = jnp.asarray(meta['inclination_deg'] + rng.uniform(-5, 5, n), jnp.float32)
    return th


_, stg_inv = build(linsolve='inv', **ITERS['900'])
SUMMARY['E_vmap'] = {}
for n in (2, 4):
    th = thetas(n)
    row = {}
    t, v0s, m = timed(jax.vmap(stg0['pass1']), th)
    row['pass1'] = (t, m)
    t, libs, m = timed(jax.vmap(stg0['pass2']), th, v0s) if v0s is not None else (None, None, None)
    row['pass2'] = (t, m)
    if libs is not None:
        row['solve_chol_default'] = timed(jax.vmap(stg0['solve']), th, libs)[::2]
        row['solve_inv_900'] = timed(jax.vmap(stg_inv['solve']), th, libs)[::2]
    del libs
    print('%d models: ' % n + '; '.join('%s %s' % (k, 'skipped (memory est. %s)' % fmt(m) if t is None
                                                  else '%.2f s per model (%s)' % (t / n, fmt(m)))
                                       for k, (t, m) in row.items()))
    SUMMARY['E_vmap'][n] = {k: dict(per_model=None if t is None else t / n, mem=m) for k, (t, m) in row.items()}'''

CELL17 = '''# F. All together

`FAST` is picked from the measurements above (rules printed; set `FAST` by hand to override): the fewest solver
iterations with |dAIC| <= 1 and |d ln L| <= 2.5, the lowest skip threshold with |dAIC| <= 0.5 and dP <= 1e-3, the
fewest pass-1 steps with |dAIC| <= 1 (the run-to-run AIC scatter between libraries is ~10-15). Then one model,
compared with the BASELINE MODEL compiled the same way (one jit of the whole model: it differs from the separately
jitted stages above by ~10 in AIC through float rounding in chaotic orbits; CPU smoke test -9.8), and `N` models
per call with `model_batch` (pass 1 and 2 vmapped, the solve one model at a time).'''

CELL18 = '''def _pick(section, cands, ok):
    for name, ch in cands:
        r = SUMMARY.get(section, {}).get(name)
        if r is not None and ok(r):
            return name, ch
    return 'baseline', {}


_s, ch_s = _pick('B_solver', [('inv_' + k, dict(linsolve='inv', **ITERS[k])) for k in ('150', '200', '300', '500', '600',
                                                                                    '900', 'default')],
                 lambda r: abs(r['AIC']) <= 1 and abs(r['lnL_star']) <= 2.5)
_k, ch_k = _pick('C_star', [('tiled, skip 8', dict(star_sort=True, star_skip=8.0)),
                            ('tiled, skip 12.5', dict(star_sort=True, star_skip=12.5)),
                            ('tiled, skip 30', dict(star_sort=True))],
                 lambda r: abs(r['AIC']) <= 0.5 and r['dlnP'] <= 1e-3)
_p, ch_p = _pick('D_pass1', [(n, dict(pass1_N_max=n)) for n in (500, 1000, 2000)], lambda r: abs(r['AIC']) <= 1)
FAST = dict(**ch_s, **ch_k, **ch_p)
print('picked: solver %s | star kernel %s | pass 1 %s steps -> FAST = %s' % (_s, _k, _p, FAST))
t_m0, res_m0, _ = timed(model0, theta_true)
model_f, stg_f = build(**FAST)
t, r, m = timed(model_f, theta_true)
print('one model, FAST: %.2f s (baseline model %.2f s), memory est. %s' % (t, t_m0, fmt(m)))
SUMMARY['F_fast'] = dict(settings={k: v for k, v in FAST.items()}, baseline_model=t_m0,
                         one_model=dict(time=t, **compare(r, res_m0)))
for n in (2, 4, 6, 8):
    th = thetas(n)
    t, r, m = timed(stg_f['model_batch'], th)
    if t is None:
        print('%d models per call: memory estimate %s > 90%% of the GPU, skipped' % (n, fmt(m)))
        continue
    print('%d models per call (model_batch): %.2f s, %.2f s per model, memory est. %s; AIC %s'
          % (n, t, t / n, fmt(m), np.round(np.asarray(r['AIC']), 1)))
    SUMMARY['F_fast']['batch_%d' % n] = dict(time=t, per_model=t / n, mem=m)
print('peak GPU memory of the session: %.2f GB' % mem_now()[1])'''

CELL19 = '''# Summary (paste this back)'''

CELL20 = '''def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 3)
    return o


print(json.dumps(_clean(SUMMARY), indent=1))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13), ('code', CELL14),
         ('markdown', CELL15), ('code', CELL16), ('markdown', CELL17), ('code', CELL18), ('markdown', CELL19),
         ('code', CELL20)]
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
