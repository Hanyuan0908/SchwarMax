#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_speed2.ipynb: the second round of GPU (L4) speed tests of the
hybrid model, after SchwarMAX_OmegaCen_hybrid_speed.ipynb (results/discrete_test/l4_hybrid_speed_v3.txt):
  A. baseline stage timing (the converged reference);  B. the solver in full float32 ('inv' failed under TF32);
  C. where pass 2's time goes (fixed vs per-step cost, star term, GPU kernel profile);
  D. the star kernel's tile-level skip;  E. the combined settings, one model and several per call.
Every test prints its time AND how far the AIC pieces move from the baseline.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_hybrid_speed2_nb.py [--out SchwarMAX_OmegaCen_hybrid_speed2.ipynb]
CPU smoke test: python test_hybrid_speed2_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_speed2.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: speed tests, round 2

Round 1 (`SchwarMAX_OmegaCen_hybrid_speed.ipynb`, L4): baseline 46.9 s per model; the settings it picked (stars in
sky tiles with skip threshold 12.5, pass 1 at 500 steps) 39.9 s. Left from round 1:

- **B. Solver.** `linsolve='inv'` was fast (2.8 ms per ADMM iteration against 7.5 ms) but WRONG on the GPU
  (χ²_kin +137): JAX computes float32 matrix products in TF32 on an L4 by default. Here every product of the solve
  in full float32 (`solve_precision='highest'`), for both linear solves, and the solver's objective F of each
  solution (lower = closer to the optimum; ΔF against the baseline).
- **C. Pass 2** (17.4 s; 8.9 s outside the star term) did not get cheaper per model in a vmap. Its time split into a
  fixed part and a per-step part (1000 vs 4000 steps), and a GPU kernel profile of pass 1 and pass 2.
- **D. Star kernel.** The skip so far drops only a sample's velocity work; the radial part (~5.5 s) always runs.
  `star_skip=('tile', thr)` also drops a tile's radial work when a bound from the tile's centre and radius puts all
  its stars beyond the threshold (laptop count: 59% of (sample, tile) pairs at 12.5, 66% at 8).
- **E.** The combined settings, one model and 2–4 per call.

The comparisons in B and D use one compiled solve, so they carry no compile-to-compile scatter (round 1: ~0.5 in AIC).
It writes nothing to Drive (the profiles go to a temporary folder). **Paste back the printed output.**

**Files on Drive:** re-upload `nnls_star.py`, `model_cluster_hybrid.py`, `star_kernel_pallas.py`, `model.py`.'''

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
import numpy as np, json, time, glob, gzip, collections, tempfile

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2')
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

`build(**changes)` makes the model with the baseline settings changed as given; `timed` compiles a function, runs it
once to warm up and times a second call, and also returns the compiled function; `compare` prints the AIC pieces
against the baseline; `profile` runs a function under the JAX profiler and prints the GPU kernels that take the most
time.'''

CELL6 = '''N_MAIN, N_TAIL = 5000, 500
ITERS = {'default': dict(n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200),     # 3000 ADMM iterations
         '900': dict(n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100),
         '600': dict(n_outer=4, n_inner=100, n_outer_b=2, n_inner_b=100),
         '300': dict(n_outer=4, n_inner=50, n_outer_b=2, n_inner_b=50)}
BASE = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='chol', star_sort=False, star_skip=True,
            pass1_N_max=None, solve_precision=None, **ITERS['default'])
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star')
SUMMARY = {}


def build(**changes):
    o = dict(BASE, **changes)
    dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
    tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                   meta['nLOS'], meta['nPM'], return_stages=True, **o)


def timed(fn, *args):
    \"\"\"(seconds per call after a warm-up, result, XLA memory estimate [GB], the compiled function).\"\"\"
    c = jax.jit(fn).lower(*args).compile()
    est = mem_estimate(c)
    if est is not None and LIMIT and est > 0.9 * LIMIT:
        return None, None, est, c
    jax.block_until_ready(c(*args))
    t0 = time.time()
    r = jax.block_until_ready(c(*args))
    return time.time() - t0, r, est, c


def compare(res, ref, label=''):
    dd = {k: float(res[k]) - float(ref[k]) for k in KEYS}
    print('   %s' % label + ', '.join('d%s %+.2f' % (k, v) for k, v in dd.items()))
    return dd


def profile(compiled, *args, top=20, label=''):
    \"\"\"Run compiled(*args) under the JAX profiler; print the `top` GPU kernels by total time (name, ms, calls, share
    of the GPU total). Falls back to every traced event when the trace has no GPU (CPU smoke test).\"\"\"
    jax.block_until_ready(compiled(*args))
    log = tempfile.mkdtemp()
    with jax.profiler.trace(log, create_perfetto_trace=True):
        jax.block_until_ready(compiled(*args))
    f = sorted(glob.glob(log + '/**/perfetto_trace.json.gz', recursive=True))
    if not f:
        print('   no trace written'); return {}
    ev = json.load(gzip.open(f[-1]))
    ev = ev['traceEvents'] if isinstance(ev, dict) else ev
    pname = {e['pid']: e.get('args', {}).get('name', '') for e in ev if e.get('ph') == 'M' and e.get('name') == 'process_name'}
    gpu = {p for p, n in pname.items() if 'GPU' in n or 'gpu' in n}
    tot, cnt = collections.Counter(), collections.Counter()
    for e in ev:
        if e.get('ph') == 'X' and (not gpu or e.get('pid') in gpu):
            tot[e['name']] += e.get('dur', 0); cnt[e['name']] += 1
    s = sum(tot.values()) or 1
    print('%s: %d kernels, %.1f ms in total on %s' % (label, len(tot), s / 1e3, 'the GPU' if gpu else 'all threads'))
    for name, t in tot.most_common(top):
        print('   %8.1f ms  %5.1f%%  %7d calls  %s' % (t / 1e3, 100 * t / s, cnt[name], name[:110]))
    return {n: dict(ms=t / 1e3, calls=cnt[n]) for n, t in tot.most_common(top)}


fmt = lambda m: 'n/a' if m is None else '%.2f GB' % m                     # noqa: E731
_, _, LIMIT = mem_now()
model0, stg0 = build()
print('device memory limit %.1f GB; star kernel %s' % (LIMIT, 'fused' if jax.default_backend() == 'gpu' else 'xla'))'''

CELL7 = '''# A. Baseline (the converged reference)'''

CELL8 = '''t_p1, v0_0, m_p1, _ = timed(stg0['pass1'], theta_true)
t_p2, lib0, m_p2, _ = timed(stg0['pass2'], theta_true, v0_0)
t_p2s, _, _, _ = timed(stg0['pass2_one_star'], theta_true, v0_0)
t_sv, res0, m_sv, solve0 = timed(stg0['solve'], theta_true, lib0)
obj = jax.jit(stg0['objective']).lower(theta_true, lib0, res0['weights']).compile()
F0 = float(obj(theta_true, lib0, res0['weights']))
print('pass 1 %.2f s | pass 2 %.2f s, of which the star term %.2f s | solve %.2f s | sum %.2f s | objective F %.3f'
      % (t_p1, t_p2, t_p2 - t_p2s, t_sv, t_p1 + t_p2 + t_sv, F0))
print('   ' + ', '.join('%s %.2f' % (k, float(res0[k])) for k in KEYS))
SUMMARY['A_baseline'] = dict(pass1=t_p1, pass2=t_p2, star=t_p2 - t_p2s, solve=t_sv, F=F0,
                             **{k: float(res0[k]) for k in KEYS})'''

CELL9 = '''# B. Solver in full float32

Same library `lib0`. dF = the solver's objective of each solution minus the baseline's (full float32; negative =
a better optimum than the baseline).'''

CELL10 = '''SUMMARY['B_solver'] = {}
for lin, it, prec in (('chol', '900', None), ('chol', 'default', 'highest'), ('chol', '900', 'highest'),
                      ('inv', 'default', 'highest'), ('inv', '900', 'highest'), ('inv', '600', 'highest'),
                      ('inv', '300', 'highest')):
    _, stg = build(linsolve=lin, solve_precision=prec, **ITERS[it])
    t, r, m, _ = timed(stg['solve'], theta_true, lib0)
    key = '%s_%s_%s' % (lin, it, prec or 'default')
    if t is None:
        print('%s: memory estimate %s > 90%% of the GPU, skipped' % (key, fmt(m))); continue
    dF = float(obj(theta_true, lib0, r['weights'])) - F0
    print('%-26s %6.2f s (baseline %.2f s); dF %+.3f' % (key, t, t_sv, dF))
    SUMMARY['B_solver'][key] = dict(time=t, dF=dF, **compare(r, res0))'''

CELL11 = '''# C. Where pass 2's time goes

Pass 2 (stars in sky tiles, skip threshold 12.5: round 1's pick) at 1000 and 4000 integration steps, with all stars
and with one star: the fixed part (design matrices, 3-D target, the GH-only NNLS that gives the solver its start)
and the per-step part, with and without the star term. Then the GPU kernels of pass 1 and of pass 2 at 1000 steps.'''

CELL12 = '''SUMMARY['C_pass2'] = {}
_, stg_c = build(star_sort=True, star_skip=12.5)
_, stg_c1 = build(star_sort=True, star_skip=12.5, pass2_N_max=1000)
_, stg_p1 = build(pass1_N_max=1000)
row = {}
for label, stg in (('4000 steps', stg_c), ('1000 steps', stg_c1)):
    t_all, _, _, c_all = timed(stg['pass2'], theta_true, v0_0)
    t_one, _, _, c_one = timed(stg['pass2_one_star'], theta_true, v0_0)
    row[label] = dict(all_stars=t_all, one_star=t_one)
    print('pass 2, %s: %.2f s with all stars, %.2f s with one star' % (label, t_all, t_one))
per_step = {k: (row['4000 steps'][k] - row['1000 steps'][k]) / 3000 for k in ('all_stars', 'one_star')}
fixed = {k: row['4000 steps'][k] - 4000 * per_step[k] for k in per_step}
print('per step: %.2f ms with all stars, %.2f ms with one star; fixed part: %.2f s / %.2f s'
      % (1e3 * per_step['all_stars'], 1e3 * per_step['one_star'], fixed['all_stars'], fixed['one_star']))
SUMMARY['C_pass2'] = dict(times=row, per_step_ms={k: 1e3 * v for k, v in per_step.items()}, fixed_s=fixed)
_, _, _, c_p1 = timed(stg_p1['pass1'], theta_true)
SUMMARY['C_pass2']['profile_pass1_1000'] = profile(c_p1, theta_true, label='pass 1, 1000 steps')
_, _, _, c_p2 = timed(stg_c1['pass2'], theta_true, v0_0)
SUMMARY['C_pass2']['profile_pass2_1000'] = profile(c_p2, theta_true, v0_0, label='pass 2, 1000 steps, all stars')'''

CELL13 = '''# D. Star kernel: the tile-level skip

Pass 2 with the stars in sky tiles: the velocity-only skip at 12.5 (round 1's pick) and the tile-level skip at 12.5
and 8. Then the baseline's compiled solve on each library. dP = the largest change of any star's ln P at the
baseline weights.'''

CELL14 = '''def ln_p(lib, w):
    A, M = lib['aF'].T @ w, lib['mF'].T @ w
    return jnp.log(A / jnp.maximum(M, 1e-30) + eps_star)


lp0 = ln_p(lib0, res0['weights'])
SUMMARY['D_star'] = {}
for label, ch in (('tiled, skip 12.5', dict(star_sort=True, star_skip=12.5)),
                  ('tile skip 12.5', dict(star_sort=True, star_skip=('tile', 12.5))),
                  ('tile skip 8', dict(star_sort=True, star_skip=('tile', 8.0)))):
    _, stg = build(**ch)
    t, lib, m, _ = timed(stg['pass2'], theta_true, v0_0)
    rel = float(jnp.sum(jnp.abs(lib['aF'] - lib0['aF'])) / jnp.sum(jnp.abs(lib0['aF'])))
    dlp = float(jnp.max(jnp.abs(ln_p(lib, res0['weights']) - lp0)))
    r = solve0(theta_true, lib)
    print('%-17s pass 2 %6.2f s, star term %6.2f s (baseline %.2f s); star columns rel. L1 %.1e, dP %.1e'
          % (label, t, t - t_p2s, t_p2 - t_p2s, rel, dlp))
    SUMMARY['D_star'][label] = dict(pass2=t, star=t - t_p2s, rel_L1=rel, dlnP=dlp, **compare(r, res0))
    del lib'''

CELL15 = '''# E. All together

`FAST` is picked from B and D by the printed rules (set `FAST` by hand to override): the cheapest solver with
|dAIC| <= 1, |d ln L| <= 2.5 and dF <= 1; the strongest star-kernel skip with |dAIC| <= 0.75 and dP <= 1e-3; pass 1
at 500 steps (round 1: dAIC +0.85). One model against the baseline model compiled the same way (a whole-model jit),
then 2 and 4 models per call with `model_batch` (pass 1 and 2 vmapped, the solve one model at a time).'''

CELL16 = '''def _pick(section, cands, ok):
    for name, ch in cands:
        r = SUMMARY.get(section, {}).get(name)
        if r is not None and ok(r):
            return name, ch
    return 'baseline', {}


_s, ch_s = _pick('B_solver', [('inv_300_highest', dict(linsolve='inv', solve_precision='highest', **ITERS['300'])),
                              ('inv_600_highest', dict(linsolve='inv', solve_precision='highest', **ITERS['600'])),
                              ('inv_900_highest', dict(linsolve='inv', solve_precision='highest', **ITERS['900'])),
                              ('chol_900_default', dict(**ITERS['900'])),
                              ('chol_900_highest', dict(solve_precision='highest', **ITERS['900']))],
                 lambda r: abs(r['AIC']) <= 1 and abs(r['lnL_star']) <= 2.5 and r['dF'] <= 1)
_k, ch_k = _pick('D_star', [('tile skip 8', dict(star_sort=True, star_skip=('tile', 8.0))),
                            ('tile skip 12.5', dict(star_sort=True, star_skip=('tile', 12.5))),
                            ('tiled, skip 12.5', dict(star_sort=True, star_skip=12.5))],
                 lambda r: abs(r['AIC']) <= 0.75 and r['dlnP'] <= 1e-3)
FAST = dict(**ch_s, **ch_k, pass1_N_max=500)
print('picked: solver %s | star kernel %s | pass 1 500 steps -> FAST = %s' % (_s, _k, FAST))
t_m0, res_m0, _, _ = timed(model0, theta_true)
model_f, stg_f = build(**FAST)
t, r, m, _ = timed(model_f, theta_true)
print('one model, FAST: %.2f s (baseline model %.2f s), memory est. %s' % (t, t_m0, fmt(m)))
SUMMARY['E_fast'] = dict(settings={k: str(v) for k, v in FAST.items()}, baseline_model=t_m0,
                         one_model=dict(time=t, **compare(r, res_m0)))
for n in (2, 4):
    rng = np.random.default_rng(1)
    th = {k: jnp.asarray(np.float32(v) * (1 + 0.01 * rng.standard_normal(n)), jnp.float32) for k, v in theta_true.items()}
    th['inc_deg'] = jnp.asarray(meta['inclination_deg'] + rng.uniform(-5, 5, n), jnp.float32)
    t, r, m, _ = timed(stg_f['model_batch'], th)
    if t is None:
        print('%d models per call: memory estimate %s > 90%% of the GPU, skipped' % (n, fmt(m))); continue
    print('%d models per call (model_batch): %.2f s, %.2f s per model, memory est. %s' % (n, t, t / n, fmt(m)))
    SUMMARY['E_fast']['batch_%d' % n] = dict(time=t, per_model=t / n, mem=m)
print('peak GPU memory of the session: %.2f GB' % mem_now()[1])'''

CELL17 = '''# Summary (paste this back)'''

CELL18 = '''def _clean(o):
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
         ('markdown', CELL15), ('code', CELL16), ('markdown', CELL17), ('code', CELL18)]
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
