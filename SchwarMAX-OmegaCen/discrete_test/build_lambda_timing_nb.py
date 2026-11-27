#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_lambda_timing.ipynb (2026-11-24): can the solves at several
regularisations run side by side on the L4? The pipeline solves its log10 lambda grid one after another (jax.lax.map
in make_cluster_hybrid_aic); the claim that a vmap would not be faster was never measured (devlog 2026-11-24).
For one library with 5000 + 500 orbits and one with 10000 + 1000 (the new IC generator, the truth's parameters), the
solve + AIC of the pipeline (solve_logsplit_aic_boot + aic_terms_boot, 'inv', full float32) at:
  - seq6: the 6 lambdas one after another (the pipeline now); seq4: the 4 worth keeping, one after another;
  - b2x2: the 4 in two vmapped pairs (jax.lax.map with batch_size 2);
  - vmap4: the 4 side by side; vmap6: the 6 side by side;
timed after compiling (median of N_REP calls), with XLA's planned temporary memory and the peak GPU memory, an
out-of-memory caught and reported; every configuration's AICs compared with seq6's, and seq6's with the pipeline's own
stages['solve'].
    python build_lambda_timing_nb.py [--out SchwarMAX_OmegaCen_lambda_timing.ipynb]
CPU smoke test: python test_lambda_timing_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_lambda_timing.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the λ solves side by side?

al_v2 (twice the orbits) takes 136 s per model, of which ~105 s are the 6 λ solves done one after another
(17.5 s each against 4.6 s with half the orbits; noise_v2). Whether a vmap over λ is faster was never measured.
For one library of each size (5000 + 500 and 10000 + 1000 orbits, the new IC generator, the truth's parameters) this
notebook times the pipeline's solve + AIC at:

- `seq6`: the 6 λ one after another (the pipeline now); `seq4`: the 4 worth keeping (log10 λ 0, 1, 1.5, 2; no model of
  hm2_v1 or al_v1 chose 2.5 or 3), one after another;
- `b2x2`: the 4 in two vmapped pairs; `vmap4`: the 4 side by side; `vmap6`: the 6 side by side.

Each after compiling, the median of `N_REP` calls, with XLA's planned temporary memory and the peak GPU memory; an
out-of-memory is caught and reported. Every configuration's AICs are compared with `seq6`'s, and `seq6`'s with the
pipeline's own `stages['solve']`.

**Time on the L4** (an estimate): two library builds and ~10 compiles, ~15–20 min. **Files on Drive:** nothing new.
**Paste back** the printed table at the end.'''

CELL1 = '''# Set-up'''

CELL2 = INSTALL + '''
import os, sys, subprocess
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
_need = ('cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed2', 'cluster_hybrid_lambdas',
         'cluster_hybrid_meff_boot', 'cluster_hybrid_aic_precision', 'cluster_hybrid_ic_jeans', 'cluster_hybrid_ic_taper')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster.py and model_cluster_hybrid.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail, sample_cluster_ic_positions
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
# the fused star kernel (Pallas, compiled by Triton) needs compute capability >= 8.0: an L4 is 8.9, a T4 7.5
_cc = getattr(dev, 'compute_capability', None)
print('GPU: %s, compute capability %s' % (getattr(dev, 'device_kind', '?'), _cc))
assert dev.platform != 'gpu' or (_cc is not None and float(_cc) >= 8.0), (
    'this runtime is a %s (compute capability %s): the fused star kernel needs 8.0 or higher. In Colab: Runtime -> '
    'Change runtime type -> L4 GPU, then run from the top.' % (getattr(dev, 'device_kind', '?'), _cc))
'''

CELL3 = '''# Data (as the al notebook)'''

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
print('%d LOS + %d PM bins, %d discrete stars' % (meta['nLOS'], meta['nPM'], N_STAR))'''

CELL5 = '''# 1. Settings and the solve (the pipeline's, as make_cluster_hybrid_aic's solve_at with meff_star='boot_centred')'''

CELL6 = '''SIZES = dict(x1=(5000, 500), x2=(10000, 1000))
IC_OPTIONS = dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=dict(gamma_in=1.5, rb_factor=0.5))
G6 = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
G4 = (0.0, 1.0, 1.5, 2.0)
CONFIGS = (('seq6', G6, 'map', None), ('seq4', G4, 'map', None), ('b2x2', G4, 'map', 2), ('vmap4', G4, 'vmap', None),
           ('vmap6', G6, 'vmap', None))
N_REP = 2
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
N_DRAW_STAR, BOOT_SEED = 20, 20261120
LOG10_LAMBDA_REF = 2.0
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
EPS, NOISE = jnp.asarray(eps_star, jnp.float32), jnp.asarray(noise_h, jnp.float32)
_has_los = star_inputs['ivar'][0, :, 2] > 0
_p, _c, _r = _ring_density(star_inputs['XY'] / (meta['distance_kpc'] / 206264.80624709636), star_inputs['v'],
                           _has_los, RINGS)
P_RING, CENTRE, RING_OF = jnp.asarray(_p, jnp.float32), jnp.asarray(_c), jnp.asarray(_r, jnp.int32)
BOOT_KEY = jax.random.PRNGKey(BOOT_SEED)


def stages_of(n_main, n_tail):
    # the al notebook's IC set 0: the dict's positions for 5000 main orbits, new draws (seed 20261022) for more
    n_real = d['ic_normal'].shape[1]
    if n_main <= d['w0_pos'].shape[0]:
        dd = dict(d, w0_pos=d['w0_pos'][:n_main], ic_normal=d['ic_normal'][:n_main])
    else:
        pos = sample_cluster_ic_positions(d['mge_L'], d['mge_S'], d['mge_P'], d['mge_Q'], n_main, seed=20261022)
        dd = dict(d, w0_pos=pos, ic_normal=np.random.default_rng(20261023).standard_normal((n_main, n_real, 6)))
    tl = sample_cluster_ic_tail(n_tail, n_real=n_real, seed=20261028)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tl, fold, fold_mu, noise_h, eps_star, meta['nLOS'],
                                   meta['nPM'], return_stages=True, lambdas=G6, meff_star='boot_centred',
                                   star_rings=RINGS, n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED,
                                   aic_precision='highest', **IC_OPTIONS, **FAST)[1]


def solve_one(log10_lam, lib):
    # the pipeline's solve + AIC at one lambda (solve_logsplit_aic_boot + aic_terms_boot, 'inv', full float32)
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    out = solve_logsplit_aic_boot(lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'],
                                  lib['y_Rzphi_n'], lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0],
                                  e_h[1], e_h[2], e_h[3], A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0],
                                  y_h[1], y_h[2], y_h[3], NOISE, lib['weights'][0], A_st, P_RING, CENTRE, RING_OF,
                                  BOOT_KEY, lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'],
                                  n_inner=FAST['n_inner'], n_outer_b=FAST['n_outer_b'], n_inner_b=FAST['n_inner_b'],
                                  linsolve=FAST['linsolve'], precision=FAST['solve_precision'], n_rings=len(RINGS),
                                  n_draw=N_DRAW_STAR)
    with jax.default_matmul_precision('highest'):
        t = aic_terms_boot(out, NOISE, [lib['A_h%d' % k] for k in (1, 2, 3, 4)], lib['gamma_kin'], e_h, y_h, A_st,
                           M_st, EPS)
    return t['AIC_TL']


def config_fn(grid, mode, batch):
    g = jnp.asarray(grid, jnp.float32)
    if mode == 'vmap':
        return jax.jit(lambda lib: jax.vmap(lambda l: solve_one(l, lib))(g))
    if batch is None:
        return jax.jit(lambda lib: jax.lax.map(lambda l: solve_one(l, lib), g))
    return jax.jit(lambda lib: jax.lax.map(lambda l: solve_one(l, lib), g, batch_size=batch))


def peak_gb():
    try:
        return dev.memory_stats()['peak_bytes_in_use'] / 2 ** 30
    except Exception:
        return float('nan')


print('sizes %s; configs %s; %d timed calls each' % (SIZES, [c[0] for c in CONFIGS], N_REP))'''

CELL7 = '''# 2. The timing'''

CELL8 = '''RESULTS = []
for sname, (n_main, n_tail) in SIZES.items():
    stg = stages_of(n_main, n_tail)
    th = {k: jnp.float32(p_true[k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    t0 = time.time()
    lib = jax.block_until_ready(stg['pass2'](th, stg['pass1'](th)))
    t_first = time.time() - t0
    t0 = time.time()
    lib = jax.block_until_ready(stg['pass2'](th, stg['pass1'](th)))
    t_lib = time.time() - t0
    t0 = time.time()
    ref = jax.block_until_ready(stg['solve'](th, lib))                 # the pipeline's own 6-lambda solve
    pipe_aic = np.asarray(ref['AIC'], float)
    jax.block_until_ready(stg['solve'](th, lib))
    t0 = time.time()
    jax.block_until_ready(stg['solve'](th, lib))
    t_pipe = time.time() - t0
    n_col = int(lib['aF'].shape[0])
    print('\\n==== %s: %d columns | library %.1f s (first call incl. compile %.0f s) | the pipeline\\'s 6-lambda solve %.1f s'
          % (sname, n_col, t_lib, t_first, t_pipe), flush=True)
    seq6 = None
    for cname, grid, mode, batch in CONFIGS:
        row = dict(size=sname, n_col=n_col, config=cname, n_lam=len(grid), t_lib=t_lib, t_pipe=t_pipe)
        try:
            f = config_fn(grid, mode, batch)
            t0 = time.time()
            comp = f.lower(lib).compile()
            row['t_compile'] = time.time() - t0
            try:
                ma = comp.memory_analysis()
                row['xla_temp_gb'] = ma.temp_size_in_bytes / 2 ** 30
            except Exception:
                row['xla_temp_gb'] = float('nan')
            aic = np.asarray(jax.block_until_ready(comp(lib)), float)
            ts = []
            for _ in range(N_REP):
                t0 = time.time()
                jax.block_until_ready(comp(lib))
                ts.append(time.time() - t0)
            row.update(t=float(np.median(ts)), aic=aic.tolist(), peak_gb=peak_gb())
            if cname == 'seq6':
                seq6 = dict(zip(G6, aic))
                row['max_diff_vs_pipeline'] = float(np.abs(aic - pipe_aic).max())
            row['max_diff_vs_seq6'] = float(max(abs(a - seq6[l]) for l, a in zip(grid, aic))) if seq6 else float('nan')
            del comp, f
        except Exception as e:                      # out of memory (RESOURCE_EXHAUSTED) or anything else: report it
            row.update(error=type(e).__name__ + ': ' + str(e).splitlines()[0][:200])
        RESULTS.append(row)
        print('   %-6s %s' % (cname, ('%.1f s for %d lambdas (%.1f s each) | compile %.0f s | XLA temp %.1f GB | peak so '
                                     'far %.1f GB | max |dAIC| vs seq6 %.2g' % (row['t'], len(grid), row['t'] / len(grid),
                                     row['t_compile'], row['xla_temp_gb'], row['peak_gb'], row['max_diff_vs_seq6']))
                                    if 'error' not in row else 'FAILED: ' + row['error']), flush=True)
        if cname == 'seq6' and 'error' not in row:
            print('          seq6 against the pipeline\\'s stages["solve"]: max |dAIC| %.2g' % row['max_diff_vs_pipeline'])
    del lib, stg
os.makedirs(WS + 'results/discrete_test', exist_ok=True)
json.dump(RESULTS, open(WS + 'results/discrete_test/lambda_timing.json', 'w'), indent=1)'''

CELL9 = '''# 3. Summary (paste this back)'''

CELL10 = '''for sname in SIZES:
    R = [r for r in RESULTS if r['size'] == sname]
    if not R:
        continue
    base = next((r for r in R if r['config'] == 'seq6' and 'error' not in r), None)
    print('%s (%d columns; library %.1f s):' % (sname, R[0]['n_col'], R[0]['t_lib']))
    for r in R:
        if 'error' in r:
            print('   %-6s FAILED (%s)' % (r['config'], r['error'][:80]))
            continue
        print('   %-6s %5.1f s for %d lambdas (%4.1f s each; %.2fx the 6-lambda loop) | per model with the library: %.0f s '
              '| XLA temp %.1f GB | max |dAIC| vs seq6 %.2g'
              % (r['config'], r['t'], r['n_lam'], r['t'] / r['n_lam'], base['t'] / r['t'] if base else float('nan'),
                 r['t_lib'] + r['t'], r['xla_temp_gb'], r['max_diff_vs_seq6']))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10)]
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
