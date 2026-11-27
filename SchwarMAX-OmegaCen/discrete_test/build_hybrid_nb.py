#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_timing.ipynb: speed and memory of ONE hybrid model (binned GH
maps outside 10" + the 2431 discrete stars inside, model_cluster_hybrid.make_cluster_hybrid_aic) on a GPU (L4).

Cell 2 (Colab set-up) reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook
(SchwarMAX-Nbody/SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb, cell 2) byte for byte up to its
package-path section, minus the blackjax/emcee pip line, as flat_mock/build_mbh_scan_nb.py does.

    python build_hybrid_nb.py [--out SchwarMAX_OmegaCen_hybrid_timing.ipynb]
CPU smoke test: python test_hybrid_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_timing.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: speed and memory on the GPU

One model of the flattened, rotating mock (`v2_cz1.2_k0.85_j70`, true $M_\bullet = 2\times10^4\,M_\odot$,
$i = 132°$), as the MCMC will evaluate it (`model_cluster_hybrid.make_cluster_hybrid_aic`):

- **Data:** the binned Gauss–Hermite maps (LOS and the two PM components) outside 10″, plus the 2431 individual
  stars inside 10″, whose velocities enter through $P(v_k\mid x_k)$ built during the orbit integration.
- **Per call:** deproject the MGE at $i$ and build the potential; pass 1 sets the PM Gauss–Hermite centres; pass 2
  integrates the library (5000 + 500 orbits, each with its counter-rotating twin, so 11000 columns) and collects
  the GH sums and the per-star kernels; then the two-stage solve (fit + 10 cross-validation folds; 10 Thomas &
  Lipka mocks) and the AIC.
- **This notebook measures** the time and the GPU memory of one call, of each stage, of the solve with fewer
  iterations, and of several models per vmapped call (as the galaxy notebooks time their model). It writes
  nothing to Drive.

**Why it costs more than a galaxy model:** a galaxy model only bins every orbit sample into the GH maps. Here
every sample is also compared with every one of the 2431 stars (~8e7 sample–star pairs per orbit). The fused
star kernel (`star_kernel_pallas.py`) does that comparison in registers; the stage timing below shows what it
costs next to the GH channels.

**Files on Drive** (one folder, `SchwarMAX-OmegaCen` by default; cell 2 accepts the package root too):
the package source (`model.py`, `model_cluster.py`, `model_cluster_hybrid.py`, `nnls_star.py`,
`integrates_star.py`, `integrates_star_fused.py`, `star_kernel_pallas.py`, `integrates.py`, `nnls.py`,
`mge_model.py`, ...) at its top level, and
`data/mocks_flat/dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz`,
`data/mocks_flat/mge_counts_v2_cz1.2_k0.85_j70.json`, `data/discrete_test/stars_v2_cz1.2_k0.85_j70_R10.npz`.'''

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
_need = ('dopri5_dense', 'mge_cluster', 'admm_scaled', 'cluster_vmap', 'cluster_star_sym', 'cluster_star_rcut',
         'cluster_hybrid_aic', 'cluster_star_fused')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload the package .py files '
                   '(model.py, model_cluster.py, model_cluster_hybrid.py, nnls_star.py, integrates_star.py, ...) '
                   'to %s' % (_miss, path))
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

CELL3 = '''# Data

The dict of the hybrid fit (`flat_mock/make_dict_data.py ... 10`): the GH maps and bins without the stars inside
10″, the fractional bin areas outside the hole, the MGE in the bins (the fixed 2-D target) and the fixed starting
positions of the orbits. The discrete stars, their kernel inputs (velocity errors, no extra smoothing), the outlier
floor, the 500 fixed tail orbits, the 10 cross-validation folds and the 10 Thomas & Lipka noise draws are set here
and stay the same for every model.'''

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

CELL5 = '''# The model and its settings

- `N_MAIN`, `N_TAIL`: the library (5000 dict orbits + 500 tail orbits; each also gives a counter-rotating twin).
- `STAR_KERNEL`: `'fused'` (the Pallas GPU kernel: each GPU thread keeps one orbit-star pair's sums in registers,
  so no (samples x stars) arrays are stored), `'xla'` (the array version: the CPU path), `'auto'` (fused on a GPU).
- `N_ORB_BATCH`: `None` integrates every orbit in one vmap (fastest); an integer runs batches one after the other.
  The cell compiles the model first and falls back to batches only if XLA's memory estimate exceeds 90% of the GPU.
- `CHUNK`: integration steps per chunk (a divisor of 4000); the star kernel runs once per chunk on its
  `CHUNK x 4` samples, padded to a power of 2 (250 -> 1000 -> 1024).
- `SOLVE`: ADMM iterations of the two-stage solve (outer x inner, stage A and stage B).'''
CELL6 = '''N_MAIN, N_TAIL = 5000, 500
STAR_KERNEL = 'auto'
N_ORB_BATCH = None
CHUNK = 250
SOLVE = dict(n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200)


def build(n_orb_batch, chunk=CHUNK, solve=SOLVE, n_main=N_MAIN, n_tail=N_TAIL, star_kernel=STAR_KERNEL):
    dd = dict(d, w0_pos=d['w0_pos'][:n_main], ic_normal=d['ic_normal'][:n_main])
    tail = sample_cluster_ic_tail(n_tail, n_real=d['ic_normal'].shape[1], seed=20261028)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                   meta['nLOS'], meta['nPM'], n_orb_batch=n_orb_batch, chunk_size=chunk,
                                   star_kernel=star_kernel, return_stages=True, **solve)


_, _, LIMIT = mem_now()
_cands = [N_ORB_BATCH] + [b for b in (2750, 1100, 550) if N_ORB_BATCH is None or b < N_ORB_BATCH]
for nb in _cands:                                         # the largest batch whose memory estimate fits
    model, stages = build(nb)
    t0 = time.time()
    model_c = model.lower(theta_true).compile()
    t_compile = time.time() - t0
    est = mem_estimate(model_c)
    print('n_orb_batch %s: compiled in %.0f s; XLA memory estimate %s GB (device limit %.1f GB)'
          % (nb, t_compile, 'n/a' if est is None else '%.2f' % est, LIMIT))
    if est is None or LIMIT == 0 or est < 0.9 * LIMIT:
        break
N_ORB_BATCH = nb
print('using n_orb_batch =', N_ORB_BATCH, '| star kernel:', STAR_KERNEL, '->',
      'fused' if (STAR_KERNEL == 'fused' or (STAR_KERNEL == 'auto' and jax.default_backend() == 'gpu')) else 'xla')'''

CELL7 = '''# One model

Two calls of the compiled model at the truth: the first includes moving the inputs to the device; the second is the
steady cost of one MCMC step.'''

CELL8 = '''times = []
for k in range(2):
    t0 = time.time()
    out = jax.block_until_ready(model_c(theta_true))
    times.append(time.time() - t0)
used, peak, _ = mem_now()
print('one model: %.1f s (first call), %.1f s (second); peak GPU memory so far %.2f GB' % (times[0], times[1], peak))
for k in ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'chi2_3d', 'chi2_2d', 'valid_fraction'):
    print('   %-15s %.2f' % (k, float(out[k])))
print('   physical', bool(out['physical']), '| min q_intr %.3f' % float(np.min(out['q_intr'])))'''

CELL9 = '''# Where the time goes

Each stage compiled and timed on its own (the model is their composition): pass 1 (GH channels only: the cost of
a galaxy-type model), pass 2 (the library with the GH sums, twins and the star kernels of all 2431 stars), pass 2
with ONE star (the same integration without the star term), and the solve (fit + folds + Thomas & Lipka mocks).'''

CELL10 = '''def timed(fn, *args):
    c = fn.lower(*args).compile()
    jax.block_until_ready(c(*args))                       # warm-up
    t0 = time.time()
    r = jax.block_until_ready(c(*args))
    return time.time() - t0, r, mem_estimate(c)


t_p1, v0_pm, m_p1 = timed(stages['pass1'], theta_true)
t_p2, lib, m_p2 = timed(stages['pass2'], theta_true, v0_pm)
t_p2s, _, m_p2s = timed(stages['pass2_one_star'], theta_true, v0_pm)
t_sv, res, m_sv = timed(stages['solve'], theta_true, lib)
tot = t_p1 + t_p2 + t_sv
fmt = lambda m: 'n/a' if m is None else '%.2f GB' % m                     # noqa: E731
print('pass 1 (GH only)               %7.2f s  (%4.1f%%)   memory est. %s' % (t_p1, 100 * t_p1 / tot, fmt(m_p1)))
print('pass 2 (library + 2431 stars)  %7.2f s  (%4.1f%%)   memory est. %s' % (t_p2, 100 * t_p2 / tot, fmt(m_p2)))
print('   of which the star term     %7.2f s  (pass 2 with one star: %.2f s, memory est. %s)'
      % (t_p2 - t_p2s, t_p2s, fmt(m_p2s)))
print('solve (fit, folds, mocks)      %7.2f s  (%4.1f%%)   memory est. %s' % (t_sv, 100 * t_sv / tot, fmt(m_sv)))
print('sum %.2f s; star term / pass 1 = %.1f' % (tot, (t_p2 - t_p2s) / max(t_p1, 1e-9)))'''

CELL11 = '''# Solver iterations

The solve with fewer ADMM iterations, on the same library (`lib` from the cell above), against the default:
how much faster, and how much the AIC moves (it should move by much less than the ~10-15 between libraries).'''

CELL12 = '''SOLVE_FAST = dict(n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100)
_, stg_fast = build(N_ORB_BATCH, solve=SOLVE_FAST)
t_fast, res_fast, _ = timed(stg_fast['solve'], theta_true, lib)
print('solve %s: %.2f s; default %s: %.2f s' % (SOLVE_FAST, t_fast, SOLVE, t_sv))
for k in ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star'):
    print('   %-11s default %10.2f   fast %10.2f   difference %+7.2f' % (k, float(res[k]), float(res_fast[k]),
                                                                          float(res_fast[k]) - float(res[k])))'''

CELL13 = '''# Several models in one call

As the N-body notebooks time the galaxy model: `N_TIME` models in one `jax.vmap` call (the minimiser and the MCMC
evaluate many models at once), the first call compiles and is not timed. Each batch size is compiled first and
skipped if its memory estimate exceeds 90% of the GPU.'''

CELL14 = '''N_TIME_SET = (2, 4, 6)
rng = np.random.default_rng(1)
t_per_model = {}
for n_time in N_TIME_SET:
    th = {k: jnp.asarray(np.float32(v) * (1 + 0.01 * rng.standard_normal(n_time)), jnp.float32)
          for k, v in theta_true.items()}
    th['inc_deg'] = jnp.asarray(meta['inclination_deg'] + rng.uniform(-5, 5, n_time), jnp.float32)
    f = jax.jit(jax.vmap(model))
    try:
        c = f.lower(th).compile()
        est = mem_estimate(c)
        if est is not None and LIMIT and est > 0.9 * LIMIT:
            print('%d models: memory estimate %.1f GB > 90%% of %.1f GB, skipped' % (n_time, est, LIMIT))
            continue
        jax.block_until_ready(c(th))
        t0 = time.time()
        o = jax.block_until_ready(c(th))
        dt = time.time() - t0
        t_per_model[n_time] = dt / n_time
        print('%d models in one call: %.1f s, %.2f s per model; memory estimate %s; AIC %s'
              % (n_time, dt, dt / n_time, fmt(est), np.round(np.asarray(o['AIC']), 1)))
    except Exception as e:
        print('%d models: failed (%s)' % (n_time, str(e).split(chr(10))[0][:120]))
print('peak GPU memory of the session: %.2f GB' % mem_now()[1])'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13), ('code', CELL14)]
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
