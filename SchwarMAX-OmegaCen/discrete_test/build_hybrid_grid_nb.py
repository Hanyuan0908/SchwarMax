#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_hybrid_grid.ipynb: a grid (or Sobol design) of hybrid models of the
flattened mock over M_bh, M/L, M_rem, a_rem and the inclination, each solved at several regularisations (lambdas on
one library), with the speed settings measured on the L4 (results/discrete_test/l4_hybrid_speed2.txt). Results go to
Drive as one JSON line per model, so a disconnected run resumes where it stopped.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_hybrid_grid_nb.py [--out SchwarMAX_OmegaCen_hybrid_grid.ipynb]
CPU smoke test: python test_hybrid_grid_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_grid.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: grid over the model parameters

The flattened, rotating mock (`v2_cz1.2_k0.85_j70`; truth $M_\bullet = 2\times10^4\,M_\odot$, $i = 132°$, and the
M/L, $M_{\rm rem}$, $a_{\rm rem}$ of `meta['truth_params']`) fitted by the hybrid model
(`model_cluster_hybrid.make_cluster_hybrid_aic`): GH maps outside 10″ + the 2431 individual stars inside.

- **Per model:** the library is integrated once, then solved at every regularisation in `LAMBDAS` (log10 λ = 0, 1,
  1.5, 2, 2.5, 3). Saved at each λ:
  - the AIC and its pieces: χ²_kin, ln L_star, m_eff_kin, m_eff_star, and the control-base AIC;
  - the plain likelihood −2 ln L = χ²_kin − 2 ln L_star, without the m_eff correction;
  - χ² of the 3-D and 2-D density rows;
  - the best λ under each score.
- **Design:** log-uniform in M_bh (10²–10⁵ Msun; 10² acts as no BH, its GM/σ² ≈ 0.04″ being well inside the innermost
  star at 0.27″), M_rem (10^4.5–10^6.2) and a_rem; linear in M/L and the inclination.
- **Speed settings** (measured on the L4, `results/discrete_test/l4_hybrid_speed2.txt`):
  - 'inv' solve in full float32 at 900 iterations;
  - stars in sky tiles with the tile-level skip at 8;
  - pass 1 at 500 steps.
  - Against the converged baseline: AIC −0.10, ln L −1.35. 16.8 s per model with one λ, 4 models per call.
  - Each extra λ adds one solve, ~3.7 s per model, so with the 6 λ here my estimate is ~35 s per model.
- **Design (section 2):** by default 1024 points of a scrambled Sobol sequence (quasi-Monte Carlo) over five
  parameter ranges, to train an emulator of the AIC surface; a regular grid is the alternative. The cell prints
  the number of models and the estimated time before anything runs.
- **Extensible:** the first N points of a longer Sobol sequence with the same seed are the N-point design, so raising
  `N_SOBOL` later (e.g. 1024 -> 2048) keeps every model already run and only adds the new points.
- **Results:** one JSON line per model in `results/grid/<RUN_TAG>/results.jsonl` on Drive, and the orbit weights at
  each model's best λ in `weights_<index>.npz`. Re-running the run cell continues a disconnected run; any other change
  of the design (ranges, settings, λ list) is refused: use a new `RUN_TAG`.

**Files on Drive:** the package source (re-upload `model_cluster_hybrid.py` and `model.py` for this notebook) and the
data files of the timing notebooks.'''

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
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas')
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

CELL3 = '''# Data (as in the timing notebooks)'''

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

CELL5 = '''# 1. The model

The speed settings and the regularisations. `model_batch` evaluates `N_PER_CALL` models per call (pass 1 and 2
vmapped over the models, the solves one model and one λ at a time); it is compiled once here.'''

CELL6 = '''N_MAIN, N_TAIL = 5000, 500
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)      # log10 lambda solved on every library
LOG10_LAMBDA_REF = 2.0               # pass 1 (PM GH centres) and pass 2's start weights use this one
N_PER_CALL = 4                       # 4 fit the L4 (17.3 GB measured); 6 need 21.5 GB
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC_control', 'm_eff_kin_control', 'chi2_3d',
        'chi2_2d')
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, lambdas=LAMBDAS, **FAST)


def batch_theta(rows):
    \"\"\"A list of parameter dicts -> the dict of (N_PER_CALL,) arrays model_batch takes (padded with the last row).\"\"\"
    rows = list(rows) + [rows[-1]] * (N_PER_CALL - len(rows))
    th = {k: jnp.asarray([r[k] for r in rows], jnp.float32) for k in PARAMS}
    th['log10_lambda'] = jnp.full(N_PER_CALL, LOG10_LAMBDA_REF, jnp.float32)
    return th


p_true = dict(meta['truth_params'], inc_deg=meta['inclination_deg'])
t0 = time.time()
batch_c = stages['model_batch'].lower(batch_theta([p_true])).compile()
try:
    _m = batch_c.memory_analysis()
    _est = (_m.temp_size_in_bytes + _m.argument_size_in_bytes + _m.output_size_in_bytes) / 1024 ** 3
except Exception:
    _est = None
print('model_batch (%d models x %d lambdas) compiled in %.0f s; memory estimate %s GB'
      % (N_PER_CALL, len(LAMBDAS), time.time() - t0, 'n/a' if _est is None else '%.1f' % _est))'''

CELL7 = '''# 2. The design (edit this cell)

`DESIGN = 'sobol'`: `N_SOBOL` points (a power of 2) of a scrambled Sobol sequence inside `RANGES` (log-uniform where
`LOG` says so), for an emulator of the AIC surface. `DESIGN = 'grid'`: every combination of the values in `GRID`. Values are in
the model's units: M_bh and M_rem in Msun, a_rem in kpc, inc_deg in degrees, M/L in the mock's light units. Points
outside the deprojectable inclinations are dropped. `RUN_TAG` names the results folder.'''

CELL8 = '''RUN_TAG = 'sobol_v1'
DESIGN = 'sobol'
T = p_true
GRID = dict(M_bh=[0.0, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4],
            ML=[f * T['ML'] for f in (0.95, 1.0, 1.05)],
            M_rem=[f * T['M_rem'] for f in (0.5, 1.0, 1.5)],
            a_rem=[f * T['a_rem'] for f in (0.7, 1.0, 1.4)],
            inc_deg=[120.0, 132.0, 145.0])
N_SOBOL = 1024
RANGES = dict(M_bh=(1e2, 1e5), ML=(0.85 * T['ML'], 1.15 * T['ML']), M_rem=(10 ** 4.5, 10 ** 6.2),
              a_rem=(0.5 * T['a_rem'], 2.0 * T['a_rem']), inc_deg=(95.0, 154.0))
LOG = dict(M_bh=True, M_rem=True, a_rem=True)
SEC_PER_MODEL = 16.8 + 3.7 * (len(LAMBDAS) - 1)     # L4 estimate: measured one-lambda cost + one solve per extra lambda

if DESIGN == 'grid':
    points = [dict(zip(PARAMS, v)) for v in itertools.product(*[GRID[k] for k in PARAMS])]
else:
    from scipy.stats import qmc
    if N_SOBOL & (N_SOBOL - 1):
        print('note: N_SOBOL = %d is not a power of 2; the Sobol balance properties need one' % N_SOBOL)
    u = qmc.Sobol(d=len(PARAMS), scramble=True, seed=20261105).random(N_SOBOL)
    points = []
    for row in u:
        p = {}
        for k, x in zip(PARAMS, row):
            lo, hi = RANGES[k]
            p[k] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if LOG.get(k) else float(lo + x * (hi - lo))
        points.append(p)
q_min = min(mge_obs['q_obs'])
ok = [abs(np.cos(np.radians(p['inc_deg']))) < q_min for p in points]
dropped = len(points) - sum(ok)
points = [dict(p, index=i) for i, p in enumerate(q for q, g in zip(points, ok) if g)]
print('%s: %d models (%d dropped as not deprojectable: |cos i| >= %.3f); %d lambdas each'
      % (DESIGN, len(points), dropped, q_min, len(LAMBDAS)))
print('estimated time on the L4: %.1f h at %.0f s per model (an estimate from the speed tests)'
      % (len(points) * SEC_PER_MODEL / 3600, SEC_PER_MODEL))'''

CELL9 = '''# 3. Run (resumable)

Models already in `results.jsonl` are skipped, so after a disconnect re-run cells 2–10 and this one continues. Each
call evaluates `N_PER_CALL` models; every model is written as soon as its call returns.'''

CELL10 = '''OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
_def = dict(design=DESIGN, grid=GRID if DESIGN == 'grid' else None, ranges=RANGES if DESIGN == 'sobol' else None,
            n_sobol=N_SOBOL if DESIGN == 'sobol' else None, log=LOG, lambdas=LAMBDAS, log10_lambda_ref=LOG10_LAMBDA_REF,
            fast={k: str(v) for k, v in FAST.items()}, n_main=N_MAIN, n_tail=N_TAIL, dict=DICT_NAME,
            points=[{k: float(p[k]) for k in PARAMS} for p in points])
_deff = OUT + 'grid.json'
_new = json.loads(json.dumps(_def))
if os.path.exists(_deff):
    _old = json.load(open(_deff))
    _same = ({k: v for k, v in _old.items() if k not in ('points', 'n_sobol')}
             == {k: v for k, v in _new.items() if k not in ('points', 'n_sobol')})
    _prefix = _new['points'][:len(_old['points'])] == _old['points']
    assert _same and (_old == _new or (DESIGN == 'sobol' and _prefix)), (
        'results/grid/%s holds a DIFFERENT design: change RUN_TAG for a new one' % RUN_TAG)
    if _old != _new:
        print('extending the Sobol design from %d to %d points' % (len(_old['points']), len(_new['points'])))
        json.dump(_def, open(_deff, 'w'))
else:
    json.dump(_def, open(_deff, 'w'))
_resf = OUT + 'results.jsonl'
done = set()
if os.path.exists(_resf):
    done = {json.loads(l)['index'] for l in open(_resf) if l.strip()}
todo = [p for p in points if p['index'] not in done]
print('%d of %d models done; %d to go' % (len(done), len(points), len(todo)))
t_start = time.time()
for b in range(0, len(todo), N_PER_CALL):
    rows = todo[b:b + N_PER_CALL]
    t0 = time.time()
    r = jax.block_until_ready(batch_c(batch_theta(rows)))
    dt = time.time() - t0
    n = len(rows)
    kb = np.argmin(np.asarray(r['AIC'])[:n], axis=1)                          # each model's best lambda
    np.savez(OUT + 'weights_%06d.npz' % rows[0]['index'], index=np.array([q['index'] for q in rows]),
             weights=np.asarray(r['weights'])[np.arange(n), kb].astype(np.float32),
             log10_lambda=np.asarray(LAMBDAS)[kb])
    m2l = np.asarray(r['chi2_kin'], float) - 2 * np.asarray(r['lnL_star'], float)   # -2 ln L per model and lambda
    with open(_resf, 'a') as f:
        for j, p in enumerate(rows):
            line = dict(index=p['index'], theta={k: float(p[k]) for k in PARAMS}, log10_lambdas=list(LAMBDAS),
                        **{k: np.asarray(r[k][j], float).tolist() for k in KEYS},
                        AIC_best=float(r['AIC_best'][j]), log10_lambda_best=float(r['log10_lambda_best'][j]),
                        m2lnL=m2l[j].tolist(), m2lnL_best=float(m2l[j].min()),
                        log10_lambda_best_m2lnL=float(LAMBDAS[int(np.argmin(m2l[j]))]),
                        valid_fraction=float(r['valid_fraction'][j]), sec_per_model=dt / len(rows))
            f.write(json.dumps(line) + '\\n')
    n_done = b + len(rows)
    rate = (time.time() - t_start) / n_done
    print('%4d / %d  %.1f s per model  ETA %.1f h  | best of this call: AIC %.1f'
          % (len(done) + n_done, len(points), dt / len(rows), rate * (len(todo) - n_done) / 3600,
             float(np.min(np.asarray(r['AIC_best'])[:len(rows)]))), flush=True)
print('finished: %d models in %s' % (len(points), _resf))'''

CELL11 = r'''# 4. Results

Two scores per model, each minimised over λ: the AIC ($\chi^2_{\rm kin} - 2\ln L_\star + 2m_{\rm eff}$) and the
plain likelihood, $-2\ln L = \chi^2_{\rm kin} - 2\ln L_\star$ (no $m_{\rm eff}$ correction). Without the penalty
the score does not account for the flexibility a model uses to fit the data, which $m_{\rm eff}$ corrects for; the
comparison shows how much that changes the preferred parameters and λ. The best models under each score, and the profile
of each along every parameter (Sobol design: the lower envelope in 12 bins). The figure is saved next to the
results.'''

CELL12 = '''import matplotlib.pyplot as plt
res = [json.loads(l) for l in open(_resf) if l.strip()]
SCORES = (('AIC_best', 'log10_lambda_best', 'AIC'), ('m2lnL_best', 'log10_lambda_best_m2lnL', '-2 ln L (no m_eff)'))
for sk, lk, name in SCORES:
    best = sorted(res, key=lambda x: x[sk])
    print('%d models; the 10 lowest %s (min over lambda):' % (len(res), name))
    for x in best[:10]:
        print('   %.1f (log10 lambda %g) | ' % (x[sk], x[lk]) + ', '.join('%s %.4g' % (k, x['theta'][k]) for k in PARAMS))
fig, axs = plt.subplots(len(SCORES), len(PARAMS), figsize=(3.2 * len(PARAMS), 2.8 * len(SCORES)), sharey='row')
for row, (sk, lk, name) in zip(axs, SCORES):
    a_all = np.array([x[sk] for x in res])
    for ax, k in zip(row, PARAMS):
        v = np.array([x['theta'][k] for x in res])
        a = a_all - a_all.min()
        if DESIGN == 'grid':
            vals = np.unique(v)
            prof = [a[v == u].min() for u in vals]
            ax.plot(vals, prof, 'o-')
            print('%-20s %-8s ' % (name, k) + '  '.join('%.4g: %+.1f' % (u, q) for u, q in zip(vals, prof)))
        else:
            ax.scatter(v, a, s=6, alpha=0.5)
            edges = (np.logspace(np.log10(v.min()), np.log10(v.max()), 13) if LOG.get(k)
                     else np.linspace(v.min(), v.max(), 13))                 # lower envelope in 12 bins
            idx = np.clip(np.digitize(v, edges) - 1, 0, 11)
            env = [a[idx == j].min() if np.any(idx == j) else np.nan for j in range(12)]
            ax.plot(np.sqrt(edges[1:] * edges[:-1]) if LOG.get(k) else 0.5 * (edges[1:] + edges[:-1]), env, 'k-', lw=1.5)
        if LOG.get(k):
            ax.set_xscale('log')
        ax.axvline(p_true[k], color='0.6', lw=1, ls='--')
        ax.set_xlabel(k)
    row[0].set_ylabel(name + ' - min')
    row[0].set_ylim(-5, 200)
fig.tight_layout()
fig.savefig(OUT + 'profiles.png', dpi=120)
plt.show()'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10), ('markdown', CELL11), ('code', CELL12)]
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
