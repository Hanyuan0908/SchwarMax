#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb: the check of
make_cluster_hybrid_aic(meff_star='boot_centred') (nnls_star.solve_logsplit_aic_boot, aic_terms_boot) on N_MODELS of
the 40 models of SchwarMAX_OmegaCen_meff_bootstrap.ipynb (lambda 100):
  1. the pipeline's shortcut (base fit and replicas started from the data fit, stage-B iterations) against the test
     notebook's way (started from the pass-2 weights, stage-A iterations) on the SAME omega and Poisson draws;
  2. its noise over REPEATS random keys;
  3. consistency: the stage solve = a direct call with the same key; chi2_kin, ln L_star and m_eff_kin equal to the
     cross-validation path; the TF32 effect on the AIC terms (the stage solve evaluates them at default precision);
  4. context: the test notebook's values for the same models, mean / spread / slope over models, solve times.
Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_meff_bootstrap_nb.py does.
    python build_meff_boot_pipeline_nb.py [--out SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb]
CPU smoke test: python test_meff_boot_pipeline_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the model-centred star bootstrap in the pipeline

`make_cluster_hybrid_aic(meff_star='boot_centred')` computes $m_{\rm eff,star}$ by the bootstrap centred on the best-fit
model that `SchwarMAX_OmegaCen_meff_bootstrap.ipynb` tested: centring weights $\omega_k = P_k({\rm fit})/\hat p_{\rm ring}(v_k)$
(normalised to mean 1 per ring, 1 for the stars with a LOS velocity), a base fit with multiplicities $\omega$, and
`N_DRAW_STAR` replicas with multiplicities Poisson($\omega$);
$m_{\rm eff}=\langle\sum_k(\mu_k-\omega_k)[\ln P_k({\rm replica})-\ln P_k({\rm base})]\rangle$. Cross-validation stays the default.

The pipeline puts the base fit and the replicas into stage B, **started from the data fit with the stage-B iterations
(3 × 100)**; the test started them from the pass-2 weights with the stage-A iterations (6 × 100). On `N_MODELS` of the
test's 40 models (λ = 100), `REPEATS` random keys each:

1. **The shortcut:** pipeline minus the test's way, on the same $\omega$ and the same Poisson draws.
   What matters for ΔAIC is the spread of this difference across models, not its mean.
2. **Noise:** the scatter over the keys (the test: 1.9).
3. **Consistency:** the stage `solve` equals a direct call with the same key; $\chi^2_{\rm kin}$, $\ln L_{\rm star}$ and
   $m_{\rm eff,kin}$ equal the cross-validation path's; the effect of TF32 on the AIC terms (the stage `solve` evaluates
   them at the default matmul precision, as the cross-validation path does).
4. **Context:** the test's values for the same models (from `meff_bootstrap.jsonl` on Drive, if there), the mean,
   spread and slope over the models (the test: 88.6, 6.3, −0.218), and the solve time, cross-validation vs bootstrap.

If the `nnls.py` on Drive is newer than 2026-11-19 (the relative division floor `EPS_REL`), the pass-2 weights differ
slightly from the test's run of 2026-11-07, so item 4 is not like-for-like; items 1–3 are.
One JSON line per model goes to `results/grid/<RUN_TAG>/meff_boot_pipeline.jsonl` on Drive (resumable).

A variant with 6 × 100 stage-B iterations is run on the same draws (is a shortcut bias under-convergence?).

Time on the L4: about 1 minute per model (an estimate), so about 12 minutes for 12 models plus compilation. **Paste back
the printed summary.** Upload first: `model.py`, `nnls_star.py`, `model_cluster_hybrid.py`.'''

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
from functools import partial

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas', 'cluster_hybrid_sigma', 'cluster_hybrid_meff_boot')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, nnls_star.py '
                   'and model_cluster_hybrid.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import (cv_folds, meff_draws, solve_logsplit_realisations, solve_logsplit_aic_boot, aic_terms_boot,
                       ln_p_star)

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL:', hasattr(_nnls, 'EPS_REL'))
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
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los), %d dict orbits'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()), len(d['w0_pos'])))'''

CELL5 = '''# 1. The models and the two pipelines'''

CELL6 = '''RUN_TAG = 'sobol_v1'
N_MODELS = 12             # the first N_MODELS of the test notebook's 40 models (40 = all of them)
REPEATS = 3               # random keys per model
N_DRAW_STAR = 20          # Poisson replicas per key (the test: 20)
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))    # arcsec: the rings of the centring weights
LOG10_LAMBDA = 2.0        # every model at this lambda, as in the test
DAIC_CUT = 340.0          # the test's plausible region: AIC_best within this of the minimum
SEED = 20261107           # the test's seed: the same 40 models
BOOT_SEED = 20261120      # the pipeline's key (make_cluster_hybrid_aic's default boot_seed)
N_MAIN, N_TAIL = 5000, 500
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')

GRID_OUT = WS + 'results/grid/%s/' % RUN_TAG
OUTF = GRID_OUT + 'meff_boot_pipeline.jsonl'
res = [json.loads(l) for l in open(GRID_OUT + 'results.jsonl') if l.strip()]
a_min = min(r['AIC_best'] for r in res)
pool = sorted([r for r in res if r['AIC_best'] - a_min < DAIC_CUT], key=lambda r: r['index'])
pick = np.random.default_rng(SEED).choice(len(pool), min(40, len(pool)), replace=False)
MODELS = [pool[i] for i in sorted(pick)][:N_MODELS]
OLD = {}
if os.path.isfile(GRID_OUT + 'meff_bootstrap.jsonl'):
    OLD = {r['index']: r for r in (json.loads(l) for l in open(GRID_OUT + 'meff_bootstrap.jsonl') if l.strip())}
print('%d models in the plausible region; the test\\'s 40, of which the first %d: %s; the test\\'s values found for %d'
      % (len(pool), len(MODELS), [x['index'] for x in MODELS], sum(x['index'] in OLD for x in MODELS)))

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
args = (dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star, meta['nLOS'], meta['nPM'])
_, st_cv = make_cluster_hybrid_aic(*args, return_stages=True, **FAST)
_, st_bt = make_cluster_hybrid_aic(*args, return_stages=True, meff_star='boot_centred', star_rings=RINGS,
                                   n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED, **FAST)
EPS = jnp.asarray(eps_star, jnp.float32)
NOISE = jnp.asarray(noise_h, jnp.float32)
_has_los = star_inputs['ivar'][0, :, 2] > 0                                       # as make_cluster_hybrid_aic does
_p, _c, _r = _ring_density(star_inputs['XY'] / (meta['distance_kpc'] / 206264.80624709636), star_inputs['v'],
                           _has_los, RINGS)
P_RING, CENTRE, RING_OF = jnp.asarray(_p, jnp.float32), jnp.asarray(_c), jnp.asarray(_r, jnp.int32)
print('ring density: %d PM-only stars; %.2e - %.2e (km/s)^-2' % (int(_c.sum()), _p[_c].min(), _p[_c].max()))


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@partial(jax.jit, static_argnames=('n_outer_b',))
def boot_direct(lib, key, n_outer_b=FAST['n_outer_b']):
    """The pipeline's solve (solve_logsplit_aic_boot) with this key (and n_outer_b x n_inner_b stage-B iterations),
    the AIC terms at full float32 precision."""
    out = solve_logsplit_aic_boot(*lib_args(lib), NOISE, lib['weights'][0], lib['aF'].T, P_RING, CENTRE, RING_OF, key,
                                  lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'],
                                  n_outer_b=n_outer_b, n_inner_b=FAST['n_inner_b'], linsolve=FAST['linsolve'],
                                  precision=FAST['solve_precision'], n_rings=len(RINGS), n_draw=N_DRAW_STAR)
    with jax.default_matmul_precision('highest'):
        t = aic_terms_boot(out, NOISE, [lib['A_h%d' % k] for k in (1, 2, 3, 4)], lib['gamma_kin'], lib['e_h'],
                           lib['y_h'], lib['aF'].T, lib['mF'].T, EPS)
    return t, out['omega'], out['mu_draws']


@jax.jit
def test_way(lib, omega, mu):
    """The test notebook's star_bootstrap: base fit (multiplicities omega) and replicas (mu) started from the pass-2
    weights with the stage-A iterations; returns m_eff_star."""
    MU = jnp.concatenate([omega[None], mu])
    r = solve_logsplit_realisations(*lib_args(lib), jnp.zeros((MU.shape[0], 4, N_KIN), jnp.float32), MU,
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        lp = ln_p_star(r['w'], lib['aF'].T, lib['mF'].T, EPS)
    return jnp.mean(jnp.sum((mu - omega[None]) * (lp[1:] - lp[0][None]), axis=1))'''

CELL7 = '''# 2. Run (resumable)'''

CELL8 = '''os.makedirs(GRID_OUT, exist_ok=True)
done = set()
if os.path.isfile(OUTF):
    done = {json.loads(l)['index'] for l in open(OUTF) if l.strip()}
todo = [x for x in MODELS if x['index'] not in done]
print('%d of %d models done; %d to go' % (len(MODELS) - len(todo), len(MODELS), len(todo)))
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star')
t_start = time.time()
for n, x in enumerate(todo):
    t0 = time.time()
    th = {k: jnp.float32(x['theta'][k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA)
    lib = jax.block_until_ready(st_cv['pass2'](th, st_cv['pass1'](th)))
    t1 = time.time()
    rc = jax.block_until_ready(st_cv['solve'](th, lib))
    t2 = time.time()
    rb = jax.block_until_ready(st_bt['solve'](th, lib))
    t3 = time.time()
    row = dict(index=x['index'], theta=x['theta'], sec_library=t1 - t0, sec_solve_cv=t2 - t1, sec_solve_boot=t3 - t2,
               cv={k: float(rc[k]) for k in KEYS}, boot_stage={k: float(rb[k]) for k in KEYS},
               pipe=[], pipe_b6=[], test_way=[], lnL_full=[], chi2_full=[], meffkin_full=[])
    for r in range(REPEATS):
        t, om, mu = boot_direct(lib, jax.random.PRNGKey(BOOT_SEED + r))
        row['pipe'].append(float(t['m_eff_star']))
        row['test_way'].append(float(test_way(lib, om, mu)))
        row['pipe_b6'].append(float(boot_direct(lib, jax.random.PRNGKey(BOOT_SEED + r), n_outer_b=6)[0]['m_eff_star']))
        row['lnL_full'].append(float(t['lnL']))
        row['chi2_full'].append(float(t['chi2_kin']))
        row['meffkin_full'].append(float(t['m_eff_kin']))
        if r == 0:
            row['omega_max'] = float(jnp.max(om))
    row['sec'] = time.time() - t0
    with open(OUTF, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    rate = (time.time() - t_start) / (n + 1)
    print('#%4d (%3.0f s, ETA %.0f min; solve cv %.1f s, boot %.1f s): m_eff_star cv %.1f | boot stage %.1f | '
          'pipeline %s | 6x100 stage B %s | test way %s | omega max %.1f'
          % (x['index'], row['sec'], rate * (len(todo) - n - 1) / 60, row['sec_solve_cv'], row['sec_solve_boot'],
             row['cv']['m_eff_star'], row['boot_stage']['m_eff_star'], np.round(row['pipe'], 1),
             np.round(row['pipe_b6'], 1), np.round(row['test_way'], 1), row['omega_max']), flush=True)
    del lib'''

CELL9 = '''# 3. Summary'''

CELL10 = '''rows = [json.loads(l) for l in open(OUTF) if l.strip()]
rows = [r for r in rows if r['index'] in {x['index'] for x in MODELS}]
P = np.array([r['pipe'] for r in rows])                 # (n_models, REPEATS)
T = np.array([r['test_way'] for r in rows])
D = P - T
n = len(rows)
print('%d models x %d keys, lambda 10^%g, %d replicas per key' % (n, P.shape[1], LOG10_LAMBDA, N_DRAW_STAR))
P6 = np.array([r['pipe_b6'] for r in rows])
D6 = P6 - T
sp = lambda X: X.mean(1).std(ddof=1) if len(X) > 1 else np.nan                                  # noqa: E731
for name, X, DX in (('3x100 stage B (the pipeline)', P, D), ('6x100 stage B', P6, D6)):
    print('1. %-29s minus the test way (same omega, same draws): mean %+.2f, rms %.2f, worst %+.2f, ratio %.3f; '
          'spread of the per-model difference %.2f' % (name, DX.mean(), np.sqrt((DX ** 2).mean()),
                                                     DX.flat[np.argmax(np.abs(DX))], X.mean() / T.mean(), sp(DX)))
noise = lambda X: np.sqrt(np.mean(np.var(X, axis=1, ddof=1)))                                   # noqa: E731
print('2. noise of one estimate (scatter over keys): pipeline %.2f, 6x100 stage B %.2f, test way %.2f (the test '
      'notebook: 1.9)' % (noise(P), noise(P6), noise(T)))
st0 = np.array([r['boot_stage']['m_eff_star'] for r in rows])
print('3. stage solve (default precision) minus direct call at full precision, key 0: m_eff_star max |d| %.3f; '
      'lnL_star max |d| %.3f; chi2_kin max |d| %.3f; m_eff_kin max |d| %.3f'
      % tuple(np.max(np.abs(a)) for a in (st0 - P[:, 0],
                                          [r['boot_stage']['lnL_star'] - r['lnL_full'][0] for r in rows],
                                          [r['boot_stage']['chi2_kin'] - r['chi2_full'][0] for r in rows],
                                          [r['boot_stage']['m_eff_kin'] - r['meffkin_full'][0] for r in rows])))
for k in ('chi2_kin', 'lnL_star', 'm_eff_kin'):
    dk = np.array([r['boot_stage'][k] - r['cv'][k] for r in rows])
    print('   boot path minus cv path, %-9s: mean %+.3f, max |d| %.3f' % (k, dk.mean(), np.max(np.abs(dk))))
dA = np.array([r['boot_stage']['AIC'] - r['cv']['AIC'] for r in rows])
print('   AIC boot minus cv: mean %+.1f, spread over models %.1f' % (dA.mean(), dA.std(ddof=1)))
m_mod = P.mean(1)
c2 = -2 * np.array([r['cv']['lnL_star'] for r in rows])
spread = np.sqrt(max(np.var(m_mod, ddof=1) - noise(P) ** 2 / P.shape[1], 0.0))
slope = np.polyfit(c2, 2 * m_mod, 1)[0] if n > 2 else np.nan
print('4. pipeline over models: mean %.1f, spread %.1f (noise removed), slope of 2 m_eff per unit of -2 ln L_star %+.3f '
      '(the test: 88.6, 6.3, -0.218 over 40 models)' % (m_mod.mean(), spread, slope))
cv = np.array([r['cv']['m_eff_star'] for r in rows])
print('   cross-validation over the same models: mean %.1f; correlation with the pipeline %+.2f'
      % (cv.mean(), np.corrcoef(cv, m_mod)[0, 1] if n > 2 else np.nan))
old = [(np.mean(OLD[r['index']]['star_boot_centred']), m) for r, m in zip(rows, m_mod) if r['index'] in OLD]
if old:
    o = np.array(old)
    print('   against the test notebook (its 3 repeats; nnls.py as on 2026-11-07): pipeline minus test mean %+.2f, '
          'rms %.2f over %d models' % ((o[:, 1] - o[:, 0]).mean(), np.sqrt(((o[:, 1] - o[:, 0]) ** 2).mean()), len(o)))
print('   time per model: library %.1f s; solve cv %.2f s, boot %.2f s (the first model includes compilation)'
      % (np.median([r['sec_library'] for r in rows]), np.median([r['sec_solve_cv'] for r in rows]),
         np.median([r['sec_solve_boot'] for r in rows])))
summary = dict(n_models=n, shortcut_mean=float(D.mean()), shortcut_rms=float(np.sqrt((D ** 2).mean())),
               shortcut_spread=float(sp(D)), b6_mean=float(D6.mean()), b6_spread=float(sp(D6)),
               noise_pipe=float(noise(P)), noise_test_way=float(noise(T)), mean=float(m_mod.mean()), spread=float(spread),
               slope=float(slope), aic_boot_minus_cv=float(dA.mean()))
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}, indent=1))'''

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
