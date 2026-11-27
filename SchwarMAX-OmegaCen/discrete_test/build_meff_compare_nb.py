#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_meff_compare.ipynb: does the cross-validation estimate of m_eff behave like
the bootstrap (Thomas & Lipka) estimate? Tested on the GH maps, where both are possible: for N_MODELS models of the
plausible region of the Sobol run, at one lambda, REPEATS independent repeats of
  m_eff_GH by bootstrap (Thomas & Lipka mocks around the fit; new noise draws per repeat),
  m_eff_GH by K-fold cross-validation over sky bins (all GH rows of a bin left out together; new folds per repeat),
  m_eff_star by K-fold cross-validation over stars (new folds per repeat).
What matters for the posterior is the model-to-model variation, not the absolute scale (a constant cancels in every
dAIC): the notebook compares the spread across models with the spread across repeats (the estimator noise), the
model-to-model agreement of the two GH schemes, and their ratio.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_meff_compare_nb.py [--out SchwarMAX_OmegaCen_meff_compare.ipynb]
CPU smoke test: python test_meff_compare_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_meff_compare.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: $m_{\rm eff}$ by bootstrap against cross-validation

The AIC uses $m_{\rm eff}$ of the GH maps from a bootstrap (Thomas & Lipka 2022: mock data around the fit, refitted)
and $m_{\rm eff}$ of the stars from 10-fold cross-validation (a star cannot be redrawn without new orbit kernels).
On the GH maps both are possible, so they can be compared there.

**What matters is the model-to-model variation.** A constant offset in $m_{\rm eff}$ cancels in every ΔAIC. So for
`N_MODELS` models of the plausible region of the Sobol run (ΔAIC < 340), all at one λ, the notebook computes
`REPEATS` independent repeats of three quantities:

- **m_eff_GH, bootstrap around the model** (Thomas & Lipka, as in the AIC): 10 mock data sets = the fitted model
  + noise, refitted; new noise draws each repeat.
- **m_eff_GH, bootstrap around the data:** the same 10 noise draws added to the data instead, refitted. Against the
  model bootstrap it isolates the centring; against cross-validation (which also resamples the data) the scheme.
- **m_eff_GH, cross-validation:** the 403 sky bins (169 LOS, 234 PM) split into K = 10 folds, a new split each repeat.
  Each fold is refitted without its bins (all their GH rows), and its bins are predicted:
  $m_{\rm eff} = \frac12\sum(\chi^2_{\rm held\,out} - \chi^2_{\rm full\,fit})$.
- **m_eff_star, cross-validation:** the stars in 10 folds, a new split each repeat (as in the AIC).

The summary compares, for each scheme, the spread across models with the spread across repeats (the estimator's own
noise), and how well the two GH schemes agree from model to model. One JSON line per model goes to
`results/grid/<RUN_TAG>/meff_compare.jsonl` on Drive, so a disconnected run resumes.

Every matrix product of these estimates runs in full float32 (`jax.default_matmul_precision('highest')`).
Time on the L4: about 2 minutes per model after compilation (an estimate), so about 90 minutes for 40 models.
**Paste back the printed summary.**

**Files on Drive:** nothing new beyond the σ_ΔAIC notebook's (`nnls_star.py` with `solve_logsplit_realisations`).'''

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
         'cluster_hybrid_speed2', 'cluster_hybrid_lambdas', 'cluster_hybrid_sigma')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload the package .py files '
                   '(model.py, nnls_star.py, model_cluster_hybrid.py, star_kernel_pallas.py, ...) to %s' % (_miss, path))
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic
from nnls_star import cv_folds, meff_draws, solve_logsplit_realisations, solve_logsplit_aic_lin, aic_terms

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
p = meta['truth_params']
theta_true = {k: jnp.float32(v) for k, v in dict(ML=p['ML'], M_bh=p['M_bh'], M_rem=p['M_rem'], a_rem=p['a_rem'],
                                                 inc_deg=meta['inclination_deg'], log10_lambda=2.0).items()}
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los), %d dict orbits'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()), len(d['w0_pos'])))'''

CELL5 = '''# 1. The models and the settings'''

CELL6 = '''RUN_TAG = 'sobol_v1'
N_MODELS = 40             # models from the plausible region of the Sobol run
REPEATS = 3               # independent repeats of each scheme per model
K = 10                    # folds (sky bins for the GH maps, stars for the discrete term)
N_GH = 10                 # bootstrap mock data sets per repeat
LOG10_LAMBDA = 2.0        # every model at this lambda (no lambda switching between models)
DAIC_CUT = 340.0          # the plausible region: AIC_best within this of the minimum
SEED = 20261107
N_MAIN, N_TAIL = 5000, 500
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')

GRID_OUT = WS + 'results/grid/%s/' % RUN_TAG
res = [json.loads(l) for l in open(GRID_OUT + 'results.jsonl') if l.strip()]
a_min = min(r['AIC_best'] for r in res)
pool = sorted([r for r in res if r['AIC_best'] - a_min < DAIC_CUT], key=lambda r: r['index'])
pick = np.random.default_rng(SEED).choice(len(pool), min(N_MODELS, len(pool)), replace=False)
MODELS = [pool[i] for i in sorted(pick)]
print('%d models in the plausible region (dAIC < %g); %d picked at random' % (len(pool), DAIC_CUT, len(MODELS)))

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, **FAST)
EPS = jnp.asarray(eps_star, jnp.float32)
nL, nP = meta['nLOS'], meta['nPM']
N_BINS = nL + nP
BIN_ROWS = [[b] for b in range(nL)] + [[nL + b, nL + nP + b] for b in range(nP)]   # GH columns of each sky bin


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@jax.jit
def bootstrap_and_star_cv(lib, fmu, fold_of_star, nh):
    \"\"\"One repeat: the two-stage solve with these star folds and these bootstrap draws -> (m_eff_kin by the
    Thomas & Lipka bootstrap, m_eff_star by cross-validation, the data-fit weights).\"\"\"
    out = solve_logsplit_aic_lin(*lib_args(lib), fmu, nh, lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA,
                                 n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], n_outer_b=FAST['n_outer_b'],
                                 n_inner_b=FAST['n_inner_b'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    A_h = [lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4']]
    with jax.default_matmul_precision('highest'):
        t = aic_terms(out, fold_of_star, nh, A_h, lib['gamma_kin'], lib['e_h'], lib['y_h'], lib['aF'].T, lib['mF'].T, EPS)
    return t['m_eff_kin'], t['m_eff_star'], out['w_fit']


@jax.jit
def bootstrap_around_data(lib, nh):
    """m_eff_GH by the bootstrap around the DATA: the data fit (row 0) and refits to y + e nh (stars all in, 2-D and
    3-D targets as in the fit); m_eff = mean over draws of sum_i [(f_b - f_0) / e]_i nh_bi (the definition of
    aic_terms' m_eff_kin, centred on the data instead of the fitted model)."""
    nh0 = jnp.concatenate([jnp.zeros((1,) + nh.shape[1:], nh.dtype), nh])
    r = solve_logsplit_realisations(*lib_args(lib), nh0, jnp.ones((nh0.shape[0], N_STAR), jnp.float32),
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        A_h = jnp.stack([lib['A_h%d' % k] for k in (1, 2, 3, 4)])                       # (4, n_kin, N)
        g = jnp.where(jnp.abs(lib['gamma_kin']) > 1e-8, lib['gamma_kin'], 1.0)
        f = jnp.einsum('kin,bn->bki', A_h, r['w']) / g                                    # (1 + n_draw, 4, n_kin)
    e = lib['e_h']
    ok = e < 1e9
    dfe = jnp.where(ok[None], (f[1:] - f[0][None]) / jnp.where(ok, e, 1.0)[None] * nh, 0.0)
    return jnp.mean(jnp.sum(dfe, axis=(1, 2)))


@jax.jit
def refit_without(lib, held):
    \"\"\"The data fit with the GH rows where held (4, n_kin) is True left out (their errors set to 1e10).\"\"\"
    a = list(lib_args(lib))
    for k in range(4):
        a[10 + k] = jnp.where(held[k], 1e10, a[10 + k])
    r = solve_logsplit_realisations(*a, jnp.zeros((1, 4, N_KIN), jnp.float32), jnp.ones((1, N_STAR), jnp.float32),
                                    lib['weights'][0], lambda_reg=10.0 ** LOG10_LAMBDA, n_outer=FAST['n_outer'],
                                    n_inner=FAST['n_inner'], linsolve=FAST['linsolve'], precision=FAST['solve_precision'])
    return r['w'][0]


def chi2_rows(lib, w):
    \"\"\"Per-row chi2 (4, n_kin) of the GH rows at weights w (0 where the row is not fitted).\"\"\"
    A_h = np.stack([np.asarray(lib['A_h%d' % k]) for k in (1, 2, 3, 4)])
    g = np.asarray(lib['gamma_kin'], float)
    f = np.einsum('kin,n->ki', A_h, np.asarray(w, float)) / np.where(np.abs(g) > 1e-8, g, 1.0)
    e, y = np.asarray(lib['e_h'], float), np.asarray(lib['y_h'], float)
    ok = e < 1e9
    return np.where(ok, ((f - y) / np.where(ok, e, 1.0)) ** 2, 0.0)


def gh_cv(lib, w_fit, seed):
    \"\"\"m_eff_GH by K-fold cross-validation over the sky bins.\"\"\"
    assign = np.random.default_rng(seed).permutation(N_BINS) % K
    c_full = chi2_rows(lib, w_fit)
    m = 0.0
    for f in range(K):
        held = np.zeros((4, N_KIN), bool)
        for b in np.where(assign == f)[0]:
            held[:, BIN_ROWS[b]] = True
        w_cv = refit_without(lib, jnp.asarray(held))
        m += 0.5 * float(np.sum((chi2_rows(lib, w_cv) - c_full)[held]))
    return m
print('settings: lambda 10^%g, K = %d, %d repeats, %d bootstrap draws per repeat; %d sky bins (%d LOS + %d PM)'
      % (LOG10_LAMBDA, K, REPEATS, N_GH, N_BINS, nL, nP))'''

CELL7 = '''# 2. Run (resumable)'''

CELL8 = '''OUTF = GRID_OUT + 'meff_compare.jsonl'
done = {json.loads(l)['index'] for l in open(OUTF) if l.strip()} if os.path.exists(OUTF) else set()
todo = [x for x in MODELS if x['index'] not in done]
print('%d of %d models done; %d to go' % (len(done), len(MODELS), len(todo)))
t_start = time.time()
for n, x in enumerate(todo):
    t0 = time.time()
    th = {k: jnp.float32(x['theta'][k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA)
    lib = stages['pass2'](th, stages['pass1'](th))
    row = dict(index=x['index'], theta=x['theta'], tl=[], tl_data=[], gh_cv=[], star_cv=[])
    for r in range(REPEATS):
        fo, fmu = cv_folds(N_STAR, K, seed=SEED + 100 + r)
        nh = meff_draws(N_KIN, N_STAR, N_GH, 0, seed=SEED + 200 + r)[0]
        mk, ms, w_fit = bootstrap_and_star_cv(lib, jnp.asarray(fmu, jnp.float32), jnp.asarray(fo), jnp.asarray(nh, jnp.float32))
        row['tl'].append(float(mk))
        row['tl_data'].append(float(bootstrap_around_data(lib, jnp.asarray(nh, jnp.float32))))
        row['star_cv'].append(float(ms))
        row['gh_cv'].append(gh_cv(lib, w_fit, SEED + 300 + r))
    row['sec'] = time.time() - t0
    with open(OUTF, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    rate = (time.time() - t_start) / (n + 1)
    print('#%4d (%3.0f s, ETA %.0f min): m_eff_GH bootstrap around the model %s, around the data %s | GH '
          'cross-validation %s | star cross-validation %s'
          % (x['index'], row['sec'], rate * (len(todo) - n - 1) / 60, np.round(row['tl'], 1), np.round(row['tl_data'], 1),
             np.round(row['gh_cv'], 1), np.round(row['star_cv'], 1)), flush=True)
    del lib'''

CELL9 = '''# 3. Summary'''

CELL10 = '''import matplotlib.pyplot as plt
rows = [json.loads(l) for l in open(OUTF) if l.strip()]
S = {k: np.array([r[k] for r in rows]) for k in ('tl', 'tl_data', 'gh_cv', 'star_cv')}        # (n_models, REPEATS)
names = {'tl': 'm_eff_GH, bootstrap / model', 'tl_data': 'm_eff_GH, bootstrap / data',
         'gh_cv': 'm_eff_GH, cross-validation', 'star_cv': 'm_eff_star, cross-validation'}
summary = {}
print('%d models x %d repeats, lambda 10^%g' % (len(rows), REPEATS, LOG10_LAMBDA))
for k, v in S.items():
    mean_m = v.mean(1)
    noise = v.std(1, ddof=1)                                   # within-model scatter of one estimate
    across = mean_m.std(ddof=1)                                # across-model scatter of the per-model means
    signal = np.sqrt(max(across ** 2 - np.mean(noise ** 2) / v.shape[1], 0.0))   # across-model, noise removed
    summary[k] = dict(mean=float(mean_m.mean()), noise_one_estimate=float(np.sqrt(np.mean(noise ** 2))),
                      across_models=float(across), across_models_noise_removed=float(signal))
    print('%-30s mean %6.1f | noise of one estimate %5.1f | spread across models %5.1f (%5.1f after removing the noise)'
          % (names[k], mean_m.mean(), np.sqrt(np.mean(noise ** 2)), across, signal))
tl, td, cv = S['tl'].mean(1), S['tl_data'].mean(1), S['gh_cv'].mean(1)
for a_, b_, lab in ((td, tl, 'centring: bootstrap/data vs bootstrap/model'), (cv, td, 'scheme: cross-validation vs bootstrap/data'),
                    (cv, tl, 'both: cross-validation vs bootstrap/model (the AIC now)')):
    summary[lab] = dict(ratio=float(np.mean(a_ / b_)), corr=float(np.corrcoef(a_, b_)[0, 1]),
                        spread_of_difference=float(np.std(a_ - b_, ddof=1)))
    print('GH, %-52s ratio %.2f, correlation across models %.2f, spread of the difference %.1f'
          % (lab + ':', summary[lab]['ratio'], summary[lab]['corr'], summary[lab]['spread_of_difference']))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
o = np.argsort(tl)
for k, c in (('tl', 'C0'), ('tl_data', 'C3'), ('gh_cv', 'C1'), ('star_cv', 'C2')):
    v = S[k][o]
    axs[0].errorbar(np.arange(len(o)), v.mean(1) - v.mean(), yerr=v.std(1, ddof=1), fmt='o', ms=4, color=c,
                    label=names[k] + ' (minus its mean)')
axs[0].set_xlabel('model (sorted by m_eff_GH bootstrap)')
axs[0].set_ylabel('m_eff - mean over models')
axs[0].legend(fontsize=8)
axs[1].errorbar(tl, cv, xerr=S['tl'].std(1, ddof=1), yerr=S['gh_cv'].std(1, ddof=1), fmt='o', ms=4, color='C1',
                label='cross-validation')
axs[1].errorbar(tl, td, xerr=S['tl'].std(1, ddof=1), yerr=S['tl_data'].std(1, ddof=1), fmt='s', ms=4, color='C3',
                label='bootstrap around the data')
lim = [min(tl.min(), cv.min(), td.min()) * 0.95, max(tl.max(), cv.max(), td.max()) * 1.05]
axs[1].plot(lim, lim, 'k--', lw=1)
axs[1].set_xlabel('m_eff_GH, bootstrap around the model (the AIC now)')
axs[1].set_ylabel('m_eff_GH, other scheme')
axs[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(GRID_OUT + 'meff_compare.png', dpi=110)
plt.show()
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in summary.items()}, indent=1))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10)]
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
