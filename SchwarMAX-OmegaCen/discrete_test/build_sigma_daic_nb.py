#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_sigma_daic.ipynb: the AIC temperature sigma_dAIC of the hybrid model
(Thomas & Lipka 2022; the galaxy notebooks' calibration cell 15), from the best models of the Sobol run
(results/grid/<RUN_TAG>/results.jsonl on Drive): each model's library is rebuilt and refitted to the SAME data
realisations (GH maps + their errors x standard normals; a Poisson(1) bootstrap of the stars), and the scatter of the
AIC difference of every pair over the realisations is sigma_dAIC; the temperature is its mean over the pairs.

Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_nb.py does.
    python build_sigma_daic_nb.py [--out SchwarMAX_OmegaCen_sigma_daic.ipynb]
CPU smoke test: python test_sigma_daic_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_sigma_daic.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the AIC temperature $\sigma_{\Delta\rm AIC}$

The posterior uses $\ln L = -{\rm AIC}/(2S^2)$ with the temperature $S^2 = \sigma_{\Delta\rm AIC}$, the scatter of
the AIC difference between two good models over data realisations (Thomas & Lipka 2022; the galaxy notebooks,
cell 15: mean over the pairs of the best models). Here:

- **Models:** the `N_TOP` best of the Sobol run (`results/grid/<RUN_TAG>/results.jsonl` on Drive), each at its best λ.
  Each library is rebuilt with the grid's settings.
- **Realisations** (`N_CAL`, the same for every model, so every pair is matched):
  - the GH maps perturbed by their errors × standard normals;
  - a Poisson(1) bootstrap of the 2431 stars.
  Each model is refitted to every realisation in one batch (`nnls_star.solve_logsplit_realisations`). The 2-D and
  3-D density targets are not perturbed: they are the MGE, the same for every model.
- **AIC of a realisation:** χ²_kin − 2 ln L_star + 2(m_eff_kin + m_eff_star), with m_eff from the grid (fixed per
  model, so it cancels in the scatter).
- **Output:** σ_AIC per model; σ_ΔAIC and the correlation ρ for every pair, split into the GH and star parts; the
  temperature (mean pairwise σ_ΔAIC). Saved to `results/grid/<RUN_TAG>/sigma_daic.json`.
- **Check:** realisation 0 is the data itself. It reproduces the grid's χ²_kin and ln L_star up to the library
  jitter of a rebuild (chaotic orbits; ~10 in AIC so far).

Time on the L4: about 20 s per model after the compilation (an estimate). **Paste back the printed summary.**

**Files on Drive:** re-upload `nnls_star.py` and `model.py`; the grid's `results/grid/sobol_v1/` must be there (it
is, if the grid ran in this Drive folder).'''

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
from nnls_star import cv_folds, meff_draws, solve_logsplit_realisations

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

CELL5 = '''# 1. The best models of the grid, and the realisations'''

CELL6 = '''RUN_TAG = 'sobol_v1'
N_TOP = 8                 # the best models -> N_TOP (N_TOP - 1) / 2 pairs
N_CAL = 32                # realisations: each sigma is known to +-1/sqrt(2 (N_CAL - 1)) = +-13%
SEED = 20261106
N_MAIN, N_TAIL = 5000, 500
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=3, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LOG10_LAMBDA_REF = 2.0
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')

GRID_OUT = WS + 'results/grid/%s/' % RUN_TAG
res = [json.loads(l) for l in open(GRID_OUT + 'results.jsonl') if l.strip()]
top = sorted(res, key=lambda x: x['AIC_best'])[:N_TOP]
k_best = lambda x: x['log10_lambdas'].index(x['log10_lambda_best'])            # noqa: E731
print('%d grid models; the %d best:' % (len(res), N_TOP))
for x in top:
    print('   #%4d AIC %.1f (log10 lambda %g) | ' % (x['index'], x['AIC_best'], x['log10_lambda_best'])
          + ', '.join('%s %.4g' % (k, x['theta'][k]) for k in PARAMS))

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, **FAST)
rng = np.random.default_rng(SEED)
NH = np.concatenate([np.zeros((1, 4, N_KIN)), rng.standard_normal((N_CAL, 4, N_KIN))]).astype(np.float32)
MU = np.concatenate([np.ones((1, N_STAR)), rng.poisson(1.0, (N_CAL, N_STAR))]).astype(np.float32)
EPS = jnp.asarray(eps_star, jnp.float32)


@jax.jit
def refit(lib, log10_lam, nh, mu):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return solve_logsplit_realisations(
        lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
        lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
        A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3], nh, mu, lib['weights'][0],
        lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
        precision=FAST['solve_precision'])'''

CELL7 = '''# 2. Rebuild and refit each model'''

CELL8 = '''CAL = []
t_all = time.time()
for x in top:
    t0 = time.time()
    th = {k: jnp.float32(x['theta'][k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    lib = stages['pass2'](th, stages['pass1'](th))
    N_GH_ROWS = int((np.asarray(lib['e_h']) < 1e9).sum())          # fitted GH rows (for the Gaussian floor)
    kb = k_best(x)
    r = jax.block_until_ready(refit(lib, jnp.float32(x['log10_lambda_best']), jnp.asarray(NH), jnp.asarray(MU)))
    c2, ll = np.asarray(r['chi2_kin'], float), np.asarray(r['lnL_star'], float)
    me = x['m_eff_kin'][kb] + x['m_eff_star'][kb]
    CAL.append(dict(index=x['index'], theta=x['theta'], log10_lambda=x['log10_lambda_best'], m_eff=me,
                    chi2_kin=c2.tolist(), lnL_star=ll.tolist(), aic=(c2 - 2 * ll + 2 * me).tolist(),
                    grid_chi2_kin=x['chi2_kin'][kb], grid_lnL_star=x['lnL_star'][kb], grid_AIC=x['AIC_best']))
    print('#%4d: %.0f s | realisation 0 vs the grid: chi2_kin %+.2f, -2 lnL_star %+.2f | over %d realisations: '
          'sigma(chi2_kin) %.1f, sigma(-2 lnL_star) %.1f'
          % (x['index'], time.time() - t0, c2[0] - x['chi2_kin'][kb], -2 * (ll[0] - x['lnL_star'][kb]), N_CAL,
             c2[1:].std(ddof=1), (2 * ll[1:]).std(ddof=1)), flush=True)
    del lib
print('%d models in %.0f s' % (len(CAL), time.time() - t_all))'''

CELL9 = '''# 3. $\\sigma_{\\rm AIC}$, $\\sigma_{\\Delta\\rm AIC}$ and the temperature'''

CELL10 = '''def _norm(th):
    \"\"\"Parameters on the design's scale (log for the masses and a_rem), for the pair separations.\"\"\"
    return np.array([np.log10(th['M_bh']), th['ML'] / meta['truth_params']['ML'], np.log10(th['M_rem']),
                     np.log10(th['a_rem']), th['inc_deg'] / 30.0])


A = np.array([c['aic'] for c in CAL])[:, 1:]                   # (N_TOP, N_CAL) realisations only
C2 = np.array([c['chi2_kin'] for c in CAL])[:, 1:]
L2 = -2 * np.array([c['lnL_star'] for c in CAL])[:, 1:]
sig_aic = A.std(axis=1, ddof=1)
print('sigma_AIC of each model over %d realisations: %s' % (N_CAL, np.round(sig_aic, 1)))
print('   of which sigma(chi2_kin) %s; sigma(-2 lnL_star) %s' % (np.round(C2.std(1, ddof=1), 1), np.round(L2.std(1, ddof=1), 1)))
print('\\n   pair        sep   dAIC(grid)  sigma_dAIC    rho   [GH part, star part]')
PAIRS = []
for i in range(len(CAL)):
    for j in range(i + 1, len(CAL)):
        dA = A[i] - A[j]
        sd = dA.std(ddof=1)
        rho = np.corrcoef(A[i], A[j])[0, 1]
        sep = float(np.linalg.norm(_norm(CAL[i]['theta']) - _norm(CAL[j]['theta'])))
        PAIRS.append(dict(i=CAL[i]['index'], j=CAL[j]['index'], sep=sep, dAIC=CAL[i]['grid_AIC'] - CAL[j]['grid_AIC'],
                          sigma_dAIC=sd, rho=rho, sigma_gh=(C2[i] - C2[j]).std(ddof=1),
                          sigma_star=(L2[i] - L2[j]).std(ddof=1)))
        p_ = PAIRS[-1]
        print('   %4d-%-4d %6.2f %10.1f %11.1f %7.3f   [%.1f, %.1f]'
              % (p_['i'], p_['j'], sep, p_['dAIC'], sd, rho, p_['sigma_gh'], p_['sigma_star']))
sd = np.array([p_['sigma_dAIC'] for p_ in PAIRS])
S2 = float(sd.mean())
print('\\nTEMPERATURE S2 = mean pairwise sigma_dAIC = %.2f (median %.2f, range %.2f-%.2f over %d pairs; each +-%.0f%%)'
      % (S2, np.median(sd), sd.min(), sd.max(), len(sd), 100 / np.sqrt(2 * (N_CAL - 1))))
print('   for comparison: the single-model Gaussian floor sqrt(2 N_kin) = %.1f (N_kin = %d fitted GH rows)'
      % (np.sqrt(2.0 * N_GH_ROWS), N_GH_ROWS))
json.dump(dict(run_tag=RUN_TAG, n_top=N_TOP, n_cal=N_CAL, seed=SEED, models=CAL, pairs=PAIRS, S2=S2,
               n_gh_rows=N_GH_ROWS,
               sigma_aic=sig_aic.tolist()), open(GRID_OUT + 'sigma_daic.json', 'w'))
print('saved', GRID_OUT + 'sigma_daic.json')'''

CELL11 = '''# Summary (paste this back)'''

CELL12 = '''print(json.dumps(dict(S2=round(S2, 2), S2_median=round(float(np.median(sd)), 2), n_pairs=len(sd),
                      gaussian_floor=round(float(np.sqrt(2.0 * N_GH_ROWS)), 1), n_gh_rows=N_GH_ROWS,
                      sigma_aic=[round(float(v), 1) for v in sig_aic],
                      pairs=[{k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in p_.items()}
                             for p_ in PAIRS],
                      check_realisation0=[dict(index=c['index'], dchi2=round(c['chi2_kin'][0] - c['grid_chi2_kin'], 2),
                                               dm2lnL=round(-2 * (c['lnL_star'][0] - c['grid_lnL_star']), 2)) for c in CAL]),
                 indent=1))'''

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
