#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_noise_budget.ipynb (2026-11-23): what sets the model's sigma_dAIC, and
does the new initial-condition generator help? At two parameter points (the truth; al_v1's best model by the emulator),
for each library variant:
  - 'old': the ICs of al_v1 (Jeans speeds capped at 0.9 v_esc, MGE tracer, tail ICs shot at 0.3-0.9 v_esc);
  - 'new': the new generator (make_cluster_hybrid_aic: v_max_frac 0.99, tail_mode 'jeans', ic_taper gamma 1.5,
    rb_factor 0.5; devlog 2026-11-23);
  - 'new_2x': the new generator with twice the orbits (10000 + 1000);
  - 'new_notwin': the 'new' libraries without the counter-rotating twin columns (no extra integration);
it measures, split by component (GH maps; stars in 0-2", 2-5", 5-10"; total):
  A. the near-twin floor (M_bh x 1.001): the scatter over 32 data realisations of the refitted AIC difference = S2;
  B. the library noise: the reference model with 3 IC sets (positions, velocity draws, tail orbits);
  C. the BH signal at fixed other parameters: M_bh 1e2, 1e3, 3e3, 1e5 against the reference, each pair's scatter;
  D. the time per library.
Resumable (noise_budget.jsonl, one row per library and variant). The pipeline's solver settings are al_v1's.
    python build_noise_budget_nb.py [--out SchwarMAX_OmegaCen_noise_budget.ipynb]
CPU smoke test: python test_noise_budget_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_noise_budget.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the noise budget of $\sigma_{\Delta\rm AIC}$, and the new initial conditions

What sets the model's own scatter, and does the new IC generator (devlog 2026-11-23) help? Four library variants at
two parameter points (the truth; al_v1's best model by the emulator):

- `old`: al_v1's ICs (Jeans speeds capped at 0.9 $v_{\rm esc}$ with the MGE light as the tracer; tail orbits shot at
  0.3–0.9 $v_{\rm esc}$). With the BH, 49% of the main orbits starting inside 1″ were drawn above $v_{\rm esc}$.
- `new`: the new generator. Isotropic Jeans speeds with a tracer cusp near the BH ($\nu_{\rm MGE}(1+(r_b/r)^{1.5})$,
  $r_b = 0.5\,GM_\bullet/\sigma_0^2$), the tail orbits sampled the same way, the cap at 0.99 $v_{\rm esc}$. At the truth
  11% of the main orbits inside 1″ reach the cap, and $\sigma$ is 0.85–0.95 of the mock's from 0.1″ to 40″.
- `new_2x`: the new generator with 10000 + 1000 orbits.
- `new_notwin`: the `new` libraries without the counter-rotating twin columns (no extra integration).

Measured for each, by component (GH maps; stars in 0–2″, 2–5″, 5–10″; total):

- **A, the near-twin floor** ($M_\bullet \times 1.001$): the scatter over 32 data realisations of the refitted AIC
  difference, i.e. $S^2$;
- **B, the library noise:** the reference model with 3 IC sets;
- **C, the BH signal at fixed other parameters:** $M_\bullet$ = 1e2, 1e3, 3e3, 1e5 against the reference, with each
  pair's scatter;
- **D, the time** per library.

**Time on the L4** (an estimate): 48 library builds (~20 s each, ~40 s for `new_2x`), 9 compiles (~70 s), refits:
~45–60 min. Resumable. **Files on Drive:** re-upload `model.py`, `model_cluster.py` and `model_cluster_hybrid.py`
(changed 2026-11-23). **Paste back** the printed summary and the figure.'''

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
from tqdm.auto import tqdm

import model as _m
_need = ('cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed2', 'cluster_hybrid_sigma',
         'cluster_hybrid_meff_boot', 'cluster_hybrid_aic_precision', 'cluster_hybrid_ic_jeans', 'cluster_hybrid_ic_taper')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster.py and model_cluster_hybrid.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail, sample_cluster_ic_positions
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import (cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_realisations,
                       ln_p_star)

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
'''

CELL3 = '''# Data (as in the al notebook) and the sky rings'''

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
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))      # arcsec: the rings of the split (and of the bootstrap's weights)
_R_as = np.hypot(star_inputs['XY'][:, 0], star_inputs['XY'][:, 1]) / (meta['distance_kpc'] / 206264.80624709636)
RING_IDX = np.clip(np.searchsorted([r[1] for r in RINGS], _R_as, side='right'), 0, len(RINGS) - 1)
RMASK = jnp.asarray(np.stack([RING_IDX == j for j in range(len(RINGS))]).astype(np.float32))      # (n_ring, n_star)
print('%d LOS + %d PM bins outside %.0f", %d discrete stars; stars per ring %s: %s'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, [('%g-%g' % r) for r in RINGS],
         np.bincount(RING_IDX, minlength=len(RINGS)).tolist()))'''

CELL5 = '''# 1. Settings, the variants and the component split (edit the first block)'''

CELL6 = '''RUN_TAG = 'noise_v1'
OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
OLD_IC = dict(v_max_frac=0.9, tail_mode='shoot', ic_taper=None)                          # al_v1's
NEW_IC = dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=dict(gamma_in=1.5, rb_factor=0.5))
VARIANTS = dict(old=dict(ic=OLD_IC, n_main=5000, n_tail=500),
                new=dict(ic=NEW_IC, n_main=5000, n_tail=500),
                new_2x=dict(ic=NEW_IC, n_main=10000, n_tail=1000))
NOTWIN_OF = 'new'                      # 'new_notwin' = this variant's libraries without the twin columns
POINTS = dict(truth=p_true,
              best=dict(M_bh=16575.49061800093, ML=8.794846668508042, M_rem=467925.72124780243,
                        a_rem=0.0034634779765433973, inc_deg=121.74443911667913))     # al_v1 #672 (emulator's best)
BH_GRID = (1e2, 1e3, 3e3, 1e5)
TWIN = 1.001
IC_SETS = (0, 1, 2)
LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
LOG10_LAMBDA_REF = 2.0
N_DRAW_STAR, BOOT_SEED = 20, 20261120
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
# ---------------------------------------------------------------------------------------------------------------------

EPS, NOISE = jnp.asarray(eps_star, jnp.float32), jnp.asarray(noise_h, jnp.float32)
_has_los = star_inputs['ivar'][0, :, 2] > 0
_p, _c, _r = _ring_density(star_inputs['XY'] / (meta['distance_kpc'] / 206264.80624709636), star_inputs['v'],
                           _has_los, RINGS)
P_RING, CENTRE, RING_OF = jnp.asarray(_p, jnp.float32), jnp.asarray(_c), jnp.asarray(_r, jnp.int32)
BOOT_KEY = jax.random.PRNGKey(BOOT_SEED)
NH_SEED, N_CAL = 20261106, 32                       # the realisations of the sigma_dAIC notebooks
_rng = np.random.default_rng(NH_SEED)
NH = jnp.asarray(np.concatenate([np.zeros((1, 4, N_KIN)), _rng.standard_normal((N_CAL, 4, N_KIN))]), jnp.float32)
MU = jnp.asarray(np.concatenate([np.ones((1, N_STAR)), _rng.poisson(1.0, (N_CAL, N_STAR))]), jnp.float32)


def ics(n_main, n_tail, k):
    # IC set k of a library with n_main + n_tail orbits: k = 0 with 5000 main orbits = the dict's (every run so far);
    # otherwise new positions (seed 20261022 + 1000 k), velocity draws (+1) and tail orbits (20261028 + 1000 k)
    n_real = d['ic_normal'].shape[1]
    if k == 0 and n_main <= d['w0_pos'].shape[0]:
        dd = dict(d, w0_pos=d['w0_pos'][:n_main], ic_normal=d['ic_normal'][:n_main])
    else:
        pos = sample_cluster_ic_positions(d['mge_L'], d['mge_S'], d['mge_P'], d['mge_Q'], n_main, seed=20261022 + 1000 * k)
        nrm = np.random.default_rng(20261022 + 1000 * k + 1).standard_normal((n_main, n_real, 6))
        dd = dict(d, w0_pos=pos, ic_normal=nrm)
    return dd, sample_cluster_ic_tail(n_tail, n_real=n_real, seed=20261028 + 1000 * k)


def stages_of(v, k):
    dd, tl = ics(v['n_main'], v['n_tail'], k)
    return make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tl, fold, fold_mu, noise_h, eps_star, meta['nLOS'],
                                   meta['nPM'], return_stages=True, meff_star='boot_centred', star_rings=RINGS,
                                   n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED, aic_precision='highest',
                                   **v['ic'], **FAST)[1]


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@jax.jit
def components(lib, log10_lam):
    # the pipeline's solve (solve_logsplit_aic_boot) and the AIC split: chi2_kin and m_eff_kin (Thomas & Lipka), and
    # per ring the stars' sum ln P_k and the bootstrap's m_eff restricted to the ring (the split-AIC notebook's)
    A_st, M_st = lib['aF'].T, lib['mF'].T
    out = solve_logsplit_aic_boot(*lib_args(lib), NOISE, lib['weights'][0], A_st, P_RING, CENTRE, RING_OF, BOOT_KEY,
                                  lambda_reg=10.0 ** log10_lam, n_outer=FAST['n_outer'], n_inner=FAST['n_inner'],
                                  n_outer_b=FAST['n_outer_b'], n_inner_b=FAST['n_inner_b'], linsolve=FAST['linsolve'],
                                  precision=FAST['solve_precision'], n_rings=len(RINGS), n_draw=N_DRAW_STAR)
    with jax.default_matmul_precision('highest'):
        t = aic_terms_boot(out, NOISE, [lib['A_h%d' % k] for k in (1, 2, 3, 4)], lib['gamma_kin'], lib['e_h'],
                           lib['y_h'], A_st, M_st, EPS)
        lp = ln_p_star(out['w_fit'], A_st, M_st, EPS)
        lb = ln_p_star(out['w_star_base'], A_st, M_st, EPS)
        ld = ln_p_star(out['w_star_draws'], A_st, M_st, EPS)
    me_k = jnp.mean((out['mu_draws'] - out['omega'][None]) * (ld - lb[None]), axis=0)
    return dict(chi2_kin=t['chi2_kin'], m_eff_kin=t['m_eff_kin'], lnL_star=t['lnL'], m_eff_star=t['m_eff_star'],
                AIC=t['AIC_TL'], lnL_ring=RMASK @ lp, m_eff_ring=RMASK @ me_k)


@jax.jit
def refit_rings(lib, log10_lam):
    # the data fit refitted to every realisation (row 0 = the data): chi2_kin, and per ring sum mu_k ln P_k
    A_st, M_st = lib['aF'].T, lib['mF'].T
    r = solve_logsplit_realisations(*lib_args(lib), NH, MU, lib['weights'][0], lambda_reg=10.0 ** log10_lam,
                                    n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
                                    precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        lp = ln_p_star(r['w'], A_st, M_st, EPS)
    return r['chi2_kin'], (MU * lp) @ RMASK.T


def drop_twins(lib):
    # the library without the counter-rotating twin columns (the second half: [main, tail] then their twins)
    n = lib['aF'].shape[0]
    out = {}
    for k, v in lib.items():
        ax = [a for a, s in enumerate(np.shape(v)) if s == n]
        assert len(ax) <= 1, (k, np.shape(v))
        out[k] = v if not ax else jax.lax.slice_in_dim(v, 0, n // 2, axis=ax[0])
    return out


def theta_of(p):
    th = {k: jnp.float32(p[k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    return th


NAMES = ['GH'] + ['%g-%g"' % r for r in RINGS] + ['total']


def base_comps(c):
    ring = -2 * np.asarray(c['lnL_ring']) + 2 * np.asarray(c['m_eff_ring'])
    gh = c['chi2_kin'] + 2 * c['m_eff_kin']
    return np.concatenate([[gh], ring, [gh + ring.sum()]])


def real_comps(row):
    rc2 = np.asarray(row['real_chi2'])[1:]
    rr = -2 * np.asarray(row['real_lnL_ring'])[1:]
    return np.column_stack([rc2, rr, rc2 + rr.sum(1)])


def comp_row(c):
    return {k: (np.asarray(v, float).tolist() if np.ndim(v) else float(v)) for k, v in c.items()}


print('variants %s + %s_notwin; points %s; BH grid %s; IC sets %s' % (list(VARIANTS), NOTWIN_OF, list(POINTS),
                                                                     BH_GRID, IC_SETS))'''

CELL7 = '''# 2. Run (resumable)

Per variant and IC set: compile the pipeline once; at each point the reference library (IC set 0: λ chosen by the AIC
among `LAMBDAS`, then its components and refits), its near-twin and the BH grid; with IC sets 1 and 2 the reference
only. `new_notwin` rows come from the `new` libraries.'''

CELL8 = '''_fr = OUT + 'noise_budget.jsonl'
ROWS = [json.loads(l) for l in open(_fr) if l.strip()] if os.path.isfile(_fr) else []
_key = lambda r: (r['variant'], r['point'], r['label'], r['ic_set'])                         # noqa: E731
DONE = {_key(r) for r in ROWS}


def lam_of(variant, point):
    return next(r['lam'] for r in ROWS if r['variant'] == variant and r['point'] == point and r['label'] == 'ref'
                and r['ic_set'] == 0)


def measure(lib, variant, point, label, k, theta, sec_build, lam=None):
    t0 = time.time()
    if lam is None:                                          # the reference of IC set 0: lambda by the AIC
        aics = [float(components(lib, jnp.float32(l))['AIC']) for l in LAMBDAS]
        lam = LAMBDAS[int(np.argmin(aics))]
    else:
        aics = None
    c = comp_row(jax.block_until_ready(components(lib, jnp.float32(lam))))
    row = dict(variant=variant, point=point, label=label, ic_set=k, theta=theta, lam=lam, aic_lambdas=aics, comp=c,
               n_col=int(lib['aF'].shape[0]), sec_build=sec_build)
    if k == 0:                                               # the refits for A and C
        c2, lr = (np.asarray(v, float) for v in jax.block_until_ready(refit_rings(lib, jnp.float32(lam))))
        row.update(real_chi2=c2.tolist(), real_lnL_ring=lr.tolist())
    row['sec_solve'] = time.time() - t0
    ROWS.append(row)
    DONE.add(_key(row))
    with open(_fr, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    return lam


jobs = []
for vname, v in VARIANTS.items():
    for k in IC_SETS:
        for pname, p in POINTS.items():
            labels = [('ref', p)] + ([('twin', dict(p, M_bh=p['M_bh'] * TWIN))] +
                                     [('mbh_%g' % m, dict(p, M_bh=m)) for m in BH_GRID] if k == 0 else [])
            for lab, th in labels:
                need = [(vname, pname, lab, k)] + ([(vname + '_notwin', pname, lab, k)] if vname == NOTWIN_OF else [])
                if not all(n in DONE for n in need):
                    jobs.append((vname, k, pname, lab, th))
bar = tqdm(total=len(jobs), desc='libraries', unit='lib')
cur = None
for vname, k, pname, lab, th in jobs:
    if cur != (vname, k):
        stg = None
        t0 = time.time()
        stg = stages_of(VARIANTS[vname], k)
        cur = (vname, k)
        print('compiled %s, IC set %d (%.0f s to build the stages; the first library also compiles)' % (vname, k, time.time() - t0), flush=True)
    t0 = time.time()
    thj = theta_of(th)
    lib = jax.block_until_ready(stg['pass2'](thj, stg['pass1'](thj)))
    sec = time.time() - t0
    for var, L_ in ((vname, lib),) + (((vname + '_notwin', drop_twins(lib)),) if vname == NOTWIN_OF else ()):
        if (var, pname, lab, k) in DONE:
            continue
        lam = None if (lab == 'ref' and k == 0) else lam_of(var, pname)
        measure(L_, var, pname, lab, k, th, sec, lam)
    del lib
    bar.update(1)
    bar.set_postfix(variant=vname, ic=k, point=pname, lib=lab, s='%.0f' % sec)
bar.close()
print('%d rows in %s' % (len(ROWS), _fr))'''

CELL9 = '''# 3. The budget (paste this back)'''

CELL10 = '''import matplotlib.pyplot as plt

fmt = lambda v: '[' + ' '.join('%7.1f' % x for x in v) + ']'                         # noqa: E731
VNAMES = list(VARIANTS) + [NOTWIN_OF + '_notwin']
SUMMARY = {}
print('components: %s' % NAMES)
for vname in VNAMES:
    for pname in POINTS:
        R = {r['label']: r for r in ROWS if r['variant'] == vname and r['point'] == pname and r['ic_set'] == 0}
        if 'ref' not in R:
            continue
        ref = R['ref']
        b0, r0 = base_comps(ref['comp']), real_comps(ref)
        s = dict(lam=ref['lam'], n_col=ref['n_col'], sec_build=float(np.median([r['sec_build'] for r in ROWS
                                                                              if r['variant'] == vname])))
        if 'twin' in R:
            s['twin_d'] = (base_comps(R['twin']['comp']) - b0).tolist()
            s['twin_sigma'] = (real_comps(R['twin']) - r0).std(0, ddof=1).tolist()
        icr = [r for r in ROWS if r['variant'] == vname and r['point'] == pname and r['label'] == 'ref']
        if len(icr) > 1:
            X = np.array([base_comps(r['comp']) for r in icr])
            s['ic_sd'] = X.std(0, ddof=1).tolist()
            s['ic_n'] = len(icr)
        s['bh'] = {}
        for m in BH_GRID:
            lab = 'mbh_%g' % m
            if lab in R:
                s['bh'][lab] = dict(d=(base_comps(R[lab]['comp']) - b0).tolist(),
                                    sigma=(real_comps(R[lab]) - r0).std(0, ddof=1).tolist())
        SUMMARY['%s|%s' % (vname, pname)] = s
        print('\\n==== %s at %s (log10 lambda %g; %d columns; %.0f s per library)' % (vname, pname, s['lam'], s['n_col'], s['sec_build']))
        if 'twin_sigma' in s:
            print('   A  near-twin floor sigma %s   (dAIC %s)' % (fmt(s['twin_sigma']), fmt(s['twin_d'])))
        if 'ic_sd' in s:
            print('   B  library noise, sd over %d IC sets %s' % (s['ic_n'], fmt(s['ic_sd'])))
        for lab, o in s['bh'].items():
            print('   C  %-9s dAIC %s' % (lab, fmt(o['d'])))
            print('      %-9s sigma %s' % ('', fmt(o['sigma'])))
print('\\nTHE COMPARISON (total AIC; S2 = the near-twin floor; the BH signal in units of S2):')
for pname in POINTS:
    for vname in VNAMES:
        s = SUMMARY.get('%s|%s' % (vname, pname))
        if s is None or 'twin_sigma' not in s:
            continue
        S2 = s['twin_sigma'][-1]
        sig = ', '.join('%s %+.0f (%.1f S2)' % (lab[4:], o['d'][-1], o['d'][-1] / S2) for lab, o in s['bh'].items())
        print('   %-6s %-11s S2 %.1f (GH %.1f, stars %s) | IC noise %s | BH signal: %s | %.0f s per library'
              % (pname, vname, S2, s['twin_sigma'][0], np.round(s['twin_sigma'][1:4], 1).tolist(),
                 '%.1f' % s['ic_sd'][-1] if 'ic_sd' in s else '-', sig, s['sec_build']))
json.dump(dict(names=NAMES, summary=SUMMARY), open(OUT + 'noise_budget_summary.json', 'w'), indent=1)

COL = dict(old='#2a78d6', new='#eb6834', new_2x='#1baf7a')
COL[NOTWIN_OF + '_notwin'] = '#eda100'
MRK = dict(old='o', new='s', new_2x='^')
MRK[NOTWIN_OF + '_notwin'] = 'D'
fig, ax = plt.subplots(1, len(POINTS), figsize=(6.5 * len(POINTS), 4.6), squeeze=False)
for a, pname in zip(ax[0], POINTS):
    for j, vname in enumerate(VNAMES):
        s = SUMMARY.get('%s|%s' % (vname, pname))
        if s is None:
            continue
        x = [np.log10(POINTS[pname]['M_bh'])] + [np.log10(float(l[4:])) for l in s['bh']]
        y = [0.0] + [o['d'][-1] for o in s['bh'].values()]
        e = [s['twin_sigma'][-1] if 'twin_sigma' in s else 0.0] + [o['sigma'][-1] for o in s['bh'].values()]
        o_ = np.argsort(x)
        a.errorbar(np.array(x)[o_] + 0.03 * (j - 1.5), np.array(y)[o_], yerr=np.array(e)[o_], color=COL[vname],
                   marker=MRK[vname], ms=7, lw=2, capsize=3, label=vname)
    a.axhline(0, color='0.6', lw=1)
    a.set_xlabel('log10 M_bh (other parameters fixed)')
    a.set_ylabel('AIC - AIC(reference)')
    a.set_title('%s: the BH signal, error bars = the pair scatter over 32 realisations' % pname, fontsize=10)
    a.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT + 'noise_budget.png', dpi=100)
plt.show()'''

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
