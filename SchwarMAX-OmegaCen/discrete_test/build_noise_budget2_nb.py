#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_noise_budget2.ipynb (2026-11-23): the follow-up of noise_v1 with enough
samples to compare the library variants (noise_v1 had one twin pair per point and 3 IC sets).
Variants: 'old' (al_v1's ICs); 'c99' and 'c90' (the new IC generator, Jeans tracer taper + Jeans-sampled tail orbits,
with the speed cap at 0.99 or 0.9 v_esc); 'c99_2x' and 'c90_2x' (the same with 10000 + 1000 orbits).
For each variant:
  - the temperature at 4 anchors (the truth and 3 of al_v1's best models), each with 2 near-twins (M_bh x 1.001 and
    x 0.999): 8 twin pairs, refitted to 32 data realisations, by component (GH; stars 0-2", 2-5", 5-10"; total);
  - the no-BH version of each anchor (the variance-to-mean check T and the BH signal at fixed other parameters);
  - the library noise: al_v1's 8 best models (by its emulator) with 3 IC sets, each set's common offset removed (as
    the al notebook's section 5), by component; and the fit quality (their mean AIC);
  - the time per library.
lambda: chosen per model and variant by the AIC among LAMBDA_CHOICE at IC set 0, then kept for its twins, its no-BH
version and its other IC sets. Resumable (noise_budget2.jsonl).
    python build_noise_budget2_nb.py [--out SchwarMAX_OmegaCen_noise_budget2.ipynb]
CPU smoke test: python test_noise_budget2_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_noise_budget2.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: the noise budget, part 2 — enough samples to decide

noise_v1 (devlog 2026-11-23) suggested that twice the orbits lowers the near-twin floor $S^2$ (5.9 and 5.7 against
8.7 and 9.7), and that the new IC generator raises the BH signal at fixed other parameters but may be noisier (a twin
step of −44 at the truth; library noise 16–19 against 7–8 over 3 IC sets). It had one twin pair per point and 3 IC
sets, so its noise estimates were uncertain by ~13% and ~50%. This notebook measures them with the al notebook's
design, for five variants:

- `old`: al_v1's ICs (cap 0.9 $v_{\rm esc}$, the MGE tracer, tail orbits shot at 0.3–0.9 $v_{\rm esc}$);
- `c99`, `c90`: the new generator (the Jeans tracer with a cusp near the BH, the tail orbits sampled the same way) with
  the cap at 0.99 or 0.9 $v_{\rm esc}$. The cap tests a guess: the ~150 orbits at 0.99 $v_{\rm esc}$ are barely bound,
  so a tiny change of the potential could move their far-out light a lot;
- `c99_2x`, `c90_2x`: the same with 10000 + 1000 orbits.

Measured for each:

- **The temperature:** 4 anchors (the truth and 3 of al_v1's best models) × 2 near-twins ($M_\bullet$ × 1.001 and
  × 0.999) = 8 twin pairs, each refitted to 32 data realisations, by component (GH; stars in 0–2″, 2–5″, 5–10″);
- **The no-BH version of each anchor:** the BH signal at fixed other parameters and the variance-to-mean check T;
- **The library noise:** al_v1's 8 best models with 3 IC sets, each set's common offset removed; and their mean AIC
  (the fit quality);
- **The time** per library.

**Time on the L4** (an estimate from noise_v1's 15 s and 27 s per library): 185 libraries, 15 compiles, the refits
and the λ choice: ~1.5–2 h. Resumable. **Files on Drive:** nothing new since noise_v1. **Paste back** the printed
comparison and the figure.'''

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

CELL3 = '''# Data and the sky rings (as noise_v1)'''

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
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
_R_as = np.hypot(star_inputs['XY'][:, 0], star_inputs['XY'][:, 1]) / (meta['distance_kpc'] / 206264.80624709636)
RING_IDX = np.clip(np.searchsorted([r[1] for r in RINGS], _R_as, side='right'), 0, len(RINGS) - 1)
RMASK = jnp.asarray(np.stack([RING_IDX == j for j in range(len(RINGS))]).astype(np.float32))      # (n_ring, n_star)
print('%d LOS + %d PM bins outside %.0f", %d discrete stars; stars per ring %s: %s'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, [('%g-%g' % r) for r in RINGS],
         np.bincount(RING_IDX, minlength=len(RINGS)).tolist()))'''

CELL5 = '''# 1. Settings, the variants and the component split (edit the first block)'''

CELL6 = '''RUN_TAG = 'noise_v2'
OUT = WS + 'results/grid/%s/' % RUN_TAG
os.makedirs(OUT, exist_ok=True)
OLD_IC = dict(v_max_frac=0.9, tail_mode='shoot', ic_taper=None)                          # al_v1's
TAPER = dict(gamma_in=1.5, rb_factor=0.5)
VARIANTS = dict(old=dict(ic=OLD_IC, n_main=5000, n_tail=500),
                c99=dict(ic=dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=TAPER), n_main=5000, n_tail=500),
                c90=dict(ic=dict(v_max_frac=0.9, tail_mode='jeans', ic_taper=TAPER), n_main=5000, n_tail=500),
                c99_2x=dict(ic=dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=TAPER), n_main=10000, n_tail=1000),
                c90_2x=dict(ic=dict(v_max_frac=0.9, tail_mode='jeans', ic_taper=TAPER), n_main=10000, n_tail=1000))
# al_v1's 8 best models by its final emulator (noise averaged), and the truth
MODELS = dict(truth=p_true,
              m672=dict(M_bh=16575.49061800093, ML=8.794846668508042, M_rem=467925.72124780243, a_rem=0.0034634779765433973, inc_deg=121.74443911667913),
              m576=dict(M_bh=14172.820572168745, ML=8.846837012703237, M_rem=491976.4451009829, a_rem=0.0034872198115829503, inc_deg=124.11622744984925),
              m709=dict(M_bh=8503.91535226143, ML=9.929882683975753, M_rem=287395.10321090976, a_rem=0.002514813999498734, inc_deg=123.98585148528218),
              m583=dict(M_bh=8760.500643028241, ML=9.332753483046506, M_rem=364976.66210344166, a_rem=0.0028264672884058695, inc_deg=125.98490445967764),
              m707=dict(M_bh=15012.417263248812, ML=8.936012335007197, M_rem=476230.1912695205, a_rem=0.0035449496971126375, inc_deg=123.96771237067878),
              m545=dict(M_bh=21631.720405887754, ML=8.412774590583693, M_rem=615667.6523335213, a_rem=0.004182897019197881, inc_deg=123.90553015563637),
              m741=dict(M_bh=15342.527051372565, ML=8.583251605913091, M_rem=535278.5552936712, a_rem=0.003677317439191964, inc_deg=120.32271934393793),
              m537=dict(M_bh=28500.41965417555, ML=9.114515981792842, M_rem=447671.10299391794, a_rem=0.003776871864798017, inc_deg=117.26964964997023))
ANCHORS = ('truth', 'm672', 'm709', 'm545')                 # the temperature: 2 twins and the no-BH version of each
NOISE_MODELS = ('m672', 'm576', 'm709', 'm583', 'm707', 'm545', 'm741', 'm537')    # the library noise: 3 IC sets each
TWINS = (1.001, 0.999)
NO_BH = 1e2
IC_SETS = (0, 1, 2)
LAMBDA_CHOICE = (1.5, 2.0, 2.5)        # lambda chosen by the AIC among these at IC set 0 (al_v1's best models: 1.5-2)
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
    # IC set k: k = 0 with 5000 main orbits = the dict's (every run so far); otherwise new positions
    # (seed 20261022 + 1000 k), velocity draws (+1) and tail orbits (20261028 + 1000 k)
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
    # the pipeline's solve (solve_logsplit_aic_boot) and the AIC split (the split-AIC notebook's)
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


print('variants %s; anchors %s (twins x %s, no BH %g); noise models %s x IC sets %s; lambda among %s'
      % (list(VARIANTS), ANCHORS, TWINS, NO_BH, NOISE_MODELS, IC_SETS, LAMBDA_CHOICE))'''

CELL7 = '''# 2. Run (resumable)

Per variant and IC set: compile once. With IC set 0: every model (λ by the AIC), and at the anchors their twins and
no-BH versions with the refits. With IC sets 1 and 2: the noise models only, at their λ.'''

CELL8 = '''_fr = OUT + 'noise_budget2.jsonl'
ROWS = [json.loads(l) for l in open(_fr) if l.strip()] if os.path.isfile(_fr) else []
_key = lambda r: (r['variant'], r['model'], r['label'], r['ic_set'])                         # noqa: E731
DONE = {_key(r) for r in ROWS}


def lam_of(variant, model):
    return next(r['lam'] for r in ROWS if r['variant'] == variant and r['model'] == model and r['label'] == 'ref'
                and r['ic_set'] == 0)


jobs = []
for vname in VARIANTS:
    for k in IC_SETS:
        for mname, p in MODELS.items():
            labels = []
            if k == 0 and (mname in ANCHORS or mname in NOISE_MODELS):
                labels.append(('ref', p))
            if k > 0 and mname in NOISE_MODELS:
                labels.append(('ref', p))
            if k == 0 and mname in ANCHORS:
                labels += [('twin_%g' % t, dict(p, M_bh=p['M_bh'] * t)) for t in TWINS] + [('nobh', dict(p, M_bh=NO_BH))]
            for lab, th in labels:
                if (vname, mname, lab, k) not in DONE:
                    jobs.append((vname, k, mname, lab, th))
bar = tqdm(total=len(jobs), desc='libraries', unit='lib')
cur = None
for vname, k, mname, lab, th in jobs:
    if cur != (vname, k):
        stg = None
        stg = stages_of(VARIANTS[vname], k)
        cur = (vname, k)
    t0 = time.time()
    thj = theta_of(th)
    lib = jax.block_until_ready(stg['pass2'](thj, stg['pass1'](thj)))
    sec_build = time.time() - t0
    t0 = time.time()
    if lab == 'ref' and k == 0:
        aics = [float(components(lib, jnp.float32(l))['AIC']) for l in LAMBDA_CHOICE]
        lam = LAMBDA_CHOICE[int(np.argmin(aics))]
    else:
        aics, lam = None, lam_of(vname, mname)
    c = comp_row(jax.block_until_ready(components(lib, jnp.float32(lam))))
    row = dict(variant=vname, model=mname, label=lab, ic_set=k, theta=th, lam=lam, aic_lambdas=aics, comp=c,
               n_col=int(lib['aF'].shape[0]), sec_build=sec_build)
    if k == 0 and mname in ANCHORS:                          # the refits for the temperature and the no-BH check
        c2, lr = (np.asarray(v, float) for v in jax.block_until_ready(refit_rings(lib, jnp.float32(lam))))
        row.update(real_chi2=c2.tolist(), real_lnL_ring=lr.tolist())
    row['sec_solve'] = time.time() - t0
    ROWS.append(row)
    DONE.add(_key(row))
    with open(_fr, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    del lib
    bar.update(1)
    bar.set_postfix(variant=vname, ic=k, model=mname, lib=lab, s='%.0f' % sec_build)
bar.close()
print('%d rows in %s' % (len(ROWS), _fr))'''

CELL9 = '''# 3. The comparison (paste this back)'''

CELL10 = '''import matplotlib.pyplot as plt

fmt = lambda v: '[' + ' '.join('%6.1f' % x for x in v) + ']'                         # noqa: E731
SUM = {}


def get(v, m, lab, k=0):
    return next((r for r in ROWS if r['variant'] == v and r['model'] == m and r['label'] == lab and r['ic_set'] == k), None)


print('components: %s' % NAMES)
for vname in VARIANTS:
    if not any(r['variant'] == vname for r in ROWS):
        continue
    s = dict(twin=[], twin_d=[], nobh=[], T=[])
    for a in ANCHORS:
        ref = get(vname, a, 'ref')
        if ref is None or 'real_chi2' not in ref:
            continue
        b0, r0 = base_comps(ref['comp']), real_comps(ref)
        sig_tw = []
        for t in TWINS:
            tw = get(vname, a, 'twin_%g' % t)
            if tw is None:
                continue
            sg = (real_comps(tw) - r0).std(0, ddof=1)
            s['twin'].append(sg.tolist())
            s['twin_d'].append((base_comps(tw['comp']) - b0).tolist())
            sig_tw.append(sg[-1])
        nb = get(vname, a, 'nobh')
        if nb is not None:
            dl = base_comps(nb['comp']) - b0
            sg = (real_comps(nb) - r0).std(0, ddof=1)
            s['nobh'].append(dict(anchor=a, d=dl.tolist(), sigma=sg.tolist()))
            if sig_tw:
                s['T'].append(float((sg[-1] ** 2 - np.mean(np.square(sig_tw))) / (4 * max(abs(dl[-1]), 1e-9))))
    # the library noise: noise models x IC sets, each set's common offset removed (as the al notebook)
    sets = [k for k in IC_SETS if all(get(vname, m, 'ref', k) is not None for m in NOISE_MODELS)]
    if len(sets) >= 2:
        X = np.array([[base_comps(get(vname, m, 'ref', k)['comp']) for m in NOISE_MODELS] for k in sets])   # (n_set, n_mod, n_comp)
        res = X - X.mean(1, keepdims=True)
        M = len(NOISE_MODELS)
        s['lib'] = np.sqrt(res.var(0, ddof=1).mean(0) / (1 - 1.0 / M)).tolist()
        s['lib_per_model'] = np.sqrt(res[:, :, -1].var(0, ddof=1) / (1 - 1.0 / M)).tolist()
        s['offsets'] = (X[:, :, -1].mean(1) - X[0, :, -1].mean()).tolist()
        s['mean_aic'] = float(X[:, :, -1].mean())
        rk = lambda a: np.argsort(np.argsort(a))                                                  # noqa: E731
        s['rank_corr'] = [float(np.corrcoef(rk(X[0, :, -1]), rk(X[j, :, -1]))[0, 1]) for j in range(1, len(sets))]
    s['sec'] = float(np.median([r['sec_build'] for r in ROWS if r['variant'] == vname]))
    s['lam'] = sorted({r['lam'] for r in ROWS if r['variant'] == vname and r['label'] == 'ref'})
    SUM[vname] = s
    tw = np.array(s['twin']) if s['twin'] else np.zeros((0, len(NAMES)))
    print('\\n==== %s (%.0f s per library; lambda %s)' % (vname, s['sec'], s['lam']))
    if len(tw):
        print('   twin sigma, mean over %d pairs %s (total: min %.1f, max %.1f; SE of the mean %.1f)'
              % (len(tw), fmt(tw.mean(0)), tw[:, -1].min(), tw[:, -1].max(), tw[:, -1].std(ddof=1) / np.sqrt(len(tw))))
        print('   twin steps dAIC (total) %s' % np.round(np.array(s['twin_d'])[:, -1], 1).tolist())
    for o in s['nobh']:
        print('   no BH at %-5s dAIC %s  sigma %s' % (o['anchor'], fmt(o['d']), fmt(o['sigma'])))
    if s['T']:
        print('   variance-to-mean T on the no-BH pairs %s' % np.round(s['T'], 2).tolist())
    if 'lib' in s:
        print('   library noise over %d IC sets x %d models %s; per model (total) %s; set offsets %s; rank correlation %s; '
              'mean AIC %.1f' % (len(sets), M, fmt(s['lib']), np.round(s['lib_per_model'], 1).tolist(),
                                 np.round(s['offsets'], 1).tolist(), np.round(s['rank_corr'], 2).tolist(), s['mean_aic']))
print('\\nTHE COMPARISON (total AIC):')
for vname, s in SUM.items():
    tw = np.array(s['twin'])[:, -1] if s['twin'] else np.array([np.nan])
    S2 = float(np.mean(tw))
    nb = np.array([o['d'][-1] for o in s['nobh']]) if s['nobh'] else np.array([np.nan])
    print('   %-7s S2 %.1f +- %.1f | library noise %s | no BH %+.0f (%.1f S2) | mean AIC %s | %.0f s per library'
          % (vname, S2, np.std(tw, ddof=1) / np.sqrt(len(tw)) if len(tw) > 1 else np.nan,
             '%.1f' % s['lib'][-1] if 'lib' in s else '-', np.mean(nb), np.mean(nb) / S2,
             '%.1f' % s['mean_aic'] if 'mean_aic' in s else '-', s['sec']))
json.dump(dict(names=NAMES, summary=SUM), open(OUT + 'noise_budget2_summary.json', 'w'), indent=1)

COL = dict(zip(VARIANTS, ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4')))
MRK = dict(zip(VARIANTS, ('o', 's', '^', 'D', 'v')))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for j, (vname, s) in enumerate(SUM.items()):
    if s['twin']:
        y = np.array(s['twin'])[:, -1]
        ax[0].scatter(np.full(len(y), j) + np.linspace(-0.15, 0.15, len(y)), y, color=COL[vname], marker=MRK[vname], s=40)
        ax[0].plot([j - 0.3, j + 0.3], [y.mean()] * 2, color=COL[vname], lw=2)
    if 'lib' in s:
        y = np.array(s['lib_per_model'])
        ax[1].scatter(np.full(len(y), j) + np.linspace(-0.15, 0.15, len(y)), y, color=COL[vname], marker=MRK[vname], s=40)
        ax[1].plot([j - 0.3, j + 0.3], [s['lib'][-1]] * 2, color=COL[vname], lw=2)
for a, t in zip(ax, ('near-twin sigma (total AIC), 8 pairs; line = mean = S2',
                     'library noise per model (3 IC sets, offsets removed); line = pooled')):
    a.set_xticks(range(len(SUM)))
    a.set_xticklabels(list(SUM))
    a.set_title(t, fontsize=10)
    a.set_ylim(bottom=0)
ax[0].set_ylabel('AIC')
fig.tight_layout()
fig.savefig(OUT + 'noise_budget2.png', dpi=100)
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
