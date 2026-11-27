#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_split_aic.ipynb: the AIC of the hybrid model split into components
(the GH maps; the stars in sky rings 0-2", 2-5", 5-10"), to test whether M_bh decouples from the rest
(the user's argument of 2026-11-21: the BH acts only inside ~10", so the GH term's response to M_bh is model noise and
its scatter should not set the M_bh uncertainty).
  A. sigma_dAIC by component: models rebuilt and refitted to 32 paired data realisations (as
     SchwarMAX_OmegaCen_sigma_daic.ipynb), for (i) the 8 best hm_v1 models (all pairs), (ii) M_bh varied alone at the
     best model's other parameters, (iii) M_bh varied alone at the truth's other parameters; each M_bh set has a
     near-twin (M_bh x 1.001), whose scatter is the model's own noise.
  B. the component AICs of every hm_v1 model within B_CUT of the minimum (library rebuilt, one solve at its best
     lambda; the star term and its bootstrap m_eff split by ring).
  C. the factorised posterior: an emulator of the outer AIC (GH + stars outside the split) without M_bh, an emulator
     of the inner stars' AIC with all parameters, each with its own temperature from A, against the joint posterior.
No package change: the model's stage functions, nnls_star.solve_logsplit_aic_boot / solve_logsplit_realisations and
ln_p_star; the emulator code of emulator_hm.py is embedded. The settings are hm_v1's (SchwarMAX_OmegaCen_hybrid_hm.ipynb).
Cell 2 reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook, as build_hybrid_grid_nb.py does.
    python build_split_aic_nb.py [--out SchwarMAX_OmegaCen_split_aic.ipynb]
CPU smoke test: python test_split_aic_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_split_aic.ipynb'))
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

_em = open(os.path.join(HERE, 'emulator_hm.py')).read()
EMULATOR_SRC = _em[_em.index('"""'):] if _em.startswith('#!') else _em

CELL0 = r'''# Hybrid $\omega$ Cen model: the AIC split by component — does $M_\bullet$ decouple?

The hypothesis (2026-11-21): the BH acts only inside ~10″ (its sphere of influence is ~6–8″ for 2×10⁴ M☉), so the
GH term's response to $M_\bullet$ is the model's own noise (orbit libraries differ chaotically), and only the
stars near the centre carry $M_\bullet$. Then the GH scatter should not set the $M_\bullet$ uncertainty, and the
posterior factorises: an outer term (GH maps + stars outside the split radius) of M/L, $M_{\rm rem}$, $a_{\rm rem}$, $i$,
and an inner-star term with its own temperature.

Components of the AIC of a model (all from one solve; the hm_v1 pipeline: bootstrap $m_{\rm eff,star}$, 6 × 100
iterations in both stages, the AIC terms in full float32):
- GH: $\chi^2_{\rm kin} + 2m_{\rm eff,kin}$ (Thomas & Lipka);
- each sky ring of stars (0–2″, 2–5″, 5–10″): $-2\sum_{\rm ring}\ln P_k + 2m_{\rm eff,ring}$, where $m_{\rm eff,ring}$ is
  the bootstrap's sum restricted to the ring's stars (the rings add up to the total exactly).

**A. σ_ΔAIC by component** (32 paired realisations: the GH maps + errors × normals, a Poisson(1) bootstrap of the stars,
the seed of `SchwarMAX_OmegaCen_sigma_daic.ipynb`):
- `top8`: the 8 best hm_v1 models, all 28 pairs (they differ in every parameter: the calibration pairs);
- `mbh_best`: $M_\bullet$ = 10², 10³, 3×10³, 10⁴, (the best model's), 5×10⁴, 10⁵ at the best model's other parameters;
- `mbh_truth`: the same at the truth's other parameters (reference $M_\bullet$ = 2×10⁴);
- each $M_\bullet$ set has a near-twin ($M_\bullet$ × 1.001): its scatter is the model's own noise for a negligible change.
- Every model also gets a GH-only fit (the same library, every star's weight 0). The joint fit shares one set of
  orbit weights between the GH maps and the stars, so the joint χ²_kin can depend on $M_\bullet$ because the stars pull
  the weights, without any physical effect of the BH outside 10″.
- What decides the hypothesis, for the $M_\bullet$ pairs:
  - the GH-only Δχ²_kin against the twin's scatter: direct physics of the BH on the GH maps, or not;
  - the joint minus the GH-only Δχ²_kin: the price the GH maps pay for the stars (shared weights);
  - the 0–2″ stars' ΔAIC and its σ: how strongly and how noisily the central stars carry $M_\bullet$.
- Expected physics (an estimate): the sphere of influence G$M_\bullet/σ^2$ is ~0.2 pc ≈ 8″ at 2×10⁴ M☉ but ~1 pc ≈ 40″
  at 10⁵ M☉, so the largest masses of the grid should act on the GH maps directly.

**B.** The components of every hm_v1 model within `B_CUT` of the minimum (library rebuilt, one solve at its best λ),
best first, resumable. Each rebuild also checks the AIC against hm_v1's (rebuild noise ~5).

**C. The factorised posterior** from B: emulators of the outer AIC (without $M_\bullet$, and with it as a check) and of
the inner AIC, temperatures from A, against the joint posterior; inside hm_v1's last history-matching region.

**Time on the L4** (estimates): A ~24 models × ~25 s ≈ 10 min; B 646 models × ~20 s ≈ 3.6 h at `B_CUT` = 15 S² (stop
it any time: the best models come first); C a few minutes. **Files on Drive:** nothing new to upload (the hm_v1 run's
package files and `results/grid/hm_v1/`). **Paste back** the printed summaries of A and C.'''

CELL1 = '''# Set-up'''

CELL2 = INSTALL + '''
import os, sys, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'corner'], check=False)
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
import numpy as np, json, time, pickle

import model as _m
_need = ('cluster_star_rcut', 'cluster_hybrid_aic', 'cluster_star_fused', 'cluster_hybrid_speed',
         'cluster_hybrid_speed2', 'cluster_hybrid_sigma', 'cluster_hybrid_meff_boot', 'cluster_hybrid_aic_precision')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster_hybrid.py and nnls_star.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import (cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_realisations,
                       ln_p_star)

dev = jax.devices()[0]
print(dev, '| x64 =', jax.config.jax_enable_x64, '| nnls.py with the relative floor EPS_REL (2026-11-19):',
      hasattr(_nnls, 'EPS_REL'))
'''

CELL3 = '''# Data (as in the hm notebook) and the sky rings'''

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
print('%d LOS + %d PM bins outside %.0f", %d discrete stars (%d with v_los); stars per ring %s: %s'
      % (meta['nLOS'], meta['nPM'], meta['gh_rcut_arcsec'], N_STAR, int(st['mask'][:, 2].sum()),
         [('%g-%g' % r) for r in RINGS], np.bincount(RING_IDX, minlength=len(RINGS)).tolist()))'''

CELL5 = '''# 1. The model (hm_v1's settings) and the component split'''

CELL6 = '''HM_TAG = 'hm_v1'
HM_DIR = WS + 'results/grid/%s/' % HM_TAG          # the history-matching run (read)
OUT = HM_DIR                                        # this notebook's outputs (split_aic_*)
N_MAIN, N_TAIL = 5000, 500
N_DRAW_STAR, BOOT_SEED = 20, 20261120
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
LOG10_LAMBDA_REF = 2.0               # pass 1 and pass 2's start weights, as in hm_v1
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
_des = json.load(open(HM_DIR + 'design.json'))['settings']
assert _des['meff_star'] == 'boot_centred' and _des['fast']['n_outer_b'] == str(FAST['n_outer_b']), \\
    'the settings here are not those of %s' % HM_TAG
HM_RES = [json.loads(l) for l in open(HM_DIR + 'results.jsonl') if l.strip()]
HM_MIN = min(r['AIC_best'] for r in HM_RES)
print('%s: %d models, AIC min %.1f' % (HM_TAG, len(HM_RES), HM_MIN))

dd = dict(d, w0_pos=d['w0_pos'][:N_MAIN], ic_normal=d['ic_normal'][:N_MAIN])
tail = sample_cluster_ic_tail(N_TAIL, n_real=d['ic_normal'].shape[1], seed=20261028)
_, stages = make_cluster_hybrid_aic(dd, mge_obs, star_inputs, tail, fold, fold_mu, noise_h, eps_star,
                                    meta['nLOS'], meta['nPM'], return_stages=True, meff_star='boot_centred',
                                    n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED, aic_precision='highest', **FAST)
EPS, NOISE = jnp.asarray(eps_star, jnp.float32), jnp.asarray(noise_h, jnp.float32)
_has_los = star_inputs['ivar'][0, :, 2] > 0                                       # as make_cluster_hybrid_aic does
_p, _c, _r = _ring_density(star_inputs['XY'] / (meta['distance_kpc'] / 206264.80624709636), star_inputs['v'],
                           _has_los, RINGS)
P_RING, CENTRE, RING_OF = jnp.asarray(_p, jnp.float32), jnp.asarray(_c), jnp.asarray(_r, jnp.int32)
BOOT_KEY = jax.random.PRNGKey(BOOT_SEED)                                          # the pipeline's key


def lib_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3])


@jax.jit
def components(lib, log10_lam):
    # the pipeline's solve (solve_logsplit_aic_boot, as make_cluster_hybrid_aic calls it) and the AIC split: chi2_kin
    # and m_eff_kin (Thomas & Lipka), and per ring sum ln P_k and the bootstrap's m_eff restricted to the ring's stars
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
    me_k = jnp.mean((out['mu_draws'] - out['omega'][None]) * (ld - lb[None]), axis=0)        # (n_star,)
    return dict(chi2_kin=t['chi2_kin'], m_eff_kin=t['m_eff_kin'], lnL_star=t['lnL'], m_eff_star=t['m_eff_star'],
                AIC=t['AIC_TL'], lnL_ring=RMASK @ lp, m_eff_ring=RMASK @ me_k)


NH_SEED, N_CAL = 20261106, 32                       # the realisations of SchwarMAX_OmegaCen_sigma_daic.ipynb
_rng = np.random.default_rng(NH_SEED)
NH = jnp.asarray(np.concatenate([np.zeros((1, 4, N_KIN)), _rng.standard_normal((N_CAL, 4, N_KIN))]), jnp.float32)
MU = jnp.asarray(np.concatenate([np.ones((1, N_STAR)), _rng.poisson(1.0, (N_CAL, N_STAR))]), jnp.float32)


@jax.jit
def refit_rings(lib, log10_lam):
    # the data fit refitted to every realisation (row 0 = the data): chi2_kin against each realisation's GH rows, and
    # per ring sum mu_k ln P_k (as SchwarMAX_OmegaCen_sigma_daic.ipynb, split by ring)
    A_st, M_st = lib['aF'].T, lib['mF'].T
    r = solve_logsplit_realisations(*lib_args(lib), NH, MU, lib['weights'][0], lambda_reg=10.0 ** log10_lam,
                                    n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
                                    precision=FAST['solve_precision'])
    with jax.default_matmul_precision('highest'):
        lp = ln_p_star(r['w'], A_st, M_st, EPS)                                       # (n_r, n_star)
    return r['chi2_kin'], (MU * lp) @ RMASK.T                                          # (n_r,), (n_r, n_ring)


ZNH, ZMU = jnp.zeros((1, 4, N_KIN), jnp.float32), jnp.zeros((1, N_STAR), jnp.float32)


@jax.jit
def gh_only(lib, log10_lam):
    # the GH maps fitted alone (every star's multiplicity 0): chi2_kin against the data without the stars' pull on the
    # shared orbit weights; the joint fit's chi2_kin minus this is the price the GH maps pay for the stars
    r = solve_logsplit_realisations(*lib_args(lib), ZNH, ZMU, lib['weights'][0], lambda_reg=10.0 ** log10_lam,
                                    n_outer=FAST['n_outer'], n_inner=FAST['n_inner'], linsolve=FAST['linsolve'],
                                    precision=FAST['solve_precision'])
    return r['chi2_kin'][0]


def theta_of(p):
    th = {k: jnp.float32(p[k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    return th


def library(p):
    th = theta_of(p)
    return jax.block_until_ready(stages['pass2'](th, stages['pass1'](th)))


def comp_row(c):
    return {k: (np.asarray(v, float).tolist() if np.ndim(v) else float(v)) for k, v in c.items()}'''

CELL7 = '''# 2. A: σ_ΔAIC by component (resumable)

`A_TOP` best hm_v1 models (each at its best λ, all pairs), and the $M_\\bullet$ sets (each at one λ, every model against
the set's reference; the twin is the reference with $M_\\bullet$ × 1.001).'''

CELL8 = '''A_TOP = 8
M_BH_GRID = (1e2, 1e3, 3e3, 1e4, 5e4, 1e5)          # besides each set's reference M_bh
TWIN = 1.001
_best = min(HM_RES, key=lambda r: r['AIC_best'])
MODELS_A = []
for r in sorted(HM_RES, key=lambda r: r['AIC_best'])[:A_TOP]:
    MODELS_A.append(dict(set='top', label='#%d' % r['index'], theta=r['theta'], lam=r['log10_lambda_best'], ref=False,
                         hm_index=r['index']))
for name, base, lam in (('mbh_best', _best['theta'], _best['log10_lambda_best']),
                        ('mbh_truth', {k: p_true[k] for k in PARAMS}, 2.0)):
    MODELS_A.append(dict(set=name, label='ref', theta=dict(base), lam=lam, ref=True))
    MODELS_A.append(dict(set=name, label='twin', theta=dict(base, M_bh=base['M_bh'] * TWIN), lam=lam, ref=False))
    for m in M_BH_GRID:
        MODELS_A.append(dict(set=name, label='%.0e' % m, theta=dict(base, M_bh=m), lam=lam, ref=False))
_fa = OUT + 'split_aic_A.jsonl'
_done = {(r['set'], r['label']) for r in (json.loads(l) for l in open(_fa) if l.strip())} if os.path.isfile(_fa) else set()
todo = [m for m in MODELS_A if (m['set'], m['label']) not in _done]
print('A: %d models (%d done, %d to go)' % (len(MODELS_A), len(MODELS_A) - len(todo), len(todo)))
for m in todo:
    t0 = time.time()
    lib = library(m['theta'])
    c = comp_row(components(lib, jnp.float32(m['lam'])))
    c2, lr = (np.asarray(a, float) for a in jax.block_until_ready(refit_rings(lib, jnp.float32(m['lam']))))
    row = dict(m, comp=c, real_chi2=c2.tolist(), real_lnL_ring=lr.tolist(),
               gh_only_chi2=float(gh_only(lib, jnp.float32(m['lam']))), sec=time.time() - t0)
    if 'hm_index' in m:
        h = next(r for r in HM_RES if r['index'] == m['hm_index'])
        row['hm_AIC'] = h['AIC'][h['log10_lambdas'].index(m['lam'])]
    with open(_fa, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    print('   %-9s %-6s M_bh %.3g (%.0f s): AIC %.1f%s | GH %.1f (chi2_kin %.1f; GH-only fit %.1f) | rings -2lnL %s, '
          '2m_eff %s'
          % (m['set'], m['label'], m['theta']['M_bh'], row['sec'], c['AIC'],
             (' (hm_v1 %.1f)' % row['hm_AIC']) if 'hm_AIC' in row else '', c['chi2_kin'] + 2 * c['m_eff_kin'],
             c['chi2_kin'], row['gh_only_chi2'],
             np.round(-2 * np.asarray(c['lnL_ring']), 1).tolist(), np.round(2 * np.asarray(c['m_eff_ring']), 1).tolist()),
          flush=True)
    del lib'''

CELL9 = '''# A: summary

Per pair: the AIC difference of each component (the "signal", from the data fit) and its scatter over the 32
realisations (σ). Components: GH; the rings; inner = the rings inside `SPLIT_ARCSEC`; outer = GH + the other rings;
total. In each $M_\\bullet$ set the twin's σ is the model's own noise for a negligible change.'''

CELL10 = '''SPLIT_ARCSEC = 2.0                                    # inner = the rings inside this radius
INNER = [j for j, r in enumerate(RINGS) if r[1] <= SPLIT_ARCSEC]
OUTER_R = [j for j in range(len(RINGS)) if j not in INNER]
ROWS_A = [json.loads(l) for l in open(_fa) if l.strip()]
NAMES = ['GH'] + ['%g-%g"' % r for r in RINGS] + ['inner', 'outer', 'total']


def base_comps(c):
    # the component AICs (n_comp,) of one solve's output c
    ring = -2 * np.asarray(c['lnL_ring']) + 2 * np.asarray(c['m_eff_ring'])
    gh = c['chi2_kin'] + 2 * c['m_eff_kin']
    return np.concatenate([[gh], ring, [ring[INNER].sum(), gh + ring[OUTER_R].sum(), gh + ring.sum()]])


def comps(row):
    # (base components (n_comp,), realisation components (N_CAL, n_comp)) of one model; realisations without the
    # m_eff constants (they cancel in a pair's scatter)
    base = base_comps(row['comp'])
    rc2 = np.asarray(row['real_chi2'])[1:]
    rr = -2 * np.asarray(row['real_lnL_ring'])[1:]
    real = np.column_stack([rc2, rr, rr[:, INNER].sum(1), rc2 + rr[:, OUTER_R].sum(1), rc2 + rr.sum(1)])
    return base, real


def pair(a, b):
    ba, ra = comps(a)
    bb, rb = comps(b)
    return ba - bb, (ra - rb).std(axis=0, ddof=1)


SUMMARY_A = {}
fmt = lambda v: '[' + ' '.join('%7.1f' % x for x in v) + ']'                        # noqa: E731
print('components: %s (inner = %s)' % (NAMES, [NAMES[1 + j] for j in INNER]))
for s in ('top', 'mbh_best', 'mbh_truth'):
    rows = [r for r in ROWS_A if r['set'] == s]
    if len(rows) < 2:
        continue
    print('\\n==== %s' % s)
    out = []
    if s == 'top':
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                dlt, sg = pair(rows[i], rows[j])
                out.append(dict(a=rows[i]['label'], b=rows[j]['label'], d=dlt.tolist(), sigma=sg.tolist()))
    else:
        ref = next(r for r in rows if r['ref'])
        for r in rows:
            if r is ref:
                continue
            dlt, sg = pair(r, ref)
            out.append(dict(a=r['label'], b='ref', dlogMbh=float(np.log10(r['theta']['M_bh'] / ref['theta']['M_bh'])),
                            d=dlt.tolist(), sigma=sg.tolist(), twin=r['label'] == 'twin',
                            dchi2_joint=r['comp']['chi2_kin'] - ref['comp']['chi2_kin'],
                            dchi2_gh_only=r['gh_only_chi2'] - ref['gh_only_chi2']))
    for o in out:
        print('   %-7s - %-6s dAIC %s' % (o['a'], o['b'], fmt(o['d'])))
        print('   %-16s sigma %s' % ('', fmt(o['sigma'])))
        if 'dchi2_gh_only' in o:
            print('   %-16s chi2_kin: joint fit %+.1f, GH-only fit %+.1f' % ('', o['dchi2_joint'], o['dchi2_gh_only']))
    sig = np.array([o['sigma'] for o in out if not o.get('twin')])
    SUMMARY_A[s] = dict(pairs=out, mean_sigma=sig.mean(0).tolist(), median_sigma=np.median(sig, 0).tolist())
    print('   mean sigma over the %d pairs%s: %s' % (len(sig), '' if s == 'top' else ' (without the twin)', fmt(sig.mean(0))))
    tw = [o for o in out if o.get('twin')]
    if tw:
        print('   the twin (M_bh x %.3f): dAIC %s, sigma %s' % (TWIN, fmt(tw[0]['d']), fmt(tw[0]['sigma'])))
        SUMMARY_A[s]['twin'] = tw[0]
ii, io, it = NAMES.index('inner'), NAMES.index('outer'), NAMES.index('total')
_mb = [SUMMARY_A[s]['mean_sigma'] for s in ('mbh_best', 'mbh_truth') if s in SUMMARY_A]
S2_IN = float(np.mean([v[ii] for v in _mb])) if _mb else float('nan')       # inner stars: M_bh pairs
S2_OUT = SUMMARY_A['top']['mean_sigma'][io] if 'top' in SUMMARY_A else float('nan')      # outer: the calibration pairs
S2_TOT = SUMMARY_A['top']['mean_sigma'][it] if 'top' in SUMMARY_A else float('nan')
print('\\ntemperatures from A: inner (mean sigma of the inner stars over the M_bh pairs) S2_IN = %.2f; outer (mean '
      'sigma of GH + outer stars over the top pairs) S2_OUT = %.2f; total over the top pairs S2_TOT = %.2f '
      '(sobol_v1 calibration with cross-validation m_eff: 34.3)' % (S2_IN, S2_OUT, S2_TOT))
json.dump(dict(names=NAMES, split_arcsec=SPLIT_ARCSEC, summary=SUMMARY_A, S2_IN=S2_IN, S2_OUT=S2_OUT, S2_TOT=S2_TOT),
          open(OUT + 'split_aic_A_summary.json', 'w'), indent=1)'''

CELL11 = '''# 3. B: the components of the hm_v1 models (resumable, best first)'''

CELL12 = '''B_CUT = 15 * 34.3             # hm_v1 models with AIC_best within this of the minimum
B_MAX = None                  # or an integer: at most this many models
_fb = OUT + 'split_aic_B.jsonl'
_doneB = {json.loads(l)['index'] for l in open(_fb) if l.strip()} if os.path.isfile(_fb) else set()
poolB = sorted([r for r in HM_RES if r['AIC_best'] - HM_MIN < B_CUT], key=lambda r: r['AIC_best'])[:B_MAX]
todoB = [r for r in poolB if r['index'] not in _doneB]
print('B: %d models within %.0f of the minimum (%d done, %d to go; ~%.1f h at ~20 s per model, an estimate)'
      % (len(poolB), B_CUT, len(poolB) - len(todoB), len(todoB), len(todoB) * 20 / 3600))
t_start = time.time()
for n, r in enumerate(todoB):
    t0 = time.time()
    lib = library(r['theta'])
    c = comp_row(components(lib, jnp.float32(r['log10_lambda_best'])))
    row = dict(index=r['index'], wave=r['wave'], u=r['u'], theta=r['theta'], lam=r['log10_lambda_best'], comp=c,
               hm_AIC=r['AIC_best'], sec=time.time() - t0)
    with open(_fb, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    if n % 10 == 0 or n == len(todoB) - 1:
        rate = (time.time() - t_start) / (n + 1)
        print('   %4d / %d  #%d: AIC %.1f (hm_v1 %.1f, rebuild %+.1f) | %.1f s per model, ETA %.1f h'
              % (len(poolB) - len(todoB) + n + 1, len(poolB), r['index'], c['AIC'], r['AIC_best'],
                 c['AIC'] - r['AIC_best'], rate, rate * (len(todoB) - n - 1) / 3600), flush=True)
    del lib
ROWS_B = [json.loads(l) for l in open(_fb) if l.strip()]
_rb = np.array([x['comp']['AIC'] - x['hm_AIC'] for x in ROWS_B])
print('B: %d models; rebuild AIC minus hm_v1: mean %+.1f, rms %.1f' % (len(ROWS_B), _rb.mean(), np.sqrt((_rb ** 2).mean())))'''

CELL13 = '''# 4. C: the factorised posterior

The emulator code of `discrete_test/emulator_hm.py` (as in the hm notebook), then: an emulator of each component AIC
over the B models; the outer one without $M_\\bullet$ (and with it, as a check: if leaving $M_\\bullet$ out costs
nothing in cross-validation, the outer AIC does not depend on it), the inner one with all five parameters; the
posterior $\\propto \\exp[-{\\rm AIC_{out}}/2S^2_{\\rm out} - {\\rm AIC_{in}}/2S^2_{\\rm in}]$ against the joint
$\\exp[-{\\rm AIC}/2S^2_{\\rm tot}]$, on a Sobol set inside hm_v1's last history-matching region.'''

CELL14 = EMULATOR_SRC

CELL15 = '''import matplotlib.pyplot as plt
import corner

N_Q = 2 ** 18
Q_SEED = 20261124
ROWS_B = [json.loads(l) for l in open(_fb) if l.strip()]
U_B = np.array([x['u'] for x in ROWS_B])
_base = np.array([base_comps(x['comp']) for x in ROWS_B])
Y_IN, Y_OUT, Y_TOT = _base[:, NAMES.index('inner')], _base[:, NAMES.index('outer')], _base[:, NAMES.index('total')]
_hm_design = json.load(open(HM_DIR + 'design.json'))
RG, LG = _hm_design['settings']['ranges'], _hm_design['settings']['log']
_es, _st = pickle.load(open(HM_DIR + 'emulator_after_wave%d.pkl' % (len(_hm_design['waves']) - 1), 'rb'))
EM_HM = Emulator.from_state(_es)
Q = box_sobol(N_Q, Q_SEED)
REG = in_region(EM_HM, Q, _st['I_cut'])
QR = Q[REG]
print('C: %d B models; hm_v1 region: %d of %d Sobol points (%.3f)' % (len(ROWS_B), len(QR), len(Q), REG.mean()))
t0 = time.time()
EMS, CVS = {}, {}
for name, y, cols, s2 in (('total', Y_TOT, slice(None), S2_TOT), ('outer_5', Y_OUT, slice(None), S2_OUT),
                          ('outer_4', Y_OUT, slice(1, None), S2_OUT), ('inner', Y_IN, slice(None), S2_IN)):
    T_ = 15 * s2
    em = Emulator(U_B[:, cols], y, T_, 3 * T_)
    stt, _ = calibrate(em, U_B[:, cols], y, k=min(10, len(y)), post_cut=10 * s2)
    EMS[name], CVS[name] = em, stt
    print('   %-8s (%d parameters, S2 %.1f): CV rms %.1f (dAIC < 10 S2), %.1f (< T); z rms %.2f; noise sd %.1f; %s'
          % (name, U_B[:, cols].shape[1], s2, stt['cv_rms_post'], stt['cv_rms_T'], stt['z_rms_T'], stt['noise_sd'],
             'quadratic' if stt['quadratic'] else 'constant'), flush=True)
print('   the outer AIC with M_bh minus without, CV rms (dAIC < 10 S2): %+.1f' % (CVS['outer_5']['cv_rms_post'] - CVS['outer_4']['cv_rms_post']))
mu = {n: EMS[n].predict_mean(QR[:, slice(1, None)] if n == 'outer_4' else QR) for n in EMS}
LOGW = dict(joint=-mu['total'] / (2 * S2_TOT),
            factorised=-mu['outer_4'] / (2 * S2_OUT) - mu['inner'] / (2 * S2_IN),
            factorised_outer_with_Mbh=-mu['outer_5'] / (2 * S2_OUT) - mu['inner'] / (2 * S2_IN))
ZQ = unit_to_plot(QR, RG, LG)
TRUTH_PLOT = [np.log10(p_true[k]) if LG.get(k) else p_true[k] for k in PARAMS]
POST = {}
for n, lw in LOGW.items():
    w = np.exp(lw - lw.max())
    w /= w.sum()
    POST[n] = dict(summary=summarize(ZQ, w), ess=ess(w), p_lt_1e3=float(w[ZQ[:, 0] < 3].sum()),
                   p_gt_1e4=float(w[ZQ[:, 0] > 4].sum()), w=w)
print('   (%.0f s)' % (time.time() - t0))
for j, k in enumerate(PARAMS):
    print('   %-14s truth %8.4g | ' % (('log10 ' if LG.get(k) else '') + k, TRUTH_PLOT[j])
          + ' | '.join('%s %.4g [%.4g, %.4g]' % (n, POST[n]['summary'][k][1], POST[n]['summary'][k][0],
                                                  POST[n]['summary'][k][2]) for n in POST))
print('   P(M_bh < 1e3), P(M_bh > 1e4) [prior 0.33, 0.33]: ' + ', '.join(
    '%s %.2f, %.2f' % (n, POST[n]['p_lt_1e3'], POST[n]['p_gt_1e4']) for n in POST))
fig = None
rng_box = [(np.log10(RG[k][0]), np.log10(RG[k][1])) if LG.get(k) else tuple(RG[k]) for k in PARAMS]
for (n, col) in zip(POST, ('C0', 'C3', 'C2')):
    fig = corner.corner(ZQ, weights=POST[n]['w'], fig=fig, labels=list(PARAMS), range=rng_box, bins=30, smooth=1.0,
                        color=col, levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False,
                        plot_density=False, fill_contours=False, hist_kwargs=dict(density=True),
                        contour_kwargs=dict(linewidths=1.3))
corner.overplot_lines(fig, TRUTH_PLOT, color='k', lw=1, ls='--')
fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label='%s (ESS %.0f)' % (n, POST[n]['ess']))
                    for n, c in zip(POST, ('C0', 'C3', 'C2'))]
           + [plt.Line2D([], [], color='k', ls='--', label="the mock's truth")], loc='upper right', fontsize=12,
           frameon=False)
fig.suptitle('joint (S2_TOT %.1f) against factorised (S2_OUT %.1f, S2_IN %.1f; inner = stars inside %g")'
             % (S2_TOT, S2_OUT, S2_IN, SPLIT_ARCSEC), fontsize=12)
fig.savefig(OUT + 'split_aic_posterior.png', dpi=100)
plt.show()
json.dump(dict(S2_IN=S2_IN, S2_OUT=S2_OUT, S2_TOT=S2_TOT, split_arcsec=SPLIT_ARCSEC, n_models=len(ROWS_B),
               cv={n: {k: v for k, v in c.items() if k != 'kernel'} for n, c in CVS.items()},
               posterior={n: {k: v for k, v in p_.items() if k != 'w'} for n, p_ in POST.items()}),
          open(OUT + 'split_aic_posterior.json', 'w'), indent=1)'''

CELL15b = '''# 5. D: BH against no BH with the other parameters free (added 2026-11-21)

The 3 best hm_v1 models with $M_\\bullet > 10^4$ and the 3 best with $M_\\bullet < 10^3$, each refitted to the same 32
realisations (at its best λ, hm_v1's $m_{\\rm eff}$). Per pair: ΔAIC (hm_v1), its σ over the realisations by component,
z = ΔAIC/σ, and the significance the tempered posterior gives it (−2Δln L = ΔAIC/S²) for S² = S2_TOT and for the near-twin
floor (8.5, part A). Runs after A–C, which read back from Drive.'''

CELL15c = '''import itertools
D_N_EACH = 3
S2_COMPARE = (S2_TOT, 8.5)
_fd = OUT + 'split_aic_D.jsonl'
_srt = sorted(HM_RES, key=lambda r: r['AIC_best'])
MODELS_D = ([('BH', r) for r in _srt if r['theta']['M_bh'] > 1e4][:D_N_EACH]
            + [('noBH', r) for r in _srt if r['theta']['M_bh'] < 1e3][:D_N_EACH])
_doneD = {json.loads(l)['index'] for l in open(_fd) if l.strip()} if os.path.isfile(_fd) else set()
for grp, r in MODELS_D:
    if r['index'] in _doneD:
        continue
    t0 = time.time()
    lib = library(r['theta'])
    c2, lr = (np.asarray(a, float) for a in jax.block_until_ready(refit_rings(lib, jnp.float32(r['log10_lambda_best']))))
    k = r['log10_lambdas'].index(r['log10_lambda_best'])
    row = dict(index=r['index'], group=grp, theta=r['theta'], lam=r['log10_lambda_best'], hm_AIC=r['AIC_best'],
               m_eff=r['m_eff_kin'][k] + r['m_eff_star'][k], hm_chi2=r['chi2_kin'][k], hm_lnL=r['lnL_star'][k],
               real_chi2=c2.tolist(), real_lnL_ring=lr.tolist(), sec=time.time() - t0)
    with open(_fd, 'a') as f:
        f.write(json.dumps(row) + '\\n')
    print('   %-4s #%-5d M_bh %8.4g (%.0f s): dAIC (hm_v1) %+6.1f; data fit against hm_v1: chi2 %+.1f, -2lnL %+.1f'
          % (grp, r['index'], r['theta']['M_bh'], row['sec'], r['AIC_best'] - HM_MIN, c2[0] - row['hm_chi2'],
             -2 * (lr[0].sum() - row['hm_lnL'])), flush=True)
    del lib
ROWS_D = [json.loads(l) for l in open(_fd) if l.strip()]
ROWS_D = [x for x in ROWS_D if x['index'] in {r['index'] for _, r in MODELS_D}]


def real_comps(row):
    rc2 = np.asarray(row['real_chi2'])[1:]
    rr = -2 * np.asarray(row['real_lnL_ring'])[1:]
    return np.column_stack([rc2, rr, rr[:, INNER].sum(1), rc2 + rr[:, OUTER_R].sum(1), rc2 + rr.sum(1)])


PAIRS_D = []
print('components %s; z = dAIC / sigma(total); tempered -2 dlnL = dAIC / S2 for S2 = %s'
      % (NAMES, [round(v, 1) for v in S2_COMPARE]))
for a, b in itertools.combinations(ROWS_D, 2):
    sg = (real_comps(a) - real_comps(b)).std(axis=0, ddof=1)
    dd = a['hm_AIC'] - b['hm_AIC']
    kind = a['group'] + '-' + b['group']
    PAIRS_D.append(dict(a=a['index'], b=b['index'], kind=kind, d=dd, sigma=sg.tolist(), z=float(dd / sg[-1])))
    print('   %-9s #%-5d - #%-5d dAIC %+7.1f | sigma %s | z %+5.2f | ' % (kind, a['index'], b['index'], dd, fmt(sg), dd / sg[-1])
          + '  '.join('S2 %.1f: %+.2f' % (s2, dd / s2) for s2 in S2_COMPARE))
SUMMARY_D = {}
for kind in ('BH-noBH', 'BH-BH', 'noBH-noBH'):
    sel = [q for q in PAIRS_D if q['kind'] == kind]
    if sel:
        sgm = np.array([q['sigma'] for q in sel])
        SUMMARY_D[kind] = dict(n=len(sel), mean_sigma=sgm.mean(0).tolist(), mean_abs_d=float(np.mean([abs(q['d']) for q in sel])),
                               mean_abs_z=float(np.mean([abs(q['z']) for q in sel])))
        print('   %-9s %d pairs: mean sigma %s; mean |dAIC| %.1f; mean |z| %.2f'
              % (kind, len(sel), fmt(sgm.mean(0)), SUMMARY_D[kind]['mean_abs_d'], SUMMARY_D[kind]['mean_abs_z']))
json.dump(dict(names=NAMES, pairs=PAIRS_D, summary=SUMMARY_D, s2_compare=S2_COMPARE),
          open(OUT + 'split_aic_D_summary.json', 'w'), indent=1)'''

CELL16 = '''# Summary (paste this back)'''

CELL17 = '''print(json.dumps(dict(
    S2_IN=round(S2_IN, 2), S2_OUT=round(S2_OUT, 2), S2_TOT=round(S2_TOT, 2), split_arcsec=SPLIT_ARCSEC, names=NAMES,
    A={s: dict(mean_sigma=[round(v, 1) for v in SUMMARY_A[s]['mean_sigma']],
               twin_sigma=[round(v, 1) for v in SUMMARY_A[s]['twin']['sigma']] if 'twin' in SUMMARY_A[s] else None,
               pairs=[dict(a=o['a'], b=o['b'], d=[round(v, 1) for v in o['d']], sigma=[round(v, 1) for v in o['sigma']],
                           dchi2_joint=round(o['dchi2_joint'], 1), dchi2_gh_only=round(o['dchi2_gh_only'], 1))
                      for o in SUMMARY_A[s]['pairs']] if s != 'top' else None) for s in SUMMARY_A},
    B=dict(n=len(ROWS_B), rebuild_mean=round(float(_rb.mean()), 1), rebuild_rms=round(float(np.sqrt((_rb ** 2).mean())), 1)),
    C=dict(cv={n: dict(rms_post=round(c['cv_rms_post'], 1), z=round(c['z_rms_T'], 2)) for n, c in CVS.items()},
           post={n: dict(ess=round(p_['ess']), p=[round(p_['p_lt_1e3'], 2), round(p_['p_gt_1e4'], 2)],
                         med={k: [round(v, 3) for v in p_['summary'][k]] for k in PARAMS}) for n, p_ in POST.items()}),
    D=dict(pairs=[dict(a=q['a'], b=q['b'], kind=q['kind'], d=round(q['d'], 1), sigma_total=round(q['sigma'][-1], 1),
                       z=round(q['z'], 2)) for q in PAIRS_D],
           summary={k: dict(n=v['n'], mean_sigma=[round(x, 1) for x in v['mean_sigma']], mean_abs_z=round(v['mean_abs_z'], 2))
                    for k, v in SUMMARY_D.items()})),
    indent=1))'''

CELLS = [('markdown', CELL0), ('markdown', CELL1), ('code', CELL2), ('markdown', CELL3), ('code', CELL4),
         ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8), ('markdown', CELL9),
         ('code', CELL10), ('markdown', CELL11), ('code', CELL12), ('markdown', CELL13), ('code', CELL14),
         ('code', CELL15), ('markdown', CELL15b), ('code', CELL15c), ('markdown', CELL16), ('code', CELL17)]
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
