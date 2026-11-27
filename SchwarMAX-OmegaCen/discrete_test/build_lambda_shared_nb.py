#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_lambda_shared.ipynb (2026-11-24): the L4 benchmark of
nnls_star.solve_logsplit_aic_boot_lambdas (the ridge in the ADMM's z-update: one factor and one batch for every
lambda) against the pipeline's per-lambda solver nnls_star.solve_logsplit_aic_boot (one factor per lambda, one after
another), for a 5000 + 500 and a 10000 + 1000 library (the new IC generator, the truth's parameters) at log10 lambda
0, 1, 1.5, 2: the old solver at the pipeline's iterations; the new one at 100, 150, 200, 300 inner iterations per
outer pass; a converged reference (the new solver at 20 x 500). Timed (median of N_REP calls after compiling), with
the AIC terms per lambda and their distance to the reference. Derived from build_lambda_timing_nb.py (the same set-up
cell with the GPU guard, the same data cell). CPU benchmark of the same solvers: test_shared_lambda_solver.py.
    python build_lambda_shared_nb.py [--out SchwarMAX_OmegaCen_lambda_shared.ipynb]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_lambda_shared.ipynb'))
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

CELL0 = r'''# Hybrid $\omega$ Cen model: one factor for every λ, each with its own penalty — benchmark v3

v1–v2 of this notebook (devlog 2026-11-24): the solver that shares one matrix across the λ grid (the ridge moved to
the elementwise z-step) is ~2.6× faster for 4 λ at 22000 columns (27.5 s against 71.9 s), but with ONE ADMM penalty
ρ for all λ it converged worse than the per-λ solver at some λ: ρ at λ_max was too large at small λ (the AIC 15–41
too low from an unconverged m_eff), ρ at λ_min too small at large λ.

Here each λ gets its own penalty with the SAME factor (`nnls_star.solve_logsplit_aic_boot_lambdas_prox`): the
factor is K̄ = G + ρ̄ I with ρ̄ = max ρ_λ, and the row of λ takes the x-step x ← K̄⁻¹(rhs_λ + (ρ̄ − ρ_λ) x_prev):
the exact x-step with penalty ρ_λ plus a proximal term ½(ρ̄ − ρ_λ)|x − x_prev|², which vanishes at convergence
(proximal ADMM; the same minimiser). One product with K̄⁻¹ per iteration, as v2's shared solver. ρ_λ = the per-λ
solver's ρ_z(λ) = ρ_0 + (λ/N) mean(D²). On the CPU it converges as one factor per λ at ρ_λ (110 columns: within 0.03
in the objective) and, at 1100 columns, at least as well as the pipeline's solver (AIC distance to the long run
+2.8 / +2.4 / +3.0 / +3.4 against +4.5 / +4.4 / +3.3 / +3.6).

For one library of each size (5000 + 500 and 10000 + 1000 orbits, the new IC generator, the truth), at log10 λ
0, 1, 1.5, 2:

- `old`: the pipeline now (per λ, 6 × 100 + 6 × 100 iterations);
- `prox100`, `prox150`: the proximal shared-factor solver at 6 × 100 and 6 × 150; `prox100_x2`: with 2 ρ_λ;
- `ref_old`, `ref_prox`: both solvers at 20 × 300 per stage; the reference at each λ is the one with the lower
  objective F_A (v2: the old solver's long run was not converged at small λ at 22000 columns);

timed (median of `N_REP` calls after compiling; the references once), with the AIC terms per λ, the distance of the AIC
and of F_A to the reference, and each library's ρ_λ.

**Time on the L4** (an estimate from v2's timings): ~35 min. **Files on Drive:** re-upload `nnls_star.py` and
`model.py` (2026-11-24, the proximal solver). **Paste back** the printed summary.'''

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
         'cluster_hybrid_meff_boot', 'cluster_hybrid_aic_precision', 'cluster_hybrid_ic_jeans', 'cluster_hybrid_ic_taper',
         'nnls_star_lambdas_shared', 'nnls_star_lambdas_prox')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. Re-upload model.py, '
                   'model_cluster.py, model_cluster_hybrid.py and nnls_star.py to %s' % (_miss, path))
import nnls as _nnls
from model_cluster import sample_cluster_ic_tail, sample_cluster_ic_positions
from model_cluster_hybrid import make_cluster_hybrid_aic, _ring_density
from nnls_star import (cv_folds, meff_draws, solve_logsplit_aic_boot, aic_terms_boot, solve_logsplit_aic_boot_lambdas,
                       solve_logsplit_aic_boot_lambdas_prox)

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

CELL5 = """# 1. Settings and the two solvers"""

CELL6 = """SIZES = dict(x1=(5000, 500), x2=(10000, 1000))
IC_OPTIONS = dict(v_max_frac=0.99, tail_mode='jeans', ic_taper=dict(gamma_in=1.5, rb_factor=0.5))
G4 = (0.0, 1.0, 1.5, 2.0)
OLD_IT = dict(n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100)         # the pipeline's
REF_IT = dict(n_outer=20, n_inner=300, n_outer_b=20, n_inner_b=300)         # the converged references
N_REP = 2
RINGS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
N_DRAW_STAR, BOOT_SEED = 20, 20261120
LOG10_LAMBDA_REF = 2.0
FAST = dict(n_orb_batch=None, chunk_size=250, star_kernel='auto', linsolve='inv', solve_precision='highest',
            n_outer=6, n_inner=100, n_outer_b=6, n_inner_b=100, star_sort=True, star_skip=('tile', 8.0),
            pass1_N_max=500)
PARAMS = ('M_bh', 'ML', 'M_rem', 'a_rem', 'inc_deg')
TERMS = ('AIC_TL', 'chi2_kin', 'lnL', 'm_eff_kin', 'm_eff_star')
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
                                   meta['nPM'], return_stages=True, meff_star='boot_centred', star_rings=RINGS,
                                   n_draw_star=N_DRAW_STAR, boot_seed=BOOT_SEED, aic_precision='highest',
                                   **IC_OPTIONS, **FAST)[1]


def common_args(lib):
    A_st, M_st = lib['aF'].T, lib['mF'].T
    e_h, y_h = lib['e_h'], lib['y_h']
    return (lib['A_Rzphi'], lib['A_xy'], lib['A_h1'], lib['A_h2'], lib['A_h3'], lib['A_h4'], lib['y_Rzphi_n'],
            lib['gamma_kin'], lib['sig_Rzphi_n'], lib['sig_xy_n'], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + EPS[:, None] * M_st, M_st, lib['y_xy_n'], y_h[0], y_h[1], y_h[2], y_h[3], NOISE, lib['weights'][0],
            A_st, P_RING, CENTRE, RING_OF, BOOT_KEY)


def terms_of(lib, out):
    with jax.default_matmul_precision('highest'):
        t = aic_terms_boot(out, NOISE, [lib['A_h%d' % k] for k in (1, 2, 3, 4)], lib['gamma_kin'], lib['e_h'],
                           lib['y_h'], lib['aF'].T, lib['mF'].T, EPS)
    return {k: t[k] for k in ('AIC_TL', 'chi2_kin', 'lnL', 'm_eff_kin', 'm_eff_star')}


def old_fn(it):
    # the pipeline now: every lambda one after another (jax.lax.map), each with its own factor
    g = jnp.asarray(G4, jnp.float32)

    def one(l, lib):
        out = solve_logsplit_aic_boot(*common_args(lib), lambda_reg=10.0 ** l, linsolve='inv', precision='highest',
                                      n_rings=len(RINGS), n_draw=N_DRAW_STAR, **it)
        return dict(F_A=out['F_hist_A'][0, -1], **terms_of(lib, out))
    return jax.jit(lambda lib: jax.lax.map(lambda l: one(l, lib), g))


def new_fn(it, pen_ref=1.0):
    # every lambda in one batch with one factor; pen_ref 1 = the ADMM penalty at the per-lambda solver's rho_z of the
    # largest lambda (the default; v1 of this notebook ran pen_ref 0)
    g = jnp.asarray(G4, jnp.float32)

    def run(lib):
        out = solve_logsplit_aic_boot_lambdas(*common_args(lib), log10_lambdas=g, linsolve='inv', precision='highest',
                                              n_rings=len(RINGS), n_draw=N_DRAW_STAR, pen_ref=pen_ref, **it)
        keys = ('w_fit', 'w_control', 'w_mocks', 'w_star_base', 'w_star_draws', 'omega', 'mu_draws')
        t = jax.vmap(lambda o: terms_of(lib, o))({k: out[k] for k in keys})
        return dict(F_A=out['F_hist_A'][:, -1], **t)
    return jax.jit(run)


def prox_fn(it, mult=1.0):
    # every lambda in one batch with one factor; each lambda its own ADMM penalty mult x rho_lambda (the per-lambda
    # solver's) by the proximal x-step
    g = jnp.asarray(G4, jnp.float32)

    def run(lib):
        out = solve_logsplit_aic_boot_lambdas_prox(*common_args(lib), log10_lambdas=g, linsolve='inv',
                                                   precision='highest', n_rings=len(RINGS), n_draw=N_DRAW_STAR,
                                                   pen_mult=mult, **it)
        keys = ('w_fit', 'w_control', 'w_mocks', 'w_star_base', 'w_star_draws', 'omega', 'mu_draws')
        t = jax.vmap(lambda o: terms_of(lib, o))({k: out[k] for k in keys})
        return dict(F_A=out['F_hist_A'][:, -1], rho=out['rho_lambda'], **t)
    return jax.jit(run)


IT150 = dict(n_outer=6, n_inner=150, n_outer_b=6, n_inner_b=150)
CONFIGS = (('old', lambda it: old_fn(it), OLD_IT), ('prox100', lambda it: prox_fn(it, 1.0), OLD_IT),
           ('prox150', lambda it: prox_fn(it, 1.0), IT150), ('prox100_x2', lambda it: prox_fn(it, 2.0), OLD_IT),
           ('ref_old', lambda it: old_fn(it), REF_IT), ('ref_prox', lambda it: prox_fn(it, 1.0), REF_IT))
REF = 'best'                                   # per lambda: the reference run (ref_old, ref_prox) with the lower F_A
print('sizes %s; log10 lambda %s; configs %s' % (SIZES, G4, [c[0] for c in CONFIGS]))"""

CELL7 = """# 2. The benchmark"""

CELL8 = """RESULTS = {}
for sname, (n_main, n_tail) in SIZES.items():
    stg = stages_of(n_main, n_tail)
    th = {k: jnp.float32(p_true[k]) for k in PARAMS}
    th['log10_lambda'] = jnp.float32(LOG10_LAMBDA_REF)
    lib = jax.block_until_ready(stg['pass2'](th, stg['pass1'](th)))
    t0 = time.time()
    lib = jax.block_until_ready(stg['pass2'](th, stg['pass1'](th)))
    t_lib = time.time() - t0
    print('\\n==== %s: %d columns | library %.1f s' % (sname, int(lib['aF'].shape[0]), t_lib), flush=True)
    R = RESULTS[sname] = dict(n_col=int(lib['aF'].shape[0]), t_lib=t_lib)
    for cname, fn, it in CONFIGS:
        try:
            f = fn(it)
            t0 = time.time()
            comp = f.lower(lib).compile()
            t_c = time.time() - t0
            out = {k: np.asarray(v, float).tolist() for k, v in jax.block_until_ready(comp(lib)).items()}
            ts = []
            for _ in range(N_REP if not cname.startswith('ref') else 1):
                t0 = time.time()
                jax.block_until_ready(comp(lib))
                ts.append(time.time() - t0)
            R[cname] = dict(t=float(np.median(ts)), t_compile=t_c, **out)
            print('   %-10s %.1f s (compile %.0f s) | AIC %s' % (cname, R[cname]['t'], t_c, np.round(out['AIC_TL'], 2).tolist()),
                  flush=True)
            del comp, f
        except Exception as e:
            R[cname] = dict(error=type(e).__name__ + ': ' + str(e).splitlines()[0][:200])
            print('   %-7s FAILED: %s' % (cname, R[cname]['error']), flush=True)
    if all(k in R and 'error' not in R[k] for k in ('ref_old', 'ref_prox')):     # the better reference per lambda
        use = [R['ref_old'] if a <= b else R['ref_prox'] for a, b in zip(R['ref_old']['F_A'], R['ref_prox']['F_A'])]
        R['best'] = {k: [u[k][j] for j, u in enumerate(use)] for k in ('F_A', 'AIC_TL', 'chi2_kin', 'lnL', 'm_eff_kin',
                                                                       'm_eff_star')}
        R['best']['t'] = float('nan')
        print('   reference per lambda: %s (ref_prox - ref_old F_A %s)'
              % (['old' if a <= b else 'prox' for a, b in zip(R['ref_old']['F_A'], R['ref_prox']['F_A'])],
                 np.round(np.array(R['ref_prox']['F_A']) - np.array(R['ref_old']['F_A']), 2).tolist()), flush=True)
    if 'prox100' in R and 'rho' in R['prox100']:
        print('   the ADMM penalty per lambda (rho_lambda): %s' % np.round(R['prox100']['rho'], 3).tolist(), flush=True)
    del lib, stg
os.makedirs(WS + 'results/discrete_test', exist_ok=True)
json.dump(RESULTS, open(WS + 'results/discrete_test/lambda_shared_v3.json', 'w'), indent=1)"""

CELL9 = """# 3. Summary (paste this back)"""

CELL10 = """for sname, R in RESULTS.items():
    ref = R.get(REF)
    print('%s (%d columns; library %.1f s); distance to ref per log10 lambda %s:' % (sname, R['n_col'], R['t_lib'], G4))
    for cname, *_ in CONFIGS:
        r = R.get(cname)
        if r is None or 'error' in r:
            print('   %-7s FAILED (%s)' % (cname, (r or {}).get('error', 'not run')[:80]))
            continue
        if ref is None or 'error' in ref or cname == REF:
            dist = ''
        else:
            dA = np.array(r['AIC_TL']) - np.array(ref['AIC_TL'])
            dF = np.array(r['F_A']) - np.array(ref['F_A'])
            dist = '| AIC - ref %s (max |.| %.2f) | F_A - ref %s' % (np.round(dA, 2).tolist(), np.abs(dA).max(),
                                                                     np.round(dF, 2).tolist())
        print('   %-10s %6.1f s for 4 lambdas, per model with the library %5.0f s %s' % (cname, r['t'], R['t_lib'] + r['t'], dist))"""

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
