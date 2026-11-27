#!/usr/bin/env python
"""Dry run of SchwarMAX_OmegaCen_hybrid_al.ipynb's stage 0, active learning and final posterior (sections 4, 6, 7) on a
synthetic AIC with a known posterior, on the CPU, with the notebook's own code cells and settings.
The synthetic AIC ('oracle'), plus independent Gaussian noise of sd SIGMA per evaluation (the same value at the same
point, as for the pipeline's fixed initial conditions):
  - 'gauss' (default): S2 (u - m)^T C^-1 (u - m), with m and C the mean and covariance of the local emulator's
    posterior from the 2048 hm2_v1 models (t_train 15, trust 1): a posterior of hm2's centre, widths and correlations,
    with walls everywhere;
  - 'fit40': a LocalEmulator fitted to the hm2_v1 models within 40 S2 of their minimum (its mean). Rejected as a test
    function: it is nearly flat along two directions and extrapolates a valley to the box corner that no model
    supports (devlog 2026-11-22).
Its posterior at S2 is computed exactly (importance sampling of the oracle's mean over the whole box) and every
batch's posterior is compared with it. Caveat: the noise is white and the surface smooth, so the test is optimistic
about the number of models; it tests the logic (window widening, exploration, trust region, stopping rule) from zero.
Section 5 is replaced by S2 = 7.84 and a library noise of SIGMA (the hm2 measurements); section 8 is skipped.
Usage (astro312): python test_al_synthetic.py [--sigma 14.5] [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time

import matplotlib
import numpy as np
import psutil

matplotlib.use('Agg')
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE) + '/'
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_al.ipynb')
P = argparse.ArgumentParser()
P.add_argument('--sigma', type=float, default=14.5)
P.add_argument('--s2', type=float, default=7.84)
P.add_argument('--out', default=None)
P.add_argument('--mem', type=float, default=6.0)
P.add_argument('--oracle', default='gauss', choices=('gauss', 'fit40'))
P.add_argument('--width', type=float, default=1.0, help="gauss: the oracle posterior's widths x this")
P.add_argument('--n-new', type=int, default=None, help='override N_NEW (to follow the convergence further)')
ARGS = P.parse_args()


def watchdog():
    p = psutil.Process()
    while True:
        rss = p.memory_info().rss / 2**30
        watchdog.peak = max(watchdog.peak, rss)
        if rss > ARGS.mem:
            print('\nMEMORY GUARD: RSS %.2f GB > %g GB, stopping' % (rss, ARGS.mem), flush=True)
            os._exit(3)
        time.sleep(0.5)


watchdog.peak = 0.
threading.Thread(target=watchdog, daemon=True).start()
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
assert len(cells) == 11, 'expected 11 code cells, found %d' % len(cells)
setup, data, emu, emu_local, model, settings, stage0, calib, al, final, checks = cells


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


OUT = (ARGS.out.rstrip('/') + '/') if ARGS.out else tempfile.mkdtemp() + '/'
os.makedirs(OUT, exist_ok=True)
settings = sub(settings, "OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % OUT)
if ARGS.n_new:
    settings = sub(settings, 'N_NEW = 512 ', 'N_NEW = %d ' % ARGS.n_new)
ns = dict(__name__='__al_synthetic__')
for name, code in (('emulator_hm', emu), ('emulator_local', emu_local)):
    exec(compile(code, name, 'exec'), ns)
LocalEmulator, unit_to_plot, summarize, box_sobol = (ns[k] for k in ('LocalEmulator', 'unit_to_plot', 'summarize',
                                                                     'box_sobol'))

# ---- the mock's numbers the settings cell needs (no orbit library is built) ------------------------------------------
_f = np.load(WS + 'data/mocks_flat/dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz')
meta = json.loads(str(_f['meta']))
_mge = json.load(open(WS + 'data/mocks_flat/mge_counts_v2_cz1.2_k0.85_j70.json'))
ns.update(WS=WS, meta=meta, p_true=dict(meta['truth_params'], inc_deg=meta['inclination_deg']),
          mge_obs=dict(L=_mge['L'], sigma_arcsec=_mge['sigma_arcsec'], q_obs=_mge['q_obs']), L_TOT=float(np.sum(_mge['L'])))

# ---- the oracle -----------------------------------------------------------------------------------------------------
t0 = time.time()
D = WS + 'results/grid/hm2_v1/'
_res = [json.loads(l) for l in open(D + 'results.jsonl') if l.strip()]
_U, _y = np.array([r['u'] for r in _res]), np.array([r['AIC_best'] for r in _res])
if ARGS.oracle == 'fit40':
    ORACLE = LocalEmulator(_U, _y, ARGS.s2, t_train=40.0, noise_bounds=(3.0, 40.0))
    print('oracle fit40 (%.0f s): %s' % (time.time() - t0, ORACLE.describe()), flush=True)
else:
    _e = LocalEmulator(_U, _y, ARGS.s2, t_train=15.0, noise_bounds=(3.0, 40.0))
    _Up, _w, _, _ = _e.posterior(2 ** 17, trust=1.0, seed=5)
    _m = np.sum(_w[:, None] * _Up, 0)
    _C = np.cov(_Up.T, aweights=_w)
    _C = _C * ARGS.width ** 2
    _Ci = np.linalg.inv(_C)

    class _Gauss:
        y_min = float(_y.min())

        @staticmethod
        def predict_mean(U):
            V = np.atleast_2d(U) - _m
            return ARGS.s2 * np.einsum('ij,jk,ik->i', V, _Ci, V)
    ORACLE = _Gauss()
    print('oracle gauss (%.0f s): centre %s, sds %s (unit cube)' % (time.time() - t0, np.round(_m, 3).tolist(),
                                                                    np.round(np.sqrt(np.diag(_C)), 3).tolist()), flush=True)


def oracle_noisy(U):
    out = ORACLE.predict_mean(U) + ORACLE.y_min
    for j, u in enumerate(np.atleast_2d(U)):
        h = int.from_bytes(hashlib.sha256(np.round(u, 9).tobytes()).digest()[:8], 'little')
        out[j] += ARGS.sigma * np.random.default_rng(h).standard_normal()
    return out


# ---- a fake model cell: batch_c evaluates the oracle -------------------------------------------------------------------
import jax                                                                     # noqa: E402  (block_until_ready only)
PARAMS = ns['HM_PARAMS']
LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
N_PER_CALL = 4
KEYS = ('AIC', 'chi2_kin', 'lnL_star', 'm_eff_kin', 'm_eff_star', 'AIC_control', 'm_eff_kin_control', 'chi2_3d',
        'chi2_2d', 'omega_max')


def batch_theta(rows):
    rows = list(rows) + [rows[-1]] * (N_PER_CALL - len(rows))
    return {k: np.asarray([r[k] for r in rows], float) for k in PARAMS}


def batch_c(th):
    rows = [{k: float(th[k][j]) for k in PARAMS} for j in range(N_PER_CALL)]
    U = ns['theta_to_unit'](rows, ns['RANGES'], ns['LOG'])
    a = oracle_noisy(U)
    lam_off = np.array([6.0, 3.0, 1.0, 0.0, 2.0, 5.0])
    z = np.zeros((N_PER_CALL, len(LAMBDAS)))
    return dict(AIC=a[:, None] + lam_off, chi2_kin=z, lnL_star=z, m_eff_kin=z, m_eff_star=z, AIC_control=z,
                m_eff_kin_control=z, chi2_3d=z, chi2_2d=z, omega_max=z, AIC_best=a, log10_lambda_best=np.full(N_PER_CALL, 2.0),
                weights=np.zeros((N_PER_CALL, len(LAMBDAS), 2)), valid_fraction=np.ones(N_PER_CALL))


ns.update(jax=jax, PARAMS=PARAMS, LAMBDAS=LAMBDAS, N_PER_CALL=N_PER_CALL, KEYS=KEYS, batch_theta=batch_theta,
          batch_c=batch_c, PIPELINE=dict(synthetic=True, sigma=ARGS.sigma), np=np, json=json, os=os, time=time)
exec('import pickle\nfrom tqdm.auto import tqdm', ns)
calib_fake = ('S2_STAGE0 = S2 = %r\nSIG_EVAL0, SIG_LIB0 = 4.6, %r\nNOISE_BOUNDS = (0.7 * SIG_LIB0, 1.5 * SIG_LIB0)\n'
              "print('synthetic: S2 = %%.2f, library noise %%.1f, emulator noise bounds %%s' %% (S2, SIG_LIB0, NOISE_BOUNDS))"
              % (ARGS.s2, ARGS.sigma))
for name, code in (('settings', settings), ('stage 0', stage0), ('section 5 (synthetic values)', calib_fake)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)

# ---- the oracle's own posterior (the answer) ----------------------------------------------------------------------------
Q = box_sobol(2 ** 18, 99)
ok = ns['physical'](Q) & np.isfinite(ns['log_prior'](Q))
Q = Q[ok]
lw = -ORACLE.predict_mean(Q) / (2 * ARGS.s2) + ns['log_prior'](Q)
wq = np.exp(lw - lw.max())
wq /= wq.sum()
TRUE_POST = summarize(unit_to_plot(Q, ns['RANGES'], ns['LOG']), wq)
print('ORACLE POSTERIOR (ESS %.0f): ' % (1 / np.sum(wq ** 2))
      + ' | '.join('%s %.3g [%.3g, %.3g]' % (k, *[TRUE_POST[k][i] for i in (1, 0, 2)]) for k in PARAMS), flush=True)

for name, code in (('active learning', al), ('final', final)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)

# ---- every batch against the answer ------------------------------------------------------------------------------------
print('AGAINST THE ORACLE (median offset in units of the oracle half-width; width ratio):')
rows = []
for p in ns['POSTS']:
    off = {k: (p['summary'][k][1] - TRUE_POST[k][1]) / (0.5 * (TRUE_POST[k][2] - TRUE_POST[k][0])) for k in PARAMS}
    wr = {k: (p['summary'][k][2] - p['summary'][k][0]) / (TRUE_POST[k][2] - TRUE_POST[k][0]) for k in PARAMS}
    rows.append(dict(batch=p['batch'], n_models=p['n_models'], offset=off, width_ratio=wr, sd=p['sd_at_posterior'][0],
                     trust_sensitivity=p['trust_sensitivity']))
    print('   batch %2d, %4d models: offsets %s (max %.2f) | width ratios %s | sd %.1f | trust x1.5 moves %.2f'
          % (p['batch'], p['n_models'], ' '.join('%+.2f' % off[k] for k in PARAMS), max(abs(v) for v in off.values()),
             ' '.join('%.2f' % wr[k] for k in PARAMS), p['sd_at_posterior'][0], p['trust_sensitivity']), flush=True)
json.dump(dict(sigma=ARGS.sigma, S2=ARGS.s2, oracle=ARGS.oracle, width=ARGS.width, oracle_posterior=TRUE_POST, batches=rows, rule_fired_at=ns['K_RULE']),
          open(OUT + 'synthetic_vs_oracle.json', 'w'), indent=1)
print('done; peak RSS %.2f GB; outputs in %s' % (watchdog.peak, OUT))
