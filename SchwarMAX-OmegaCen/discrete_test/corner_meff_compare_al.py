#!/usr/bin/env python3
"""The al_v1 posterior with and without the m_eff correction (2026-11-23; the al_v1 counterpart of
corner_meff_compare.py). Same temperature for both: S2 = the near-twin floor measured at stage 0 (the realisation
scatter is of chi2_kin - 2 ln L_star, so m_eff, fixed per model, does not enter it). Scores:
  - 'AIC_best': chi2_kin - 2 ln L_star + 2 (m_eff_kin + m_eff_star), at each model's AIC-best lambda (the run's score);
  - 'm2lnL_best': chi2_kin - 2 ln L_star, at its own best lambda (no m_eff).
al_v3 (ADDED 2026-11-27): lambda is a parameter (one solve per model at its own log10_lambda): both scores at that
lambda, emulated over the 6 parameters (5 physical + log10_lambda).
Each score gets the notebook's local emulator (window 15 S2 widened to >= 40 models, length scales >= 0.5 spreads,
noise within [0.7, 1.5] x the stage-0 library noise), its cross-validation, and the importance-sampled posterior with
trust 2.0 (the notebook's) and 1.0. Read-only on the run's files; writes corner_meff_compare.png and
meff_compare.json next to them.
Usage (astro312): python corner_meff_compare_al.py [run_dir]
"""
import json
import os
import sys
import warnings

import matplotlib
import numpy as np

matplotlib.use('Agg')
import corner                                                                     # noqa: E402
import matplotlib.pyplot as plt                                                   # noqa: E402

from emulator_hm import HM_PARAMS, summarize, unit_to_plot, wquantile, ess        # noqa: E402
from emulator_local import LocalEmulator, cross_validate, cv_report              # noqa: E402

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE) + '/'
D = (sys.argv[1].rstrip('/') + '/') if len(sys.argv) > 1 else WS + 'results/grid/al_v1/'
SET = json.load(open(D + 'design.json'))['settings']
RANGES, LOG = SET['ranges'], SET['log']
T_TRAIN, N_TRAIN_MIN = SET['t_train']
LS_MIN = SET['ls_min']
P = HM_PARAMS + (('log10_lambda',) if 'log10_lambda' in RANGES else ())      # al_v3: lambda a parameter
RUN = os.path.basename(D.rstrip('/'))
COL = {'AIC_best': '#2a78d6', 'm2lnL_best': '#eb6834'}
LAB = {'AIC_best': 'AIC (with m_eff)', 'm2lnL_best': 'chi2 - 2 ln L (no m_eff)'}

S2 = float(np.mean([a['sigma_twin'] for a in json.load(open(D + 'calibration_stage0.json'))['anchors']]))
_lib = json.load(open(D + 'library_noise_stage0.json'))
_X = np.stack([np.asarray(_lib['AIC'][t]) for t in ['run'] + [t for t in _lib['AIC'] if t.startswith('ic')]])
SIG_LIB = float(np.sqrt(np.mean((_X - _X.mean(1, keepdims=True)).var(0, ddof=1)) / (1 - 1.0 / _X.shape[1])))
NOISE_BOUNDS = (0.7 * SIG_LIB, 1.5 * SIG_LIB)
L_TOT = float(np.sum(json.load(open(WS + 'data/mocks_flat/mge_counts_v2_cz1.2_k0.85_j70.json'))['L']))
meta = json.loads(str(np.load(WS + 'data/mocks_flat/dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz')['meta']))
p_true = dict(meta['truth_params'], inc_deg=meta['inclination_deg'])
TRUTH = [((np.log10(p_true[k]) if LOG.get(k) else p_true[k]) if k in p_true else np.nan) for k in P]
_lo = {k: (np.log10(RANGES[k][0]) if LOG.get(k) else RANGES[k][0]) for k in P}
_sp = {k: ((np.log10(RANGES[k][1]) if LOG.get(k) else RANGES[k][1]) - _lo[k]) for k in P}
_q_min = min(json.load(open(WS + 'data/mocks_flat/mge_counts_v2_cz1.2_k0.85_j70.json'))['q_obs'])


def physical(U):
    i = RANGES['inc_deg'][0] + np.atleast_2d(U)[:, 4] * (RANGES['inc_deg'][1] - RANGES['inc_deg'][0])
    return np.abs(np.cos(np.radians(i))) < _q_min


def f_rem_of(U):
    U = np.atleast_2d(U)
    return 10 ** (_lo['M_rem'] + U[:, 2] * _sp['M_rem']) / ((_lo['ML'] + U[:, 1] * _sp['ML']) * L_TOT)


def log_prior(U):
    f = f_rem_of(U)
    return np.where(f <= SET['f_rem_max'], np.log(np.maximum(f, 1e-300)), -np.inf)


res = [json.loads(l) for l in open(D + 'results.jsonl') if l.strip()]
U = np.array([r['u'] for r in res])
print('S2 = %.2f (stage-0 near-twin floor); library noise %.1f -> emulator noise within [%.1f, %.1f]; %d models'
      % (S2, SIG_LIB, *NOISE_BOUNDS, len(res)))
if 'log10_lambdas' in res[0]:                       # al_v1-v2: every model at a grid of lambdas
    lam = np.array(res[0]['log10_lambdas'])
    lam_aic = np.array([r['log10_lambda_best'] for r in res])
    lam_m2l = lam[np.array([int(np.argmin(r['m2lnL'])) for r in res])]
    pen = np.array([r['AIC_best'] - r['m2lnL'][int(np.argmin(r['AIC']))] for r in res])   # 2 m_eff at the AIC-best lambda
    for name, l in (('AIC', lam_aic), ('chi2 - 2 ln L', lam_m2l)):
        v, n = np.unique(l, return_counts=True)
        print('   best log10 lambda by %-14s %s' % (name + ':', dict(zip(v.tolist(), n.tolist()))))
else:                                               # al_v3: one lambda per model, a parameter
    pen = np.array([r['AIC_best'] - r['m2lnL_best'] for r in res])                     # 2 m_eff at the model's lambda

out, post = {}, {}
for score in ('AIC_best', 'm2lnL_best'):
    y = np.array([r[score] for r in res])
    dA = np.sort(y - y.min())
    tw = max(float(T_TRAIN), dA[min(N_TRAIN_MIN, len(dA)) - 1] / S2 * (1 + 1e-6) + 1e-6)
    em = LocalEmulator(U, y, S2, t_train=tw, ls_min=LS_MIN, noise_bounds=NOISE_BOUNDS)
    cv = cv_report(*cross_validate(em, U, y), S2)['by prediction']
    mp = em.predict_mean(U)
    print('%s: emulator on %d models (window %.0f S2): noise %.1f, length scales %s | CV within 10 S2 rms %.1f bias %+.1f '
          'z %.2f | %d models within 2 S2 of its minimum'
          % (LAB[score], em.n_train, tw, em.noise, np.round(em.ls, 2).tolist(), cv['rms'], cv['bias'], cv['z_rms'],
             int((mp - mp.min() < 2 * S2).sum())))
    out[score] = dict(n_train=em.n_train, window=tw, noise=em.noise, cv=cv)
    for tr in (2.0, 1.0):
        Up, w, mu, sd = em.posterior(2 ** 17, log_prior=log_prior, inside=physical, trust=tr, seed=16)
        Z = unit_to_plot(Up, RANGES, LOG, P)
        s = summarize(Z, w, P)
        fr = wquantile(f_rem_of(Up), w, [0.16, 0.5, 0.84])
        out[score]['trust_%.1f' % tr] = dict(summary=s, f_rem=[float(v) for v in fr], p_gt_1e4=float(w[Z[:, 0] > 4].sum()),
                                            p_lt_1e3=float(w[Z[:, 0] < 3].sum()), sd=float(wquantile(sd, w, [0.5])[0]),
                                            ess=float(ess(w)))
        print('   trust %.1f (ESS %.0f, sd at the posterior %.1f): %s | f_rem %.3f [%.3f, %.3f] | P(M_bh < 1e3) %.2f, '
              'P(> 1e4) %.2f' % (tr, ess(w), wquantile(sd, w, [0.5])[0],
                                 ' | '.join('%s %.3g [%.3g, %.3g]' % (('log ' if LOG.get(k) else '') + k, s[k][1], s[k][0],
                                                                      s[k][2]) for k in P),
                                 fr[1], fr[0], fr[2], w[Z[:, 0] < 3].sum(), w[Z[:, 0] > 4].sum()), flush=True)
        if tr == 2.0:
            post[score] = (Z, w)

# how much does 2 m_eff vary among the good models, and with which parameter?
y = np.array([r['AIC_best'] for r in res])
good = y - y.min() < 10 * S2
Zm = unit_to_plot(U, RANGES, LOG, P)
print('2 m_eff (at the AIC-best lambda) among the %d models within 10 S2 of the best AIC: median %.1f, 16-84%% [%.1f, %.1f]; '
      'correlation with %s' % (good.sum(), *np.percentile(pen[good], [50, 16, 84]),
                               ', '.join('%s %+.2f' % (k, np.corrcoef(Zm[good, j], pen[good])[0, 1]) for j, k in enumerate(P))))
out['two_meff_good'] = dict(n=int(good.sum()), pct_16_50_84=np.percentile(pen[good], [16, 50, 84]).tolist(),
                            corr={k: float(np.corrcoef(Zm[good, j], pen[good])[0, 1]) for j, k in enumerate(P)})
json.dump(dict(S2=S2, sigma_lib=SIG_LIB, scores=out), open(D + 'meff_compare.json', 'w'), indent=1)

rng_box = [(np.log10(RANGES[k][0]), np.log10(RANGES[k][1])) if LOG.get(k) else tuple(RANGES[k]) for k in P]
labels = ['log10 M_bh', 'M/L', 'log10 M_rem', 'log10 a_rem', 'i [deg]', 'log10 lambda'][:len(P)]
fig = None
for score in ('AIC_best', 'm2lnL_best'):
    Z, w = post[score]
    fig = corner.corner(Z, weights=w, fig=fig, labels=labels, range=rng_box, bins=30, smooth=1.0, color=COL[score],
                        levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)), plot_datapoints=False, plot_density=False,
                        fill_contours=False, hist_kwargs=dict(density=True, lw=2), contour_kwargs=dict(linewidths=2))
corner.overplot_lines(fig, [v if np.isfinite(v) else None for v in TRUTH], color='#444444', lw=1, ls='--')
fig.legend(handles=[plt.Line2D([], [], color=COL['AIC_best'], lw=2, label=LAB['AIC_best']),
                    plt.Line2D([], [], color=COL['m2lnL_best'], lw=2, label=LAB['m2lnL_best']),
                    plt.Line2D([], [], color='#444444', ls='--', lw=1, label="the mock's truth")],
           loc='upper right', bbox_to_anchor=(0.97, 0.82), fontsize=12, frameon=False)
fig.suptitle('%s, %d models: the posterior with and without m_eff\nS$^2$ = %.2f for both; local emulator, trust 2.0; '
             '68%% and 95%% contours' % (RUN, len(res), S2), fontsize=12, x=0.42, y=0.97, ha='left')
fig.savefig(D + 'corner_meff_compare.png', dpi=100)
print('wrote', D + 'corner_meff_compare.png')
