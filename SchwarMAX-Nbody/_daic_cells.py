CELL14 = r'''# The $\chi^2$ scale: $\sigma_{\Delta\rm AIC}$ between the best minimiser models

Two quantities, after Wang, Thomas & Lipka (2026) and Lipka & Thomas (2021):

**1. Is the noise model right?** $\sigma_{\rm AIC}$, the scatter of one model's AIC over noise
realisations, should sit near the Gaussian floor $\sqrt{2\chi^2}$ (Wang+2026 measure a ratio of 1.13).

**2. The temperature.** Two models refitted to the *same* noise realisations share most of it, so
the significance scale of a $\Delta$AIC is the paired scatter
$$\sigma_{\Delta\rm AIC}=\sigma_{\rm AIC}\sqrt{2(1-\rho)}\,,$$
a property of a model **pair**. It is measured here between real, equally good models: the
`N_TOP` best distinct particles of the minimiser ensemble (cell 13). Every pair is evaluated on the
same `N_CAL` realisations, so `N_TOP` models cost `N_TOP` evaluations and all
`N_TOP(N_TOP-1)/2` pairs come free. The pairs differ in every parameter, $\lambda$ included.
**The adopted $S^2$ is the mean over the pairs** (`ADOPT = 'pairwise'`;
`'gaussian'` keeps $\sqrt{2N_{\rm kin}}$).

*Measured on the IFU-field chain (2026-10-21; 7500 orbits, 24 realisations,
`daic_pair_compare.py`):* the two best posterior models give $\sigma_{\Delta\rm AIC}=23.4$
($\rho=0.938$). The previous random-direction crossing gave 18.1, and $\sqrt{2N_{\rm kin}}=69.8$.
Each $\sigma$ from 24 realisations is uncertain by about $\pm15\%$.

**A different $S^2$ is a different posterior.** Cell 17 records the $S^2$ each chain was run at
(`<chain>.S2.json`) and refuses to resume a chain at another value.'''

CELL15 = r'''N_CAL  = 24                            # noise realisations per model
N_TOP  = 5                             # <<< the best N_TOP DISTINCT minimiser models -> N_TOP(N_TOP-1)/2 pairs
ADOPT  = 'pairwise'                    # 'pairwise' = the MEAN pairwise sigma_dAIC (the temperature);
                                       # 'gaussian' = sqrt(2 N_kin), the single-model floor

# The noise realisations are the ones ALREADY in dict_data (rows 1..N_CAL; row 0 is zeroed by
# load_data_bootstrap and is skipped by the m_eff path).  Every model is refitted to the SAME rows, so
# any two of them are PAIRED: the common-mode noise cancels in a_i - a_j.
_NROW = int(np.asarray(dict_data['XY_standard_normal']).shape[0]) - 1
assert N_CAL <= _NROW, 'only %d stored noise rows; raise N_BOOTSTRAP in load_data_bootstrap' % _NROW


def _realisations(th):
    """(chi2_kin per realisation, m_eff_kin) -- kept apart so the Gaussian floor uses chi2 alone."""
    r = run_model(jnp.asarray(th), dict_data, NUM_VBIN, RZ_TOT, n_boot=N_CAL)
    return np.asarray(r['chi2_boot_kin'], float), float(r['m_eff_kin'])


# ---- the best N_TOP DISTINCT models of the minimiser ensemble (cell 13: pos, val) --------------
_val = np.asarray(val, float)
DAIC_TOP = []
for _k in np.argsort(_val)[::-1]:
    if np.all(np.isfinite(pos[_k])) and not any(np.allclose(pos[_k], pos[_j]) for _j in DAIC_TOP):
        DAIC_TOP.append(int(_k))
    if len(DAIC_TOP) == N_TOP:
        break
assert len(DAIC_TOP) >= 2, 'need two distinct minimiser models; the ensemble has %d' % len(DAIC_TOP)
spread = np.std(pos, axis=0) + 1e-6

t0 = time.time()
DAIC_AIC = {}
for _k in DAIC_TOP:
    _c2, _me = _realisations(pos[_k])
    _a = _c2 + 2.0 * _me
    if np.all(np.isfinite(_a)):
        DAIC_AIC[_k] = (_c2, _me, _a)
    else:      # a failed model would silently poison every pair it is in
        print('   minimiser model %d: non-finite AIC in %d of %d realisations -- LEFT OUT'
              % (_k, int(np.sum(~np.isfinite(_a))), N_CAL))
_ks = [k for k in DAIC_TOP if k in DAIC_AIC]
assert len(_ks) >= 2, 'fewer than two minimiser models gave a finite AIC'
print('%d models x %d realisations in %.0f s' % (len(DAIC_TOP), N_CAL, time.time() - t0))

c2A, meA, aA = DAIC_AIC[_ks[0]]
SIG_AIC = float(aA.std(ddof=1))
FLOOR   = float(np.sqrt(2.0 * c2A.mean()))      # on chi2, NOT on chi2 + 2 m_eff
print('\nQUESTION 1 -- is the noise model right?   (the best model, %d realisations)' % N_CAL)
print('   <chi2_kin> %.1f over %d points | m_eff_kin %.2f' % (c2A.mean(), N_KIN, meA))
print('   sigma_AIC (one model)        %9.2f' % SIG_AIC)
print('   Gaussian floor sqrt(2 chi2)  %9.2f' % FLOOR)
print('   RATIO                        %9.2f    [Wang+2026: 1.13]' % (SIG_AIC / FLOOR))
print('   sqrt(2 N_kin)                %9.2f' % S2)

print('\nQUESTION 2 -- sigma_dAIC between the best minimiser models (every pair, same realisations)')
print('   %9s %8s %9s %10s %10s %10s %7s' % ('pair', 'sep', 'dlogL', 'dAIC', 'sig_dAIC', 'rho', 'ratio'))
DAIC_PAIRS = []
for _i in range(len(_ks)):
    for _j in range(_i + 1, len(_ks)):
        ki, kj = _ks[_i], _ks[_j]
        ai, aj = DAIC_AIC[ki][2], DAIC_AIC[kj][2]
        d   = float(ai.mean() - aj.mean())
        sd  = float((ai - aj).std(ddof=1))
        rho = float(np.corrcoef(ai, aj)[0, 1])
        sep = float(np.sqrt(np.mean(((pos[ki] - pos[kj]) / spread) ** 2)))
        DAIC_PAIRS.append((ki, kj, sep, float(_val[ki] - _val[kj]), d, sd, rho))
        print('   %4d-%-4d %8.3f %9.3f %+10.2f %10.2f %10.6f %7.3f'
              % (ki, kj, sep, _val[ki] - _val[kj], d, sd, rho, abs(d) / max(sd, 1e-12)))
DAIC_PAIRS = np.asarray(DAIC_PAIRS)
print('   sep = rms parameter difference in ensemble spreads; dlogL from the minimiser (cell 13)')
S2_PAIRWISE = float(np.mean(DAIC_PAIRS[:, 5]))
print('\nmean pairwise sigma_dAIC = %.2f  (median %.2f, range %.2f-%.2f over %d pairs; each +-%.0f%% from %d realisations)'
      % (S2_PAIRWISE, np.median(DAIC_PAIRS[:, 5]), DAIC_PAIRS[:, 5].min(), DAIC_PAIRS[:, 5].max(),
         len(DAIC_PAIRS), 100 / np.sqrt(2 * (N_CAL - 1)), N_CAL))
if ADOPT == 'pairwise' and np.isfinite(S2_PAIRWISE) and S2_PAIRWISE > 0:
    S2_ADOPTED = S2_PAIRWISE
    print('ADOPTED: the mean pairwise sigma_dAIC (ADOPT = %r)' % ADOPT)
else:
    S2_ADOPTED = S2
    print('ADOPTED: sqrt(2 N_kin) = %.2f (ADOPT = %r)' % (S2, ADOPT))
SIGMA_AMPLIFY = jnp.sqrt(S2_ADOPTED)
print('S2 in force for the chain: %.2f   (posterior widths scale as sqrt(S2))' % S2_ADOPTED)'''

GUARD_RESUME = r'''    _p0 = _backend.get_last_sample()
    # A different S2 is a different posterior: never resume a chain at another temperature.
    import json
    _s2file = EMCEE_FILE + '.S2.json'
    assert os.path.isfile(_s2file), (
        'no record of the S2 this chain was run at (%s). Set RESUME = False to start a fresh chain; or, '
        'if you KNOW it was run at the S2 now in force (%.4f), write that record and re-run this cell.'
        % (_s2file, float(S2_ADOPTED)))
    _s2_run = float(json.load(open(_s2file))['S2'])
    assert abs(_s2_run / float(S2_ADOPTED) - 1.0) < 1e-6, (
        'this chain was run at S2 = %.4f, but cell 15 now gives S2 = %.4f. A different temperature is a '
        'different posterior: set RESUME = False (or a new RUN_TAG) to start a fresh chain.'
        % (_s2_run, float(S2_ADOPTED)))'''

GUARD_RESET = r'''    _backend.reset(EMCEE_WALKERS, NDIM)          # DELETES whatever was in the file
    import json
    json.dump({'S2': float(S2_ADOPTED)}, open(EMCEE_FILE + '.S2.json', 'w'))     # the temperature of THIS chain'''
