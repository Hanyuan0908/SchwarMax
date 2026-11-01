#!/usr/bin/env python
"""Build a CHEAP version of an AIC notebook: the dAIC calibration and the MCMC only.

Input:  an exponential-disc AIC notebook (default the IFU-field, 3%-logL one)
Output: <input>_mcmc_only.ipynb

What is dropped, and what replaces it:
  cell 9    (markdown) no longer refers to the scans or to chi2_report output
  cell 10   the truth is DEFINED but no longer evaluated (chi2_report + logL at the truth: one
            JIT compile and one model evaluation)
  cell 11   the three likelihood scans (27 evaluations)   -> a note
  cell 13   the minimiser (968 evaluations, ~1 h)          -> a LOADER for the minimiser ensemble of
            an earlier run, RUN_TAG PREV_TAG.  Cell 15 needs that ensemble's spread (pos) and best
            point (best); cell 17 starts its walkers around MINIMISER_RESULT.
Everything else is the input notebook's own, byte for byte -- in particular the likelihood, the
dAIC calibration (cell 15), the emcee cell (17), the corner (18) and RUN_TAG, so the chain is the
same likelihood's chain as the full notebook would write, and the analysis scripts map it to the
full notebook.  The cell count stays 19, so test_example_aic_expdisc_nb.py addresses the same cells.

The loaded ensemble's logL values were computed under the PREVIOUS run's likelihood; they only pick
the best point and set the spread, which is all cells 15 and 17 use them for.

--integrator dopri5 (added 2026-10-21) also switches the orbit integrator to Dormand-Prince 5(4) with
dense output (model.py integrator=), which is a DIFFERENT likelihood, so it also gets its own RUN_TAG
(<tag>_dp5) and file (<input>_dp5_mcmc_only.ipynb): cell 8 gains INTEGRATOR / N_SUB_DENSE and passes
them, and cell 2 requires the package features 'dopri5_dense' and 'integrator_fourier'.
--nsub N sets N_SUB_DENSE, the dense-output samples per step (default 2, the production choice since
2026-10-21: 4 cost 117 s/step on Colab against 105 for BS2(3)).  Any N other than 4 is a different
likelihood again, so it adds _nsub<N> to the tag and the file name (4 keeps the plain _dp5 names).

    python build_example_mcmc_only_nb.py [--base SchwarMAX_Nbody_AIC_expdisc_field_den3.ipynb]
                                         [--prev-tag aic_exp_field] [--integrator bs23|dopri5] [--nsub 2]
"""
import argparse, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
A = argparse.ArgumentParser()
A.add_argument('--base', default=os.path.join(HERE, 'SchwarMAX_Nbody_AIC_expdisc_field_den3.ipynb'))
A.add_argument('--prev-tag', dest='prev_tag', default='aic_exp_field',
               help='RUN_TAG of the run whose minimiser ensemble is loaded')
A.add_argument('--integrator', default='bs23', choices=('bs23', 'dopri5'))
A.add_argument('--nsub', type=int, default=2, help='dopri5 only: dense-output samples per step')
A.add_argument('--daic', default='pairwise', choices=('pairwise', 'scan'),
               help="cell 15's temperature: the mean pairwise sigma_dAIC of the best N_TOP minimiser models "
                    "(2026-10-21), or the base notebook's random-direction scan")
A.add_argument('--out', default=None)
A = A.parse_args()
DP5 = A.integrator == 'dopri5'
NSUB_SFX = '' if A.nsub == 4 else '_nsub%d' % A.nsub
A.out = A.out or A.base.replace('.ipynb', ('_dp5%s_mcmc_only.ipynb' % NSUB_SFX) if DP5 else '_mcmc_only.ipynb')
# logL at the IFU-field chain's best fit (7500 orbits, CPU, compare_integrators.py): (1%, 3%) per n_sub
LOGL_AT_BEST = {4: (-67.60, -19.32), 2: (-67.42, -19.44), 1: (-65.69, -19.61)}

nb = json.load(open(A.base))
CELLS = [[c['cell_type'], ''.join(c['source'])] for c in nb['cells']]
assert len(CELLS) == 19, 'the base notebook changed its cell count (%d)' % len(CELLS)
for i, head in ((10, '# The disc and bar shapes and f_bar'), (11, '# The old notebook scans M/L and Omega'),
                (12, '# Optimisation pipeline'), (13, '# Multi-start optimisation'),
                (15, 'N_CAL  = 24'), (17, '# ======')):
    assert CELLS[i][1].startswith(head), 'cell %d is not what this builder expects: %r' % (i, CELLS[i][1][:60])
BASE_TAG = re.search(r"RUN_TAG = '([^']+)'", CELLS[8][1]).group(1)
TAG = BASE_TAG + ('_dp5' + NSUB_SFX if DP5 else '')

# ---------------------------------------------------------------- cell 0: say what this is
if DP5:
    _intro = ('''**This is `%s` with the expensive set-up removed, and with the NEW ORBIT INTEGRATOR:**
Dormand–Prince 5(4) with dense output (`INTEGRATOR = 'dopri5'` in cell 8) instead of the
Bogacki–Shampine 2(3) the other notebooks use. Its galaxy default is rtol 2e-5 over 1800 steps,
10,800 force evaluations per orbit against 15,000, with `N_SUB_DENSE = %d` dense-output samples per
step%s. Everything else in the likelihood is the base notebook's. A different integrator is a different
likelihood, so the chain has its own `RUN_TAG = '%s'` and never resumes a BS2(3) chain.

* **Float32:** do NOT lower the tolerance. At rtol 1e-6 and below the error estimate is roundoff,
  the steps stall and the orbits are zeroed (1e-7: 60%% of the library).
* **The package on Drive must be the current one** (`model.py` AND `integrates.py`); cell 2 checks.''' %
              (os.path.basename(A.base), A.nsub,
               ('. At the field chain\'s best fit (7500 orbits, CPU) it gives logL %.2f (%.2f with the density at 3%%), '
                'against -69.05 (-20.18) for BS2(3)' % LOGL_AT_BEST[A.nsub]) if A.nsub in LOGL_AT_BEST else '',
               TAG))
else:
    _intro = ('''**This is `%s` with the expensive set-up removed.** Nothing in the model or the likelihood
changes; it is the same likelihood, so the chain is written with the same `RUN_TAG = '%s'`.''' %
              (os.path.basename(A.base), TAG))
CELLS[0][1] = ('''# CHEAP RUN: the $\\Delta$AIC calibration and the MCMC only%s

%s

* **No likelihood scans**''' % (' (Dormand–Prince integrator)' if DP5 else '', _intro)) + (''' (cell 11) and **no evaluation at the truth** (cell 10 only defines it).
* **No minimiser** (cell 13): it **loads the minimiser ensemble of an earlier run**,
  `PREV_TAG = '%s'` -- the files `example/minimiser_pos_%s.npy`, `minimiser_val_%s.npy` and
  `minimisation_result_%s.npy`. Their logL values belong to that run's likelihood; here they only
  pick the best point and set the ensemble spread, which is all cells 15 and 17 use.
* Then the $\\Delta$AIC calibration (cell 15) and the MCMC (cell 17), unchanged.

---

''' % (A.prev_tag, A.prev_tag, A.prev_tag, A.prev_tag)) + CELLS[0][1]

# ---------------------------------------------------------------- cell 9: no scans, no chi2_report here
for old, new in (("# Example code for calling the likelihood function\n\nThe mock's generating parameters are known, "
                  "so these scans have a right answer.",
                  "# The ground truth\n\nThe mock's generating parameters are known. This cheap run only DEFINES them, "
                  "for the minimiser table and the corner plot; the full notebook also evaluates the likelihood "
                  "there and scans it."),
                 ("`chi2_report` prints the derived\n$M_\\star$ and $p_{\\rm box}$",
                  "The full notebook's `chi2_report` prints the derived\n$M_\\star$ and $p_{\\rm box}$")):
    assert CELLS[9][1].count(old) == 1, 'cell 9 changed: %r' % old[:50]
    CELLS[9][1] = CELLS[9][1].replace(old, new)

# ---------------------------------------------------------------- cell 10: define, do not evaluate
c10 = CELLS[10][1]
CELLS[10][1] = c10[:c10.index('t0 = time.time()')].rstrip() + '''

# (the full notebook evaluates chi2_report and logL here; this cheap run skips that evaluation)
print('ground truth defined:', ', '.join('%s %.4f' % (n, float(v)) for n, v in zip(param_names, theta_true)))'''

# ---------------------------------------------------------------- cell 11: the scans -> a note
CELLS[11] = ['markdown', '''*The likelihood scans of the full notebook (M/L, $\\Omega$, inclination; 27 evaluations) are
skipped in this cheap run.*''']

# ---------------------------------------------------------------- cells 12-13: load the minimiser
CELLS[12][1] = '''# The minimiser ensemble of an earlier run

The minimiser is not run here. Its saved ensemble is loaded instead: every particle's final
position (`pos`), its logL (`val`) and the best one (`best`). The $\\Delta$AIC calibration below
steps away from `best` in units of the ensemble spread, and the MCMC starts its walkers in a ball
around `best`.'''
CELLS[13][1] = '''# Load the minimiser ensemble of an EARLIER run (no minimisation in this notebook).
PREV_TAG = %r      # <<< the RUN_TAG of the run whose minimiser ensemble to use
MINIMISER_RESULT = os.path.join(path, 'example/minimisation_result_%%s.npy' %% PREV_TAG)
MINIMISER_POS    = os.path.join(path, 'example/minimiser_pos_%%s.npy' %% PREV_TAG)
MINIMISER_VAL    = os.path.join(path, 'example/minimiser_val_%%s.npy' %% PREV_TAG)
for _f in (MINIMISER_RESULT, MINIMISER_POS, MINIMISER_VAL):
    assert os.path.isfile(_f), ('%%s is missing -- run the full notebook with RUN_TAG %%r first, or set '
                                'PREV_TAG to a run whose minimiser files are in example/' %% (_f, PREV_TAG))

pos = np.load(MINIMISER_POS)
val = np.load(MINIMISER_VAL)
best = pos[int(np.argmax(val))]
assert pos.shape[1] == NDIM, 'the loaded ensemble has %%d parameters, this notebook %%d' %% (pos.shape[1], NDIM)
assert np.allclose(best, np.load(MINIMISER_RESULT)), 'minimisation_result does not match the best of the ensemble'
print('loaded the minimiser ensemble of run %%r: %%d particles; best logL %%.4f (under THAT run\\'s likelihood),'
      ' spread %%.4f' %% (PREV_TAG, len(val), val.max(), float(np.std(val))))
print('%%-26s %%11s %%11s %%11s' %% ('parameter', 'truth', 'best fit', 'offset'))
for j, n in enumerate(param_names):
    t = float(np.asarray(theta_true)[j])
    print('%%-26s %%11.4f %%11.4f %%+11.4f' %% (n, t, best[j], best[j] - t))
_jb = param_names.index('beta')
print('\\n   i_true = %%.2f deg | i_fit = %%.2f deg'
      %% (np.degrees(float(np.asarray(theta_true)[_jb])), np.degrees(best[_jb])))''' % A.prev_tag

# ---------------------------------------------------------------- cells 14-15: the temperature
exec(open(os.path.join(HERE, '_daic_cells.py')).read())      # CELL14, CELL15, GUARD_RESUME, GUARD_RESET
if A.daic == 'pairwise':
    assert CELLS[14][1].startswith('# The $\\chi^2$ scale'), 'cell 14 is not what this builder expects'
    CELLS[14][1], CELLS[15][1] = CELL14, CELL15
# ---------------------------------------------------------------- cell 17: one chain, one S2
for old, new in (("    _p0 = _backend.get_last_sample()", GUARD_RESUME),
                 ("    _backend.reset(EMCEE_WALKERS, NDIM)          # DELETES whatever was in the file", GUARD_RESET)):
    assert CELLS[17][1].count(old) == 1, 'cell 17 changed: %r' % old[:50]
    CELLS[17][1] = CELLS[17][1].replace(old, new)

# ---------------------------------------------------------------- dopri5: cells 2 and 8
if DP5:
    _need = "_need = ('fourier3d', 'meff_fourier', 'sigma_scheme', 'pow_spacing')"
    assert CELLS[2][1].count(_need) == 1, 'cell 2 no longer lists the features as expected'
    CELLS[2][1] = CELLS[2][1].replace(_need, _need[:-1] + ", 'dopri5_dense', 'integrator_fourier')")
    c8 = CELLS[8][1]
    for old, new in (
            ("RUN_TAG = '%s'" % BASE_TAG, "RUN_TAG = '%s'" % TAG),
            ("# --- the temperature ---",
             '''# --- the orbit integrator (model.py integrator=; added 2026-10-21) --------------------------
# Dormand-Prince 5(4) with dense output (integrates.py, from SchwarMAX-OmegaCen) instead of the
# Bogacki-Shampine 2(3) of the other notebooks.  Its galaxy default: rtol 2e-5 over 1800 steps,
# N_SUB_DENSE samples per step at weight dt/N_SUB_DENSE -- 10,800 force evaluations per orbit
# against 15,000.%s
# FLOAT32: do NOT lower rtol (integrator_rtol=) below ~2e-5.  At 1e-6 and below the error estimate
# is roundoff, steps stall and orbits are zeroed (1e-7: 60%% of the library; fine only in float64).
INTEGRATOR  = 'dopri5'
N_SUB_DENSE = %d           # dense samples per step.  4 cost 117 s/step on Colab (BS2(3): 105); 2 halves
                          # the binning (CPU -13%%, logL(3%%) -0.12).  Not below 2: 1 inflates m_eff.
                          # Changing it changes the likelihood: give the chain a new RUN_TAG.

# --- the temperature ---''' % (('  At the field chain\'s best fit (7500 orbits, CPU): logL %.2f vs -69.05.' %
                                LOGL_AT_BEST[A.nsub][0]) if A.nsub in LOGL_AT_BEST else '', A.nsub)),
            ("err_den_meff=ERR_DEN_MEFF, n_boot_meff=n_boot)",
             "err_den_meff=ERR_DEN_MEFF, n_boot_meff=n_boot,\n"
             "        integrator=INTEGRATOR, n_sub_dense=N_SUB_DENSE)")):
        assert c8.count(old) == 1, 'cell 8 changed: %r' % old[:60]
        c8 = c8.replace(old, new)
    CELLS[8][1] = c8

# ================================================================= write + guards
cells = []
for t, s in CELLS:
    lines = s.split('\n')
    c = {'cell_type': t, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
    if t == 'code':
        c['execution_count'] = None
        c['outputs'] = []
    cells.append(c)
out = {'cells': cells, 'metadata': nb.get('metadata', {}), 'nbformat': 4, 'nbformat_minor': 5}
code = '\n'.join(s for t, s in CELLS if t == 'code')
assert 'parallel_minimize(' not in code and 'chi2_report(theta_true)' not in code
assert 'best = pos[int(np.argmax(val))]' in code and 'res = np.load(MINIMISER_RESULT)' in code
assert ("RUN_TAG = '%s'" % TAG) in code
assert DP5 == ('integrator=INTEGRATOR, n_sub_dense=N_SUB_DENSE)' in code) == ("INTEGRATOR  = 'dopri5'" in code)
assert len(cells) == 19
json.dump(out, open(A.out, 'w'), indent=1)
print('wrote %s  (19 cells; RUN_TAG %r; integrator %s; loads the minimiser ensemble of %r)'
      % (A.out, TAG, A.integrator, A.prev_tag))
