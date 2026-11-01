#!/usr/bin/env python
"""Regression gate for the PROJECTED (line-of-sight) Schwarzschild scheme.

Runs test_example_aic_expdisc_nb.py on both exponential-disc notebooks and requires control 5 --
the vmapped likelihood at the truth and at beta + 0.03 rad -- to reproduce the values pinned below.
Every commit to the shared package must pass this, from either workstream (docs/DEVELOPMENT.md).
A change that is MEANT to move these numbers must say so in its commit message and re-pin them here.

Pinned 2026-10-20 at commit 9e629d1: CPU, float32, jax 0.7.2, numpy 2.4.3, the test's defaults
(600 orbits, n_realizations 2, n_boot_meff 3).  Three independent runs gave identical values.
Re-pinned 2026-10-21: the exp notebooks' truth L_bar went from 5.343 to 4.87 kpc (the published
example's), which moves the point the gate evaluates at; the package itself did not change.
Takes ~1 min and ~4 GB per notebook.

    python test_regression_projected.py [--tol 0.01]
"""
import argparse, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
P = argparse.ArgumentParser()
P.add_argument('--tol', type=float, default=0.01, help='absolute logL tolerance')
A = P.parse_args()

PINNED = {
    'SchwarMAX_Nbody_AIC_expdisc.ipynb':       (-257.30835, -282.28104),
    'SchwarMAX_Nbody_AIC_expdisc_field.ipynb': (-180.9246, -190.58885),
    # added 2026-10-21: the same likelihood with the surface density at 3% in logL (NNLS still 1%)
    'SchwarMAX_Nbody_AIC_expdisc_field_den3.ipynb': (-57.335625, -58.962715),
    # added 2026-10-21: the cheap (dAIC + MCMC only) copy of den3 -- it must stay the SAME likelihood
    'SchwarMAX_Nbody_AIC_expdisc_field_den3_mcmc_only.ipynb': (-57.335625, -58.962715),
    # added 2026-10-21: the same with the Dormand-Prince 5(4) integrator (integrator='dopri5') at
    # n_sub_dense = 2 -- this entry pins the DOPRI5 path; the four above pin the BS2(3) one.  Two runs
    # identical.  (n_sub 4, retired the same day, pinned -57.681004 / -56.368.)
    'SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb': (-59.50556, -57.69824),
    # added 2026-10-22: the demonstration notebook -- the best model, so the SAME likelihood as the line above
    'example_schwarmax_aic.ipynb': (-59.50556, -57.69824),
}

failed = []
for nb, vals in PINNED.items():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'test_example_aic_expdisc_nb.py'),
                            '--nb', os.path.join(HERE, nb), '--scratch', os.path.join(scratch, 's'),
                            # '=' form: the values are negative and would parse as options
                            '--expect=%r,%r' % vals, '--tol', str(A.tol)],
                           capture_output=True, text=True)
    ok = r.returncode == 0
    line = [l for l in r.stdout.splitlines() if 'expected' in l or 'vmapped logL' in l]
    print('%-42s %s  (%.0f s)' % (nb, 'PASS' if ok else 'FAIL', time.time() - t0))
    for l in line:
        print('   ' + l.strip())
    if not ok:
        failed.append(nb)
        print('\n'.join(r.stdout.splitlines()[-15:]))
        print('\n'.join(r.stderr.splitlines()[-15:]))

if failed:
    sys.exit('REGRESSION GATE FAILED: %s' % ', '.join(failed))
print('\nREGRESSION GATE PASSED: the projected scheme reproduces its pinned likelihood values.')
