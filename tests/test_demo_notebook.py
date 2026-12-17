"""The remaining cells of 01_run_model.ipynb, shortened: scan, timing, minimiser, temperature, MCMC and corner plot."""
import re

import numpy as np


def test_scan_minimiser_and_temperature(demo):
    G = demo.G
    demo.run('LOG_OM = np', ('LOG_OM = np.round(np.arange(1.10, 1.7001, 0.05), 2)', 'LOG_OM = np.array([1.35, 1.40])'))
    assert np.all(np.isfinite(G['ll_scan']))
    demo.run('N_TIME   = 6', ('N_TIME   = 6', 'N_TIME   = 2'), ('N_REPEAT = 2', 'N_REPEAT = 1'))
    assert np.all(np.isfinite(np.asarray(G['ll_time'])))
    short = (('N_PART     = 8 ', 'N_PART     = 4 '), ('N_ITER     = 120', 'N_ITER     = 1'), ('VMAP_BATCH = 8 ', 'VMAP_BATCH = 2 '))
    demo.run('RUN_MINIMISER = True', *short)
    pos, val = G['pos'].copy(), G['val'].copy()
    assert pos.shape == (4, G['NDIM']) and np.all(np.isfinite(val))
    demo.run('RUN_MINIMISER = True', *short, ('RUN_MINIMISER = True ', 'RUN_MINIMISER = False '))
    assert np.array_equal(G['pos'], pos)
    demo.run('N_CAL  = 24', ('N_CAL  = 24', 'N_CAL  = 3'), ('N_TOP  = 5', 'N_TOP  = 3'))
    assert float(G['S2_ADOPTED']) > 0 and len(G['DAIC_PAIRS']) == 3


def test_mcmc_resumes(demo, tmp_path):
    """The emcee cell on a Gaussian stand-in: a resumed chain continues the stored one exactly."""
    G = dict(demo.G); jnp = G['jnp']; th = np.asarray(G['theta_true'])
    width = jnp.asarray([0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.1, 0.05, 0.1, 0.3])
    G.update(OUT_DIR=str(tmp_path), S2_ADOPTED=G['S2'], SIGMA_AMPLIFY=1.0, MINIMISER_RESULT=str(tmp_path / 'best.npy'),
             model_likelihood=lambda t, dd, nv, nr, sigma_amplify=1.0: -0.5 * jnp.sum(((t - jnp.asarray(th)) / width) ** 2))
    np.save(G['MINIMISER_RESULT'], th)
    cell = demo.cell('EMCEE_STEPS   = 700')
    steps = lambda n: re.sub(r'^EMCEE_STEPS(\s*)=\s*\d+', r'EMCEE_STEPS\1= %d' % n, cell, flags=re.M)
    exec(steps(300), G); first = np.array(G['chain'])
    exec(steps(500), G); second = np.array(G['chain'])
    assert first.shape[0] == 300 and second.shape[0] == 500 and np.array_equal(second[:300], first)
    exec(demo.cell('corner.corner('), G)
