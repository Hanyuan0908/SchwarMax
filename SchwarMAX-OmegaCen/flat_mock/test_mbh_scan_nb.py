#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb: executes the notebook's own code cells in one
namespace, with
  - cell 2's Colab block (Drive mount, jax 0.7.2 + CUDA install, GPU check) cut off: only its package-path and
    import section runs, with DRIVE_FOLDER pointing at the local package;
  - the 200-orbit dict instead of the 5000-orbit one, three BH masses, results to a scratch directory;
  - the scan cell run twice, so the second run must resume and compute nothing;
  - the residual-map cell with PLOT_MBH = [0, 2e4, 5e4]: 5e4 is not in the test grid, so it exercises the
    compute-if-missing path. Checked: the per-bin residuals reproduce the scan's chi2_kin.
A watchdog stops the process above MEM_LIMIT_GB (default 6). Checks only that the notebook runs; the chi2 of a
200-orbit library mean nothing.
--layout workstream mimics a Drive copy of SchwarMAX-OmegaCen/ with the package source in its top level (symlinks in
a temporary folder); the default `package` is the repository layout (package root with SchwarMAX-OmegaCen/ inside).
Usage (astro312): python test_mbh_scan_nb.py [--out-dir DIR] [--layout package|workstream]
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import time

import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb')
A = argparse.ArgumentParser()
A.add_argument('--out-dir', default=None)
A.add_argument('--layout', default='package', choices=('package', 'workstream'))
A = A.parse_args()
OUT_DIR = (A.out_dir or tempfile.mkdtemp(prefix='mbh_scan_test_')).rstrip('/') + '/'
LIMIT = float(os.environ.get('MEM_LIMIT_GB', '6'))


def watchdog():
    p = psutil.Process()
    while True:
        rss = p.memory_info().rss / 2**30
        watchdog.peak = max(watchdog.peak, rss)
        if rss > LIMIT:
            print('\nMEMORY GUARD: RSS %.2f GB > %g GB, stopping' % (rss, LIMIT), flush=True)
            os._exit(3)
        time.sleep(0.5)


watchdog.peak = 0.
threading.Thread(target=watchdog, daemon=True).start()
os.environ['MPLBACKEND'] = 'Agg'

cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
assert len(cells) == 6, 'expected 6 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, model, scan, results, resid = cells
setup = setup[setup.index('\nimport os, sys\n# Two Drive layouts work'):]
if A.layout == 'workstream':
    FOLDER = os.path.join(tempfile.mkdtemp(prefix='drive_'), 'SchwarMAX-OmegaCen') + '/'
    os.makedirs(FOLDER)
    for f in os.listdir(PKG):
        if f.endswith('.py'):
            os.symlink(os.path.join(PKG, f), FOLDER + f)
    os.symlink(os.path.join(PKG, 'SchwarMAX-OmegaCen', 'data'), FOLDER + 'data')
else:
    FOLDER = PKG
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % FOLDER)
data = sub(data, "DICT_NAME = 'dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz'",
           "DICT_NAME = 'dict_v2_cz1.2_k0.85_j70_gauss_N200_i132.npz'")
model = sub(model, 'MBH_GRID = [0., 2.5e3, 5e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4, 5e4]', 'MBH_GRID = [0., 1e4, 2e4]')
model = sub(model, "RESULTS_DIR = WS + 'results/flat_mock/'", 'RESULTS_DIR = %r' % OUT_DIR)

ns = {}
t0 = time.time()
for name, src in (('setup', setup), ('data', data), ('model', model), ('scan', scan), ('scan again', scan),
                  ('results', results), ('residual maps', resid)):
    t = time.time()
    print('\n===== cell: %s' % name, flush=True)
    exec(compile(src, '<%s>' % name, 'exec'), ns)
    print('----- %s: %.1f s, peak RSS %.2f GB' % (name, time.time() - t, watchdog.peak), flush=True)

rows = json.load(open(ns['OUT']))['rows']
assert ns['WS'] == (FOLDER if A.layout == 'workstream' else PKG + '/SchwarMAX-OmegaCen/'), ns['WS']
assert ns['N_OBS'] == 4 * ns['N_LOS'] + 6 * ns['N_PM'] == 2176, ns['N_OBS']
assert [r['M_bh'] for r in rows] == [0., 1e4, 2e4], [r['M_bh'] for r in rows]
assert all(abs(r['chi2_kin'] - (r['chi2_LOS'] + r['chi2_PM_R'] + r['chi2_PM_T'])) < 1e-3 * r['chi2_kin'] for r in rows)
assert all(len(r['blocks']) == 10 for r in rows)
assert os.path.isfile(ns['RESULTS_DIR'] + ns['RUN_TAG'] + '.png')
for tail in ('_resid_LOS.png', '_resid_PM_radial.png', '_resid_PM_tangential.png', '_cumchi2.png'):
    assert os.path.isfile(ns['RESULTS_DIR'] + ns['RUN_TAG'] + tail), tail
for r in rows:                                            # residual maps = the fitted kinematic chi2, bin by bin
    c = sum(float(np.sum(ns['resid'](n, s, c_, sl, q, r['M_bh']) ** 2)) for n, s, c_, sl, moms in ns['CHANNELS']
            for q in moms) if r['M_bh'] in ns['MODELS'] else None
    if c is not None:
        assert abs(c - r['chi2_kin']) < 1e-3 * r['chi2_kin'], (r['M_bh'], c, r['chi2_kin'])
        print('M_bh %g: chi2 from the residual maps %.2f = scan chi2_kin %.2f' % (r['M_bh'], c, r['chi2_kin']))
print('\nPASS: %d models, chi2_kin %s; total %.0f s, peak RSS %.2f GB; outputs in %s'
      % (len(rows), [round(r['chi2_kin'], 1) for r in rows], time.time() - t0, watchdog.peak, OUT_DIR))
