#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_noise_budget.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block cut off and DRIVE_FOLDER at the local package; tiny libraries (50 + 5 orbits, 100 + 10 for the 2x
variant), BH grid (1e2, 1e5), IC sets (0, 1); outputs in a temporary folder; the run cell twice (the second time
everything is read back). It checks only that every cell runs (55-orbit numbers mean nothing). A watchdog stops it above
MEM_LIMIT_GB (default 10).
Usage (astro312): python test_noise_budget_nb.py
"""
import json
import os
import tempfile
import threading
import time

import matplotlib
import psutil

matplotlib.use('Agg')
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_noise_budget.ipynb')
LIMIT = float(os.environ.get('MEM_LIMIT_GB', '10'))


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
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
assert len(cells) == 5, 'expected 5 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, settings, run, summary = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
OUT = tempfile.mkdtemp() + '/'
for old, new in (("OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % OUT),
                 ("VARIANTS = dict(old=dict(ic=OLD_IC, n_main=5000, n_tail=500),\n"
                  "                new=dict(ic=NEW_IC, n_main=5000, n_tail=500),\n"
                  "                new_2x=dict(ic=NEW_IC, n_main=10000, n_tail=1000))",
                  "VARIANTS = dict(old=dict(ic=OLD_IC, n_main=50, n_tail=5),\n"
                  "                new=dict(ic=NEW_IC, n_main=50, n_tail=5),\n"
                  "                new_2x=dict(ic=NEW_IC, n_main=100, n_tail=10))"),
                 ('BH_GRID = (1e2, 1e3, 3e3, 1e5)', 'BH_GRID = (1e2, 1e5)'), ('IC_SETS = (0, 1, 2)', 'IC_SETS = (0, 1)')):
    settings = sub(settings, old, new)
ns = {}
for name, code in (('setup', setup), ('data', data), ('settings', settings), ('run', run),
                   ('run again (resume)', run), ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
