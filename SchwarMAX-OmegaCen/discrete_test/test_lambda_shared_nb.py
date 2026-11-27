#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_lambda_shared.ipynb: the notebook's own code cells in one namespace, with cell
2's Colab block cut off and DRIVE_FOLDER at the local package; tiny libraries (50 + 5 and 100 + 10 orbits), one timed
call, a short reference; the json written to a temporary folder. It checks only that every cell runs (CPU times and
55-orbit numbers mean nothing). A watchdog stops it above MEM_LIMIT_GB (default 6).
Usage (astro312): python test_lambda_shared_nb.py
"""
import json
import os
import tempfile
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_lambda_shared.ipynb')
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
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
assert len(cells) == 5, 'expected 5 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, settings, run, summary = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
settings = sub(settings, "SIZES = dict(x1=(5000, 500), x2=(10000, 1000))", "SIZES = dict(x1=(50, 5), x2=(100, 10))")
settings = sub(settings, 'N_REP = 2', 'N_REP = 1')
settings = sub(settings, 'REF_IT = dict(n_outer=20, n_inner=300, n_outer_b=20, n_inner_b=300)',
               'REF_IT = dict(n_outer=6, n_inner=200, n_outer_b=6, n_inner_b=200)')
OUT = tempfile.mkdtemp() + '/'
run = sub(run, "os.makedirs(WS + 'results/discrete_test', exist_ok=True)\n", '')
run = sub(run, "open(WS + 'results/discrete_test/lambda_shared_v3.json', 'w')", 'open(%r, "w")' % (OUT + 'lambda_shared_v3.json'))
ns = {}
for name, code in (('setup', setup), ('data', data), ('settings', settings), ('run', run), ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
