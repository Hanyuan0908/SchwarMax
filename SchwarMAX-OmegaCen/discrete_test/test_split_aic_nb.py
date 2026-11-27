#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_split_aic.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block cut off and DRIVE_FOLDER at the local package; a 50 + 5-orbit library; A with the 3 best hm_v1
models and M_bh grids of 2 values (+ reference and twin); B with the 4 best hm_v1 models; C on a 2^12-point Sobol set.
It reads the local copy of results/grid/hm_v1 and writes to a temporary folder. A and B run twice (the second time
everything is read back); D with the best BH and no-BH model. Checks only that the notebook runs (a 55-orbit library gives meaningless numbers).
A watchdog stops it above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_split_aic_nb.py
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
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_split_aic.ipynb')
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
assert len(cells) == 10, 'expected 10 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, model, runA, sumA, runB, emu, post, runD, summ = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
OUT = tempfile.mkdtemp() + '/'
model = sub(model, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
model = sub(model, "OUT = HM_DIR ", "OUT = %r " % OUT)
runA = sub(runA, 'A_TOP = 8', 'A_TOP = 3')
runA = sub(runA, 'M_BH_GRID = (1e2, 1e3, 3e3, 1e4, 5e4, 1e5)', 'M_BH_GRID = (1e2, 5e4)')
runB = sub(runB, 'B_MAX = None ', 'B_MAX = 4 ')
post = sub(post, 'N_Q = 2 ** 18', 'N_Q = 2 ** 12')
runD = sub(runD, 'D_N_EACH = 3', 'D_N_EACH = 1')
ns = {}
for name, code in (('setup', setup), ('data', data), ('model', model), ('A', runA), ('A again (resume)', runA),
                   ('A summary', sumA), ('B', runB), ('B again (resume)', runB), ('emulator code', emu),
                   ('C posterior', post), ('D', runD), ('D again (resume)', runD), ('summary', summ)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
