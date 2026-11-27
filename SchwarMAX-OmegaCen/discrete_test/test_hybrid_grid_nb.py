#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_grid.ipynb: runs the notebook's own code cells in one namespace,
with cell 2's Colab block (Drive mount, jax install, GPU check) cut off and DRIVE_FOLDER at the local package, a
50 + 5-orbit library, a 4-point Sobol design at 3 models per call (one call padded), results in a
temporary folder, the run cell executed twice (the second time every model is done), then the design extended
to 8 points (only the 4 new ones run). Checks only that the notebook runs (the CPU has no memory
statistics, so the batch choice and the memory estimates print n/a or 0). A watchdog stops it above MEM_LIMIT_GB
(default 10).
Usage (astro312): python test_hybrid_grid_nb.py
"""
import json
import os
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_grid.ipynb')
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
assert len(cells) == 6, 'expected 6 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


import tempfile
setup, data, model, grid, run, results = cells
setup = setup[setup.index('\nimport os, sys\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
model = sub(model, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
model = sub(model, 'N_PER_CALL = 4 ', 'N_PER_CALL = 3 ')
grid8 = sub(grid, "N_SOBOL = 1024", "N_SOBOL = 8")
grid = sub(grid, "N_SOBOL = 1024", "N_SOBOL = 4")
run = sub(run, "OUT = WS + 'results/grid/%s/' % RUN_TAG", "OUT = %r" % (tempfile.mkdtemp() + '/'))
ns = {}
for name, code in (('setup', setup), ('data', data), ('model', model), ('grid', grid), ('run', run),
                   ('run again (resume)', run), ('design extended to 8', grid8), ('run (4 new)', run),
                   ('results', results)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB' % watchdog.peak)
