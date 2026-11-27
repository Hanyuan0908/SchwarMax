#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_speed.ipynb: runs the notebook's own code cells in one namespace,
with cell 2's Colab block (Drive mount, jax install, GPU check) cut off and DRIVE_FOLDER at the local package, a
200 + 20-orbit library, and two models per call (sections E and F). Checks only that the notebook runs (the CPU has no memory
statistics, so the batch choice and the memory estimates print n/a or 0). A watchdog stops it above MEM_LIMIT_GB
(default 10).
Usage (astro312): python test_hybrid_speed_nb.py
"""
import json
import os
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_speed.ipynb')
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


setup, data, settings, base, solver, star, pass1, vm, fast, summary = cells
setup = setup[setup.index('\nimport os, sys\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
settings = sub(settings, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 200, 20')
vm = sub(vm, "for n in (2, 4):", "for n in (2,):")
fast = sub(fast, "for n in (2, 4, 6, 8):", "for n in (2,):")
ns = {}
for name, code in (('setup', setup), ('data', data), ('settings', settings), ('A baseline', base),
                   ('B solver', solver), ('C star kernel', star), ('D pass 1', pass1), ('E vmap', vm),
                   ('F fast', fast), ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB' % watchdog.peak)
