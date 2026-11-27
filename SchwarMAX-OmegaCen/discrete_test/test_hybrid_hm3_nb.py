#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_hm3.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block cut off and DRIVE_FOLDER at the local package; seeded with the local copy of results/grid/hm2_v1
(read only); a 50 + 5-orbit library for the new models and the library-noise section (so their AICs are not comparable
with the seed's: the smoke test checks only that every cell runs); 2 models and 1 new IC set for the library noise;
2 batches of 3 new models; outputs in a temporary folder; sections 4 and 5 run twice (the second time everything is
read back). A watchdog stops it above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_hybrid_hm3_nb.py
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
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm3.ipynb')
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
assert len(cells) == 9, 'expected 9 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, emu, emu_local, model, settings, lib, run, final = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
model = sub(model, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
model = sub(model, 'N_PER_CALL = 4', 'N_PER_CALL = 3')
OUT = tempfile.mkdtemp() + '/'
for old, new in (("OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % OUT),
                 ('N_NEW = 512 ', 'N_NEW = 6 '), ('BATCH = 32 ', 'BATCH = 3 '), ('N_POST = 2 ** 17', 'N_POST = 2 ** 11'),
                 ('LIB_N, LIB_IC = 8, (1, 2)', 'LIB_N, LIB_IC = 2, (1,)'),
                 # the smoke test's library is smaller than the seed's: exempt its size from the seed check
                 ("_bad = [k for k in _pipe if SEED_SET['pipeline'].get(k) != _pipe[k]]",
                  "_bad = [k for k in _pipe if SEED_SET['pipeline'].get(k) != _pipe[k] and k not in ('n_main', 'n_tail')]")):
    settings = sub(settings, old, new)
ns = {}
for name, code in (('setup', setup), ('data', data), ('emulator_hm', emu), ('emulator_local', emu_local),
                   ('model', model), ('settings', settings), ('library noise', lib), ('library noise again (read back)', lib),
                   ('active learning', run), ('active learning again (resume)', run), ('final', final)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
