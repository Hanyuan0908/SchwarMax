#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_hm2.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block cut off and DRIVE_FOLDER at the local package; seeded with the local copy of results/grid/hm_v1
(read only); a 50 + 5-orbit library for the new models and the temperature section (so their AICs are not comparable
with the seed's: the smoke test checks only that every cell runs), 1 anchor, waves of 8, 2 waves, a 2^10-point Sobol
set, short emcee chains; outputs in a temporary folder; the run cell twice (the second time everything is read back).
A watchdog stops it above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_hybrid_hm2_nb.py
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
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm2.ipynb')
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
assert len(cells) == 8, 'expected 8 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, emu, model, settings, seedcal, run, summary = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
model = sub(model, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
model = sub(model, 'N_PER_CALL = 4', 'N_PER_CALL = 3')
OUT = tempfile.mkdtemp() + '/'
for old, new in (('N_WAVE, FRAC_OUT, N_WAVES = 256, 0.1, 3', 'N_WAVE, FRAC_OUT, N_WAVES = 8, 0.1, 2'),
                 ('NOISE_FLOOR, LS_MIN, ROTATE, CV_K = 5.0, 0.05, True, 10', 'NOISE_FLOOR, LS_MIN, ROTATE, CV_K = 5.0, 0.05, True, 4'),
                 ('N_Q = 2 ** 18', 'N_Q = 2 ** 10'),
                 ('EMCEE_MAX_STEPS, EMCEE_BLOCK = 20000, 2000', 'EMCEE_MAX_STEPS, EMCEE_BLOCK = 400, 200'),
                 ('CAL_N, CAL_TWIN = 4, 1.001', 'CAL_N, CAL_TWIN = 1, 1.001'),
                 ("OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % OUT)):
    settings = sub(settings, old, new)
# the smoke test's library is smaller than the seed's: exempt its size from the seed check (the notebook refuses it)
seedcal = sub(seedcal, "_bad = [k for k in _pipe if SEED_SET.get(k) != _pipe[k]]",
              "_bad = [k for k in _pipe if SEED_SET.get(k) != _pipe[k] and k not in ('n_main', 'n_tail')]")
ns = {}
for name, code in (('setup', setup), ('data', data), ('emulator', emu), ('model', model), ('settings', settings),
                   ('seed and temperature', seedcal), ('seed and temperature again (read back)', seedcal),
                   ('run', run), ('run again (resume)', run), ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
