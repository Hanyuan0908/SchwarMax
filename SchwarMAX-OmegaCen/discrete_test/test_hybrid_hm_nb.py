#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_hm.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block (jax install, pip) cut off and DRIVE_FOLDER at the local package; a 50 + 5-orbit library, 3 models
per call, wave 0 of 8 models and 2 waves of 8, a 2^10-point Sobol set, short emcee chains, results in a temporary
folder. The run cell is executed three times: the waves; again (every step read back, nothing rerun); and with
N_WAVES = 3 (one more wave, unless the stopping rule has fired). Section 5 runs against the local copy of the sobol_v1
results. Checks only that the notebook runs (a 55-orbit library gives meaningless AIC values). A watchdog stops it
above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_hybrid_hm_nb.py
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
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_hm.ipynb')
OLD = os.path.join(os.path.dirname(PKG), 'ocen_dynamics', 'results', 'sobol_v1_20261106', 'sobol_v1', 'results.jsonl')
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


setup, data, emu, model, settings, run, compare, summary = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
model = sub(model, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
model = sub(model, 'N_PER_CALL = 4 ', 'N_PER_CALL = 3 ')
for old, new in (('N0 = 256 ', 'N0 = 8 '), ('N_WAVE = 256 ', 'N_WAVE = 8 '), ('N_WAVES = 4 ', 'N_WAVES = 2 '),
                 ('N_Q = 2 ** 18', 'N_Q = 2 ** 10'), ('CV_K = 10', 'CV_K = 4'),
                 ('EMCEE_MAX_STEPS, EMCEE_BLOCK = 20000, 2000', 'EMCEE_MAX_STEPS, EMCEE_BLOCK = 400, 200')):
    settings = sub(settings, old, new)
settings3 = sub(settings, 'N_WAVES = 2 ', 'N_WAVES = 3 ')
run = sub(run, "OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % (tempfile.mkdtemp() + '/'))
compare = sub(compare, "OLD_F = WS + 'results/grid/sobol_v1/results.jsonl'", 'OLD_F = %r' % OLD)
ns = {}
for name, code in (('setup', setup), ('data', data), ('emulator', emu), ('model', model), ('settings', settings),
                   ('run', run), ('run again (resume)', run), ('settings, N_WAVES = 3', settings3),
                   ('run (one more wave)', run), ('wave 0 vs sobol_v1', compare), ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s' % (watchdog.peak, ns['OUT']))
print('files:', sorted(os.listdir(ns['OUT'])))
