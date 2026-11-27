#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_hybrid_al.ipynb: runs the notebook's own code cells in one namespace, with
cell 2's Colab block cut off and DRIVE_FOLDER at the local package; a 50 + 5-orbit library; stage 0 of 8 models; the
temperature at 1 anchor and the library noise at 2 models with 1 new IC set (sections 5 and 8); batches of 4 (1 of them
Sobol), 8 new models, the emulator window widened to >= 6 models; a 2^11-point posterior; outputs in a temporary
folder; sections 4-6 run twice (the second time everything is read back). It checks only that every cell runs: the
numbers of a 55-orbit library mean nothing. A watchdog stops it above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_hybrid_al_nb.py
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
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_hybrid_al.ipynb')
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
assert len(cells) == 11, 'expected 11 code cells, found %d' % len(cells)


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


setup, data, emu, emu_local, model, settings, stage0, calib, al, final, checks = cells
setup = 'import os, sys\n' + setup[setup.index('\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
model = sub(model, 'N_MAIN, N_TAIL = 10000, 1000 ', 'N_MAIN, N_TAIL = 50, 5 ')
model = sub(model, 'N_PER_CALL = 2 ', 'N_PER_CALL = 3 ')
OUT = tempfile.mkdtemp() + '/'
for old, new in (("OUT = WS + 'results/grid/%s/' % RUN_TAG", 'OUT = %r' % OUT), ('N0 = 256 ', 'N0 = 8 '),
                 ('CAL_N, CAL_TWIN = 4, 1.001', 'CAL_N, CAL_TWIN = 1, 1.001'),
                 ('LIB_N, LIB_IC = 8, (1, 2)', 'LIB_N, LIB_IC = 2, (1,)'),
                 ('T_TRAIN, N_TRAIN_MIN = 15, 40', 'T_TRAIN, N_TRAIN_MIN = 15, 6'),
                 ('BATCH, N_EXPLORE = 32, 4', 'BATCH, N_EXPLORE = 4, 1'), ('N_NEW = 1024 ', 'N_NEW = 8 '),
                 ('N_POST = 2 ** 17', 'N_POST = 2 ** 11')):
    settings = sub(settings, old, new)
final = sub(final, 'ch, tau, steps, acc = emcee_posterior(em, S2, _start, physical, log_prior=_lp_t, progress=True)',
            'ch, tau, steps, acc = emcee_posterior(em, S2, _start, physical, log_prior=_lp_t, block=200, max_steps=400)')
ns = {}
for name, code in (('setup', setup), ('data', data), ('emulator_hm', emu), ('emulator_local', emu_local),
                   ('model', model), ('settings', settings), ('stage 0', stage0), ('temperature and library noise', calib),
                   ('stage 0 again (read back)', stage0), ('temperature and library noise again (read back)', calib),
                   ('active learning', al), ('active learning again (resume)', al), ('final', final),
                   ('self-consistency', checks), ('self-consistency again (read back)', checks)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s: %s' % (watchdog.peak, OUT, sorted(os.listdir(OUT))))
