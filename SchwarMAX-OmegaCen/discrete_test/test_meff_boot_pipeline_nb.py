#!/usr/bin/env python
"""CPU smoke test of SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb: runs the notebook's own code cells in one namespace,
with cell 2's Colab block (Drive mount, jax install, GPU check) cut off and DRIVE_FOLDER at the local package, a
50 + 5-orbit library, 2 models of the Sobol run (results.jsonl copied to a temporary folder, from SOBOL_RESULTS), 2 keys,
3 replicas, the run cell executed twice (resume). A stand-in meff_bootstrap.jsonl (made-up values for the 2 models)
exercises the comparison with the test notebook. A watchdog stops it above MEM_LIMIT_GB (default 10).
Usage (astro312): python test_meff_boot_pipeline_nb.py
"""
import json
import os
import shutil
import tempfile
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, 'SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb')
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
SOBOL = os.environ.get('SOBOL_RESULTS', os.path.join(os.path.dirname(PKG), 'ocen_dynamics', 'results', 'sobol_v1_20261106',
                                                      'sobol_v1', 'results.jsonl'))


def sub(s, old, new):
    assert s.count(old) == 1, 'not found exactly once: %r' % old
    return s.replace(old, new)


tmp = tempfile.mkdtemp() + '/'
shutil.copy(SOBOL, tmp + 'results.jsonl')
with open(tmp + 'meff_bootstrap.jsonl', 'w') as f:                  # made-up values, only to run the comparison code
    for i in (9, 25):
        f.write(json.dumps(dict(index=i, star_boot_centred=[10.0, 11.0, 12.0])) + '\n')
setup, data, models, run, summary = cells
setup = setup[setup.index('\nimport os, sys\n# Two Drive layouts work'):]
setup = sub(setup, "DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'", 'DRIVE_FOLDER = %r' % PKG)
models = sub(models, 'N_MAIN, N_TAIL = 5000, 500', 'N_MAIN, N_TAIL = 50, 5')
models = sub(models, 'N_MODELS = 12 ', 'N_MODELS = 2 ')
models = sub(models, 'REPEATS = 3 ', 'REPEATS = 2 ')
models = sub(models, 'N_DRAW_STAR = 20 ', 'N_DRAW_STAR = 3 ')
models = sub(models, "GRID_OUT = WS + 'results/grid/%s/' % RUN_TAG", 'GRID_OUT = %r' % tmp)
ns = {}
for name, code in (('setup', setup), ('data', data), ('models', models), ('run', run), ('run again (resume)', run),
                   ('summary', summary)):
    t0 = time.time()
    print('==== cell:', name, flush=True)
    exec(compile(code, name, 'exec'), ns)
    print('==== %s: %.0f s, peak RSS %.2f GB' % (name, time.time() - t0, watchdog.peak), flush=True)
print('notebook ran on the CPU; peak RSS %.2f GB; outputs in %s' % (watchdog.peak, tmp))
