#!/usr/bin/env python
"""Execute the demonstration notebook's scan, timing, minimiser and sigma_dAIC cells locally.

test_example_aic_expdisc_nb.py --nb example_schwarmax_aic.ipynb covers cells 4, 6, 8, 10 and the emcee
and corner cells (and the regression gate pins its likelihood).  Here, on a small library, with every
cell after cell 10 found by its content rather than its number:
  1. the Omega-scan cell on a 2-point grid: finite logL, the npz written, and the point at the true
     Omega equal to the likelihood at theta_true
  2. the timing cell with 2 models: a finite logL per model and a positive time per model
  3. the minimiser cell RUNS a short minimisation, saves the ensemble, and the result is its argmax
  4. the minimiser cell with RUN_MINIMISER = False LOADS the same ensemble back
  5. the sigma_dAIC cell measures sigma_dAIC between the best minimiser models and adopts the mean
     over the pairs

    python test_example_demo_nb.py [--nsamples 600]
"""
import argparse, json, os, re, sys, threading, time, resource, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = argparse.ArgumentParser()
A.add_argument('--nb', default=os.path.join(HERE, 'example_schwarmax_aic.ipynb'))
A.add_argument('--nsamples', type=int, default=600)
A.add_argument('--scratch', default=os.path.join(HERE, '_test_demo_scratch'))
A.add_argument('--cap', type=float, default=7.0, help='abort if RSS exceeds this many GB')
A = A.parse_args()


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 3


def _watch():
    while True:
        time.sleep(0.25)
        if _rss_gb() > A.cap:
            sys.stderr.write('\n*** WATCHDOG: RSS %.2f GB > cap %.1f GB -- ABORTING\n' % (_rss_gb(), A.cap))
            os._exit(42)


threading.Thread(target=_watch, daemon=True).start()
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
H = open(os.path.join(HERE, 'compare_integrators.py')).read()
HEADER = H[H.index("HEADER = '''") + 12:H.index("''' % (ROOT, ROOT)")] % (ROOT, ROOT)
G = {'__name__': '__main__'}
exec(compile(HEADER, '<header>', 'exec'), G)
nb = json.load(open(A.nb))
cell = lambda i: ''.join(nb['cells'][i]['source'])
assert len(nb['cells']) == 22


def find(pattern):
    """The index of the one code cell whose text matches pattern (a line-anchored regex)."""
    hits = [i for i, c in enumerate(nb['cells'])
            if c['cell_type'] == 'code' and re.search(pattern, cell(i), flags=re.M)]
    assert len(hits) == 1, 'expected one cell matching %r, found %s' % (pattern, hits)
    return hits[0]


I_SCAN, I_TIME = find(r'^LOG_OM\s*='), find(r'^N_TIME\s*=')
I_MIN, I_DAIC = find(r'^RUN_MINIMISER\s*='), find(r'^N_CAL\s*=')
assert 10 < I_SCAN < I_TIME < I_MIN < I_DAIC, (I_SCAN, I_TIME, I_MIN, I_DAIC)
print('cells: scan %d, timing %d, minimiser %d, sigma_dAIC %d' % (I_SCAN, I_TIME, I_MIN, I_DAIC))

for i in (4, 6, 8, 10):
    s = cell(i)
    if i == 10:
        s = s[:s.index('t0 = time.time()')]
    s = s.replace('N_ORBIT = 7_500', 'N_ORBIT = %d' % A.nsamples)
    s = s.replace('N_REALIZATIONS = 4', 'N_REALIZATIONS = 2').replace('N_BOOT_MEFF    = 9', 'N_BOOT_MEFF    = 3')
    exec(compile(s, '<cell %d>' % i, 'exec'), G)
    print('   cell %-3d OK  (peak RSS %.2f GB)' % (i, _rss_gb()), flush=True)

shutil.rmtree(A.scratch, ignore_errors=True)
os.makedirs(os.path.join(A.scratch, 'example'))
G['path'] = A.scratch + '/'


def sub(src, pattern, repl):
    out, n = re.subn(pattern, repl, src, flags=re.M)
    assert n == 1, 'cell text changed: %s' % pattern
    return out


# ---------------------------------------------------------------- 1. the Omega scan
s_scan = sub(cell(I_SCAN), r'^LOG_OM\s*=.*$', 'LOG_OM = np.array([1.35, 1.40])')
t0 = time.time()
exec(compile(s_scan, '<cell %d, scan>' % I_SCAN, 'exec'), G)
ll = np.asarray(G['ll_scan'])
assert ll.shape == (2,) and np.all(np.isfinite(ll))
_z = np.load(G['OMEGA_SCAN'])
assert np.array_equal(_z['logL'], ll) and np.array_equal(_z['log_Omega'], [1.35, 1.40])
assert np.isclose(float(G['theta_true'][G['J_OM']]), 1.40)
_l0 = float(G['model_likelihood'](G['theta_true'], G['dict_data'], G['NUM_VBIN'], G['RZ_TOT'],
                                  G['jnp'].sqrt(G['S2'])))
assert ll[1] == _l0, (ll[1], _l0)
print('\n1. scan cell: 2 points in %.0f s, logL %s; the point at the truth = logL(theta_true) exactly'
      % (time.time() - t0, np.round(ll, 3).tolist()))
print('   PASS')

# ---------------------------------------------------------------- 2. the timing cell
s_time = sub(cell(I_TIME), r'^N_TIME\s*=\s*\d+', 'N_TIME   = 2')
s_time = sub(s_time, r'^N_REPEAT\s*=\s*\d+', 'N_REPEAT = 1')
t0 = time.time()
exec(compile(s_time, '<cell %d, timing>' % I_TIME, 'exec'), G)
lt = np.asarray(G['ll_time'])
assert lt.shape == (2,) and np.all(np.isfinite(lt)) and len(G['_dt']) == 1 and G['_dt'][0] > 0
print('\n2. timing cell with 2 models in %.0f s (incl. compile): logL %s, %.1f s per model'
      % (time.time() - t0, np.round(lt, 3).tolist(), G['_dt'][0] / 2))
print('   PASS')

# ---------------------------------------------------------------- 3. run the minimiser
s13 = cell(I_MIN)
s13 = sub(s13, r'^N_PART\s*=\s*\d+', 'N_PART     = 4')
s13 = sub(s13, r'^N_ITER\s*=\s*\d+', 'N_ITER     = 1')
s13 = sub(s13, r'^VMAP_BATCH\s*=\s*\d+', 'VMAP_BATCH = 2')
t0 = time.time()
exec(compile(s13, '<cell %d, run>' % I_MIN, 'exec'), G)
pos, val = np.array(G['pos']), np.array(G['val'])
assert pos.shape == (4, G['NDIM']) and np.all(np.isfinite(val))
assert np.array_equal(G['best'], pos[np.argmax(val)])
assert np.array_equal(np.load(G['MINIMISER_RESULT']), pos[np.argmax(val)])
print('\n3. minimiser cell ran 4 particles x 2 evaluations in %.0f s; best logL %.3f; ensemble saved'
      % (time.time() - t0, val.max()))
print('   PASS')

# ---------------------------------------------------------------- 4. load it back
exec(compile(sub(s13, r'^RUN_MINIMISER\s*=\s*True', 'RUN_MINIMISER = False'), '<cell %d, load>' % I_MIN, 'exec'), G)
assert np.array_equal(G['pos'], pos) and np.array_equal(G['val'], val) and np.array_equal(G['best'], pos[np.argmax(val)])
print('\n4. minimiser cell with RUN_MINIMISER = False loads the same ensemble')
print('   PASS')

# ---------------------------------------------------------------- 5. sigma_dAIC
s15 = sub(cell(I_DAIC), r'^N_CAL\s*=\s*\d+', 'N_CAL  = 3')
s15 = sub(s15, r'^N_TOP\s*=\s*\d+', 'N_TOP  = 3')
t0 = time.time()
exec(compile(s15, '<cell %d>' % I_DAIC, 'exec'), G)
P = G['DAIC_PAIRS']
assert G['DAIC_TOP'][0] == int(np.argmax(val)) and len(P) == 3
assert np.isclose(float(G['S2_ADOPTED']), np.mean(P[:, 5])) and np.isclose(float(G['SIGMA_AMPLIFY']), np.sqrt(float(G['S2_ADOPTED'])))
print('\n5. sigma_dAIC cell: 3 models x 3 realisations in %.0f s; sigma_dAIC %s -> S2 = their mean %.2f'
      % (time.time() - t0, np.round(P[:, 5], 2).tolist(), float(G['S2_ADOPTED'])))
print('   PASS')
shutil.rmtree(A.scratch)
print('\nALL CONTROLS PASS.  peak RSS %.2f GB' % _rss_gb())
