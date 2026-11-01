#!/usr/bin/env python
"""logL of ONE point with the BS2(3) and the Dormand-Prince 5(4) integrator, through a notebook's own cells.

The notebook's cells 4, 6, 8 and the definitions of 10 are exec'd as written, except that cell 8's
build_model_acc_meff_fourier call gets `integrator=INTEGRATOR` (and, if given, integrator_rtol /
integrator_n_max / n_sub_dense).  run_model is evaluated SERIALLY at the point; the output is one
JSON line per run with the channel chi2, m_eff_kin, the orbits' chi2 against the 3-D target, logL as
the notebook scores it, logL with the surface density at 1% and at 3%, and the wall time.  Run each
integrator in its own process (memory, and so that the jitted run_model is traced afresh):

    python compare_integrators.py --integrator bs23   [--point bestfit|truth] [--nsamples 7500]
    python compare_integrators.py --integrator dopri5 [--rtol 2e-5] [--nmax 1800] [--nsub 4]

--point bestfit = the max-logP sample of --chain (default the IFU-field chain).
"""
import argparse, json, os, sys, threading, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = argparse.ArgumentParser()
P.add_argument('--nb', default=os.path.join(HERE, 'SchwarMAX_Nbody_AIC_expdisc_field.ipynb'))
P.add_argument('--chain', default=os.path.join(ROOT, 'example', 'emcee_aic_exp_field.h5'))
P.add_argument('--point', default='bestfit', choices=('bestfit', 'truth'))
P.add_argument('--integrator', default='bs23', choices=('bs23', 'dopri5'))
P.add_argument('--rtol', type=float, default=None)
P.add_argument('--nmax', type=int, default=None)
P.add_argument('--nsub', type=int, default=4)
P.add_argument('--nsamples', type=int, default=7500, help='orbits (the notebooks use 7500)')
P.add_argument('--repeat', type=int, default=2, help='evaluations; the first includes the compile')
P.add_argument('--out', default=None, help='append the JSON line to this file')
P.add_argument('--cap', type=float, default=12.0, help='abort if RSS exceeds this many GB')
A = P.parse_args()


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

HEADER = '''
import os, sys, time
sys.path.insert(0, %r)
import warnings; warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle, corner
from functools import partial
from tqdm import tqdm
from utils import logMenc_logc_to_logM_logRs, load_data_bootstrap, makeRotationMatrix
from constants import EPSILON, KPCGYR_TO_KMS
from model import build_model_acc_meff_fourier
from potentials import NFW_potential, T3_density, T3_potential, V4_density, V4_potential
from CylindricalSpline import get_phi_m, evaluate_phi, evaluate_phi_axisymmetric, get_acc
path = %r + "/"
''' % (ROOT, ROOT)
G = {'__name__': '__main__'}
exec(compile(HEADER, '<header>', 'exec'), G)
cells = [''.join(c['source']) for c in json.load(open(A.nb))['cells']]

_kw = 'integrator=%r, n_sub_dense=%d' % (A.integrator, A.nsub)
if A.rtol is not None:
    _kw += ', integrator_rtol=%r' % A.rtol
if A.nmax is not None:
    _kw += ', integrator_n_max=%d' % A.nmax
CALL = 'err_den_meff=ERR_DEN_MEFF, n_boot_meff=n_boot)'
for i in (4, 6, 8, 10):
    s = cells[i]
    if i == 10 and 't0 = time.time()' in s:
        s = s[:s.index('t0 = time.time()')]
    if i == 8:
        assert s.count(CALL) == 1, 'cell 8 no longer ends its build_model_acc_meff_fourier call with %r' % CALL
        s = s.replace(CALL, CALL[:-1] + ', ' + _kw + ')')
    s = s.replace('N_ORBIT = 7_500', 'N_ORBIT = %d' % A.nsamples)
    exec(compile(s, '<cell %d>' % i, 'exec'), G)
jnp = G['jnp']
names = list(G['param_names'])

if A.point == 'truth':
    theta = np.asarray(G['theta_true'], float)
else:
    import emcee
    b = emcee.backends.HDFBackend(A.chain, read_only=True)
    ch, lp = b.get_chain(), b.get_log_prob()
    k = np.unravel_index(int(np.argmax(lp)), lp.shape)
    theta = np.asarray(ch[k], float)
    print('best fit = %s step %d walker %d, logP %.3f, L_bar %.3f kpc'
          % (os.path.basename(A.chain), k[0], k[1], lp[k], 10 ** theta[names.index('logL_bar')]))

times = []
for r in range(A.repeat):
    t0 = time.time()
    res = G['run_model'](jnp.asarray(theta), G['dict_data'], G['NUM_VBIN'], G['RZ_TOT'])
    jnp.asarray(res['m_eff_kin']).block_until_ready()
    times.append(time.time() - t0)
    print('   run_model %d: %.1f s  (peak RSS %.2f GB)' % (r, times[-1], _rss_gb()), flush=True)

dd = G['dict_data']
O = np.asarray(dd['XY_density_data']); m = np.asarray(res['surface_density'])[0]
r = np.log10(m + 1e-30) - np.log10(O + 1e-30)
c = {'den_1pct': float(np.nansum((r / (0.01 / np.log(10))) ** 2)),
     'den_3pct': float(np.nansum((r / (0.03 / np.log(10))) ** 2))}
for k_ in (1, 2, 3, 4):
    c['h%d' % k_] = float(np.nansum(((np.asarray(res['h%d' % k_])[0] - np.asarray(dd['h%d_data' % k_]))
                                     / np.asarray(dd['h%d_data_err' % k_])) ** 2))
c['kin'] = sum(c['h%d' % k_] for k_ in (1, 2, 3, 4))
c['m_eff_kin'] = float(res['m_eff_kin'])
c['chi2_3d'] = float(np.sum(((np.asarray(res['density_3d_model']) - np.asarray(res['density_3d']))
                             / np.asarray(res['sig_Rzphi'])) ** 2))
S2 = float(G['S2'])
c['logL_1pct'] = -0.5 * (c['kin'] + 2 * c['m_eff_kin'] + c['den_1pct']) / S2
c['logL_3pct'] = -0.5 * (c['kin'] + 2 * c['m_eff_kin'] + c['den_3pct']) / S2
c['logL_notebook'] = float(G['model_likelihood'](jnp.asarray(theta), dd, G['NUM_VBIN'], G['RZ_TOT'], jnp.sqrt(S2)))
out = dict(integrator=A.integrator, rtol=A.rtol, nmax=A.nmax, nsub=A.nsub, nsamples=A.nsamples, point=A.point,
           notebook=os.path.basename(A.nb), time_first=times[0], time_rest=times[1:], peak_rss_gb=_rss_gb(),
           theta=theta.tolist(), sum_weights=float(np.sum(np.asarray(res['weights']))),
           n_active=int(np.sum(np.asarray(res['weights']) > 1e-8 * np.max(np.asarray(res['weights'])))), **c)
print(json.dumps(out))
if A.out:
    with open(A.out, 'a') as fh:
        fh.write(json.dumps(out) + '\n')
