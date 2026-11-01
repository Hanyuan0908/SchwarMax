#!/usr/bin/env python
"""Per-orbit health of the orbit library under different integrator settings, float32 or float64.

The library's own initial conditions at one point: the notebook's run_model parameter set-up
(cell 8) and build_model_acc_fourier's IC / orbital-period / step set-up (model.py) are cut out of
their LIVE source and exec'd, so nothing here is retyped.  Every orbit x realisation is then
integrated with the per-orbit vmaps of integrates.py, which return each orbit's validity and its
integrated time.  Printed per setting: the fraction of valid orbits (valid = E_J drift < 10% AND
integrated time > T_total/10 -- an invalid orbit is ZEROED in the library) and the number of
circular periods actually covered (both integrators run a fixed N_max steps), overall and for
orbits seeded inside R = 1 kpc.

    python diagnose_integrator_orbits.py [--x64] [--nsamples 600]
"""
import argparse, json, os, sys, threading, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = argparse.ArgumentParser()
P.add_argument('--nb', default=os.path.join(HERE, 'SchwarMAX_Nbody_AIC_expdisc_field.ipynb'))
P.add_argument('--chain', default=os.path.join(ROOT, 'example', 'emcee_aic_exp_field.h5'))
P.add_argument('--x64', action='store_true', help='float64 (the notebooks and the GPU run float32)')
P.add_argument('--nsamples', type=int, default=600)
P.add_argument('--settings', default='bs23:1e-4:5000,dopri5:2e-5:1800,dopri5:1e-6:5000,dopri5:1e-7:5000',
               help='integrator:rtol:N_max,...')
P.add_argument('--cap', type=float, default=12.0)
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
import jax
if A.x64:
    jax.config.update('jax_enable_x64', True)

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
for i in (4, 6, 8, 10):
    s = cells[i]
    if i == 10 and 't0 = time.time()' in s:
        s = s[:s.index('t0 = time.time()')]
    s = s.replace('N_ORBIT = 7_500', 'N_ORBIT = %d' % A.nsamples)
    exec(compile(s, '<cell %d>' % i, 'exec'), G)
jnp = G['jnp']
import model, integrates

# ---- the point: the chain's max-logP sample
import emcee
b = emcee.backends.HDFBackend(A.chain, read_only=True)
ch, lp = b.get_chain(), b.get_log_prob()
theta = jnp.asarray(ch[np.unravel_index(int(np.argmax(lp)), lp.shape)])


def _cut(src, start, stop):
    """The lines of src from the first `start` up to (excluding) the first `stop` after it, dedented by 4."""
    a = src.index(start)
    z = src.index(stop, a)
    return '\n'.join(l[4:] if l.startswith('    ') else l for l in src[a:z].split('\n'))


# ---- run_model's parameter set-up (cell 8), up to the build_model call
src8 = cells[8]
body = _cut(src8[src8.index('def run_model('):], '    logM_enc, log_c = theta[0], theta[2]', '    X_minmax, Y_minmax = dict_data')
G['theta'] = theta
exec(compile(body, '<run_model set-up>', 'exec'), G)

# ---- build_model_acc_fourier's IC / timescale / step set-up (model.py), up to the integrator call
msrc = open(os.path.join(ROOT, 'model.py')).read()
msrc = msrc[msrc.index('def build_model_acc_fourier('):]
ic = _cut(msrc, "    w0 = dict_data['w0']", '    # integrator= picks the step')
M = dict(vars(model))
M.update(dict_data=G['dict_data'], params_disk_rho=G['params_baryon_rho'], params_halo_pot=G['params_halo_pot'],
         density_func=G['dens'], potential_func=G['pot'], acceleration_func=G['acc'],
         potential_func_axi=G['pot_axi'], density_func_axi=G['dens_axi'],
         jeans_z_int_max=5.0, anisotropy_b=G['ANISO_B'], n_realizations=G['N_REALIZATIONS'], v_sys=0.0)
exec(compile(ic, '<build_model_acc_fourier set-up>', 'exec'), M)
assert (M['atol'], M['rtol'], M['N_max'], M['dt_min'], M['dt_max']) == (1e-7, 1e-4, 5000, 1e-5, 0.3)
w0 = M['w0_new_batch'].reshape(-1, 6)
T_orb = M['T_orb_batch'].ravel()
T_tot = M['T_total_batch'].ravel()
dt0 = M['dt_init_batch'].ravel()
R_seed = np.asarray(jnp.sqrt(w0[:, 0] ** 2 + w0[:, 1] ** 2))
dd = G['dict_data']
print('%s | %d orbits (%d seeds x %d realisations) | L_bar %.2f kpc | T_orb median %.4f Gyr'
      % ('float64' if A.x64 else 'float32', w0.shape[0], A.nsamples, G['N_REALIZATIONS'],
         float(10 ** theta[5]), float(np.median(np.asarray(T_orb)))))

grid = (dd['Rzphi_n_grid'], jnp.array([dd['R_minmax'], dd['z_minmax'], dd['phi_minmax']]))
common = lambda rtol, n_max: (
    w0, M['acc_fn'], M['pot_fn'], n_max, T_tot, dt0, M['Omega_bar'], M['atol'], rtol, M['dt_min'], M['dt_max'],
    G['NUM_VBIN'], dd['bin_mapping'], dd['num_per_bin'],
    grid[1], jnp.array([dd['X_minmax'], dd['Y_minmax']]),
    grid[0], jnp.array(dd['nX_nY']), G['RZ_TOT'],
    dd['v0'], dd['s'], M['rotation_matrix'], 100,
    G['F3D_MMAX'], G['F3D_R'][2], G['F3D_Z'][2], G['F3D_LOG'], G['F3D_LOG'],
    G['F3D_R'][0], G['F3D_R'][1], G['F3D_Z'][0], G['F3D_Z'][1], G['F3D_POW_R'], G['F3D_POW_Z'], G['F3D_CLOSE_INNER'])

print('%-22s %7s %8s | periods covered: %6s %6s %6s | inner R<1: %6s %8s | %5s' %
      ('setting', 'valid', 'zeroed', 'p10', 'median', 'p90', 'valid', 'median', 's'))
inner = R_seed < 1.0
for st in A.settings.split(','):
    integ, rtol, n_max = st.split(':')
    rtol, n_max = float(rtol), int(n_max)
    t0 = time.time()
    if integ == 'bs23':
        out = integrates._integrate_adaptive_chunked_fourier_vmap(*common(rtol, n_max))
    else:
        out = integrates._integrate_adaptive_chunked_fourier_dopri5_vmap(*common(rtol, n_max), 4)
    valid, T_int = np.asarray(out[7]), np.asarray(out[9])
    per = T_int / 4.0 / np.asarray(T_orb)          # T_acc sums dt over the 4 bar images
    q = np.percentile(per, [10, 50, 90])
    print('%-22s %6.1f%% %8d | %23s %6.1f %6.1f %6.1f | %9.1f%% %8.1f | %5.0f   (RSS %.1f GB)'
          % ('%s rtol %g N %d' % (integ, rtol, n_max), 100 * valid.mean(), int((valid < 0.5).sum()), '',
             q[0], q[1], q[2], 100 * valid[inner].mean(), np.median(per[inner]), time.time() - t0, _rss_gb()),
          flush=True)
