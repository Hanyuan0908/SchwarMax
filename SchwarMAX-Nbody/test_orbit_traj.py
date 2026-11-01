#!/usr/bin/env python
"""orbit_traj (the DOPRI5 digital-twin path) against the fit's own integrator, at one point of a chain.

  1. MAPS: get_model_with_orbit_acc_fourier_dopri5 against build_model_acc_fourier(integrator='dopri5',
     n_realizations=1) with the demo notebook's settings: same ICs, step and binning, so the NNLS
     weights and the maps must agree to float32 rounding.
  2. KNOTS: with n_traj = 8, a CubicSpline through every 2nd knot (= n_traj 4) and through every 8th
     (= the step ends only), evaluated at the left-out knots, against the integrator's own dense
     output there.
  3. PARTICLES: sample_orbit_particles, projected through the same rotation onto the same Voronoi
     bins, with the GH moments taken on the same (v0, s) and the model's normalisation: the particle
     maps against the model maps, and both against the data.

    python test_orbit_traj.py [--nsamples 600] [--ntraj 8] [--nstar 1000000] [--skip-maps]
"""
import argparse, json, os, sys, threading, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = argparse.ArgumentParser()
P.add_argument('--nb', default=os.path.join(HERE, 'example_schwarmax_aic.ipynb'))
P.add_argument('--analysis', default=os.path.join(HERE, 'example_analysis_aic.ipynb'))
P.add_argument('--chain', default=os.path.join(ROOT, 'example', 'emcee_aic_exp_field_den3_dp5_nsub2.h5'))
P.add_argument('--nsamples', type=int, default=600)
P.add_argument('--ntraj', type=int, default=8)
P.add_argument('--nstar', type=int, default=1_000_000)
P.add_argument('--skip-maps', action='store_true', help='skip test 1 (one model call fewer)')
P.add_argument('--cap', type=float, default=7.0, help='abort if RSS exceeds this many GB')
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
H = open(os.path.join(HERE, 'compare_integrators.py')).read()
HEADER = H[H.index("HEADER = '''") + 12:H.index("''' % (ROOT, ROOT)")] % (ROOT, ROOT)
G = {'__name__': '__main__'}
exec(compile(HEADER, '<header>', 'exec'), G)
cells = [''.join(c['source']) for c in json.load(open(A.nb))['cells']]
for i in (4, 6, 8):
    exec(compile(cells[i].replace('N_ORBIT = 7_500', 'N_ORBIT = %d' % A.nsamples), '<cell %d>' % i, 'exec'), G)
_an = [''.join(c['source']) for c in json.load(open(A.analysis))['cells']]
_src = next(c for c in _an if 'def unpack_params' in c)
_src = _src[_src.index('def unpack_params'):]
exec(compile(_src[:_src.index('return params_halo_pot, params_baryon_rho') + 41], '<unpack_params>', 'exec'), G)

import jax, jax.numpy as jnp
from model import build_model_acc_fourier
from orbit_traj import get_model_with_orbit_acc_fourier_dopri5, sample_orbit_particles
from ghmoments import gauss, H1, H2, H3, H4
from utils import assign_regular_grid
from constants import KPCGYR_TO_KMS

import emcee
b = emcee.backends.HDFBackend(A.chain, read_only=True)
ch, lp = b.get_chain(), b.get_log_prob()
k = np.unravel_index(int(np.argmax(lp)), lp.shape)
theta = np.asarray(ch[k], float)
print('point: max-logP sample of %s (step %d walker %d, logP %.3f); %d orbits'
      % (os.path.basename(A.chain), k[0], k[1], lp[k], A.nsamples))

dd = G['dict_data']
p_halo, p_bar = G['unpack_params'](theta)
dens, pot, acc, pax, dax = G['make_model_funcs'](p_bar, p_halo)
KW = dict(mmax=G['F3D_MMAX'], nR_f=G['F3D_R'][2], nZ_f=G['F3D_Z'][2], log_R=G['F3D_LOG'], log_z=G['F3D_LOG'],
          R_lo_f=G['F3D_R'][0], R_hi_f=G['F3D_R'][1], z_lo_f=G['F3D_Z'][0], z_hi_f=G['F3D_Z'][1],
          n_phi_t=G['F3D_NPHI_T'], n_sub_t=G['F3D_NSUB_T'], sigma_frac_3d=G['SIG_FRAC_An'],
          floor_frac_3d=G['F3D_FLOOR'], v_sys=0.0, pow_R=G['F3D_POW_R'], pow_z=G['F3D_POW_Z'],
          sigma_scheme=G['F3D_SCHEME'], sigma_frac_m0=G['SIG_FRAC_A0'], close_inner=G['F3D_CLOSE_INNER'],
          Rzphi_n_tot=G['RZ_TOT'], Rzphi_n_grid=dd['Rzphi_n_grid'],
          Rzphi_lim_grid=jnp.array([dd['R_minmax'], dd['z_minmax'], dd['phi_minmax']]),
          xy_lim_grid=jnp.array([dd['X_minmax'], dd['Y_minmax']]), xy_n_grid=jnp.array(dd['nX_nY']),
          nnls_maxiter=200, regularization=10.0 ** theta[G['J_LAM']], anisotropy_b=G['ANISO_B'])
NUM_VBIN = G['NUM_VBIN']
NSUB = G['N_SUB_DENSE']

t0 = time.time()
tw = get_model_with_orbit_acc_fourier_dopri5(dens, pot, acc, pax, dax, p_halo, p_bar, dd, NUM_VBIN,
                                             n_sub_dense=NSUB, n_traj=A.ntraj, **KW)
jax.block_until_ready(tw['weights'])
print('twin model: %.1f s, peak RSS %.2f GB; y_traj %s; %d of %d orbits valid'
      % (time.time() - t0, _rss_gb(), tw['y_traj'].shape, int(np.sum(tw['valid'])), A.nsamples), flush=True)

# ---------------------------------------------------------------- 1. maps against the fit's integrator
if not A.skip_maps:
    fit = build_model_acc_fourier(dens, pot, acc, pax, dax, p_halo, p_bar, dd, NUM_VBIN,
                                  n_realizations=1, integrator='dopri5', n_sub_dense=NSUB, **KW)
    w_a, w_b = np.asarray(tw['weights']), np.asarray(fit['weights'])[0]
    print('\n1. maps: twin vs build_model_acc_fourier(dopri5, n_realizations=1)   [peak RSS %.2f GB]' % _rss_gb())
    print('   weights   max|dw|/max w = %.2e   sum %.6e vs %.6e' % (np.max(np.abs(w_a - w_b)) / w_b.max(), w_a.sum(), w_b.sum()))
    for key in ('surface_density', 'h1', 'h2', 'h3', 'h4', 'density_3d_model'):
        a, c = np.asarray(tw[key])[0], np.asarray(fit[key])[0]
        print('   %-16s max|diff| = %.2e  (scale %.3e)' % (key, np.max(np.abs(a - c)), np.max(np.abs(c))))
    del fit

# ---------------------------------------------------------------- 2. knots: spline error
from scipy.interpolate import CubicSpline
Y = np.asarray(tw['y_traj'], float)[:, 0]          # (n_orb, N_max*n_traj + 1, 6) kpc, km/s
T = np.asarray(tw['t_traj'], float)[:, 0]
W = np.asarray(tw['weights'], float)
nt = A.ntraj
top = np.argsort(W)[::-1][:min(60, int(np.sum(W > 0)))]
print('\n2. knots: spline through a subset of the n_traj = %d knots vs the dense output at the rest '
      '(the %d heaviest orbits)' % (nt, top.size))
for keep_every, label in ((2, 'n_traj %d' % (nt // 2)), (nt, 'step ends only')):
    ex, ev, scale_r, scale_v = [], [], [], []
    for o in top:
        ys, ts = Y[o, 1:].reshape(-1, nt, 6), T[o, 1:].reshape(-1, nt)
        ok = np.isfinite(ts[:, 0])
        ys, ts = ys[ok], ts[ok]
        sel = np.zeros(nt, bool); sel[keep_every - 1::keep_every] = True
        tk = np.concatenate([[T[o, 0]], ts[:, sel].ravel()]); yk = np.concatenate([Y[o, :1], ys[:, sel].reshape(-1, 6)])
        m = np.concatenate([[True], np.diff(tk) > 0])
        sp = CubicSpline(tk[m], yk[m], axis=0)
        tl, yl = ts[:, ~sel].ravel(), ys[:, ~sel].reshape(-1, 6)
        d = sp(tl) - yl
        ex.append(np.linalg.norm(d[:, :3], axis=1)); ev.append(np.linalg.norm(d[:, 3:], axis=1))
        scale_r.append(np.median(np.linalg.norm(yl[:, :3], axis=1))); scale_v.append(np.median(np.linalg.norm(yl[:, 3:], axis=1)))
    ex, ev = np.concatenate(ex), np.concatenate(ev)
    print('   %-15s |dx| median %.2e p99 %.2e max %.2e kpc   |dv| median %.2e p99 %.2e max %.2e km/s'
          '   (orbit scales: r ~ %.2f kpc, v ~ %.0f km/s)'
          % (label, np.median(ex), np.percentile(ex, 99), ex.max(), np.median(ev), np.percentile(ev, 99), ev.max(),
             np.median(scale_r), np.median(scale_v)))

# ---------------------------------------------------------------- 3. particles against the model maps
t0 = time.time()
S = sample_orbit_particles(tw['y_traj'], tw['t_traj'], tw['weights'], A.nstar, seed=1,
                           mass_per_orbit=tw['mass_per_orbit'])
print('\n3. particles: %d drawn in %.1f s' % (A.nstar, time.time() - t0))
xv, m_i = S['xv'], S['mass']
Rm = np.asarray(tw['rotation_matrix'], float)
xr, vr = xv[:, :3] @ Rm.T, xv[:, 3:] @ Rm.T
nX, nY = [int(v) for v in np.asarray(dd['nX_nY'])]
Xmm, Ymm = np.asarray(dd['X_minmax'], float), np.asarray(dd['Y_minmax'], float)
idx = np.asarray(assign_regular_grid(jnp.asarray(xr[:, :2]), grid_min=jnp.array([Xmm[0], Ymm[0]]),
                                     grid_max=jnp.array([Xmm[1], Ymm[1]]), n_bins=jnp.array([nX, nY]),
                                     strides=jnp.array([1, nX])))
inside = idx < nX * nY
vb = np.asarray(dd['bin_mapping'])[idx[inside]]
vz, mm = vr[inside, 2], m_i[inside]
v0, s = np.asarray(dd['v0'], float), np.asarray(dd['s'], float)
npb = np.asarray(dd['num_per_bin'], float)
ML = p_bar['mass_to_light_ratio']
pix_pc2 = (Xmm[1] - Xmm[0]) / nX * (Ymm[1] - Ymm[0]) / nY * 1e6
Mb_model = np.bincount(vb, weights=mm, minlength=NUM_VBIN)[:NUM_VBIN]
sd_part = Mb_model / (npb * pix_pc2) / ML                              # luminosity units, as the model's
O = np.asarray(dd['XY_density_data'], float)
M_b = O * ML * npb * pix_pc2                                            # gamma_kin's mass per bin (data)
norm = 1.0 + np.asarray(dd['h4_data'], float) * np.sqrt(6.0) / 4.0
yv = (vz - v0[vb]) / s[vb]
gau = (2 * np.pi) ** -0.5 / s[vb] * np.exp(-0.5 * yv ** 2)
hp = {}
for kk, Hk in ((1, H1), (2, H2), (3, H3), (4, H4)):
    hp[kk] = np.bincount(vb, weights=mm * gau * np.asarray(Hk(yv)), minlength=NUM_VBIN)[:NUM_VBIN] \
        * norm * 2 * np.sqrt(np.pi) * s / M_b
sd_mod = np.asarray(tw['surface_density'])[0]
print('   in-field mass fraction %.4f; particles per bin median %d'
      % (mm.sum() / m_i.sum(), int(np.median(np.bincount(vb, minlength=NUM_VBIN)))))
print('   logSigma particles - model: median %+.4f dex, rms %.4f dex' %
      (np.median(np.log10(sd_part / sd_mod)), np.std(np.log10(sd_part / sd_mod))))
sl = 0.03 / np.log(10)
chi_m = {'logSig': np.mean(((np.log10(sd_mod) - np.log10(O)) / sl) ** 2)}
chi_p = {'logSig': np.mean(((np.log10(sd_part) - np.log10(O)) / sl) ** 2)}
for kk in (1, 2, 3, 4):
    e = np.asarray(dd['h%d_data_err' % kk], float); dat = np.asarray(dd['h%d_data' % kk], float)
    hm = np.asarray(tw['h%d' % kk])[0]
    chi_m['h%d' % kk] = np.mean(((hm - dat) / e) ** 2)
    chi_p['h%d' % kk] = np.mean(((hp[kk] - dat) / e) ** 2)
    print('   h%d particles - model: mean %+.4f, rms %.4f  (data error median %.4f)'
          % (kk, np.mean(hp[kk] - hm), np.std(hp[kk] - hm), np.median(e)))
print('   chi2/bin vs data      ' + '  '.join('%s %.3f' % (k_, v_) for k_, v_ in chi_m.items()) + '   <- model')
print('                         ' + '  '.join('%s %.3f' % (k_, v_) for k_, v_ in chi_p.items()) + '   <- particles')
print('\npeak RSS %.2f GB' % _rss_gb())
