#!/usr/bin/env python
"""Build the Colab notebook SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb: chi2 of the kinematics against the BH mass,
every other parameter at the flattened mock's truth.

Cell 2 (Colab set-up) reuses the jax 0.7.2 + CUDA 12 install block of the N-body DOPRI5 notebook
(SchwarMAX-Nbody/SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb, cell 2) byte for byte, up to its
package-path section, minus the pip line for blackjax/emcee/corner, which this notebook does not use. The builder
asserts the pieces it cuts on, so it fails if that cell changes shape.

    python build_mbh_scan_nb.py [--out SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb]
Test on the CPU: python test_mbh_scan_nb.py
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
A = argparse.ArgumentParser()
A.add_argument('--out', default=os.path.join(HERE, 'SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb'))
A.add_argument('--setup-from', default=os.path.join(
    PKG, 'SchwarMAX-Nbody', 'SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb'))
A = A.parse_args()

# ---------------------------------------------------------------- cell 2: the tested Colab install block
_src = ''.join(json.load(open(A.setup_from))['cells'][2]['source'])
_CUT = "\nimport os, sys\n# This folder IS the package"
_PIP = ("    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',\n"
        "                    'blackjax', 'fastprogress', 'jaxopt', 'typing-extensions', 'corner', 'emcee'], check=False)\n")
assert _src.count(_CUT) == 1, 'the N-body set-up cell no longer has its package-path section where expected'
assert _src.startswith('# ====') and "TARGET = '0.7.2'" in _src, 'the N-body set-up cell is not the jax 0.7.2 one'
INSTALL = _src[:_src.index(_CUT)]
assert INSTALL.count(_PIP) == 1, 'the blackjax pip line changed'
INSTALL = INSTALL.replace(_PIP, '')

CELL2 = INSTALL + '''
import os, sys
# Two Drive layouts work:
#   (a) the SchwarMAX-OmegaCen folder with the package source (model.py, model_cluster.py, integrates.py, nnls.py,
#       mge_model.py, ...) copied into its top level, next to data/ and results/;
#   (b) the package root (model.py ... at its top level) with the SchwarMAX-OmegaCen/ folder inside it.
# Set DRIVE_FOLDER to the folder that holds model.py if it is named differently.
DRIVE_FOLDER = '/content/drive/MyDrive/SchwarMAX-OmegaCen'
path = None
for _c in (DRIVE_FOLDER, '/content/drive/MyDrive/SchwarMAX-OmegaCen', '/content/drive/MyDrive/SchwarMAX',
           '/content/drive/MyDrive/SchwarMAX-Nbody',
           os.getcwd(), os.path.dirname(os.getcwd()), os.path.dirname(os.path.dirname(os.getcwd()))):
    _c = _c.rstrip('/') + '/'
    if os.path.isfile(_c + 'model.py') and os.path.isfile(_c + 'model_cluster.py'):
        path = _c
        break
assert path is not None, (
    'could not find the SchwarMAX package root (the folder with model.py AND model_cluster.py). '
    'Set DRIVE_FOLDER to it.  Looked first in: %s' % DRIVE_FOLDER)
print('SchwarMAX source:', path)
sys.path.insert(0, path)
# the workstream folder (data/, results/): `path` itself in layout (a), path/SchwarMAX-OmegaCen/ in layout (b)
WS = next((w for w in (path, path + 'SchwarMAX-OmegaCen/') if os.path.isdir(w + 'data/mocks_flat')), None)
assert WS is not None, 'no data/mocks_flat/ in %s or %sSchwarMAX-OmegaCen/' % (path, path)
print('workstream folder:', WS)

import jax, jax.numpy as jnp
import numpy as np, json, time
import matplotlib.pyplot as plt

from utils import makeRotationMatrix
from model_cluster import build_model_cluster_pm, make_cluster_potential

# The cluster builder and its GPU path are recent additions: fail here, not in the middle of the scan, if the
# package on Drive predates them.  'cluster_vmap' matters most: an older model_cluster.py runs n_orb_batch=None as
# ONE ORBIT AT A TIME.
import model as _m
_need = ('dopri5_dense', 'pm_gh', 'mge_cluster', 'admm_scaled', 'cluster_builder', 'cluster_vmap')
_miss = [f for f in _need if f not in getattr(_m, 'SCHWARMAX_FEATURES', ())]
assert not _miss, ('the SchwarMAX on Drive is OLDER than this notebook: missing %s. '
                   'Re-upload model.py, model_cluster.py, integrates.py, nnls.py, mge_model.py to %s' % (_miss, path))
print(jax.devices(), '| x64 =', jax.config.jax_enable_x64)
'''

CELL0 = r'''# $\chi^2$ against the black-hole mass: flattened $\omega$ Cen mock

For each BH mass on a grid, the Schwarzschild model of the flattened, rotating mock
(`v2_cz1.2_k0.85_j70`, true $M_\bullet = 2\times10^4\,M_\odot$) is built with **every other parameter at the
truth**: M/L, the dark remnants (mass and Plummer scale), the inclination (132°) and the distance. The orbit
library is the same for every model: the same starting positions and random numbers, with the velocities
rescaled to each potential.

**What enters where**

| | in the NNLS (the weights) | in the $\chi^2$ of the scan |
|---|---|---|
| 3-D density (Fourier $m=0$ rings of the MGE, 18 × 18 over 0.05–50 pc) | yes, 2% of each ring's mass (+ floor) | **no** |
| 2-D surface density (240 PM bins) | yes, **1%** of the MGE projected into each bin (`TARGET_2D = 'mge'`) | **no** |
| LOS $h_1$–$h_4$ (184 MUSE-like bins) | yes | yes |
| PM radial and tangential $h_2$–$h_4$ (240 HST-like bins each) | yes | yes |
| PM $h_1$ | no (locally corrected PMs carry no mean motion) | no |

So $\chi^2_{\rm kin}$ has $4\times184 + 2\times3\times240 = 2176$ rows. The 2-D target is the MGE, not the star
counts: the counts carry ~4.3% Poisson noise per bin, and at 1% the model is forced to fit that noise (measured at
the truth: $\chi^2_{\rm kin}$ 2216 instead of 1813, 3-D $\chi^2$ 97 instead of 23). The MGE matches the counts to
exactly their Poisson noise, so it is the same information without the noise; this is also how DYNAMITE-type
models build their aperture constraints. The 3-D floor is 0.05 of the mean orbit
mass: without it a few needle-shaped rings on the minor axis, each holding ~1/20 of an orbit, make the fit swing
between equally good libraries (`model_cluster.py`).

**Per model:** two passes. Pass 2 centres the PM Gauss–Hermite basis on the model's own mean PM from pass 1, so
the PM shapes are compared about each one's own mean, as the locally corrected data require.

**Numerics:** float32 on the GPU; DOPRI5 with dense output, rtol 1e-6, 4000 steps, 50 circular periods
(validated for $\omega$ Cen in float32); column-scaled bootstrap ADMM, 500 iterations (at the truth: kinematic
$\chi^2$ within 2.2 of 2000 iterations). All 5000 orbits are integrated in one vmap (~1 GB).

**Files on Drive:** the SchwarMAX-OmegaCen folder with the package source copied into it (or the package root
with SchwarMAX-OmegaCen/ inside: cell 2 accepts both), including the data file of cell 4,
`data/mocks_flat/dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz`. Results go to `results/flat_mock/` of that
folder, and the scan resumes from there after a disconnect.

**Expect noise.** Between models whose potentials differ, a 5000-orbit library scatters by ~15–20 in
$\chi^2_{\rm kin}$ (CPU scan, 2026-10-22), i.e. ~0.25–0.3 in units of the 1σ level $\sqrt{2N_{\rm obs}} = 66$
used below; the BH signal in binned GH maps was of the same size.'''

CELL3 = '''# Load the mock data

The data dictionary written by `flat_mock/make_dict_data.py` holds everything the builder needs:
the orbit starting positions and random numbers, the bin maps (4" pixels over ±420"), the LOS and PM
Gauss–Hermite maps with their errors (`gauss` maps: the noise-free truth plus Gaussian noise with the real data's
bootstrap errors), the surface density in both bin sets, the deprojected MGE (`mge_*`) and the truth.

The 2-D target for the NNLS is set here: by default (`TARGET_2D = 'mge'`) the MGE of the file, projected back onto
the sky and averaged over each bin's pixels, with an error of 1%. `'counts'` uses the mock HST star counts instead
(Poisson noise ~4% per bin: at 1% the model then fits that noise). The LOS bins' surface density, which normalises
the LOS Gauss-Hermite moments, follows the same choice. Only bootstrap 0 (the unperturbed data) is solved: the scan needs nothing else, and it is 20×
cheaper.'''

CELL4 = '''DICT_NAME = 'dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz'
DATA_DIR = WS + 'data/mocks_flat/'

_f = np.load(DATA_DIR + DICT_NAME)
meta = json.loads(str(_f['meta']))
d = {k: _f[k] for k in _f.files if k != 'meta'}
TRUTH = dict(meta['truth_params'])        # ML [Msun per wide-sample star], M_bh [Msun], M_rem [Msun], a_rem [kpc]
N_LOS, N_PM, INC = meta['nLOS'], meta['nPM'], meta['inclination_deg']

TARGET_2D = 'mge'                          # 'mge': the MGE projected into each bin (noise-free); 'counts': star counts
ERR_2D = 0.01                              # 2-D surface-density error IN THE NNLS, fraction of Sigma (not in chi2)


def mge_sigma_bins(mapping, n, sub=4):
    """The file's deprojected MGE projected back onto the sky (q' = sqrt(q^2 sin^2 i + cos^2 i)), averaged over each
    bin's pixels (sub x sub points per pixel) [light / pc^2, the unit of Sigma_pm]."""
    L, S, Q = d['mge_L'], d['mge_S'], d['mge_Q']                    # intrinsic Gaussians, S in kpc
    qp = np.sqrt(Q ** 2 * np.sin(np.radians(INC)) ** 2 + np.cos(np.radians(INC)) ** 2)
    nx, ny = (int(v) for v in d['nX_nY'])
    (x0, x1), (y0, y1) = d['XY_minmax']
    u = (np.arange(sub) + 0.5) / sub
    X, Y = np.meshgrid((x0 + (np.arange(nx)[:, None] + u) * (x1 - x0) / nx).ravel(),
                       (y0 + (np.arange(ny)[:, None] + u) * (y1 - y0) / ny).ravel())
    sp = sum(l / (2 * np.pi * s ** 2 * q) * np.exp(-0.5 * (X ** 2 + (Y / q) ** 2) / s ** 2) for l, s, q in zip(L, S, qp))
    sp = sp.reshape(ny, sub, nx, sub).mean(axis=(1, 3)) / 1e6       # per pc^2
    img = np.asarray(mapping[:-1]).reshape(ny, nx)
    m = img >= 0
    return np.bincount(img[m], weights=sp[m], minlength=n) / np.bincount(img[m], minlength=n)


SIGMA_COUNTS = d['Sigma_pm'].copy()
if TARGET_2D == 'mge':
    d['Sigma_pm'] = mge_sigma_bins(d['pm_bin_mapping'], N_PM)
    d['Sigma_los'] = mge_sigma_bins(d['los_bin_mapping'], N_LOS)
    _r = SIGMA_COUNTS / d['Sigma_pm']
    print('2-D target = MGE: counts / MGE per PM bin median %.4f, rms %.2f%% (Poisson %.2f%%)'
          % (np.median(_r), 100 * np.std(_r), 100 * np.median(d['Sigma_pm_err'] / SIGMA_COUNTS)))
elif TARGET_2D != 'counts':
    raise ValueError("TARGET_2D must be 'mge' or 'counts'")
d['Sigma_pm_err'] = ERR_2D * d['Sigma_pm']
N_BOOT = 1                                 # bootstrap 0 only = the data themselves
d['boot_xy'], d['boot_h'] = d['boot_xy'][:N_BOOT], d['boot_h'][:N_BOOT]

# float32 / int32 for the GPU; the MGE (mge_*) stays NumPy: it builds the potential once, below
DJ = {k: jnp.asarray(v, jnp.int32 if np.issubdtype(v.dtype, np.integer) else jnp.float32)
      for k, v in d.items() if not k.startswith('mge_')}

print('%s: %d orbits x %d, %d LOS bins, %d PM bins, i = %g deg, D = %.2f kpc'
      % (meta['tag'], meta['n_orb'], meta['n_real'], N_LOS, N_PM, INC, meta['distance_kpc']))
print('truth:', {k: float('%.4g' % v) for k, v in TRUTH.items()})
print('PM components:', meta['pm_components'])'''

CELL5 = '''# Model set-up

The potential is M/L × the MGE (one exact spline of the unit-M/L potential, built once) + a Plummer sphere of
dark remnants + a softened point-mass BH. M/L, $M_\\bullet$ and the remnants are traced parameters, so the model
compiles once and every BH mass reuses it.

`BATCH = None` integrates all orbits at once. An integer integrates them in batches of that size (less memory,
slower). **Keep `BATCH` fixed for the whole scan:** a different batch shape changes the float32 rounding, and the
sensitive inner orbits amplify it (up to tens of per cent in a single orbit's contribution; same shape =
bitwise reproducible).'''

CELL6 = '''SIGMA_3D = 0.02          # 3-D ring mass error IN THE NNLS (fraction of each ring's mass); not in chi2
FLOOR_3D_ORB = 0.05      # + in quadrature: 0.05 x the mean mass per orbit (needle rings on the axis)
NNLS_MAXITER = 500       # column-scaled bootstrap ADMM iterations
BATCH = None             # None: every orbit in one vmap (GPU). KEEP FIXED within a scan.
TWO_PASS = True          # pass 2 centres the PM GH basis on the model's own mean PM
MBH_GRID = [0., 2.5e3, 5e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4, 5e4]     # Msun; the truth is 2e4

RUN_TAG = 'mbh_scan_' + DICT_NAME[:-4] + ('' if TARGET_2D == 'counts' else '_2d-' + TARGET_2D)
RESULTS_DIR = WS + 'results/flat_mock/'

dens, pot, acc = make_cluster_potential(d['mge_L'], d['mge_S'], d['mge_P'], d['mge_Q'])
ROT = jnp.asarray(makeRotationMatrix(0., INC, 0.), jnp.float32)

# the kinematic chi2: LOS h1..h4, PM radial (pm0) and tangential (pm1) h2..h4.  NOT rzphi (3-D) or xy (2-D).
KIN = {'LOS': ['h1_los', 'h2_los', 'h3_los', 'h4_los'],
       'PM_R': ['h2_pm0', 'h3_pm0', 'h4_pm0'],
       'PM_T': ['h2_pm1', 'h3_pm1', 'h4_pm1']}
# number of kinematic constraints = moments x bins: 4 N_LOS + 3 N_PM + 3 N_PM.  The 1-sigma Delta chi2 is
# sqrt(2 N_OBS) (Tahmasebzadeh et al. 2022, ApJ 941, 109, Sec. 3.2.1: sqrt(2 n_GH N_kin); Zhu et al. 2018).
N_OBS = sum(N_LOS if k.endswith('_los') else N_PM for ks in KIN.values() for k in ks)
CHI2_SCALE = np.sqrt(2 * N_OBS)


def build(params, dj):
    res = build_model_cluster_pm(dens, pot, acc, params, dj, ROT, N_LOS, N_PM, n_orb_batch=BATCH,
                                 sigma_frac_3d=SIGMA_3D, floor_3d_orb=FLOOR_3D_ORB, nnls_maxiter=NNLS_MAXITER)
    return jax.tree_util.tree_map(np.asarray, res)


def fit_one(m_bh):
    """One model at the truth with M_bh = m_bh; two passes (see the top of the notebook)."""
    params = {k: jnp.float32(v) for k, v in dict(TRUTH, M_bh=m_bh).items()}
    res = build(params, DJ)
    if TWO_PASS:
        V = res['V'][0]                                            # rows: LOS | PM radial | PM tangential
        v0_pm = jnp.asarray(np.stack([V[N_LOS:N_LOS + N_PM], V[N_LOS + N_PM:]]), jnp.float32)
        res = build(params, dict(DJ, v0_pm=v0_pm))
    return res


def summarise(res):
    c = {k: float(v[0]) for k, v in res['chi2'].items()}          # bootstrap 0
    parts = {g: sum(c[k] for k in ks) for g, ks in KIN.items()}
    return dict(chi2_kin=sum(parts.values()), **{'chi2_' + g: v for g, v in parts.items()},
                blocks={k: c[k] for ks in KIN.values() for k in ks},
                nnls_3d=c['rzphi'], nnls_2d=c['xy'],               # for reference only: NOT in chi2_kin
                valid=float(res['valid_fraction']))


SETTINGS = dict(dict=DICT_NAME, truth=TRUTH, TARGET_2D=TARGET_2D, ERR_2D=ERR_2D, SIGMA_3D=SIGMA_3D, FLOOR_3D_ORB=FLOOR_3D_ORB,
                NNLS_MAXITER=NNLS_MAXITER, BATCH=BATCH, TWO_PASS=TWO_PASS, N_BOOT=N_BOOT,
                backend=jax.default_backend())
print('chi2_kin: %d constraints (LOS 4 x %d bins, PM 2 x 3 x %d bins); 1-sigma Delta chi2 = sqrt(2 N) = %.1f'
      % (N_OBS, N_LOS, N_PM, CHI2_SCALE))
print(json.dumps(SETTINGS, indent=1))'''

CELL7 = '''# The scan

One model per BH mass (two passes each). The first model includes the compilation. Results are written after
every model to `RESULTS_DIR/<RUN_TAG>.json`; with `RESUME = True` a rerun skips the masses already done, but only
if the file was written with the same settings.'''

CELL8 = '''RESUME = True
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT = RESULTS_DIR + RUN_TAG + '.json'
MAP_DIR = RESULTS_DIR + RUN_TAG + '_maps/'          # one small npz per model: its maps and weights (bootstrap 0)
os.makedirs(MAP_DIR, exist_ok=True)


def map_file(m_bh):
    return MAP_DIR + 'Mbh_%08.1f.npz' % m_bh


def save_maps(m_bh, res):
    np.savez(map_file(m_bh), weights=res['weights'][0],
             **{k: res[k][0] for k in ('V', 'sigma', 'h1', 'h2', 'h3', 'h4', 'surface_density_pm',
                                       'surface_density_los')})


rows = []
if RESUME and os.path.isfile(OUT):
    _old = json.load(open(OUT))
    if _old['settings'] == json.loads(json.dumps(SETTINGS)):
        rows = _old['rows']
        print('resuming: %d models already in %s' % (len(rows), OUT))
    else:
        raise SystemExit('%s was written with other settings; change RUN_TAG or set RESUME = False' % OUT)
done = {r['M_bh'] for r in rows}

t_all = time.time()
for m_bh in MBH_GRID:
    if m_bh in done:
        continue
    t0 = time.time()
    res = fit_one(m_bh)
    save_maps(m_bh, res)
    row = dict(M_bh=float(m_bh), **summarise(res), seconds=time.time() - t0)
    rows.append(row)
    rows.sort(key=lambda r: r['M_bh'])
    json.dump(dict(settings=SETTINGS, rows=rows), open(OUT, 'w'), indent=1)
    print('M_bh %7.0f: chi2_kin %8.1f  (LOS %7.1f  PM_R %7.1f  PM_T %7.1f)   valid %.4f   %5.0f s'
          % (m_bh, row['chi2_kin'], row['chi2_LOS'], row['chi2_PM_R'], row['chi2_PM_T'], row['valid'],
             row['seconds']), flush=True)
print('done in %.0f s -> %s' % (time.time() - t_all, OUT))'''

CELL9 = r'''# Results: $\chi^2$ against $M_\bullet$

$\Delta\chi^2_{\rm kin}$ is shown in units of $\sqrt{2N_{\rm obs}}$, the 1σ confidence level of
Tahmasebzadeh et al. (2022, ApJ 941, 109, §3.2.1): $\Delta\chi^2 \equiv \sqrt{2\,n_{\rm GH}N_{\rm kin}}$, the
$\chi^2$ fluctuation caused by the model's numerical noise (Zhu et al. 2018). Here the fitted moments differ
between channels, so $N_{\rm obs}$ counts every fitted moment in every bin:
$N_{\rm obs} = 4\times184$ (LOS $V, \sigma, h_3, h_4$) $+\ 2\times3\times240$ (PM radial and tangential
$\sigma, h_3, h_4$) $= 2176$, so $\sqrt{2N_{\rm obs}} = 66.0$. Models below 1 lie within 1σ of the best.

Both panels are relative to the best grid model, so the three channels add up to the total. The parabola through
the five lowest points gives the best mass and the half-width at which it rises by $\sqrt{2N_{\rm obs}}$; the
formal $\Delta\chi^2 = 1$ width is printed for comparison.'''

CELL10 = r'''M = np.array([r['M_bh'] for r in rows])
o = np.argsort(M)
M = M[o]
KEYS = ('chi2_kin', 'chi2_LOS', 'chi2_PM_R', 'chi2_PM_T')
X = {k: np.array([rows[i][k] for i in o]) for k in KEYS}
VALID = np.array([rows[i]['valid'] for i in o])
ib = int(np.argmin(X['chi2_kin']))                         # the best grid model: reference of every Delta
D = {k: (X[k] - X[k][ib]) / CHI2_SCALE for k in KEYS}      # in units of the 1-sigma level sqrt(2 N_OBS)

print('Delta chi2 / sqrt(2 N_obs) = Delta chi2 / %.1f, relative to the best grid model (M_bh = %g)'
      % (CHI2_SCALE, M[ib]))
print('%9s %10s %8s | %7s %7s %7s %7s' % ('M_bh', 'chi2_kin', 'valid', 'total', 'LOS', 'PM_R', 'PM_T'))
for i in range(len(M)):
    print('%9.0f %10.1f %8.4f | %7.2f %7.2f %7.2f %7.2f'
          % (M[i], X['chi2_kin'][i], VALID[i], *(D[k][i] for k in KEYS)))
print('grid models within 1 sigma: %s' % ', '.join('%g' % m for m in M[D['chi2_kin'] < 1]))

best = None
if len(M) >= 3:
    sel = np.sort(np.argsort(X['chi2_kin'])[:min(5, len(M))])
    a, b, c = np.polyfit(M[sel], X['chi2_kin'][sel], 2)
    if a > 0:
        best = -b / (2 * a)
        h1 = np.sqrt(CHI2_SCALE / a)                        # where the parabola has risen by sqrt(2 N_OBS)
        print('parabola through the %d lowest points: M_bh = %.0f +- %.0f Msun (1 sigma, Delta chi2 < %.1f); '
              'truth %.0f   [formal Delta chi2 = 1: +- %.0f]'
              % (len(sel), best, h1, CHI2_SCALE, TRUTH['M_bh'], 1 / np.sqrt(a)))
    else:
        print('the lowest points do not curve upwards: no minimum')

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {'chi2_LOS': '#2a78d6', 'chi2_PM_R': '#eb6834', 'chi2_PM_T': '#1baf7a'}
LAB = {'chi2_LOS': 'LOS $V, \\sigma, h_3, h_4$', 'chi2_PM_R': 'PM radial $\\sigma, h_3, h_4$',
       'chi2_PM_T': 'PM tangential $\\sigma, h_3, h_4$'}
YLAB = r'$\Delta\chi^2_{\rm kin} \,/\, \sqrt{2N_{\rm obs}}$'
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axs[0]
if best is not None:
    ax.axvspan((best - h1) / 1e4, (best + h1) / 1e4, color=GRID, alpha=0.6, lw=0, label='1σ from the parabola')
    mm = np.linspace(M.min(), M.max(), 200)
    ax.plot(mm / 1e4, (np.polyval([a, b, c], mm) - X['chi2_kin'][ib]) / CHI2_SCALE, '--', color=INK2, lw=1,
            label='parabola')
ax.plot(M / 1e4, D['chi2_kin'], 'o-', color=INK, lw=2, ms=6, label='total, $N_{\\rm obs}$ = %d' % N_OBS)
ax.axhline(1, color=INK2, ls=':', lw=1.2)
ax.text(0.99, 1, r'1σ: $\Delta\chi^2 = \sqrt{2N_{\rm obs}}$ = %.0f ' % CHI2_SCALE, transform=ax.get_yaxis_transform(),
        ha='right', va='bottom', color=INK2, fontsize=9)
ax.set_ylabel(YLAB)
ax.set_title(r'Kinematic $\chi^2$ (no density terms)', loc='left')
ax = axs[1]
ax.axhline(0, color=INK2, lw=1)
for k in COL:
    ax.plot(M / 1e4, D[k], 'o-', color=COL[k], lw=2, ms=6, label=LAB[k])
ax.set_ylabel(YLAB)
ax.set_title('Per channel (they add up to the total)', loc='left')
for ax in axs:
    ax.axvline(TRUTH['M_bh'] / 1e4, color=INK2, ls=':', lw=1)
    ax.text(TRUTH['M_bh'] / 1e4, 0.97, ' truth', transform=ax.get_xaxis_transform(), va='top', color=INK2)
    ax.set_xlabel(r'$M_\bullet$ [$10^4\,M_\odot$]')
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle('%s; %d orbits; NNLS: 3-D %g%%, 2-D (%s) %g%%; ADMM %d it' % (meta['tag'], meta['n_orb'], 100 * SIGMA_3D,
             TARGET_2D, 100 * ERR_2D, NNLS_MAXITER), x=0.01, ha='left', fontsize=10, color=INK2)
fig.tight_layout()
fig.savefig(RESULTS_DIR + RUN_TAG + '.png', dpi=130)
plt.show()'''

CELL11 = r'''# Residual maps for a few BH masses

$({\rm data}-{\rm model})/{\rm error}$ per bin for the masses in `PLOT_MBH`, one figure per direction. Only the
fitted moments are shown: LOS $V$, $\sigma$, $h_3$, $h_4$; PM $\sigma$, $h_3$, $h_4$ (the PM mean is not fitted).
The stamped $\chi^2$ is over **all** bins of that panel, whatever `ZOOM` shows. The $V$ and $\sigma$ residuals
are the fitted $h_1$ and $h_2$ residuals exactly, since the data have $h_1 = h_2 = 0$ about their own $V$, $\sigma$.

The last figure shows **where** the BH changes the fit: the cumulative $\chi^2(<R)$ of each model minus that of
the model at `REF_MBH`, summing bins in order of radius. A real BH signal piles up in the central bins; library
noise accumulates everywhere. Models the scan did not save are computed here.'''

CELL12 = r'''PLOT_MBH = [0., 2e4, 5e4]      # the models to show (computed here if the scan did not save them)
REF_MBH = TRUTH['M_bh']        # reference model for the cumulative Delta chi2
ZOOM = 330.                    # half-width of the maps [arcsec]; e.g. 60 to look at the centre
RES_MAX = 5.


def model_maps(m_bh):
    if not os.path.isfile(map_file(m_bh)):
        print('computing M_bh = %g (not saved by the scan)' % m_bh, flush=True)
        save_maps(m_bh, fit_one(m_bh))
    return dict(np.load(map_file(m_bh)))


# the sky grid of the bins, in arcsec (pixel [iy, ix] -> bin; -1 outside)
AS_PER_KPC = 206264.806 / meta['distance_kpc']
NX, NY = (int(v) for v in d['nX_nY'])
(X0, X1), (Y0, Y1) = np.asarray(d['XY_minmax'], float) * AS_PER_KPC
EXT = (X0, X1, Y0, Y1)
IMG = {'los': np.asarray(d['los_bin_mapping'][:-1]).reshape(NY, NX),
       'pm': np.asarray(d['pm_bin_mapping'][:-1]).reshape(NY, NX)}
_xc = X0 + (np.arange(NX) + 0.5) * (X1 - X0) / NX
_yc = Y0 + (np.arange(NY) + 0.5) * (Y1 - Y0) / NY
_RPIX = np.hypot(*np.meshgrid(_xc, _yc))


def bin_radius(img, n):
    m = img >= 0
    return np.bincount(img[m], weights=_RPIX[m], minlength=n) / np.maximum(np.bincount(img[m], minlength=n), 1)


def data_of(src, comp):
    """data value and error per bin of V, sigma, h3, h4 (errors as the fit uses them: eV = eh1 sqrt2 s, ...)"""
    g = (lambda k: np.asarray(d[k + '_' + src])) if comp is None else (lambda k: np.asarray(d[k + '_' + src])[comp])
    s = g('s')
    return dict(V=(g('v0'), g('eh1') * np.sqrt(2) * s), sigma=(s, g('eh2') * np.sqrt(2) * s),
                h3=(g('h3'), g('eh3')), h4=(g('h4'), g('eh4')))


# name, bin set, PM component, rows in the model vectors (LOS | PM radial | PM tangential), fitted moments
CHANNELS = [('LOS', 'los', None, slice(0, N_LOS), ('V', 'sigma', 'h3', 'h4')),
            ('PM radial', 'pm', 0, slice(N_LOS, N_LOS + N_PM), ('sigma', 'h3', 'h4')),
            ('PM tangential', 'pm', 1, slice(N_LOS + N_PM, N_LOS + 2 * N_PM), ('sigma', 'h3', 'h4'))]
QLAB = {'V': '$V$', 'sigma': r'$\sigma$', 'h3': '$h_3$', 'h4': '$h_4$'}
masses = sorted(set(float(m) for m in PLOT_MBH))
MODELS = {m: model_maps(m) for m in sorted(set(masses) | {float(REF_MBH)})}


def resid(name, src, comp, sl, q, m):
    dat, err = data_of(src, comp)[q]
    return (dat - MODELS[m][q][sl]) / err


for name, src, comp, sl, moms in CHANNELS:
    img = IMG[src]
    fig, axs = plt.subplots(len(moms), len(masses), figsize=(3.2 * len(masses) + 1.2, 3.1 * len(moms)),
                            squeeze=False, layout='constrained')
    for i, q in enumerate(moms):
        for j, m in enumerate(masses):
            r = resid(name, src, comp, sl, q, m)
            pix = np.where(img >= 0, r[np.maximum(img, 0)], np.nan)
            ax = axs[i, j]
            im = ax.imshow(np.clip(pix, -RES_MAX, RES_MAX), origin='lower', extent=EXT, cmap='coolwarm',
                           vmin=-RES_MAX, vmax=RES_MAX, interpolation='nearest')
            ax.set_xlim(ZOOM, -ZOOM); ax.set_ylim(-ZOOM, ZOOM); ax.set_aspect('equal')
            ax.text(0.03, 0.96, r'$\chi^2$ = %.0f' % np.sum(r ** 2), transform=ax.transAxes, va='top', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='0.4', alpha=0.85))
            if i == 0:
                ax.set_title(r'$M_\bullet$ = %g $M_\odot$' % m + ('  (truth)' if m == TRUTH['M_bh'] else ''))
            if j == 0:
                ax.set_ylabel('%s\nY [arcsec]' % QLAB[q])
            if i == len(moms) - 1:
                ax.set_xlabel('X [arcsec]')
    fig.colorbar(im, ax=axs, shrink=0.5, label='(data $-$ model) / error')
    fig.suptitle('%s: residuals, %d bins per map' % (name, sl.stop - sl.start))
    fig.savefig(RESULTS_DIR + RUN_TAG + '_resid_%s.png' % name.replace(' ', '_'), dpi=120)
    plt.show()

# where the chi2 difference to the reference model accumulates
COLS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
others = [m for m in masses if m != float(REF_MBH)]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), layout='constrained')
for ax, (name, src, comp, sl, moms) in zip(axs, CHANNELS):
    Rb = bin_radius(IMG[src], sl.stop - sl.start)
    o = np.argsort(Rb)
    c_ref = sum(resid(name, src, comp, sl, q, float(REF_MBH)) ** 2 for q in moms)
    for k, m in enumerate(others):
        dc = sum(resid(name, src, comp, sl, q, m) ** 2 for q in moms) - c_ref
        ax.plot(Rb[o], np.cumsum(dc[o]), '-', color=COLS[k % len(COLS)], lw=2,
                label=r'$M_\bullet$ = %g: %+.1f (%+.2f σ)' % (m, dc.sum(), dc.sum() / CHI2_SCALE))
    ax.axhline(0, color='0.3', lw=1)
    for sgn in (-1, 1):                       # the 1-sigma level of the TOTAL chi2_kin, for scale
        ax.axhline(sgn * CHI2_SCALE, color='0.5', ls=':', lw=1)
    ax.text(0.01, CHI2_SCALE, ' 1σ of the total', transform=ax.get_yaxis_transform(), va='bottom', fontsize=8,
            color='0.4')
    ax.set_xscale('log'); ax.set_xlabel('bin radius [arcsec]')
    ax.set_title(name, loc='left')
    ax.grid(color='#e4e3df', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
axs[0].set_ylabel(r'cumulative $\chi^2(<R) - \chi^2_{\rm ref}(<R)$')
fig.suptitle(r'Relative to $M_\bullet$ = %g $M_\odot$ (positive: worse than the reference)' % REF_MBH)
fig.savefig(RESULTS_DIR + RUN_TAG + '_cumchi2.png', dpi=120)
plt.show()'''

CELLS = [('markdown', CELL0), ('markdown', '# Import functions'), ('code', CELL2), ('markdown', CELL3),
         ('code', CELL4), ('markdown', CELL5), ('code', CELL6), ('markdown', CELL7), ('code', CELL8),
         ('markdown', CELL9), ('code', CELL10), ('markdown', CELL11), ('code', CELL12)]
for t, s in CELLS:
    if t == 'code':
        compile(s, '<cell>', 'exec')                       # syntax check every code cell

nb = dict(nbformat=4, nbformat_minor=5,
          metadata={'accelerator': 'GPU', 'colab': {'gpuType': 'L4', 'machine_shape': 'hm', 'provenance': []},
                    'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
          cells=[])
for i, (t, s) in enumerate(CELLS):
    lines = s.split('\n')
    cell = dict(cell_type=t, id='cell-%02d' % i, metadata={}, source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
    if t == 'code':
        cell.update(execution_count=None, outputs=[])
    nb['cells'].append(cell)
json.dump(nb, open(A.out, 'w'), indent=1)
print('wrote %s (%d cells)' % (os.path.relpath(A.out, HERE), len(CELLS)))
