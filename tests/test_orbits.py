"""orbit_traj: the trajectory-storing model against the fit's own, and the particles drawn from it."""
import numpy as np

from schwarmax.ghmoments import H1, H2, H3, H4
from schwarmax.model import build_model_acc_fourier
from schwarmax.orbit_traj import get_model_with_orbit_acc_fourier_dopri5, sample_orbit_particles
from schwarmax.utils import assign_regular_grid


def test_trajectories_and_particles(demo):
    G = demo.G; jnp, dd = G['jnp'], G['dict_data']
    ph, pb = demo.params(G['theta_true'])
    funcs = G['make_model_funcs'](pb, ph)
    kw = dict(mmax=G['F3D_MMAX'], nR_f=G['F3D_R'][2], nZ_f=G['F3D_Z'][2], log_R=G['F3D_LOG'], log_z=G['F3D_LOG'],
              R_lo_f=G['F3D_R'][0], R_hi_f=G['F3D_R'][1], z_lo_f=G['F3D_Z'][0], z_hi_f=G['F3D_Z'][1],
              n_phi_t=G['F3D_NPHI_T'], n_sub_t=G['F3D_NSUB_T'], sigma_frac_3d=G['SIG_FRAC_An'], floor_frac_3d=G['F3D_FLOOR'],
              v_sys=0.0, pow_R=G['F3D_POW_R'], pow_z=G['F3D_POW_Z'], sigma_scheme=G['F3D_SCHEME'],
              sigma_frac_m0=G['SIG_FRAC_A0'], close_inner=G['F3D_CLOSE_INNER'], Rzphi_n_tot=G['RZ_TOT'],
              Rzphi_n_grid=dd['Rzphi_n_grid'], Rzphi_lim_grid=jnp.array([dd['R_minmax'], dd['z_minmax'], dd['phi_minmax']]),
              xy_lim_grid=jnp.array([dd['X_minmax'], dd['Y_minmax']]), xy_n_grid=jnp.array(dd['nX_nY']),
              nnls_maxiter=200, regularization=1.0, anisotropy_b=G['ANISO_B'], n_sub_dense=G['N_SUB_DENSE'])
    nb = G['NUM_VBIN']
    twin = get_model_with_orbit_acc_fourier_dopri5(*funcs, ph, pb, dd, nb, n_traj=4, **kw)
    fit = build_model_acc_fourier(*funcs, ph, pb, dd, nb, n_realizations=1, integrator='dopri5', **kw)

    # same orbits and weights as the fit
    w, wf = np.asarray(twin['weights']), np.asarray(fit['weights'])[0]
    assert np.max(np.abs(w - wf)) < 1e-3 * wf.max()
    for k in ('surface_density', 'h1', 'h2', 'h3', 'h4'):
        a, b = np.asarray(twin[k])[0], np.asarray(fit[k])[0]
        assert np.max(np.abs(a - b)) < 1e-3 * np.max(np.abs(b)), k

    # particles, projected and binned like the data, reproduce the model maps
    S = sample_orbit_particles(twin['y_traj'], twin['t_traj'], twin['weights'], 1_000_000, seed=1,
                               mass_per_orbit=twin['mass_per_orbit'], verbose=False)
    Rm = np.asarray(twin['rotation_matrix'], float)
    xs, vs = S['xv'][:, :3] @ Rm.T, S['xv'][:, 3:] @ Rm.T
    nX, nY = [int(v) for v in np.asarray(dd['nX_nY'])]; X, Y = np.asarray(dd['X_minmax'], float), np.asarray(dd['Y_minmax'], float)
    idx = np.asarray(assign_regular_grid(jnp.asarray(xs[:, :2]), grid_min=jnp.array([X[0], Y[0]]), grid_max=jnp.array([X[1], Y[1]]),
                                         n_bins=jnp.array([nX, nY]), strides=jnp.array([1, nX])))
    ok = idx < nX * nY; b = np.asarray(dd['bin_mapping'])[idx[ok]]; v, m = vs[ok, 2], S['mass'][ok]
    area = np.asarray(dd['num_per_bin'], float) * (X[1] - X[0]) / nX * (Y[1] - Y[0]) / nY * 1e6
    ML, O = pb['mass_to_light_ratio'], np.asarray(dd['XY_density_data'], float)
    sd = np.bincount(b, weights=m, minlength=nb)[:nb] / area / ML
    ratio = np.log10(sd / np.asarray(twin['surface_density'])[0])
    assert abs(np.median(ratio)) < 0.005 and np.std(ratio) < 0.03
    v0, s = np.asarray(dd['v0'], float), np.asarray(dd['s'], float)
    y = (v - v0[b]) / s[b]; g = np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi) / s[b]
    norm = (1.0 + np.asarray(dd['h4_data'], float) * np.sqrt(6.0) / 4.0) * 2 * np.sqrt(np.pi) * s / (O * ML * area)
    for k, H in ((1, H1), (2, H2), (3, H3), (4, H4)):
        h = np.bincount(b, weights=m * g * np.asarray(H(y)), minlength=nb)[:nb] * norm
        rms = np.std(h - np.asarray(twin['h%d' % k])[0])
        assert rms < np.median(np.asarray(dd['h%d_data_err' % k])), 'h%d: rms %.4f' % (k, rms)
