"""The AIC of a hybrid star-cluster model (binned GH maps + individual central stars) as ONE jittable function of
the model parameters. ADDED 2026-11-04 (SchwarMAX-OmegaCen; see SchwarMAX-OmegaCen/discrete_test/README.md).
Nothing else in the package is changed.

theta = dict(ML, M_bh, M_rem, a_rem, inc_deg, log10_lambda) -> dict(AIC, its pieces, diagnostics).

Per call (everything traced, so a new theta never recompiles; the pattern of likelihood.make_mge_logL):
  1. the observed MGE deprojected at inc_deg (oblate: q_intr = sqrt((q_obs^2 - cos^2 i)/sin^2 i));
     `physical` = every q_obs > |cos i| (a hard prior: reject theta before calling when it is False);
  2. the potential spline of that MGE x M/L + Plummer remnants + BH (model_cluster.make_cluster_potential, built
     inside the trace), and the rotation matrix makeRotationMatrix(0, inc_deg, 0);
  3. pass 1: model_cluster.build_model_cluster_pm (GH channels only) for the model's mean PM per bin, the PM GH
     centres v0_pm (the two-pass scheme of the flat-mock fits);
  4. pass 2: model_cluster.build_model_cluster_pm_star_sym_rcut: the library from the FIXED initial conditions (the
     dict's w0_pos / ic_normal and the fixed tail ICs; their velocities rescale with the current potential),
     4 images + twins, the per-star kernels, the GH/density channels without the light at R < gh_rcut, and the
     3-D Fourier target of the current deprojection;
  5. nnls_star.solve_logsplit_aic: stage A = the joint fit + K cross-validation folds of the stars, stage B =
     Thomas & Lipka bootstrap data around the fit (kinematic rows; 2-D density hard; all stars in);
  6. AIC = chi2_kin - 2 ln L_star + 2 (m_eff_kin + m_eff_star): ln L_star raw (with the outlier floor), m_eff_kin
     by Thomas & Lipka around the fit (base w), m_eff_star by K-fold CV (nnls_star.aic_terms).
The 2-D target is the dict's MGE in the bins (Sigma_pm_mge, the observed light outside the hole, the same for
every theta) at err_2d (1%) in the NNLS; chi2 of the 3-D and 2-D rows are returned but not in the AIC.
"""
import contextlib
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from utils import makeRotationMatrix
# imported here, outside any trace: their module-level arrays (e.g. mge_model's quadrature nodes) would
# otherwise be created as tracers during the first model's trace and leak into the next (2026-11-04)
import mge_model  # noqa: F401
import CylindricalSpline  # noqa: F401
from model_cluster import (make_cluster_potential, build_model_cluster_pm, build_model_cluster_pm_star_sym_rcut,
                           build_model_cluster_pm_star_sym_rcut_fused, tapered_ic_tracer)
from nnls_star import (solve_logsplit_aic, solve_logsplit_aic_lin, aic_terms, logsplit_fit_objective,
                       solve_logsplit_aic_boot, aic_terms_boot)

ARCSEC_PER_RAD = 206264.80624709636


def deproject_cluster_mge_jax(L, sigma_arcsec, q_obs, inc_deg, distance_kpc):
    """model_cluster.deproject_cluster_mge in JAX (traced inc_deg): intrinsic oblate Gaussians (L, sigma [kpc],
    p = 1, q) and `physical` (every q_obs > |cos i|). Where unphysical, q is clamped to 1e-3 so the call still
    runs; the caller must reject such theta."""
    ci2 = jnp.cos(jnp.radians(inc_deg))**2
    q2 = (q_obs**2 - ci2) / jnp.maximum(1.0 - ci2, 1e-12)
    physical = jnp.all(q_obs**2 > ci2 + 1e-6)
    q = jnp.sqrt(jnp.clip(q2, 1e-6, 1.0))
    S = sigma_arcsec * distance_kpc / ARCSEC_PER_RAD
    return L, S, jnp.ones_like(S), q, physical


def _ring_density(XY_as, v, has_los, rings):
    """ADDED 2026-11-20, for meff_star='boot_centred': a Gaussian kernel density estimate (Scott's rule, full
    covariance) of the observed (v_R, v_T) of all the stars in each sky ring (rings: ((r0, r1), ...) arcsec),
    evaluated at the stars without a LOS velocity [(km/s)^-2]. Returns (p (n_star,), centre (n_star,) bool: the stars
    that get a centring weight, ring_of (n_star,) int)."""
    XY_as, v = np.asarray(XY_as, float), np.asarray(v, float)
    R = np.hypot(XY_as[:, 0], XY_as[:, 1])
    vR = (XY_as[:, 0] * v[:, 0] + XY_as[:, 1] * v[:, 1]) / np.maximum(R, 1e-12)
    vT = (XY_as[:, 0] * v[:, 1] - XY_as[:, 1] * v[:, 0]) / np.maximum(R, 1e-12)
    ring_of = np.clip(np.searchsorted([r[1] for r in rings], R, side='right'), 0, len(rings) - 1)
    p = np.ones(len(R))
    centre = np.zeros(len(R), bool)
    for r, (r0, r1) in enumerate(rings):
        ring = ring_of == r
        if ring.sum() < 3:
            continue
        V = np.column_stack([vR[ring], vT[ring]])
        C = np.cov(V.T) * len(V) ** (-2.0 / 6.0)
        Ci = np.linalg.inv(C)
        at = np.where(ring & ~np.asarray(has_los, bool))[0]
        dv = np.column_stack([vR[at], vT[at]])[:, None, :] - V[None, :, :]
        p[at] = (np.mean(np.exp(-0.5 * np.einsum('ijk,kl,ijl->ij', dv, Ci, dv)), axis=1)
                 / (2 * np.pi * np.sqrt(np.linalg.det(C))))
        centre[at] = True
    return p, centre, ring_of


def _tile_order(XY, tile=128):
    """ADDED 2026-11-04. An order of the stars in which every consecutive block of `tile` stars is a compact patch
    of the sky: strips in X of about sqrt(n_tiles) tiles each, sorted in Y within a strip. Parallel lines of sight
    cross any plane z at points offset by a z-independent vector, so a compact sky patch has a narrow R* range at
    every z, which is what the fused kernel's per-tile skip needs."""
    XY = np.asarray(XY, float)
    n = XY.shape[0]
    n_tiles = -(-n // tile)
    per_strip = tile * max(1, int(round(np.sqrt(n_tiles))))
    by_x = np.argsort(XY[:, 0], kind="stable")
    out = [s[np.argsort(XY[s, 1], kind="stable")] for s in np.array_split(by_x, range(per_strip, n, per_strip))]
    return np.concatenate(out)


def make_cluster_hybrid_aic(dict_data, mge_obs, star_inputs, tail_ics, fold, fold_mu, noise_h, eps_star,
                            num_LOSbin, num_PMbin, n_orb_batch=None, err_2d=0.01, nnls_maxiter=500,
                            star_fh=(0.1,), star_block=50, tail_f=(0.3, 0.9), chunk_size=100,
                            n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200, return_stages=False,
                            star_kernel='auto', star_skip=True, star_interpret=False, linsolve='chol',
                            star_sort=False, pass1_N_max=None, solve_precision=None, pass2_N_max=None,
                            lambdas=None, meff_star='cv', star_rings=((0.0, 2.0), (2.0, 5.0), (5.0, 10.0)),
                            n_draw_star=20, boot_seed=20261120, aic_precision=None, v_max_frac=0.9,
                            tail_mode='shoot', ic_taper=None, lambda_build=None):
    """Build the jitted model(theta) of the module docstring.

    dict_data: a flat_mock/make_dict_data.py dict WITH the central hole (gh_rcut, fractional num_per_bin,
      Sigma_pm_mge), NumPy arrays (mge_* are not used: the MGE comes from mge_obs).
    mge_obs: dict(L, sigma_arcsec, q_obs, distance_kpc): the observed MGE (fit_mge_counts.py's json).
    star_inputs: discrete_test/star_data.kernel_inputs(stars, (xi,)) (ONE velocity smoothing).
    tail_ics: (pos (n,3), normal (n, n_real, 6), u (n,)) from model_cluster.sample_cluster_ic_tail (fixed).
    fold, fold_mu: nnls_star.cv_folds(n_star, K); noise_h (n_gh, 4, n_kin): fixed standard normals.
    eps_star (n_star,): the outlier floor of each star's P.
    STATIC: num_LOSbin, num_PMbin, n_orb_batch (None = one vmap over every orbit, the GPU path; an integer =
    lax.map batches of that many orbits: less memory), star_fh, star_block (samples per step of the star-kernel
    scan: chunk_size / 2 * n_sub must be a multiple of it; larger = more parallel work and memory), chunk_size,
    the iteration counts.
    star_kernel: 'fused' (star_kernel_pallas: the GPU kernel; with star_interpret=True through the Pallas
      interpreter, for CPU tests), 'xla' (integrates_star._star_chunk_sym, the CPU path) or 'auto' (fused on a GPU,
      xla otherwise); star_skip: the fused kernel's skip of negligible samples (True: star_kernel_pallas.SKIP_ARG,
      a float: that threshold on the radial exponent, False: no skip).
    ADDED 2026-11-04 (defaults = the behaviour above), for the speed tests of discrete_test/README.md:
    linsolve: 'chol' (nnls_star.solve_logsplit_aic) or 'inv' (nnls_star.solve_logsplit_aic_lin: K^-1 formed once,
      one matrix product per ADMM iteration instead of two triangular solves);
    star_sort: give the star kernel the stars in compact sky tiles (_tile_order), so the fused kernel's skip,
      which needs every star of a 128-star tile outside a sample's radial band, can fire; the outputs are put
      back in the input order, so nothing downstream changes;
    pass1_N_max: integration steps of pass 1 (None: the builder's default, 4000), which only sets v0_pm.
    ADDED 2026-11-05: solve_precision: None (JAX's default matmul precision: TF32 on an L4) or 'highest' (full
      float32 in every product of the solve; uses nnls_star.solve_logsplit_aic_lin); pass2_N_max: integration steps
      of pass 2 (None: 4000; other values only for profiling); star_skip=('tile', thr): see star_kernel_pallas.
    meff_star (ADDED 2026-11-20): 'cv' (10-fold cross-validation over the stars, as before; the default) or
      'boot_centred' (nnls_star.solve_logsplit_aic_boot: a bootstrap of the stars centred on the best-fit model, with
      centring weights from a kernel density estimate of the observed (v_R, v_T) in the sky rings star_rings [arcsec],
      n_draw_star Poisson replicas from the fixed seed boot_seed; fold / fold_mu are then not used).
    v_max_frac, tail_mode (ADDED 2026-11-23; the defaults are the behaviour before):
      v_max_frac: the cap on the Jeans-sampled IC speeds, as a fraction of the local escape speed (passes 1 and 2;
        0.9 before; the user's choice for new runs is 0.99);
      tail_mode: 'shoot' (the tail ICs of tail_ics get isotropic directions and speeds flat in tail_f x v_esc, as
        before) or 'jeans' (the tail ICs get velocities as the main ones: isotropic Gaussian with the spherical
        isotropic Jeans dispersion of the light, capped at v_max_frac x v_esc, from their own standard normals; they
        are integrated in pass 2 only, after the main ICs, with their twins in the same column order as before).
    ic_taper (ADDED 2026-11-23): None (the IC velocities' Jeans tracer is the MGE light, as before) or a dict of
      model_cluster.tapered_ic_tracer's options, e.g. dict(gamma_in=1.5, rb_factor=0.5): the light times
      (1 + (r_b / r)^gamma_in) near the black hole, for the IC velocities only (passes 1 and 2).
    aic_precision (ADDED 2026-11-20): None (the AIC terms -- chi2_kin, ln L_star, m_eff_kin, m_eff_star, chi2_3d,
      chi2_2d -- at JAX's default matmul precision: TF32 on an L4, as before) or 'highest' (full float32).
    lambdas (ADDED 2026-11-05): None, or a tuple of log10 lambda values: the solve and the AIC are then done at each
      of them on the same library (theta['log10_lambda'] still sets pass 1's fit for v0_pm and pass 2's GH-only start
      weights, i.e. a reference lambda), returning the outputs with a leading lambda axis plus AIC_best and
      log10_lambda_best. Cost: one more solve per extra value (L4: 3.7 s at the 'inv'/900-iteration settings).
    lambda_build (ADDED 2026-11-26): None (theta['log10_lambda'] sets pass 1's fit for v0_pm, pass 2's GH-only start
      weights and the solve, as before) or a fixed log10 lambda for pass 1 and pass 2, the solve then at
      theta['log10_lambda'] alone: lambda as a free parameter of the model, without the library (v0_pm, the start
      weights) changing with it. With lambdas=None and theta['log10_lambda'] = l this equals lambdas=(l,) with
      theta['log10_lambda'] = lambda_build.
    return_stages: also return dict(pass1, pass2, pass2_one_star, solve) of separately jitted stages (for timing;
      the model is their composition): pass1(theta) -> v0_pm; pass2(theta, v0_pm) -> the library and design;
      pass2_one_star(theta, v0_pm) -> the same with the first star only (= the cost without the star term);
      solve(theta, lib) -> the AIC dict; model_batch(thetas) -> the AIC dicts of n models (pass 1 and 2 vmapped, the
      solve one model at a time).
    """
    f32 = lambda a: jnp.asarray(a, jnp.float32)                                    # noqa: E731
    d = {}
    for k, v in dict_data.items():
        if k.startswith("mge_") or k in ("Sigma_pm_mge", "Sigma_los_mge"):
            continue
        v = np.asarray(v)
        d[k] = jnp.asarray(v, jnp.int32) if np.issubdtype(v.dtype, np.integer) else f32(v)
    assert "gh_rcut" in d, "the hybrid fit needs the dict with the central hole (make_dict_data.py RCUT)"
    sig2d = np.asarray(dict_data["Sigma_pm_mge"], float)
    d["Sigma_pm"], d["Sigma_pm_err"] = f32(sig2d), f32(err_2d * sig2d)                # the fixed 2-D target
    d["Sigma_los"] = f32(dict_data["Sigma_los_mge"])
    d["boot_xy"], d["boot_h"] = d["boot_xy"][:1], d["boot_h"][:1]                      # the data only (row 0 = 0)
    d["tail_pos"], d["tail_normal"], d["tail_u"] = (f32(a) for a in tail_ics)
    assert tail_mode in ('shoot', 'jeans'), tail_mode
    if tail_mode == 'jeans':          # pass 2's dict: the tail ICs appended to the main ones (Jeans velocities)
        d2 = {k: v for k, v in d.items() if k not in ("tail_pos", "tail_normal", "tail_u")}
        d2["w0_pos"] = jnp.concatenate([d["w0_pos"], d["tail_pos"]])
        d2["ic_normal"] = jnp.concatenate([d["ic_normal"], d["tail_normal"]])
    else:
        d2 = d
    n_star = np.asarray(star_inputs['XY']).shape[0]
    perm = _tile_order(np.asarray(star_inputs['XY'])) if star_sort else np.arange(n_star)
    unperm = jnp.asarray(np.argsort(perm))
    S_in = {k: (f32(v)[perm] if k in ('XY', 'v') else f32(v)[:, perm]) for k, v in star_inputs.items()}
    S_one = {k: v[:1] if k in ("XY", "v") else v[:, :1] for k, v in S_in.items()}
    L_obs, sig_obs, q_obs = (f32(mge_obs[k]) for k in ("L", "sigma_arcsec", "q_obs"))
    D_kpc = float(mge_obs["distance_kpc"])
    assert meff_star in ('cv', 'boot_centred'), meff_star
    if meff_star == 'boot_centred':
        has_los = np.asarray(star_inputs['ivar'])[0, :, 2] > 0
        p_ring, centre, ring_of = _ring_density(np.asarray(star_inputs['XY']) / (D_kpc / ARCSEC_PER_RAD),
                                                np.asarray(star_inputs['v']), has_los, star_rings)
        p_ring, centre, ring_of = f32(p_ring), jnp.asarray(centre), jnp.asarray(ring_of, jnp.int32)
        boot_key = jax.random.PRNGKey(boot_seed)
    fold = jnp.asarray(fold, jnp.int32)
    fold_mu, noise_h, eps_star = f32(fold_mu), f32(noise_h), f32(eps_star)
    nL, nP = num_LOSbin, num_PMbin
    if star_kernel == 'auto':
        star_kernel = 'fused' if jax.default_backend() == 'gpu' else 'xla'
    assert star_kernel in ('fused', 'xla'), star_kernel
    fused = star_kernel == 'fused'

    def frame(theta):
        L, S, P, Q, physical = deproject_cluster_mge_jax(L_obs, sig_obs, q_obs, theta["inc_deg"], D_kpc)
        dens, pot, acc = make_cluster_potential(L, S, P, Q)
        R = makeRotationMatrix(0.0, theta["inc_deg"], 0.0).astype(jnp.float32)
        params = {k: jnp.asarray(theta[k], jnp.float32) for k in ("ML", "M_bh", "M_rem", "a_rem")}
        return dens, pot, acc, R, params, 10.0 ** theta["log10_lambda"], physical, Q

    def ic_tracer(dens, pot, acc, params):
        return None if ic_taper is None else tapered_ic_tracer(dens, pot, acc, {}, params, **ic_taper)[0]

    def build_lam(fr):
        # ADDED 2026-11-26: the regularisation of passes 1 and 2 (lambda_build fixed, else theta's)
        return fr[5] if lambda_build is None else jnp.float32(10.0 ** float(lambda_build))

    def pass1(theta, fr):
        dens, pot, acc, R, params = fr[:5]
        lam = build_lam(fr)
        r1 = build_model_cluster_pm(dens, pot, acc, params, d, R, nL, nP, n_orb_batch=n_orb_batch,
                                    v_max_frac=v_max_frac, nnls_maxiter=nnls_maxiter, regularization=lam,
                                    chunk_size=chunk_size, ic_light_density_func=ic_tracer(dens, pot, acc, params),
                                    **({} if pass1_N_max is None else dict(N_max=pass1_N_max)))
        V = r1["V"][0]
        return jnp.stack([V[nL:nL + nP], V[nL + nP:]])

    def pass2(theta, fr, v0_pm, stars):
        dens, pot, acc, R, params = fr[:5]
        lam = build_lam(fr)
        kw = dict(star_skip=star_skip, star_interpret=star_interpret) if fused else {}
        builder = build_model_cluster_pm_star_sym_rcut_fused if fused else build_model_cluster_pm_star_sym_rcut
        if pass2_N_max is not None:
            kw["N_max"] = pass2_N_max
        res = builder(dens, pot, acc, params, dict(d2, v0_pm=v0_pm), R, nL, nP, n_orb_batch=n_orb_batch,
                      v_max_frac=v_max_frac, nnls_maxiter=nnls_maxiter, regularization=lam, star_data=stars,
                      star_fh=star_fh, ic_light_density_func=ic_tracer(dens, pot, acc, params),
                      star_block=star_block, return_design=True, tail_f=tail_f, chunk_size=chunk_size, **kw)
        keep = ("A_Rzphi", "A_xy", "A_h1", "A_h2", "A_h3", "A_h4", "y_Rzphi_n", "gamma_kin", "sig_Rzphi_n",
                "sig_xy_n", "y_xy_n", "e_h", "y_h", "weights", "valid_fraction")
        lib = {k: res[k] for k in keep}
        lib["aF"] = res["star_a"].sum((1, 2))[:, 0, 0, :]                             # (N, n_star)
        lib["mF"] = res["star_m"].sum(1)[:, 0, :]
        if star_sort and stars['XY'].shape[0] == n_star:                                # back to the input order
            lib["aF"], lib["mF"] = lib["aF"][:, unperm], lib["mF"][:, unperm]
        return lib

    def aic_prec():
        """ADDED 2026-11-20: the matmul precision of the AIC terms (aic_precision; None = unchanged)."""
        return contextlib.nullcontext() if aic_precision is None else jax.default_matmul_precision(aic_precision)

    def solve_at(lam, lib):
        """The two-stage solve and the AIC pieces of one library at regularisation lam."""
        A_st, M_st = lib["aF"].T, lib["mF"].T
        B = A_st + eps_star[:, None] * M_st
        e_h, y_h = lib["e_h"], lib["y_h"]
        if meff_star == 'boot_centred':
            out = solve_logsplit_aic_boot(
                lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
                lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3],
                B, M_st, lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3], noise_h, lib["weights"][0], A_st, p_ring,
                centre, ring_of, boot_key, lambda_reg=lam, n_outer=n_outer, n_inner=n_inner, n_outer_b=n_outer_b,
                n_inner_b=n_inner_b, linsolve=linsolve, precision=solve_precision, n_rings=len(star_rings),
                n_draw=n_draw_star)
            A_h = [lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"]]
            w = out["w_fit"]
            with aic_prec():
                t = aic_terms_boot(out, noise_h, A_h, lib["gamma_kin"], e_h, y_h, A_st, M_st, eps_star)
                chi2_3d = jnp.sum(((lib["A_Rzphi"] @ w - lib["y_Rzphi_n"]) / lib["sig_Rzphi_n"])**2)
                chi2_2d = jnp.sum(((lib["A_xy"] @ w - lib["y_xy_n"]) / lib["sig_xy_n"])**2)
            return dict(AIC=t["AIC_TL"], chi2_kin=t["chi2_kin"], lnL_star=t["lnL"], m_eff_kin=t["m_eff_kin"],
                        m_eff_star=t["m_eff_star"], m_eff_kin_draws=t["m_eff_kin_draws"],
                        AIC_control=t["AIC"], m_eff_kin_control=t["m_eff_kin_control"],
                        chi2_3d=chi2_3d, chi2_2d=chi2_2d, F_hist_A=out["F_hist_A"][0], F_hist_B=out["F_hist_B"][0],
                        weights=w, omega_max=jnp.max(out["omega"]))
        solver = (solve_logsplit_aic if (linsolve == 'chol' and solve_precision is None) else
                  partial(solve_logsplit_aic_lin, linsolve=linsolve, precision=solve_precision))
        out = solver(
            lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
            lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3],
            B, M_st, lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3], fold_mu, noise_h, lib["weights"][0],
            lambda_reg=lam, n_outer=n_outer, n_inner=n_inner, n_outer_b=n_outer_b, n_inner_b=n_inner_b)
        A_h = [lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"]]
        w = out["w_fit"]
        with aic_prec():
            t = aic_terms(out, fold, noise_h, A_h, lib["gamma_kin"], e_h, y_h, A_st, M_st, eps_star)
            chi2_3d = jnp.sum(((lib["A_Rzphi"] @ w - lib["y_Rzphi_n"]) / lib["sig_Rzphi_n"])**2)
            chi2_2d = jnp.sum(((lib["A_xy"] @ w - lib["y_xy_n"]) / lib["sig_xy_n"])**2)
        return dict(AIC=t["AIC_TL"], chi2_kin=t["chi2_kin"], lnL_star=t["lnL"], m_eff_kin=t["m_eff_kin"],
                    m_eff_star=t["m_eff_star"], m_eff_kin_draws=t["m_eff_kin_draws"],
                    AIC_control=t["AIC"], m_eff_kin_control=t["m_eff_kin_control"],
                    chi2_3d=chi2_3d, chi2_2d=chi2_2d, F_hist_A=out["F_hist_A"][0], F_hist_B=out["F_hist_B"][0],
                    weights=w)

    def solve(theta, fr, lib):
        physical, Q = fr[6], fr[7]
        if lambdas is None:
            res = solve_at(fr[5], lib)
        else:
            # ADDED 2026-11-05: every log10 lambda of `lambdas` on the same library, one after another (each needs its
            # own factor; the solve is bound by memory traffic, so a vmap would not be faster, only larger). Every
            # lambda-dependent output gets a leading axis of len(lambdas); AIC_best / log10_lambda_best: the minimum.
            grid = jnp.asarray(lambdas, jnp.float32)
            res = jax.lax.map(lambda l: solve_at(10.0 ** l, lib), grid)
            k = jnp.argmin(res["AIC"])
            res.update(AIC_best=res["AIC"][k], log10_lambda_best=grid[k], log10_lambdas=grid)
        res.update(physical=physical, q_intr=Q, valid_fraction=lib["valid_fraction"])
        return res

    @jax.jit
    def model(theta):
        fr = frame(theta)
        return solve(theta, fr, pass2(theta, fr, pass1(theta, fr), S_in))

    if not return_stages:
        return model
    stages = dict(pass1=jax.jit(lambda th: pass1(th, frame(th))),
                  pass2=jax.jit(lambda th, v0: pass2(th, frame(th), v0, S_in)),
                  pass2_one_star=jax.jit(lambda th, v0: pass2(th, frame(th), v0, S_one)),
                  solve=jax.jit(lambda th, lib: solve(th, frame(th), lib)))

    @jax.jit
    def model_batch(thetas):
        """ADDED 2026-11-04. n models (theta: dict of (n,) arrays): frame, pass 1 and pass 2 vmapped over the models,
        the solve run for one model at a time (lax.map), so only one model's solver arrays (three N x N for
        linsolve='inv') are in memory at once. Same outputs as jax.vmap(model)."""
        def library(th):
            fr = frame(th)
            return pass2(th, fr, pass1(th, fr), S_in)
        libs = jax.vmap(library)(thetas)
        return jax.lax.map(lambda a: solve(a[0], frame(a[0]), a[1]), (thetas, libs))
    stages["model_batch"] = model_batch

    def objective(theta, lib, w):
        """ADDED 2026-11-05: the solver's objective F of the data fit at weights w (full float32), comparable
        between solves of the same library: lower = closer to the optimum."""
        lam = frame(theta)[5]
        A_st, M_st = lib["aF"].T, lib["mF"].T
        e_h, y_h = lib["e_h"], lib["y_h"]
        return logsplit_fit_objective(
            lib["A_Rzphi"], lib["A_xy"], lib["A_h1"], lib["A_h2"], lib["A_h3"], lib["A_h4"], lib["y_Rzphi_n"],
            lib["gamma_kin"], lib["sig_Rzphi_n"], lib["sig_xy_n"], e_h[0], e_h[1], e_h[2], e_h[3],
            A_st + eps_star[:, None] * M_st, M_st, lib["y_xy_n"], y_h[0], y_h[1], y_h[2], y_h[3], lib["weights"][0], w,
            lambda_reg=lam)
    stages["objective"] = jax.jit(objective)
    return model, stages
