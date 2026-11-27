"""Orbit weights with a discrete-star term, and the effective number of parameters m_eff of such fits.
ADDED 2026-10-28 (SchwarMAX-OmegaCen). nnls.py is not changed.

OBJECTIVE (weights w >= 0, one per column):

    F(w) = 1/2 chi2(w) + 1/2 (lambda/N) |w|^2 - sum_k mu_k ln( A_k(w) / M_k(w) + eps_k )

chi2 = the 3-D density, 2-D density and GH rows exactly as nnls.solve_nnls_admm_bootstrap_scaled builds them
(same error scaling, gamma_kin normaliser, unit-norm column scaling D and ridge lambda/N, so mu = 0 is that
solver's problem); A_k = a_k . w and M_k = m_k . w are the per-star kernels of integrates_star (P(v_k | x_k) =
A_k / M_k); eps_k the outlier floor; mu_k the multiplicity of star k (1 for the data; bootstrap draws for m_eff).

With b_k = a_k + eps_k m_k, ln(A_k/M_k + eps_k) = ln(b_k . w) - ln(m_k . w). The first term makes -mu ln(b.w)
convex; the second, +mu ln(m.w), is concave. solve_nnls_admm_logsplit is a majorise-minimise (convex-concave)
loop: each outer pass replaces ln(m.w) by its tangent at the current weights (an upper bound, so F cannot
increase if the inner problem is solved), and the convex inner problem is solved by ADMM with the split
s = b~.w (SchwarMAX-OmegaCen/PLAN.md, sec. 3) and the exact prox of -mu ln s:

    x <- cho_solve(K, U^T y - c + rho_s B^T (s - t) + rho_z (z - v)),  K = U^T U + reg D^2 + rho_s B^T B + rho_z I
    z <- max(0, x^ + v)          s <- [q + sqrt(q^2 + 4 mu / rho_s)] / 2,  q = B x^ + t   (x^: over-relaxed)
    v <- v + x^ - z              t <- t + B x^ - s

in the scaled variables x = w / D, with the star rows normalised at the starting weights plus a uniform floor
(b~ = b / b.w_ref, m~ = m / m.w_ref, w_ref = w0 + 0.1 mean(w0); this only adds constants to F). K depends on the design alone, not on the data or on mu, so ONE
Cholesky serves a whole batch: the data fit, GH perturbations (other y) and star bootstraps (other mu), which is
what m_eff needs.

M_EFF (meff_terms). Generalised degrees of freedom (Ye 1998), the self-influence of each data point, as
model.build_model_acc_meff (Thomas & Lipka 2022, eqs. 6-7) but with the perturbations around the DATA (the joint
fit with stars has no noise-free 'fit' data set for the stars):
  GH rows:  m_eff_kin  = mean_b sum_i [(f_i(w_b) - f_i(w)) / e_i] [(y_i^b - y_i) / e_i],   y^b = y + e n_b
  stars:    m_eff_star = mean_b sum_k (mu_k^b - 1) [ln P_k(w_b) - ln P_k(w)],             mu^b ~ Poisson(1)
the second being the bootstrap form of sum_k d ln P_k / d mu_k: how far each star pulls the model towards itself,
i.e. the AIC's optimism of the star term. AIC = chi2_kin - 2 ln L_star + 2 (m_eff_kin + m_eff_star).
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, lambda_reg):
    """The scaled design of nnls.solve_nnls_admm_bootstrap_scaled: U, its column scaling D, ridge reg."""
    eps = 1e-8
    g = jnp.where(jnp.abs(gamma_kin) > eps, gamma_kin, 1.0)
    U = jnp.vstack([A_Rzphi / (sig_Rzphi[:, None] + eps), A_xy / (sig_xy[:, None] + eps)]
                   + [A / (g[:, None] * (s[:, None] + eps)) for A, s in zip((A_h1, A_h2, A_h3, A_h4), sig_A)])
    n = U.shape[1]
    norm = jnp.sqrt(jnp.sum(U * U, axis=0))
    D = jnp.where(norm > 0, 1.0 / jnp.where(norm > 0, norm, 1.0), 0.0)
    return U, D, lambda_reg / n


def _gh_target(y_Rzphi, y_xy, y_h, sig_Rzphi, sig_xy, sig_A):
    eps = 1e-8
    return jnp.concatenate([y_Rzphi / (sig_Rzphi + eps), y_xy / (sig_xy + eps)]
                           + [y / (s + eps) for y, s in zip(y_h, sig_A)])


@partial(jax.jit, static_argnames=('n_outer', 'n_inner'))
def solve_nnls_admm_logsplit(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                             sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                             B, M, y_xy_b, y_h1_b, y_h2_b, y_h3_b, y_h4_b, mu_b, w_start,
                             lambda_reg=1.0, rho_s=1.0, n_outer=10, n_inner=200, alpha=1.6):
    """Weights of the objective in the module docstring for a batch of data sets (see there).

    A_*, y_Rzphi, gamma_kin, sig_*: as nnls.solve_nnls_admm_bootstrap_scaled.
    B, M (n_star, N): b_k = a_k + eps_k m_k and m_k, the star kernels (summed over halves and images).
    y_xy_b (n_b, n_xy), y_h*_b (n_b, n_kin), mu_b (n_b, n_star): the batch.
    w_start (N,): starting weights (e.g. the GH-only solution); the star rows are normalised there (+ floor).
    Returns w (n_b, N), F at the end of every outer pass (n_b, n_outer) [up to a constant], and the final primal
    residuals rms(B~x - s), rms(x - z) (n_b, 2)."""
    sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
    U, D, reg = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, lambda_reg)
    Us = U * D[None, :]
    # row normalisation at the start plus a uniform floor: a star at the outlier floor of the start (b.w ~ 1e-8)
    # would otherwise get entries ~1e5 and break the float32 Cholesky (seen 2026-10-29, M_bh 3e4, lambda 1)
    w_ref = w_start + 0.1 * jnp.mean(w_start)
    Bn = B / jnp.maximum(B @ w_ref, 1e-30)[:, None]
    Mn = M / jnp.maximum(M @ w_ref, 1e-30)[:, None]
    Bs, Ms = Bn * D[None, :], Mn * D[None, :]
    n = Us.shape[1]
    Q = Us.T @ Us + jnp.diag(reg * D**2)
    rho_z = jnp.trace(Q) / n
    L = jnp.linalg.cholesky(Q + rho_s * (Bs.T @ Bs) + rho_z * jnp.eye(n, dtype=Us.dtype))
    Y = jax.vmap(lambda yx, y1, y2, y3, y4: _gh_target(y_Rzphi, yx, (y1, y2, y3, y4), sig_Rzphi, sig_xy, sig_A))(
        y_xy_b, y_h1_b, y_h2_b, y_h3_b, y_h4_b)
    UtY = Y @ Us                                                              # (n_b, N)
    x0 = jnp.where(D > 0, w_start / jnp.where(D > 0, D, 1.0), 0.0)
    nb = mu_b.shape[0]

    def F(z):                                                                 # (n_b,) up to a constant
        r = z @ Us.T - Y
        ln_b = jnp.log(jnp.maximum(z @ Bs.T, 1e-30))
        ln_m = jnp.log(jnp.maximum(z @ Ms.T, 1e-30))
        return 0.5 * jnp.sum(r**2, 1) + 0.5 * reg * jnp.sum((z * D)**2, 1) - jnp.sum(mu_b * (ln_b - ln_m), 1)

    def inner(state, _):
        x, z, v, s, t, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rho_z * (z - v)
        x = jax.scipy.linalg.cho_solve((L, True), rhs.T).T
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, xh + v)
        v = v + xh - z_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, c), None

    def outer(state, _):
        x, z, v, s, t, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms                         # tangent of sum mu ln(m~.w)
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, c), None, length=n_inner)
        return state, F(state[1])

    X0 = jnp.broadcast_to(x0, (nb, n))
    S0 = X0 @ Bs.T
    init = (X0, X0, jnp.zeros_like(X0), S0, jnp.zeros_like(S0), jnp.zeros_like(X0))
    (x, z, v, s, t, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1))], 1)
    return z * D[None, :], hist.T, res


def ln_p_star(w, A, M, eps):
    """ln(A_k/M_k + eps_k) for weights w (..., N) and kernels A, M (n_star, N): (..., n_star)."""
    return jnp.log(jnp.maximum(w @ A.T, 0.0) / jnp.maximum(w @ M.T, 1e-30) + eps)


def gh_model(w, A_h, gamma_kin):
    """GH coefficients h1..h4 of weights w (..., N) as model_cluster: (A_h @ w) / gamma, stacked (4, ..., n_kin)."""
    g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
    return jnp.stack([(w @ A.T) / g for A in A_h])


def meff_terms(w0, w_gh, w_star, n_gh, y_h, e_h, mu_star, A_h, gamma_kin, A, M, eps):
    """m_eff_kin and m_eff_star (module docstring) from the refits.
    w0 (N,) the data fit; w_gh (n_g, N) refits to y_h + e_h n_gh (n_gh: (n_g, 4, n_kin) standard normals, zero
    where a row is not fitted); w_star (n_s, N) refits with multiplicities mu_star (n_s, n_star).
    Returns dict(m_eff_kin, m_eff_star, their per-draw values (for the Monte Carlo error), per-row/per-star
    contributions)."""
    f0 = gh_model(w0, A_h, gamma_kin)                                           # (4, n_kin)
    fg = gh_model(w_gh, A_h, gamma_kin)                                         # (4, n_g, n_kin)
    ok = (e_h < 1e9)
    df = jnp.where(ok[:, None, :], (fg - f0[:, None, :]) / e_h[:, None, :], 0.0)
    kin_draw = jnp.sum(df * jnp.transpose(n_gh, (1, 0, 2)) * ok[:, None, :], axis=(0, 2))   # (n_g,)
    kin_rows = jnp.mean(df * jnp.transpose(n_gh, (1, 0, 2)), axis=1)                        # (4, n_kin)
    l0 = ln_p_star(w0, A, M, eps)
    ls = ln_p_star(w_star, A, M, eps)
    star_k = (mu_star - 1.0) * (ls - l0[None, :])                               # (n_s, n_star)
    return dict(m_eff_kin=jnp.mean(kin_draw), m_eff_kin_draws=kin_draw, m_eff_kin_rows=kin_rows,
                m_eff_star=jnp.mean(jnp.sum(star_k, 1)), m_eff_star_draws=jnp.sum(star_k, 1),
                m_eff_star_k=jnp.mean(star_k, 0))


def meff_draws(n_kin, n_star, n_gh=10, n_boot=10, seed=20261028):
    """Fixed standard normals (n_gh, 4, n_kin) and Poisson(1) multiplicities (n_boot, n_star), the same for every
    model so that the m_eff of two models are paired (as dict_data's normals in model.build_model_acc_meff)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_gh, 4, n_kin)), rng.poisson(1.0, (n_boot, n_star)).astype(float)


# ---------------------------------------------------------------------------------------------------------------
#  THE AIC OF A HYBRID FIT IN TWO BATCHED STAGES (ADDED 2026-11-04)
# ---------------------------------------------------------------------------------------------------------------
# AIC = chi2_kin(w) - 2 ln L_star(w) + 2 (m_eff_kin + m_eff_star), w the joint fit.
# Stage A (one batch): the data fit and K cross-validation refits, each with one fold of stars left out (mu = 0).
#   m_eff_star = sum_k [ln P_k(w) - ln P_k(w_-fold(k))]: the optimism of the star term, estimated by cross-
#   validation, since a star cannot be redrawn without new kernels (= a new orbit integration).
# Stage B (one batch, from w): Thomas & Lipka (Lipka & Thomas 2021 sec. 3.1; Thomas & Lipka 2022 eqs. 6-7), as
#   model.build_model_acc_meff for the galaxies: bootstrap data around the FIT, z_b = f(w) + e n_b on the
#   kinematic rows (fixed normals, paired between models), the 2-D density hard (= the fit's, err_den_meff = 0),
#   the 3-D target unchanged, all stars in; m_eff_kin = mean_b sum_i [(f_i(w_b) - f_i(base))/e_i] n_bi.
#   base = w is their formula. With stars in the fit the refit of the noise-free mock (n = 0, the CONTROL member
#   w_0) is not w (the stars pull further once the GH residual is the model's own), so base = w_0 restores their
#   assumption E(bootfit) = fit; without stars w_0 = w. Both are returned.
# One factorisation for both stages: the star rows are normalised at w_start in both (rows normalised at a
# different w would change the matrix).


def _logsplit_factor(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, B, M, w_norm,
                     lambda_reg, rho_s):
    """Scaled design, star rows and Cholesky of solve_nnls_admm_logsplit (same definitions, except the floor of
    the row normalisation: each star row is normalised to 1 at w_norm, floored at 1% of its value for uniform
    weights, so only the rare star at the outlier floor of w_norm is affected; solve_nnls_admm_logsplit's global
    floor w_norm + 0.1 mean(w_norm) slowed the ADMM 3-5x, measured 2026-11-04)."""
    U, D, reg = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, lambda_reg)
    Us = U * D[None, :]
    wu = jnp.mean(w_norm)
    Bs = B / jnp.maximum(jnp.maximum(B @ w_norm, 0.01 * wu * B.sum(1)), 1e-30)[:, None] * D[None, :]
    Ms = M / jnp.maximum(jnp.maximum(M @ w_norm, 0.01 * wu * M.sum(1)), 1e-30)[:, None] * D[None, :]
    n = Us.shape[1]
    Q = Us.T @ Us + jnp.diag(reg * D**2)
    rho_z = jnp.trace(Q) / n
    L = jnp.linalg.cholesky(Q + rho_s * (Bs.T @ Bs) + rho_z * jnp.eye(n, dtype=Us.dtype))
    return Us, D, reg, Bs, Ms, rho_z, L


def _logsplit_run(Us, D, reg, Bs, Ms, rho_z, L, Y, mu_b, x0, rho_s, n_outer, n_inner, alpha):
    """The MM + ADMM iteration of solve_nnls_admm_logsplit for targets Y (n_b, rows), multiplicities mu_b and
    start x0 (n_b, N) in the scaled variables. Returns w (n_b, N), F per outer pass (n_b, n_outer), residuals."""
    UtY = Y @ Us

    def F(z):
        r = z @ Us.T - Y
        return (0.5 * jnp.sum(r**2, 1) + 0.5 * reg * jnp.sum((z * D)**2, 1)
                - jnp.sum(mu_b * (jnp.log(jnp.maximum(z @ Bs.T, 1e-30)) - jnp.log(jnp.maximum(z @ Ms.T, 1e-30))), 1))

    def inner(state, _):
        x, z, v, s, t, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rho_z * (z - v)
        x = jax.scipy.linalg.cho_solve((L, True), rhs.T).T
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, xh + v)
        v = v + xh - z_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, c), None

    def outer(state, _):
        x, z, v, s, t, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, c), None, length=n_inner)
        return state, F(state[1])

    S0 = x0 @ Bs.T
    init = (x0, x0, jnp.zeros_like(x0), S0, jnp.zeros_like(S0), jnp.zeros_like(x0))
    (x, z, v, s, t, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1))], 1)
    return z * D[None, :], hist.T, res


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b'))
def solve_logsplit_aic(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                       sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                       B, M, y_xy, y_h1, y_h2, y_h3, y_h4, fold_mu, noise_h, w_start,
                       lambda_reg=1.0, rho_s=1.0, n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200, alpha=1.6):
    """The two stages of the block comment above in one jitted call (one Cholesky).
    Inputs as solve_nnls_admm_logsplit for ONE data set (y_xy, y_h* unbatched), plus
      fold_mu (K, n_star): 0 for the stars of fold f, else 1 (cv_folds);  noise_h (n_gh, 4, n_kin): standard normals.
    Returns dict(w_fit (N,), w_folds (K, N), w_control (N,), w_mocks (n_gh, N), the mock GH targets z_h
    (n_gh, 4, n_kin), F histories and residuals of both stages)."""
    sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
    Us, D, reg, Bs, Ms, rho_z, L = _logsplit_factor(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                     sig_xy, sig_A, B, M, w_start, lambda_reg, rho_s)
    n_star, K, n_gh = B.shape[0], fold_mu.shape[0], noise_h.shape[0]
    toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)        # noqa: E731
    # stage A: the data fit + K folds
    yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
    muA = jnp.concatenate([jnp.ones((1, n_star), fold_mu.dtype), fold_mu])
    WA, hA, rA = _logsplit_run(Us, D, reg, Bs, Ms, rho_z, L, jnp.broadcast_to(yA, (1 + K, yA.shape[0])), muA,
                               jnp.broadcast_to(toX(w_start), (1 + K, D.shape[0])), rho_s, n_outer, n_inner, alpha)
    w_fit = WA[0]
    # stage B: bootstrap data around the fit (kinematic rows), control (no noise) + n_gh mocks, all stars in
    g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
    f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])            # (4, n_kin)
    e_h = jnp.stack(sig_A)
    ok = e_h < 1e9
    noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])  # (1 + n_gh, 4, n_kin)
    z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
    f_xy = A_xy @ w_fit                                                              # hard 2-D density
    YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy, sig_A))(z_h)
    WB, hB, rB = _logsplit_run(Us, D, reg, Bs, Ms, rho_z, L, YB, jnp.ones((1 + n_gh, n_star), B.dtype),
                               jnp.broadcast_to(toX(w_fit), (1 + n_gh, D.shape[0])), rho_s, n_outer_b, n_inner_b,
                               alpha)
    return dict(w_fit=w_fit, w_folds=WA[1:], w_control=WB[0], w_mocks=WB[1:], z_h=z_h[1:],
                F_hist_A=hA, F_hist_B=hB, res_A=rA, res_B=rB)


def aic_terms(out, fold_of_star, noise_h, A_h, gamma_kin, e_h, y_h, A, M, eps):
    """AIC pieces from solve_logsplit_aic's output (NumPy or JAX arrays; A, M (n_star, N) the summed kernels a, m).
    Returns dict(chi2_kin, lnL (raw), m_eff_star (CV), m_eff_kin (base w, Thomas & Lipka), m_eff_kin_control
    (base w_0), their per-draw values, AIC (raw ln L, control base) and AIC_TL (raw ln L, base w))."""
    w, wf, w0, wb = out["w_fit"], out["w_folds"], out["w_control"], out["w_mocks"]
    ok = e_h < 1e9
    f = gh_model(w, A_h, gamma_kin)                                                  # (4, n_kin)
    chi2_kin = jnp.sum(jnp.where(ok, ((f - y_h) / jnp.where(ok, e_h, 1.0))**2, 0.0))
    lp = ln_p_star(w, A, M, eps)
    lpf = ln_p_star(wf, A, M, eps)                                                   # (K, n_star)
    lp_cv = jnp.take_along_axis(lpf, fold_of_star[None, :], axis=0)[0]
    m_star = jnp.sum(lp - lp_cv)
    fb = gh_model(wb, A_h, gamma_kin)                                                # (4, n_gh, n_kin)
    nT = jnp.transpose(noise_h, (1, 0, 2))
    e = jnp.where(ok, e_h, 1.0)[:, None, :]

    def m_kin(base):
        d = jnp.where(ok[:, None, :], (fb - gh_model(base, A_h, gamma_kin)[:, None, :]) / e * nT, 0.0)
        return jnp.sum(d, axis=(0, 2))                                               # (n_gh,)
    k_tl, k_c = m_kin(w), m_kin(w0)
    lnL = jnp.sum(lp)
    return dict(chi2_kin=chi2_kin, lnL=lnL, m_eff_star=m_star, m_eff_star_k=lp - lp_cv,
                m_eff_kin=jnp.mean(k_tl), m_eff_kin_draws=k_tl, m_eff_kin_control=jnp.mean(k_c),
                m_eff_kin_control_draws=k_c,
                AIC=chi2_kin - 2 * lnL + 2 * (jnp.mean(k_c) + m_star),
                AIC_TL=chi2_kin - 2 * lnL + 2 * (jnp.mean(k_tl) + m_star))


def cv_folds(n_star, K=10, seed=20261104):
    """A fixed random assignment of the stars to K folds (the same for every model, so m_eff_star is paired):
    fold index per star (n_star,) and the multiplicities fold_mu (K, n_star) of solve_logsplit_aic."""
    fold = np.random.default_rng(seed).permutation(n_star) % K
    return fold, np.stack([(fold != f).astype(float) for f in range(K)])


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-04: the two-stage solve with a choice of linear solve in the ADMM x-update.
# Every inner iteration solves K x = rhs with the same K (fixed for the whole solve, both stages). _logsplit_run does
# it with cho_solve: two triangular solves against the Cholesky factor, each a chain of dependent blocks, which a GPU
# runs slowly for the ~11 right-hand sides here (L4, 11000 columns: 7.5 ms per iteration, 98% of the solve).
# linsolve='inv' forms K^-1 once per solve (cho_solve against the identity: one large solve with N right-hand sides,
# fully parallel) and makes each iteration one matrix product, rhs @ K^-T. The iterates are the same up to float32
# round-off: K = U^T U + reg D^2 + rho_s B^T B + rho_z I is kept well conditioned by rho_z I (rho_z = trace/N).
# Memory: one more N x N array (11000 columns: 0.48 GB).

def _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, Y, mu_b, x0, rho_s, n_outer, n_inner, alpha):
    """_logsplit_run with the x-update solve_x(rhs) (rhs (n_b, N) -> rows of K^-1 rhs) passed in."""
    UtY = Y @ Us

    def F(z):
        r = z @ Us.T - Y
        return (0.5 * jnp.sum(r**2, 1) + 0.5 * reg * jnp.sum((z * D)**2, 1)
                - jnp.sum(mu_b * (jnp.log(jnp.maximum(z @ Bs.T, 1e-30)) - jnp.log(jnp.maximum(z @ Ms.T, 1e-30))), 1))

    def inner(state, _):
        x, z, v, s, t, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rho_z * (z - v)
        x = solve_x(rhs)
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, xh + v)
        v = v + xh - z_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, c), None

    def outer(state, _):
        x, z, v, s, t, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, c), None, length=n_inner)
        return state, F(state[1])

    S0 = x0 @ Bs.T
    init = (x0, x0, jnp.zeros_like(x0), S0, jnp.zeros_like(S0), jnp.zeros_like(x0))
    (x, z, v, s, t, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1))], 1)
    return z * D[None, :], hist.T, res


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'linsolve', 'precision'))
def solve_logsplit_aic_lin(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                           sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                           B, M, y_xy, y_h1, y_h2, y_h3, y_h4, fold_mu, noise_h, w_start,
                           lambda_reg=1.0, rho_s=1.0, n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200, alpha=1.6,
                           linsolve='inv', precision=None):
    """solve_logsplit_aic (same inputs, same two stages, same outputs) with linsolve = 'chol' (cho_solve per
    iteration: identical to solve_logsplit_aic) or 'inv' (K^-1 formed once, a matrix product per iteration).
    precision (added 2026-11-05): None = JAX's default matmul precision, which is TF32 on an L4/A100/H100 GPU
    (10-bit mantissa; 'inv' then gave chi2_kin +137 on the L4, results/discrete_test/l4_hybrid_speed_v3.txt);
    'highest' = every matrix product of the solve in full float32."""
    if precision is not None:
        with jax.default_matmul_precision(precision):
            return _solve_logsplit_aic_lin(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                           sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, fold_mu,
                                           noise_h, w_start, lambda_reg, rho_s, n_outer, n_inner, n_outer_b,
                                           n_inner_b, alpha, linsolve)
    return _solve_logsplit_aic_lin(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                   sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, fold_mu,
                                   noise_h, w_start, lambda_reg, rho_s, n_outer, n_inner, n_outer_b, n_inner_b, alpha,
                                   linsolve)


def _solve_logsplit_aic_lin(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                            sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                            B, M, y_xy, y_h1, y_h2, y_h3, y_h4, fold_mu, noise_h, w_start,
                            lambda_reg, rho_s, n_outer, n_inner, n_outer_b, n_inner_b, alpha, linsolve):
    """The body of solve_logsplit_aic_lin (traced inside it)."""
    assert linsolve in ('chol', 'inv'), linsolve
    sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
    Us, D, reg, Bs, Ms, rho_z, L = _logsplit_factor(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                     sig_xy, sig_A, B, M, w_start, lambda_reg, rho_s)
    if linsolve == 'inv':
        Kinv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))
        solve_x = lambda rhs: rhs @ Kinv.T                                         # noqa: E731
    else:
        solve_x = lambda rhs: jax.scipy.linalg.cho_solve((L, True), rhs.T).T      # noqa: E731
    n_star, K, n_gh = B.shape[0], fold_mu.shape[0], noise_h.shape[0]
    toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)        # noqa: E731
    # stage A: the data fit + K folds
    yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
    muA = jnp.concatenate([jnp.ones((1, n_star), fold_mu.dtype), fold_mu])
    WA, hA, rA = _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, jnp.broadcast_to(yA, (1 + K, yA.shape[0])),
                                   muA, jnp.broadcast_to(toX(w_start), (1 + K, D.shape[0])), rho_s, n_outer, n_inner,
                                   alpha)
    w_fit = WA[0]
    # stage B: bootstrap data around the fit (kinematic rows), control (no noise) + n_gh mocks, all stars in
    g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
    f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])            # (4, n_kin)
    e_h = jnp.stack(sig_A)
    ok = e_h < 1e9
    noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])  # (1 + n_gh, 4, n_kin)
    z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
    f_xy = A_xy @ w_fit                                                              # hard 2-D density
    YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy, sig_A))(z_h)
    WB, hB, rB = _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, YB, jnp.ones((1 + n_gh, n_star), B.dtype),
                                   jnp.broadcast_to(toX(w_fit), (1 + n_gh, D.shape[0])), rho_s, n_outer_b, n_inner_b,
                                   alpha)
    return dict(w_fit=w_fit, w_folds=WA[1:], w_control=WB[0], w_mocks=WB[1:], z_h=z_h[1:],
                F_hist_A=hA, F_hist_B=hB, res_A=rA, res_B=rB)


@partial(jax.jit, static_argnames=('precision',))
def logsplit_fit_objective(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                           sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, w_start, w,
                           lambda_reg=1.0, precision='highest'):
    """ADDED 2026-11-05. The objective F of the data fit (every star once) at weights w, in the scaled variables and
    star-row normalisation of solve_logsplit_aic / _lin (fixed by w_start, so F of different solves of the SAME library
    and w_start are directly comparable: lower = closer to the optimum), computed in full float32 by default."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        U, D, reg = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, lambda_reg)
        Us = U * D[None, :]
        wu = jnp.mean(w_start)
        Bs = B / jnp.maximum(jnp.maximum(B @ w_start, 0.01 * wu * B.sum(1)), 1e-30)[:, None] * D[None, :]
        Ms = M / jnp.maximum(jnp.maximum(M @ w_start, 0.01 * wu * M.sum(1)), 1e-30)[:, None] * D[None, :]
        y = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
        z = jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)
        r = Us @ z - y
        return (0.5 * jnp.sum(r**2) + 0.5 * reg * jnp.sum((z * D)**2)
                - jnp.sum(jnp.log(jnp.maximum(Bs @ z, 1e-30)) - jnp.log(jnp.maximum(Ms @ z, 1e-30))))


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'linsolve', 'precision'))
def solve_logsplit_realisations(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, mu,
                                w_start, lambda_reg=1.0, rho_s=1.0, n_outer=6, n_inner=100, alpha=1.6,
                                linsolve='inv', precision='highest'):
    """ADDED 2026-11-06. The data fit refitted to n_r data realisations in one batch, for the AIC temperature
    sigma_dAIC (Thomas & Lipka 2022; the galaxy notebooks' calibration cell): GH rows y_h + e_h * noise_h[r]
    (noise_h (n_r, 4, n_kin) standard normals; a row of zeros = the data) and star multiplicities mu (n_r, n_star)
    (e.g. a Poisson(1) bootstrap; ones = the data). Same solver and settings as solve_logsplit_aic_lin's data fit.
    The 2-D and 3-D density targets are not perturbed (they are the MGE, not data with noise).
    Returns w (n_r, N), chi2_kin (n_r,) against each realisation's GH rows (rows with e_h >= 1e9 left out, as in
    aic_terms) and lnL_star (n_r,) = sum_k mu_k ln(B_k.w / M_k.w) (= ln(A_k/M_k + eps_k) with B = A + eps M)."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        Us, D, reg, Bs, Ms, rho_z, L = _logsplit_factor(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                         sig_xy, sig_A, B, M, w_start, lambda_reg, rho_s)
        if linsolve == 'inv':
            Kinv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))
            solve_x = lambda rhs: rhs @ Kinv.T                                     # noqa: E731
        else:
            solve_x = lambda rhs: jax.scipy.linalg.cho_solve((L, True), rhs.T).T  # noqa: E731
        y_h = jnp.stack([y_h1, y_h2, y_h3, y_h4])
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        z_h = y_h[None] + jnp.where(ok[None], e_h[None] * noise_h, 0.0)                # (n_r, 4, n_kin)
        Y = jax.vmap(lambda z: _gh_target(y_Rzphi, y_xy, (z[0], z[1], z[2], z[3]), sig_Rzphi, sig_xy, sig_A))(z_h)
        n_r = noise_h.shape[0]
        x0 = jnp.broadcast_to(jnp.where(D > 0, w_start / jnp.where(D > 0, D, 1.0), 0.0), (n_r, D.shape[0]))
        W, _, _ = _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, Y, mu, x0, rho_s, n_outer, n_inner, alpha)
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        f = jnp.stack([(W @ A.T) / g for A in (A_h1, A_h2, A_h3, A_h4)], axis=1)       # (n_r, 4, n_kin)
        e = jnp.where(ok, e_h, 1.0)[None]
        chi2 = jnp.sum(jnp.where(ok[None], ((f - z_h) / e)**2, 0.0), axis=(1, 2))
        lnL = jnp.sum(mu * (jnp.log(jnp.maximum(W @ B.T, 1e-30)) - jnp.log(jnp.maximum(W @ M.T, 1e-30))), axis=1)
        return dict(w=W, chi2_kin=chi2, lnL_star=lnL)


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-20: m_eff of the stars by a bootstrap centred on the best-fit model (decided with the user after the
# tests SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_meff_{compare,bootstrap}.ipynb, 2026-11-07/08: on 40
# models against 10-fold cross-validation: noise 1.9 vs 3.2, spread across models 6.3 vs 11.2, slope of 2 m_eff
# against the star misfit -0.22 vs -0.38, correlation of the per-model values 0.94).
#   centring weights: omega_k = P_k(fit) / p_ring_k for the stars with centre_k (a kernel density estimate of the
#     observed velocities in star k's ring, from the data alone), normalised to mean 1 per ring; omega_k = 1 elsewhere;
#   base fit: star multiplicities omega; replicas: multiplicities Poisson(omega) (the same random key for every model);
#   m_eff_star = mean over replicas of sum_k (mu_k - omega_k) [ln P_k(replica) - ln P_k(base)].

def centring_weights(w, A, M, p_ring, centre, ring_of, n_rings):
    """omega (n_star,) for weights w (N,), kernels A, M (n_star, N); p_ring (n_star,) the data density at each star
    (any value where centre is False), centre (n_star,) bool, ring_of (n_star,) int in [0, n_rings)."""
    P = jnp.maximum(A @ w, 0.0) / jnp.maximum(M @ w, 1e-30)
    om = jnp.where(centre, P / jnp.where(centre, p_ring, 1.0), 1.0)
    s = jax.ops.segment_sum(jnp.where(centre, om, 0.0), ring_of, num_segments=n_rings)
    n = jax.ops.segment_sum(centre.astype(om.dtype), ring_of, num_segments=n_rings)
    return jnp.where(centre, om * (n / jnp.maximum(s, 1e-30))[ring_of], 1.0)


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'linsolve', 'precision',
                                   'n_rings', 'n_draw'))
def solve_logsplit_aic_boot(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                            sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                            B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, w_start, A_star, p_ring, centre, ring_of, key,
                            lambda_reg=1.0, rho_s=1.0, n_outer=10, n_inner=200, n_outer_b=5, n_inner_b=200, alpha=1.6,
                            linsolve='inv', precision=None, n_rings=3, n_draw=20):
    """The two-stage solve of solve_logsplit_aic_lin with the star m_eff from the model-centred bootstrap above:
    stage A = the data fit alone (no cross-validation folds); stage B = the zero-noise control and the Thomas & Lipka
    mocks (as before), plus the star base fit and n_draw star replicas (data GH and density targets, star
    multiplicities omega and Poisson(omega)), all started from the fit and solved in one batch.
    A_star (n_star, N): the summed kernels a (B = A_star + eps M). Returns dict(w_fit, w_control, w_mocks, z_h,
    w_star_base, w_star_draws, omega, mu_draws, F_hist_A, F_hist_B, res_A, res_B)."""
    if precision is not None:
        with jax.default_matmul_precision(precision):
            return _solve_logsplit_aic_boot(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                            sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h,
                                            w_start, A_star, p_ring, centre, ring_of, key, lambda_reg, rho_s, n_outer,
                                            n_inner, n_outer_b, n_inner_b, alpha, linsolve, n_rings, n_draw)
    return _solve_logsplit_aic_boot(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                    sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h,
                                    w_start, A_star, p_ring, centre, ring_of, key, lambda_reg, rho_s, n_outer,
                                    n_inner, n_outer_b, n_inner_b, alpha, linsolve, n_rings, n_draw)


def _solve_logsplit_aic_boot(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                             sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h,
                             w_start, A_star, p_ring, centre, ring_of, key, lambda_reg, rho_s, n_outer,
                             n_inner, n_outer_b, n_inner_b, alpha, linsolve, n_rings, n_draw):
    """The body of solve_logsplit_aic_boot (traced inside it)."""
    assert linsolve in ('chol', 'inv'), linsolve
    sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
    Us, D, reg, Bs, Ms, rho_z, L = _logsplit_factor(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                     sig_xy, sig_A, B, M, w_start, lambda_reg, rho_s)
    if linsolve == 'inv':
        Kinv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))
        solve_x = lambda rhs: rhs @ Kinv.T                                         # noqa: E731
    else:
        solve_x = lambda rhs: jax.scipy.linalg.cho_solve((L, True), rhs.T).T      # noqa: E731
    n_star, n_gh = B.shape[0], noise_h.shape[0]
    toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)        # noqa: E731
    # stage A: the data fit
    yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
    WA, hA, rA = _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, yA[None], jnp.ones((1, n_star), B.dtype),
                                   toX(w_start)[None], rho_s, n_outer, n_inner, alpha)
    w_fit = WA[0]
    # stage B: control + Thomas & Lipka mocks (2-D density hard, all stars once) and the star bootstrap
    g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
    f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])
    e_h = jnp.stack(sig_A)
    ok = e_h < 1e9
    noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])
    z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
    f_xy = A_xy @ w_fit
    YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy, sig_A))(z_h)
    omega = centring_weights(w_fit, A_star, M, p_ring, centre, ring_of, n_rings)
    mu = jax.random.poisson(key, omega, shape=(n_draw, n_star)).astype(B.dtype)
    Y = jnp.concatenate([YB, jnp.broadcast_to(yA, (1 + n_draw, yA.shape[0]))])
    MU = jnp.concatenate([jnp.ones((1 + n_gh, n_star), B.dtype), omega[None], mu])
    WB, hB, rB = _logsplit_run_lin(Us, D, reg, Bs, Ms, rho_z, solve_x, Y, MU,
                                   jnp.broadcast_to(toX(w_fit), (Y.shape[0], D.shape[0])), rho_s, n_outer_b,
                                   n_inner_b, alpha)
    return dict(w_fit=w_fit, w_control=WB[0], w_mocks=WB[1:1 + n_gh], z_h=z_h[1:], w_star_base=WB[1 + n_gh],
                w_star_draws=WB[2 + n_gh:], omega=omega, mu_draws=mu,
                F_hist_A=hA, F_hist_B=hB, res_A=rA, res_B=rB)


def aic_terms_boot(out, noise_h, A_h, gamma_kin, e_h, y_h, A, M, eps):
    """aic_terms for solve_logsplit_aic_boot's output: the same chi2_kin, lnL and Thomas & Lipka m_eff_kin; m_eff_star
    from the model-centred star bootstrap (and its per-replica values)."""
    w, w0, wb = out["w_fit"], out["w_control"], out["w_mocks"]
    ok = e_h < 1e9
    f = gh_model(w, A_h, gamma_kin)
    chi2_kin = jnp.sum(jnp.where(ok, ((f - y_h) / jnp.where(ok, e_h, 1.0))**2, 0.0))
    lnL = jnp.sum(ln_p_star(w, A, M, eps))
    lp_base = ln_p_star(out["w_star_base"], A, M, eps)                               # (n_star,)
    lp_draw = ln_p_star(out["w_star_draws"], A, M, eps)                              # (n_draw, n_star)
    star_draws = jnp.sum((out["mu_draws"] - out["omega"][None]) * (lp_draw - lp_base[None]), axis=1)
    m_star = jnp.mean(star_draws)
    fb = gh_model(wb, A_h, gamma_kin)
    nT = jnp.transpose(noise_h, (1, 0, 2))
    e = jnp.where(ok, e_h, 1.0)[:, None, :]

    def m_kin(base):
        d = jnp.where(ok[:, None, :], (fb - gh_model(base, A_h, gamma_kin)[:, None, :]) / e * nT, 0.0)
        return jnp.sum(d, axis=(0, 2))
    k_tl, k_c = m_kin(w), m_kin(w0)
    return dict(chi2_kin=chi2_kin, lnL=lnL, m_eff_star=m_star, m_eff_star_draws=star_draws,
                m_eff_kin=jnp.mean(k_tl), m_eff_kin_draws=k_tl, m_eff_kin_control=jnp.mean(k_c),
                m_eff_kin_control_draws=k_c,
                AIC=chi2_kin - 2 * lnL + 2 * (jnp.mean(k_c) + m_star),
                AIC_TL=chi2_kin - 2 * lnL + 2 * (jnp.mean(k_tl) + m_star))


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-24: several regularisations in ONE batch (the user: treat lambda like a data realisation).
# In _logsplit_factor the ridge reg D^2 (reg = lambda / N) sits in the x-update's matrix K = U^T U + reg D^2 +
# rho_s B^T B + rho_z I, and so does rho_z (= trace(U^T U + reg D^2) / N): every lambda needs its own factor and K^-1
# (22000 columns: 1.9 GB and 17.1 s per lambda on the L4; a vmap over 4 lambdas asked for 23.9 GB; devlog 2026-11-24).
# Here the ridge moves to the z-update, the prox of g(z) = 1/2 sum_j reg D_j^2 z_j^2 + [z >= 0]:
#     z = max(0, rho_z u / (rho_z + reg D^2)),   u = x^ + v   (elementwise, one reg per batch row),
# and K = U^T U + rho_s B^T B + rho_z I with rho_z = trace(U^T U) / N does not depend on lambda: one factor serves every
# lambda, and the lambdas run as extra rows of the batch, sharing each product with K^-1 as the bootstrap replicas do.
# The problem is the same (the same F, the same minimiser); the iterates differ, so after a fixed number of
# iterations so does the result: benchmarked against the per-lambda solver and long runs
# (SchwarMAX-OmegaCen/discrete_test/test_shared_lambda_solver.py).

def _logsplit_factor_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, B, M, w_norm,
                            rho_s, pen_reg=0.0, pen_scale=1.0, pen_reg_scalar=0.0):
    """_logsplit_factor without the ridge in the matrix: (Us, D, Bs, Ms, P, L) with L the Cholesky factor of
    Us^T Us + rho_s Bs^T Bs + diag(P), P = rho_z + pen_reg D^2 (N,), rho_z = trace(Us^T Us) / N (the same star-row
    normalisation). pen_reg, pen_scale, pen_reg_scalar (ADDED 2026-11-24, later): P = pen_scale rho_z +
    pen_reg_scalar mean(D^2) + pen_reg D^2 (defaults: the scalar rho_z). pen_reg_scalar = lambda_ref / N gives the
    per-lambda solver's own rho_z at lambda_ref, trace(Us^T Us + reg D^2) / N: the ADMM penalty level that matters
    (CPU benchmark 2026-11-24: x1.6 of rho_z matched the per-lambda solver at every lambda; a per-column penalty did
    nothing)."""
    U, D, _ = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, 1.0)
    Us = U * D[None, :]
    wu = jnp.mean(w_norm)
    Bs = B / jnp.maximum(jnp.maximum(B @ w_norm, 0.01 * wu * B.sum(1)), 1e-30)[:, None] * D[None, :]
    Ms = M / jnp.maximum(jnp.maximum(M @ w_norm, 0.01 * wu * M.sum(1)), 1e-30)[:, None] * D[None, :]
    n = Us.shape[1]
    Q = Us.T @ Us
    P = pen_scale * jnp.trace(Q) / n + pen_reg_scalar * jnp.mean(D**2) + pen_reg * D**2
    L = jnp.linalg.cholesky(Q + rho_s * (Bs.T @ Bs) + jnp.diag(P))
    return Us, D, Bs, Ms, P, L


def _logsplit_run_shared(Us, D, reg_b, Bs, Ms, rho_z, solve_x, Y, mu_b, x0, rho_s, n_outer, n_inner, alpha):
    """_logsplit_run_lin with the ridge in the z-update: reg_b (n_b,) the ridge of each batch row (lambda / N), the
    x-update solve_x(rhs) the lambda-free K, rho_z the ADMM penalty (a scalar or one per column, as in K).
    Returns w (n_b, N), F per outer pass (n_b, n_outer), residuals."""
    UtY = Y @ Us
    rD2 = reg_b[:, None] * (D**2)[None, :]                                            # (n_b, N)

    def F(z):
        r = z @ Us.T - Y
        return (0.5 * jnp.sum(r**2, 1) + 0.5 * jnp.sum(rD2 * z**2, 1)
                - jnp.sum(mu_b * (jnp.log(jnp.maximum(z @ Bs.T, 1e-30)) - jnp.log(jnp.maximum(z @ Ms.T, 1e-30))), 1))

    def inner(state, _):
        x, z, v, s, t, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rho_z * (z - v)
        x = solve_x(rhs)
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, rho_z * (xh + v) / (rho_z + rD2))
        v = v + xh - z_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, c), None

    def outer(state, _):
        x, z, v, s, t, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, c), None, length=n_inner)
        return state, F(state[1])

    S0 = x0 @ Bs.T
    init = (x0, x0, jnp.zeros_like(x0), S0, jnp.zeros_like(S0), jnp.zeros_like(x0))
    (x, z, v, s, t, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1))], 1)
    return z * D[None, :], hist.T, res


def _shared_solve_x(L, linsolve):
    if linsolve == 'inv':
        Kinv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))
        return lambda rhs: rhs @ Kinv.T
    return lambda rhs: jax.scipy.linalg.cho_solve((L, True), rhs.T).T


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'linsolve', 'precision',
                                   'n_rings', 'n_draw'))
def solve_logsplit_aic_boot_lambdas(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                                    sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                                    B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, w_start, A_star, p_ring, centre,
                                    ring_of, key, log10_lambdas, rho_s=1.0, n_outer=10, n_inner=200, n_outer_b=5,
                                    n_inner_b=200, alpha=1.6, linsolve='inv', precision=None, n_rings=3, n_draw=20,
                                    pen_kappa=0.0, pen_log10_lambda=None, pen_scale=1.0, pen_ref=1.0):
    """solve_logsplit_aic_boot at every log10 lambda of log10_lambdas (n_lam,) in one batch with one factor (the
    ridge in the z-update, block comment above). For each lambda the same stages, data, star centring and bootstrap
    draws (the same key) as solve_logsplit_aic_boot at that lambda; every output gets a leading lambda axis:
    dict(w_fit (n_lam, N), w_control, w_mocks (n_lam, n_gh, N), z_h, w_star_base, w_star_draws, omega, mu_draws,
    F_hist_A (n_lam, n_outer), F_hist_B (n_lam, n_rows_B, n_outer_b), res_A, res_B). aic_terms_boot applies per lambda
    (jax.vmap over the leading axis).
    pen_kappa, pen_log10_lambda (ADDED 2026-11-24, later): the ADMM penalty per column rho_z + pen_kappa x the ridge of
    pen_log10_lambda (None: the largest of log10_lambdas) x D^2, times pen_scale for the scalar part; pen_ref (default
    1): plus pen_ref x the mean ridge of pen_log10_lambda in the scalar part, i.e. the per-lambda solver's rho_z at
    that lambda (pen_kappa 0, pen_scale 1, pen_ref 0 = rho_z = trace(Us^T Us) / N alone, slow at large lambda)."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        n_col = A_h1.shape[1]
        lam_ref = jnp.max(log10_lambdas) if pen_log10_lambda is None else pen_log10_lambda
        Us, D, Bs, Ms, rho_z, L = _logsplit_factor_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                          sig_xy, sig_A, B, M, w_start, rho_s,
                                                          pen_kappa * 10.0 ** lam_ref / n_col, pen_scale,
                                                          pen_ref * 10.0 ** lam_ref / n_col)
        solve_x = _shared_solve_x(L, linsolve)
        n_star, n_gh, n_lam, n = B.shape[0], noise_h.shape[0], log10_lambdas.shape[0], D.shape[0]
        reg_l = (10.0 ** log10_lambdas / n).astype(Us.dtype)
        toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)    # noqa: E731
        # stage A: the data fit at every lambda
        yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
        YA, MUA = jnp.broadcast_to(yA, (n_lam, yA.shape[0])), jnp.ones((n_lam, n_star), B.dtype)
        WA, hA, rA = _logsplit_run_shared(Us, D, reg_l, Bs, Ms, rho_z, solve_x, YA, MUA,
                                          jnp.broadcast_to(toX(w_start), (n_lam, n)), rho_s, n_outer, n_inner, alpha)
        # stage B: per lambda, the control, the Thomas & Lipka mocks and the star bootstrap around that lambda's fit
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])

        def rows_of(w_fit):
            f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])
            z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
            f_xy = A_xy @ w_fit
            YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy,
                                                sig_A))(z_h)
            omega = centring_weights(w_fit, A_star, M, p_ring, centre, ring_of, n_rings)
            mu = jax.random.poisson(key, omega, shape=(n_draw, n_star)).astype(B.dtype)
            Y = jnp.concatenate([YB, jnp.broadcast_to(yA, (1 + n_draw, yA.shape[0]))])
            MU = jnp.concatenate([jnp.ones((1 + n_gh, n_star), B.dtype), omega[None], mu])
            return Y, MU, z_h, omega, mu
        Y, MU, Zh, Om, Mu = jax.vmap(rows_of)(WA)                                     # (n_lam, n_rows, ...)
        nb = Y.shape[1]
        WB, hB, rB = _logsplit_run_shared(Us, D, jnp.repeat(reg_l, nb), Bs, Ms, rho_z, solve_x,
                                          Y.reshape(n_lam * nb, -1), MU.reshape(n_lam * nb, -1),
                                          jnp.repeat(jax.vmap(toX)(WA), nb, axis=0), rho_s, n_outer_b, n_inner_b, alpha)
        WB = WB.reshape(n_lam, nb, n)
        return dict(w_fit=WA, w_control=WB[:, 0], w_mocks=WB[:, 1:1 + n_gh], z_h=Zh[:, 1:], w_star_base=WB[:, 1 + n_gh],
                    w_star_draws=WB[:, 2 + n_gh:], omega=Om, mu_draws=Mu, F_hist_A=hA,
                    F_hist_B=hB.reshape(n_lam, nb, -1), res_A=rA, res_B=rB.reshape(n_lam, nb, -1))


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'linsolve', 'precision'))
def solve_logsplit_realisations_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin, sig_Rzphi, sig_xy,
                                       sig_A1, sig_A2, sig_A3, sig_A4, B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, mu,
                                       w_start, lambda_reg=1.0, rho_s=1.0, n_outer=6, n_inner=100, alpha=1.6,
                                       linsolve='inv', precision='highest', pen_kappa=0.0, pen_lambda=None,
                                       pen_ref=1.0):
    """solve_logsplit_realisations with the ridge in the z-update (the splitting of solve_logsplit_aic_boot_lambdas),
    for the temperature of a run that uses it. Same inputs and outputs; pen_kappa, pen_ref, pen_lambda (the reference
    lambda, not log10; None: lambda_reg) as solve_logsplit_aic_boot_lambdas's penalty."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        n_col = A_h1.shape[1]
        Us, D, Bs, Ms, rho_z, L = _logsplit_factor_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                          sig_xy, sig_A, B, M, w_start, rho_s,
                                                          pen_kappa * (lambda_reg if pen_lambda is None else pen_lambda)
                                                          / n_col, 1.0,
                                                          pen_ref * (lambda_reg if pen_lambda is None else pen_lambda)
                                                          / n_col)
        solve_x = _shared_solve_x(L, linsolve)
        y_h = jnp.stack([y_h1, y_h2, y_h3, y_h4])
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        z_h = y_h[None] + jnp.where(ok[None], e_h[None] * noise_h, 0.0)
        Y = jax.vmap(lambda z: _gh_target(y_Rzphi, y_xy, (z[0], z[1], z[2], z[3]), sig_Rzphi, sig_xy, sig_A))(z_h)
        n_r, n = noise_h.shape[0], D.shape[0]
        x0 = jnp.broadcast_to(jnp.where(D > 0, w_start / jnp.where(D > 0, D, 1.0), 0.0), (n_r, n))
        reg_b = jnp.full((n_r,), lambda_reg / n, Us.dtype)
        W, _, _ = _logsplit_run_shared(Us, D, reg_b, Bs, Ms, rho_z, solve_x, Y, mu, x0, rho_s, n_outer, n_inner, alpha)
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        f = jnp.stack([(W @ A.T) / g for A in (A_h1, A_h2, A_h3, A_h4)], axis=1)
        e = jnp.where(ok, e_h, 1.0)[None]
        chi2 = jnp.sum(jnp.where(ok[None], ((f - z_h) / e)**2, 0.0), axis=(1, 2))
        lnL = jnp.sum(mu * (jnp.log(jnp.maximum(W @ B.T, 1e-30)) - jnp.log(jnp.maximum(W @ M.T, 1e-30))), axis=1)
        return dict(w=W, chi2_kin=chi2, lnL_star=lnL)


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-24 (later): the ridge with its own split, as the stars have theirs (the user's suggestion).
# The stars' convex term -mu ln(b.w) has the split s = B~ x; its prox curvature is ~mu ~ 1 for every star because the
# star rows are normalised (b~.w = 1 at the start), so one fixed rho_s suits every star and every bootstrap replica.
# The z-update ridge of _logsplit_run_shared has a curvature lambda D_j^2 / N that spans ~4 decades over the columns
# (median 0.012, max 149 at lambda 100 on the 1100-column CPU library) and 2 decades over the grid, so no single
# penalty suits it (L4 2026-11-24: slow at large lambda with rho_z ~ 1, slow at small lambda with rho_z at lambda_max).
# Here the ridge gets its own split on the UNSCALED weights, y = D x (= w), where it is uniform, 1/2 (lambda/N)|y|^2:
#     x <- K^-1 (U^T Y - c + rho_s B~^T (s - t) + rho_z (z - v) + rho_y D (y - t_y)),
#     K = U^T U + rho_s B~^T B~ + rho_z I + rho_y D^2          (independent of lambda: one factor for every lambda)
#     z <- max(0, x^ + v)                                       (non-negativity alone, as in _logsplit_run_lin)
#     y <- rho_y q_y / (rho_y + lambda/N),  q_y = D x^ + t_y    (the ridge: a uniform shrinkage, lambda per row)
#     s, t as before; v, t_y the scaled duals.
# rho_z = trace(U^T U)/N; rho_y = the ridge of a reference lambda (default: the middle of the grid in log10).

def _logsplit_factor_ysplit(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, B, M, w_norm,
                            rho_s, rho_y):
    """(Us, D, Bs, Ms, rho_z, L) with L the Cholesky factor of Us^T Us + rho_s Bs^T Bs + rho_z I + rho_y D^2."""
    U, D, _ = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, 1.0)
    Us = U * D[None, :]
    wu = jnp.mean(w_norm)
    Bs = B / jnp.maximum(jnp.maximum(B @ w_norm, 0.01 * wu * B.sum(1)), 1e-30)[:, None] * D[None, :]
    Ms = M / jnp.maximum(jnp.maximum(M @ w_norm, 0.01 * wu * M.sum(1)), 1e-30)[:, None] * D[None, :]
    n = Us.shape[1]
    Q = Us.T @ Us
    rho_z = jnp.trace(Q) / n
    L = jnp.linalg.cholesky(Q + rho_s * (Bs.T @ Bs) + jnp.diag(rho_z + rho_y * D**2))
    return Us, D, Bs, Ms, rho_z, L


def _logsplit_run_ysplit(Us, D, lam_b, Bs, Ms, rho_z, rho_y, solve_x, Y, mu_b, x0, rho_s, n_outer, n_inner, alpha):
    """The MM + ADMM iteration with the ridge split y = D x (block comment above): lam_b (n_b,) the ridge lambda/N of
    each batch row. Returns w (n_b, N), F per outer pass (n_b, n_outer), residuals (s, z, y)."""
    UtY = Y @ Us
    lb = lam_b[:, None]

    def F(z):
        r = z @ Us.T - Y
        return (0.5 * jnp.sum(r**2, 1) + 0.5 * lam_b * jnp.sum((z * D)**2, 1)
                - jnp.sum(mu_b * (jnp.log(jnp.maximum(z @ Bs.T, 1e-30)) - jnp.log(jnp.maximum(z @ Ms.T, 1e-30))), 1))

    def inner(state, _):
        x, z, v, s, t, y, ty, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rho_z * (z - v) + rho_y * D * (y - ty)
        x = solve_x(rhs)
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, xh + v)
        v = v + xh - z_new
        yh = alpha * (D * x) + (1 - alpha) * y
        y_new = rho_y * (yh + ty) / (rho_y + lb)
        ty = ty + yh - y_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, y_new, ty, c), None

    def outer(state, _):
        x, z, v, s, t, y, ty, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, y, ty, c), None, length=n_inner)
        return state, F(state[1])

    S0 = x0 @ Bs.T
    init = (x0, x0, jnp.zeros_like(x0), S0, jnp.zeros_like(S0), x0 * D, jnp.zeros_like(x0), jnp.zeros_like(x0))
    (x, z, v, s, t, y, ty, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1)),
                     jnp.sqrt(jnp.mean((D * x - y)**2, 1))], 1)
    return z * D[None, :], hist.T, res


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'linsolve', 'precision',
                                   'n_rings', 'n_draw'))
def solve_logsplit_aic_boot_lambdas_ysplit(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                                           sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                                           B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, w_start, A_star, p_ring,
                                           centre, ring_of, key, log10_lambdas, rho_s=1.0, n_outer=10, n_inner=200,
                                           n_outer_b=5, n_inner_b=200, alpha=1.6, linsolve='inv', precision=None,
                                           n_rings=3, n_draw=20, pen_log10_lambda=None, pen_y_scale=1.0):
    """solve_logsplit_aic_boot_lambdas with the ridge split y = D x (block comment above): rho_y = pen_y_scale x
    10^pen_log10_lambda / N (None: the mean of log10_lambdas). The same stages, data, star centring and bootstrap draws
    per lambda; the same outputs (a leading lambda axis)."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        n_star, n_gh, n_lam, n = B.shape[0], noise_h.shape[0], log10_lambdas.shape[0], A_h1.shape[1]
        lref = jnp.mean(log10_lambdas) if pen_log10_lambda is None else pen_log10_lambda
        rho_y = pen_y_scale * 10.0 ** lref / n
        Us, D, Bs, Ms, rho_z, L = _logsplit_factor_ysplit(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                          sig_xy, sig_A, B, M, w_start, rho_s, rho_y)
        solve_x = _shared_solve_x(L, linsolve)
        lam_l = (10.0 ** log10_lambdas / n).astype(Us.dtype)
        toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)    # noqa: E731
        yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
        YA, MUA = jnp.broadcast_to(yA, (n_lam, yA.shape[0])), jnp.ones((n_lam, n_star), B.dtype)
        WA, hA, rA = _logsplit_run_ysplit(Us, D, lam_l, Bs, Ms, rho_z, rho_y, solve_x, YA, MUA,
                                          jnp.broadcast_to(toX(w_start), (n_lam, n)), rho_s, n_outer, n_inner, alpha)
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])

        def rows_of(w_fit):
            f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])
            z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
            f_xy = A_xy @ w_fit
            YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy,
                                                sig_A))(z_h)
            omega = centring_weights(w_fit, A_star, M, p_ring, centre, ring_of, n_rings)
            mu = jax.random.poisson(key, omega, shape=(n_draw, n_star)).astype(B.dtype)
            Y = jnp.concatenate([YB, jnp.broadcast_to(yA, (1 + n_draw, yA.shape[0]))])
            MU = jnp.concatenate([jnp.ones((1 + n_gh, n_star), B.dtype), omega[None], mu])
            return Y, MU, z_h, omega, mu
        Y, MU, Zh, Om, Mu = jax.vmap(rows_of)(WA)
        nb = Y.shape[1]
        WB, hB, rB = _logsplit_run_ysplit(Us, D, jnp.repeat(lam_l, nb), Bs, Ms, rho_z, rho_y, solve_x,
                                          Y.reshape(n_lam * nb, -1), MU.reshape(n_lam * nb, -1),
                                          jnp.repeat(jax.vmap(toX)(WA), nb, axis=0), rho_s, n_outer_b, n_inner_b, alpha)
        WB = WB.reshape(n_lam, nb, n)
        return dict(w_fit=WA, w_control=WB[:, 0], w_mocks=WB[:, 1:1 + n_gh], z_h=Zh[:, 1:], w_star_base=WB[:, 1 + n_gh],
                    w_star_draws=WB[:, 2 + n_gh:], omega=Om, mu_draws=Mu, F_hist_A=hA,
                    F_hist_B=hB.reshape(n_lam, nb, -1), res_A=rA, res_B=rB.reshape(n_lam, nb, -1))


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-24 (later still): a penalty per lambda with one shared decomposition.
# The CPU and L4 benchmarks (devlog 2026-11-24) show the convergence is set by the non-negativity penalty rho_z: the
# per-lambda solver uses rho_z(lambda) = trace(U^T U + lambda D^2 / N) / N = 1 + mean(lambda D^2 / N), larger for larger
# lambda, and converges well at every lambda; one shared rho_z is either too small at large lambda (slow) or too large
# at small lambda (slow, m_eff unconverged). A separate split of the ridge (_logsplit_run_ysplit) changed nothing.
# rho_z enters the x-update only as rho_z I, so ONE eigendecomposition G = U^T U + rho_s B~^T B~ = V diag(e) V^T gives
#     (G + rho I)^-1 = V diag(1 / (e + rho)) V^T     for every rho,
# and each batch row (each lambda, each replica of it) can use its own rho_z(lambda): x = ((rhs V) / (e + rho_row)) V^T.
# The ridge stays in the z-update of _logsplit_run_shared (z = max(0, rho u / (rho + lambda D^2 / N))). Each iteration
# is two products with the shared V (one with K^-1 before); the decomposition replaces one Cholesky + inverse per
# lambda. CPU, 1100 columns, 6 x 100: F_A above the converged 1.02 / 0.96 / 0.58 / 0.55 at log10 lambda 0 / 1 / 1.5 / 2,
# the per-lambda solver's 1.01 / 0.95 / 0.56 / 0.54.

def _logsplit_eig_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, B, M, w_norm,
                         rho_s):
    """(Us, D, Bs, Ms, rho_0, e, V): the scaled design and star rows of _logsplit_factor_shared, rho_0 = trace(Us^T Us)
    / N, and the eigendecomposition of G = Us^T Us + rho_s Bs^T Bs (e ascending, V orthonormal columns)."""
    U, D, _ = _gh_rows(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi, sig_xy, sig_A, 1.0)
    Us = U * D[None, :]
    wu = jnp.mean(w_norm)
    Bs = B / jnp.maximum(jnp.maximum(B @ w_norm, 0.01 * wu * B.sum(1)), 1e-30)[:, None] * D[None, :]
    Ms = M / jnp.maximum(jnp.maximum(M @ w_norm, 0.01 * wu * M.sum(1)), 1e-30)[:, None] * D[None, :]
    n = Us.shape[1]
    Q = Us.T @ Us
    e, V = jnp.linalg.eigh(Q + rho_s * (Bs.T @ Bs))
    return Us, D, Bs, Ms, jnp.trace(Q) / n, jnp.maximum(e, 0.0), V


def _eig_solve_x(e, V, rho_rows):
    """x-update rows: rhs (n_b, N) -> rows of (G + rho_b I)^-1 rhs, rho_rows (n_b,) one penalty per row."""
    inv = 1.0 / (e[None, :] + rho_rows[:, None])
    return lambda rhs: ((rhs @ V) * inv) @ V.T


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'precision', 'n_rings', 'n_draw'))
def solve_logsplit_aic_boot_lambdas_eig(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                                        sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                                        B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, w_start, A_star, p_ring,
                                        centre, ring_of, key, log10_lambdas, rho_s=1.0, n_outer=10, n_inner=200,
                                        n_outer_b=5, n_inner_b=200, alpha=1.6, precision=None, n_rings=3, n_draw=20):
    """solve_logsplit_aic_boot_lambdas with each lambda's own penalty rho_z(lambda) = rho_0 + mean(lambda D^2 / N) (the
    per-lambda solver's) from one shared eigendecomposition (block comment above). The same stages, data, star
    centring and bootstrap draws per lambda; the same outputs (a leading lambda axis)."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        Us, D, Bs, Ms, rho_0, e, V = _logsplit_eig_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                          sig_xy, sig_A, B, M, w_start, rho_s)
        n_star, n_gh, n_lam, n = B.shape[0], noise_h.shape[0], log10_lambdas.shape[0], D.shape[0]
        reg_l = (10.0 ** log10_lambdas / n).astype(Us.dtype)
        rho_l = rho_0 + reg_l * jnp.mean(D**2)                                        # (n_lam,)
        toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)    # noqa: E731
        yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
        YA, MUA = jnp.broadcast_to(yA, (n_lam, yA.shape[0])), jnp.ones((n_lam, n_star), B.dtype)
        WA, hA, rA = _logsplit_run_shared(Us, D, reg_l, Bs, Ms, rho_l[:, None], _eig_solve_x(e, V, rho_l), YA, MUA,
                                          jnp.broadcast_to(toX(w_start), (n_lam, n)), rho_s, n_outer, n_inner, alpha)
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])

        def rows_of(w_fit):
            f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])
            z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
            f_xy = A_xy @ w_fit
            YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy,
                                                sig_A))(z_h)
            omega = centring_weights(w_fit, A_star, M, p_ring, centre, ring_of, n_rings)
            mu = jax.random.poisson(key, omega, shape=(n_draw, n_star)).astype(B.dtype)
            Y = jnp.concatenate([YB, jnp.broadcast_to(yA, (1 + n_draw, yA.shape[0]))])
            MU = jnp.concatenate([jnp.ones((1 + n_gh, n_star), B.dtype), omega[None], mu])
            return Y, MU, z_h, omega, mu
        Y, MU, Zh, Om, Mu = jax.vmap(rows_of)(WA)
        nb = Y.shape[1]
        rho_b = jnp.repeat(rho_l, nb)
        WB, hB, rB = _logsplit_run_shared(Us, D, jnp.repeat(reg_l, nb), Bs, Ms, rho_b[:, None],
                                          _eig_solve_x(e, V, rho_b), Y.reshape(n_lam * nb, -1),
                                          MU.reshape(n_lam * nb, -1), jnp.repeat(jax.vmap(toX)(WA), nb, axis=0),
                                          rho_s, n_outer_b, n_inner_b, alpha)
        WB = WB.reshape(n_lam, nb, n)
        return dict(w_fit=WA, w_control=WB[:, 0], w_mocks=WB[:, 1:1 + n_gh], z_h=Zh[:, 1:], w_star_base=WB[:, 1 + n_gh],
                    w_star_draws=WB[:, 2 + n_gh:], omega=Om, mu_draws=Mu, F_hist_A=hA,
                    F_hist_B=hB.reshape(n_lam, nb, -1), res_A=rA, res_B=rB.reshape(n_lam, nb, -1),
                    rho_lambda=rho_l)


# ---------------------------------------------------------------------------------------------------------------
# ADDED 2026-11-24 (latest): each lambda its own ADMM penalty with ONE shared factor (proximal ADMM).
# solve_logsplit_aic_boot_lambdas_eig gets per-lambda penalties from one eigendecomposition, but in float32 its x-step
# error grows with cond(K) (relative error 3.7e-3 at cond 1.4e4, 110 columns; 2.6e-4 at cond 923, 1100 columns; the
# Cholesky inverse 7.8e-7 and 3.6e-6): it needs a refinement step, and it reads two N x N matrices per iteration.
# Here the shared factor is K_bar = G + rho_bar I with rho_bar = max_lambda rho_lambda, and row b (penalty rho_b <=
# rho_bar) takes the x-step
#     x <- K_bar^-1 (rhs_b + (rho_bar - rho_b) x_prev),   rhs_b = U^T Y - c + rho_s B~^T (s - t) + rho_b (z - v),
# the exact minimiser of the row's augmented Lagrangian with penalty rho_b plus the proximal term
# 1/2 (rho_bar - rho_b) |x - x_prev|^2 (positive semidefinite, so the proximal ADMM converges; at the fixed point
# x = x_prev and the term vanishes: the same minimiser). The z- and dual steps use rho_b. One product with K_bar^-1
# per iteration, as _logsplit_run_shared.
# CPU stage A, 6 x 100, F above the best long run at log10 lambda 0 / 1 / 1.5 / 2: 110 columns 2.48 / 2.35 / 2.13 / 1.76
# against one factor per lambda at rho_lambda 2.45 / 2.33 / 2.13 / 1.76; 1100 columns 1.15 / 0.60 / 0.52 / 0.54 against
# 1.02 / 0.96 / 0.55 / 0.55.

def _logsplit_run_prox(Us, D, reg_b, Bs, Ms, rho_b, rho_bar, solve_x, Y, mu_b, x0, rho_s, n_outer, n_inner, alpha):
    """_logsplit_run_shared with a penalty per batch row: rho_b (n_b,) <= rho_bar, solve_x the factor of
    Us^T Us + rho_s Bs^T Bs + rho_bar I (block comment above). Returns w (n_b, N), F per outer pass, residuals."""
    UtY = Y @ Us
    rD2 = reg_b[:, None] * (D**2)[None, :]
    rz = rho_b[:, None]

    def F(z):
        r = z @ Us.T - Y
        return (0.5 * jnp.sum(r**2, 1) + 0.5 * jnp.sum(rD2 * z**2, 1)
                - jnp.sum(mu_b * (jnp.log(jnp.maximum(z @ Bs.T, 1e-30)) - jnp.log(jnp.maximum(z @ Ms.T, 1e-30))), 1))

    def inner(state, _):
        x, z, v, s, t, c = state
        rhs = UtY - c + rho_s * (s - t) @ Bs + rz * (z - v) + (rho_bar - rz) * x
        x = solve_x(rhs)
        xh = alpha * x + (1 - alpha) * z
        z_new = jnp.maximum(0.0, rz * (xh + v) / (rz + rD2))
        v = v + xh - z_new
        bh = alpha * (x @ Bs.T) + (1 - alpha) * s
        q = bh + t
        s_new = 0.5 * (q + jnp.sqrt(q**2 + 4.0 * mu_b / rho_s))
        t = t + bh - s_new
        return (x, z_new, v, s_new, t, c), None

    def outer(state, _):
        x, z, v, s, t, _c = state
        c = (mu_b / jnp.maximum(z @ Ms.T, 1e-30)) @ Ms
        state, _ = jax.lax.scan(inner, (x, z, v, s, t, c), None, length=n_inner)
        return state, F(state[1])

    S0 = x0 @ Bs.T
    init = (x0, x0, jnp.zeros_like(x0), S0, jnp.zeros_like(S0), jnp.zeros_like(x0))
    (x, z, v, s, t, c), hist = jax.lax.scan(outer, init, None, length=n_outer)
    res = jnp.stack([jnp.sqrt(jnp.mean((x @ Bs.T - s)**2, 1)), jnp.sqrt(jnp.mean((x - z)**2, 1))], 1)
    return z * D[None, :], hist.T, res


@partial(jax.jit, static_argnames=('n_outer', 'n_inner', 'n_outer_b', 'n_inner_b', 'linsolve', 'precision',
                                   'n_rings', 'n_draw'))
def solve_logsplit_aic_boot_lambdas_prox(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, y_Rzphi, gamma_kin,
                                         sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
                                         B, M, y_xy, y_h1, y_h2, y_h3, y_h4, noise_h, w_start, A_star, p_ring,
                                         centre, ring_of, key, log10_lambdas, rho_s=1.0, n_outer=10, n_inner=200,
                                         n_outer_b=5, n_inner_b=200, alpha=1.6, linsolve='inv', precision=None,
                                         n_rings=3, n_draw=20, pen_mult=1.0):
    """solve_logsplit_aic_boot_lambdas with each lambda's own penalty rho_lambda = pen_mult x (rho_0 + (lambda/N)
    mean(D^2)) (pen_mult 1: the per-lambda solver's) and one shared factor at rho_bar = max rho_lambda, by the proximal
    x-step (block comment above). The same stages, data, star centring and bootstrap draws per lambda; the same outputs
    (a leading lambda axis) plus rho_lambda."""
    with jax.default_matmul_precision(precision):
        sig_A = (sig_A1, sig_A2, sig_A3, sig_A4)
        n_col = A_h1.shape[1]
        reg_l = (10.0 ** log10_lambdas / n_col).astype(B.dtype)
        Us, D, Bs, Ms, P, L = _logsplit_factor_shared(A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4, gamma_kin, sig_Rzphi,
                                                      sig_xy, sig_A, B, M, w_start, rho_s, 0.0, pen_mult,
                                                      pen_mult * jnp.max(reg_l))
        solve_x = _shared_solve_x(L, linsolve)
        n_star, n_gh, n_lam, n = B.shape[0], noise_h.shape[0], log10_lambdas.shape[0], D.shape[0]
        rho_bar = P[0]
        rho_0, mD2 = jnp.sum(Us**2) / n, jnp.mean(D**2)
        rho_l = rho_bar * (rho_0 + reg_l * mD2) / (rho_0 + jnp.max(reg_l) * mD2)      # max(rho_l) = rho_bar exactly
        toX = lambda w: jnp.where(D > 0, w / jnp.where(D > 0, D, 1.0), 0.0)    # noqa: E731
        yA = _gh_target(y_Rzphi, y_xy, (y_h1, y_h2, y_h3, y_h4), sig_Rzphi, sig_xy, sig_A)
        YA, MUA = jnp.broadcast_to(yA, (n_lam, yA.shape[0])), jnp.ones((n_lam, n_star), B.dtype)
        WA, hA, rA = _logsplit_run_prox(Us, D, reg_l, Bs, Ms, rho_l, rho_bar, solve_x, YA, MUA,
                                        jnp.broadcast_to(toX(w_start), (n_lam, n)), rho_s, n_outer, n_inner, alpha)
        g = jnp.where(jnp.abs(gamma_kin) > 1e-8, gamma_kin, 1.0)
        e_h = jnp.stack(sig_A)
        ok = e_h < 1e9
        noiseB = jnp.concatenate([jnp.zeros((1,) + noise_h.shape[1:], noise_h.dtype), noise_h])

        def rows_of(w_fit):
            f_h = jnp.stack([(A @ w_fit) / g for A in (A_h1, A_h2, A_h3, A_h4)])
            z_h = f_h[None] + jnp.where(ok[None], e_h[None] * noiseB, 0.0)
            f_xy = A_xy @ w_fit
            YB = jax.vmap(lambda zh: _gh_target(y_Rzphi, f_xy, (zh[0], zh[1], zh[2], zh[3]), sig_Rzphi, sig_xy,
                                                sig_A))(z_h)
            omega = centring_weights(w_fit, A_star, M, p_ring, centre, ring_of, n_rings)
            mu = jax.random.poisson(key, omega, shape=(n_draw, n_star)).astype(B.dtype)
            Y = jnp.concatenate([YB, jnp.broadcast_to(yA, (1 + n_draw, yA.shape[0]))])
            MU = jnp.concatenate([jnp.ones((1 + n_gh, n_star), B.dtype), omega[None], mu])
            return Y, MU, z_h, omega, mu
        Y, MU, Zh, Om, Mu = jax.vmap(rows_of)(WA)
        nb = Y.shape[1]
        WB, hB, rB = _logsplit_run_prox(Us, D, jnp.repeat(reg_l, nb), Bs, Ms, jnp.repeat(rho_l, nb), rho_bar, solve_x,
                                        Y.reshape(n_lam * nb, -1), MU.reshape(n_lam * nb, -1),
                                        jnp.repeat(jax.vmap(toX)(WA), nb, axis=0), rho_s, n_outer_b, n_inner_b, alpha)
        WB = WB.reshape(n_lam, nb, n)
        return dict(w_fit=WA, w_control=WB[:, 0], w_mocks=WB[:, 1:1 + n_gh], z_h=Zh[:, 1:], w_star_base=WB[:, 1 + n_gh],
                    w_star_draws=WB[:, 2 + n_gh:], omega=Om, mu_draws=Mu, F_hist_A=hA,
                    F_hist_B=hB.reshape(n_lam, nb, -1), res_A=rA, res_B=rB.reshape(n_lam, nb, -1),
                    rho_lambda=rho_l)
