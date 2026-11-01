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
