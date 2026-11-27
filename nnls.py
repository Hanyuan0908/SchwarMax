import jax
import jax.numpy as jnp
from functools import partial

def _eps_scale(a):
    """Reference magnitude for the RELATIVE division floor used by the solvers below.

    The MAX, not the median: it is non-zero whenever ANY entry is, so the floor cannot vanish
    on an array that is mostly zeros -- the exact case the guard exists for.

    Why a relative floor at all: `+ eps` with a hard-coded 1e-8 stopped being a guard once the
    sigmas were divided by mean_mass_per_orb = sum(y_Rzphi)/n_orb, which leaves them at ~1e-8
    to ~1e-6 depending on the ORBIT COUNT and the dataset.  It then acted as a real inflation
    of that block's errors, and made the NNLS depend on whether y_xy was carried in mass or in
    luminosity units -- which it must not.

    EPS_REL = 1e-12 against the max, not 1e-8: in float32 a sigma that is 1e-12 of the largest
    is far below the ~1e-7 relative precision, so the floor cannot touch any legitimate entry;
    with 1e-8 it could, on an array whose dynamic range exceeds 1e8.

    NOTE this only prevents a divide-by-zero.  A genuinely zero sigma still yields a row ~1/EPS
    times a typical one and will dominate the fit, under any choice of floor; the protection
    against that is upstream, in not producing zero sigmas.
    """
    m = jnp.max(jnp.abs(a))
    return jnp.where(m > 0, m, 1.0)


EPS_REL = 1e-12   # relative division floor, applied as EPS_REL * _eps_scale(sigma)

@partial(jax.jit, static_argnames=("maxiter",))
def solve_nnls_admm(
    A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4,
    y_Rzphi, y_xy, gamma_kin, y_h1, y_h2, y_h3, y_h4,
    sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
    lambda_reg=1, maxiter=200,
    w_rzphi = jnp.sqrt(1.0), w_xy = jnp.sqrt(1.0), w_h = jnp.sqrt(1.0)
):
    eps = 1e-8
    # Fall back to 1.0, NOT eps: the kinematic rows are A_h_k / gamma_kin, so replacing a
    # near-zero normaliser by eps makes those rows explode and dominate the NNLS.  Faint bins
    # then drag the whole kinematic fit.  (Validated pipeline uses 1.0; using eps cost
    # 18-32% on every h channel while leaving the density unaffected.)
    gamma_kin_safe = jnp.where(jnp.abs(gamma_kin) > eps, gamma_kin, 1.0)

    # vdMF / Agama option-b construction: kinematic rows weight orbits by A_h0
    # (carried in A_h_k via the gamma_kin denominator), not by A_xy.
    U_rz  = w_rzphi * A_Rzphi / (sig_Rzphi[:, None] + EPS_REL*_eps_scale(sig_Rzphi))
    y_rz  = w_rzphi * y_Rzphi / (sig_Rzphi + EPS_REL*_eps_scale(sig_Rzphi))
    U_xy_ = w_xy * A_xy / (sig_xy[:, None] + EPS_REL*_eps_scale(sig_xy))
    y_xy_ = w_xy * y_xy / (sig_xy + EPS_REL*_eps_scale(sig_xy))
    U_h1_ = w_h * A_h1 / (gamma_kin_safe[:, None] * (sig_A1[:, None] + EPS_REL*_eps_scale(sig_A1)))
    U_h2_ = w_h * A_h2 / (gamma_kin_safe[:, None] * (sig_A2[:, None] + EPS_REL*_eps_scale(sig_A2)))
    U_h3_ = w_h * A_h3 / (gamma_kin_safe[:, None] * (sig_A3[:, None] + EPS_REL*_eps_scale(sig_A3)))
    U_h4_ = w_h * A_h4 / (gamma_kin_safe[:, None] * (sig_A4[:, None] + EPS_REL*_eps_scale(sig_A4)))
    y_h1_ = w_h * y_h1 / (sig_A1 + EPS_REL*_eps_scale(sig_A1))
    y_h2_ = w_h * y_h2 / (sig_A2 + EPS_REL*_eps_scale(sig_A2))
    y_h3_ = w_h * y_h3 / (sig_A3 + EPS_REL*_eps_scale(sig_A3))
    y_h4_ = w_h * y_h4 / (sig_A4 + EPS_REL*_eps_scale(sig_A4))

    U = jnp.vstack([U_rz, U_xy_, U_h1_, U_h2_, U_h3_, U_h4_])
    y = jnp.concatenate([y_rz, y_xy_, y_h1_, y_h2_, y_h3_, y_h4_])

    n_orb = U.shape[1]
    reg   = lambda_reg / n_orb

    Q = U.T @ U + reg * jnp.eye(n_orb, dtype=U.dtype)
    c = -(U.T @ y)

    rho = jnp.trace(Q) / n_orb

    L_chol = jnp.linalg.cholesky(Q + rho * jnp.eye(n_orb, dtype=U.dtype))

    w_init = jnp.ones(n_orb, dtype=U.dtype) * (jnp.sum(y_Rzphi) / n_orb)
    z_init = w_init.copy()
    u_init = jnp.zeros(n_orb, dtype=U.dtype)

    alpha = 1.6

    def admm_step(carry, _):
        w, z, u = carry
        rhs = rho * (z - u) - c
        w_new = jax.scipy.linalg.cho_solve((L_chol, True), rhs)
        w_hat = alpha * w_new + (1.0 - alpha) * z
        z_new = jnp.maximum(0.0, w_hat + u)
        u_new = u + w_hat - z_new
        return (w_new, z_new, u_new), None

    (_, z_final, _), _ = jax.lax.scan(
        admm_step,
        (w_init, z_init, u_init),
        xs=None,
        length=maxiter,
    )
    return jax.lax.stop_gradient(z_final)

@partial(jax.jit, static_argnames=("maxiter",))
def solve_nnls_admm_bootstrap(
    A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4,
    y_Rzphi, y_xy, gamma_kin,
    y_xy_boot, y_h1_boot, y_h2_boot, y_h3_boot, y_h4_boot,
    sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
    lambda_reg=1, maxiter=200,
    w_rzphi = jnp.sqrt(1.0), w_xy = jnp.sqrt(1.0), w_h = jnp.sqrt(1.0)
):
    """
    Bootstrap ADMM solver: solve NNLS for multiple observation realizations.

    y_Rzphi is model-computed (3D density grid) and shared across all bootstraps.
    Only the observational data (y_xy, h1-h4) are bootstrapped.

    Builds U, Q, L_chol once. Vmaps only the ADMM scan loop over
    the N_boot different RHS vectors c_i = -U^T y_i.

    Args:
        A_*: orbital library matrices (n_bins, n_orb) — shared.
            A_h_k (k=1..4) are the *un-normalised* per-orbit moments sw_k/T_integrated
            (vdMF / Agama option-b convention).
        y_Rzphi: model-computed 3D density (n_Rzphi_bins,) — shared, NOT bootstrapped
        y_xy: original surface density (n_xy_bins,) — for U matrix construction
        gamma_kin: per-bin base-Gaussian amplitude (n_xy_bins,), used as kinematic
            normaliser in place of y_xy. = M_b / (norm_b · 2√π · s_b).
        y_xy_boot: bootstrapped surface density (N_boot, n_xy_bins)
        y_h1_boot..y_h4_boot: bootstrapped kinematics (N_boot, n_xy_bins)
        sig_*: error vectors (n_bins,) — shared

    Returns:
        weights_all: (N_boot, n_orb) — NNLS weights for each bootstrap
    """
    eps = 1e-8
    # Fall back to 1.0, NOT eps: the kinematic rows are A_h_k / gamma_kin, so replacing a
    # near-zero normaliser by eps makes those rows explode and dominate the NNLS.  Faint bins
    # then drag the whole kinematic fit.  (Validated pipeline uses 1.0; using eps cost
    # 18-32% on every h channel while leaving the density unaffected.)
    gamma_kin_safe = jnp.where(jnp.abs(gamma_kin) > eps, gamma_kin, 1.0)

    # ---- Build design matrix U (shared across all bootstraps) ----
    # Kinematic rows: residual = (Σᵢ wᵢ · A_h_k[i,b]) / gamma_kin_b - h_k_obs[b],
    # weighted by 1/sigma_hk. Mass rows: A_xy / sigma_xy (unchanged, photometric).
    U_rz  = w_rzphi * A_Rzphi / (sig_Rzphi[:, None] + EPS_REL*_eps_scale(sig_Rzphi))
    U_xy_ = w_xy * A_xy / (sig_xy[:, None] + EPS_REL*_eps_scale(sig_xy))
    U_h1_ = w_h * A_h1 / (gamma_kin_safe[:, None] * (sig_A1[:, None] + EPS_REL*_eps_scale(sig_A1)))
    U_h2_ = w_h * A_h2 / (gamma_kin_safe[:, None] * (sig_A2[:, None] + EPS_REL*_eps_scale(sig_A2)))
    U_h3_ = w_h * A_h3 / (gamma_kin_safe[:, None] * (sig_A3[:, None] + EPS_REL*_eps_scale(sig_A3)))
    U_h4_ = w_h * A_h4 / (gamma_kin_safe[:, None] * (sig_A4[:, None] + EPS_REL*_eps_scale(sig_A4)))
    U = jnp.vstack([U_rz, U_xy_, U_h1_, U_h2_, U_h3_, U_h4_])

    n_orb = U.shape[1]
    reg = lambda_reg / n_orb

    # ---- Shared Cholesky (computed once) ----
    Q = U.T @ U + reg * jnp.eye(n_orb, dtype=U.dtype)
    rho = jnp.trace(Q) / n_orb
    L_chol = jnp.linalg.cholesky(Q + rho * jnp.eye(n_orb, dtype=U.dtype))
    w_init_val = jnp.sum(y_Rzphi) / n_orb
    alpha = 1.6

    # ---- Normalized y_Rzphi (shared, not bootstrapped) ----
    y_rz_shared = w_rzphi * y_Rzphi / (sig_Rzphi + EPS_REL*_eps_scale(sig_Rzphi))  # (n_Rzphi_bins,)

    # ---- Build normalized y vectors for each bootstrap ----
    # y_Rzphi part is the same for all bootstraps; only xy and h1-h4 vary
    def _build_y_vec(y_xy_i, y_h1_i, y_h2_i, y_h3_i, y_h4_i):
        y_xy_ = w_xy * y_xy_i / (sig_xy + EPS_REL*_eps_scale(sig_xy))
        y_h1_ = w_h * y_h1_i / (sig_A1 + EPS_REL*_eps_scale(sig_A1))
        y_h2_ = w_h * y_h2_i / (sig_A2 + EPS_REL*_eps_scale(sig_A2))
        y_h3_ = w_h * y_h3_i / (sig_A3 + EPS_REL*_eps_scale(sig_A3))
        y_h4_ = w_h * y_h4_i / (sig_A4 + EPS_REL*_eps_scale(sig_A4))
        return jnp.concatenate([y_rz_shared, y_xy_, y_h1_, y_h2_, y_h3_, y_h4_])

    y_vecs = jax.vmap(_build_y_vec)(
        y_xy_boot, y_h1_boot, y_h2_boot, y_h3_boot, y_h4_boot
    )  # (N_boot, n_data)

    # ---- c_i = -U^T y_i for all bootstraps ----
    c_all = -(y_vecs @ U)  # (N_boot, n_orb)

    # ---- Vmapped ADMM scan ----
    def admm_scan(c_vec):
        w_init = jnp.ones(n_orb, dtype=U.dtype) * w_init_val
        z_init = w_init.copy()
        u_init = jnp.zeros(n_orb, dtype=U.dtype)

        def admm_step(carry, _):
            w, z, u = carry
            rhs = rho * (z - u) - c_vec
            w_new = jax.scipy.linalg.cho_solve((L_chol, True), rhs)
            w_hat = alpha * w_new + (1.0 - alpha) * z
            z_new = jnp.maximum(0.0, w_hat + u)
            u_new = u + w_hat - z_new
            return (w_new, z_new, u_new), None

        (_, z_final, _), _ = jax.lax.scan(
            admm_step, (w_init, z_init, u_init), xs=None, length=maxiter,
        )
        return z_final

    weights_all = jax.lax.stop_gradient(jax.vmap(admm_scan)(c_all))  # (N_boot, n_orb)
    return weights_all


# ==============================================================================================
#  COLUMN-SCALED BOOTSTRAP ADMM (SchwarMAX-OmegaCen, 2026-10-22).  ADDED -- the two solvers above
#  are unchanged.  Same system, same objective, same outputs as solve_nnls_admm_bootstrap; the ADMM
#  runs on w' = w / D with D_j = 1/||U_j|| (unit-norm columns), and the ridge term keeps its meaning
#  on w (reg * D_j^2 on the diagonal).  Positive scaling preserves w >= 0, so the optimum is the
#  same; only the conditioning changes.
#  WHY: in a star-cluster library the orbit columns span orders of magnitude in norm (an orbit at
#  0.01 pc around the black hole touches one inner 3-D ring; an orbit at 30 pc touches hundreds of
#  sky bins), and ADMM with the single step rho = trace(Q)/n then crawls.  MEASURED on the
#  omega Cen mock (5000 orbits, SchwarMAX-OmegaCen/flat_mock/solver_check.py): see the dev log.
# ==============================================================================================
@partial(jax.jit, static_argnames=("maxiter",))
def solve_nnls_admm_bootstrap_scaled(
    A_Rzphi, A_xy, A_h1, A_h2, A_h3, A_h4,
    y_Rzphi, y_xy, gamma_kin,
    y_xy_boot, y_h1_boot, y_h2_boot, y_h3_boot, y_h4_boot,
    sig_Rzphi, sig_xy, sig_A1, sig_A2, sig_A3, sig_A4,
    lambda_reg=1, maxiter=200,
    w_rzphi = jnp.sqrt(1.0), w_xy = jnp.sqrt(1.0), w_h = jnp.sqrt(1.0)
):
    """solve_nnls_admm_bootstrap with unit-norm columns (see the block comment above).  Arguments and the
    returned (N_boot, n_orb) weights are those of solve_nnls_admm_bootstrap."""
    eps = 1e-8
    gamma_kin_safe = jnp.where(jnp.abs(gamma_kin) > eps, gamma_kin, 1.0)
    U_rz  = w_rzphi * A_Rzphi / (sig_Rzphi[:, None] + EPS_REL*_eps_scale(sig_Rzphi))
    U_xy_ = w_xy * A_xy / (sig_xy[:, None] + EPS_REL*_eps_scale(sig_xy))
    U_h1_ = w_h * A_h1 / (gamma_kin_safe[:, None] * (sig_A1[:, None] + EPS_REL*_eps_scale(sig_A1)))
    U_h2_ = w_h * A_h2 / (gamma_kin_safe[:, None] * (sig_A2[:, None] + EPS_REL*_eps_scale(sig_A2)))
    U_h3_ = w_h * A_h3 / (gamma_kin_safe[:, None] * (sig_A3[:, None] + EPS_REL*_eps_scale(sig_A3)))
    U_h4_ = w_h * A_h4 / (gamma_kin_safe[:, None] * (sig_A4[:, None] + EPS_REL*_eps_scale(sig_A4)))
    U = jnp.vstack([U_rz, U_xy_, U_h1_, U_h2_, U_h3_, U_h4_])

    n_orb = U.shape[1]
    reg = lambda_reg / n_orb
    norm = jnp.sqrt(jnp.sum(U * U, axis=0))
    D = jnp.where(norm > 0, 1.0 / jnp.where(norm > 0, norm, 1.0), 0.0)        # dead (all-zero) columns stay 0
    Us = U * D[None, :]

    Q = Us.T @ Us + jnp.diag(reg * D**2)
    rho = jnp.trace(Q) / n_orb
    L_chol = jnp.linalg.cholesky(Q + rho * jnp.eye(n_orb, dtype=U.dtype))
    w_init_val = jnp.sum(y_Rzphi) / n_orb
    w_init = jnp.where(D > 0, w_init_val / jnp.where(D > 0, D, 1.0), 0.0)
    alpha = 1.6

    y_rz_shared = w_rzphi * y_Rzphi / (sig_Rzphi + EPS_REL*_eps_scale(sig_Rzphi))

    def _build_y_vec(y_xy_i, y_h1_i, y_h2_i, y_h3_i, y_h4_i):
        return jnp.concatenate([y_rz_shared, w_xy * y_xy_i / (sig_xy + EPS_REL*_eps_scale(sig_xy)),
                                w_h * y_h1_i / (sig_A1 + EPS_REL*_eps_scale(sig_A1)), w_h * y_h2_i / (sig_A2 + EPS_REL*_eps_scale(sig_A2)),
                                w_h * y_h3_i / (sig_A3 + EPS_REL*_eps_scale(sig_A3)), w_h * y_h4_i / (sig_A4 + EPS_REL*_eps_scale(sig_A4))])

    y_vecs = jax.vmap(_build_y_vec)(y_xy_boot, y_h1_boot, y_h2_boot, y_h3_boot, y_h4_boot)
    c_all = -(y_vecs @ Us)

    def admm_scan(c_vec):
        def admm_step(carry, _):
            w, z, u = carry
            w_new = jax.scipy.linalg.cho_solve((L_chol, True), rho * (z - u) - c_vec)
            w_hat = alpha * w_new + (1.0 - alpha) * z
            z_new = jnp.maximum(0.0, w_hat + u)
            return (w_new, z_new, u + w_hat - z_new), None
        (_, z_final, _), _ = jax.lax.scan(admm_step, (w_init, w_init, jnp.zeros(n_orb, dtype=U.dtype)),
                                          xs=None, length=maxiter)
        return z_final * D

    return jax.lax.stop_gradient(jax.vmap(admm_scan)(c_all))
