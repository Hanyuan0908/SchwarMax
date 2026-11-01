#!/usr/bin/env python3
"""ADMM convergence on a saved design (solver_check.py): unscaled (as nnls.solve_nnls_admm_bootstrap) against
column-scaled (as nnls.solve_nnls_admm_bootstrap_scaled), the same iteration in float32, against the exact
float64 optimum (scipy bvls, bvls_<name>.npy). Prints chi2 by block and its excess over the optimum.
Then, for the scaled ADMM at a fixed budget of iterations, the penalty rho = RHO_SCALE x trace(Q)/n (the
package uses 1): does another rho converge in fewer iterations?
Usage (astro312): python solver_compare.py NAME [iters=250,500,1000,2000] [rho=0.1,0.3,1,3,10] [rho_iters=500]
(NAME = the dict stem, e.g. dict_..._gauss_N5000_i132)
"""
import sys
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).resolve().parent.parent/"results"/"flat_mock"


def admm(U, y, maxiter, scaled, lam_over_n, rho_scale=1.0):
    U = jnp.asarray(U, jnp.float32); y = jnp.asarray(y, jnp.float32)
    n = U.shape[1]
    if scaled:
        nrm = jnp.sqrt(jnp.sum(U*U, 0)); D = jnp.where(nrm > 0, 1/jnp.where(nrm > 0, nrm, 1), 0.)
    else:
        D = jnp.ones(n)
    Us = U*D[None, :]
    Q = Us.T@Us+jnp.diag(lam_over_n*D**2)
    rho = rho_scale*jnp.trace(Q)/n
    L = jnp.linalg.cholesky(Q+rho*jnp.eye(n))
    c = -(y@Us)
    w0 = jnp.where(D > 0, 1.0/jnp.where(D > 0, D, 1.), 0.)      # w = 1 (the package's start, sum(y_3d)/n = 1)

    def step(carry, _):
        w, z, u = carry
        wn = jax.scipy.linalg.cho_solve((L, True), rho*(z-u)-c)
        wh = 1.6*wn+(1-1.6)*z
        zn = jnp.maximum(0., wh+u)
        return (wn, zn, u+wh-zn), None
    (_, z, _), _ = jax.lax.scan(step, (w0, w0, jnp.zeros(n)), None, length=maxiter)
    return np.asarray(z*D, np.float64)


def main(name, iters=(250, 500, 1000, 2000), rhos=(0.1, 0.3, 1.0, 3.0, 10.0), rho_iters=500):
    d = np.load(RES/f"design_{name}.npz")
    U, y, n3, n2 = d["U"], d["y"], int(d["n_3d"]), int(d["n_xy"])
    n = U.shape[1]
    lam = 1.0/n
    w_ref = np.load(RES/f"bvls_{name}.npy")

    def chi2(w):
        r = U@w-y
        return np.sum(r**2)+lam*np.sum(w**2), np.sum(r[:n3]**2), np.sum(r[n3:n3+n2]**2), np.sum(r[n3+n2:]**2)
    ref = chi2(w_ref)
    print(f"exact optimum: total {ref[0]:.1f}  3-D {ref[1]:.1f}  2-D {ref[2]:.1f}  kin {ref[3]:.1f}; "
          f"rows {len(y)}, orbits {n}, non-zero weights {np.sum(w_ref > 1e-8*w_ref.max())}")
    for scaled in (False, True):
        for it in iters:
            c = chi2(admm(U, y, it, scaled, lam))
            print(f"{'scaled' if scaled else 'unscaled':8s} {it:5d} it: total {c[0]:10.1f} (+{c[0]-ref[0]:9.1f})  "
                  f"3-D {c[1]:8.1f}  2-D {c[2]:8.1f}  kin {c[3]:8.1f}", flush=True)
    for r in rhos:
        c = chi2(admm(U, y, rho_iters, True, lam, rho_scale=r))
        print(f"scaled   {rho_iters:5d} it, rho x {r:<5g}: total {c[0]:10.1f} (+{c[0]-ref[0]:9.1f})  "
              f"3-D {c[1]:8.1f}  2-D {c[2]:8.1f}  kin {c[3]:8.1f}", flush=True)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    nums = lambda k, d, f: tuple(f(x) for x in kw[k].split(",")) if k in kw else d   # noqa: E731
    main(sys.argv[1], nums("iters", (250, 500, 1000, 2000), int), nums("rho", (0.1, 0.3, 1.0, 3.0, 10.0), float),
         int(kw.get("rho_iters", 500)))
