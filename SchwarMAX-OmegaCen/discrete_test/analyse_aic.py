#!/usr/bin/env python3
"""AIC of the hybrid (GH + discrete-star) fit with the ADMM log-split solver, per library (configuration 'all').

For each library and regularisation lambda, one batched nnls_star.solve_nnls_admm_logsplit call (one Cholesky):
  [joint data fit] + n_gh GH-perturbed joint refits + n_boot star-bootstrap joint refits
  + [GH-only data fit] + n_gh GH-perturbed GH-only refits (mu = 0: the GH-only AIC, for comparison).
Then (nnls_star.meff_terms; perturbations around the data, paired across libraries by fixed draws):
  m_eff_kin, m_eff_star; chi2_kin, chi2 of the density rows; ln L_star (outlier floor) and its orbit-bootstrap
  bias b (analyse_sym.boot_bias), ln L_c = ln L + b; orbits per star;
  AIC = chi2_kin - 2 ln L + 2 (m_eff_kin + m_eff_star), AIC_c with ln L_c; AIC_GH = chi2_kin + 2 m_eff_kin of the
  GH-only fit.
Usage (astro312): python analyse_aic.py TAG[,TAG..] [lam=1,100] [xi=0] [n_gh=10] [n_boot=10] [outer=10] [inner=200]
                  [out=NAME]
Writes results/discrete_test/aic_<NAME>.json (appends/overwrites per tag and lambda).
"""
import json
import sys
import time

import numpy as np

import analyse_sym as AS
from analyse_star_test import floor_eps, lnP, chi2_kin, neff, by_radius
from followup_bias_nnls import chi2_dens
from common import RESULTS
import star_data
import jax.numpy as jnp
from nnls_star import solve_nnls_admm_logsplit, meff_terms, meff_draws


def run(tag, lam, xj, n_gh, n_boot, outer, inner, st, eps, rng_boot):
    AS.LAM = lam
    L = AS.load(tag)
    cols = AS.columns(L, "all")
    D = AS.design(L, cols)
    a, m = AS.kernels(L, "all", cols, xj)
    aF, mF = a.sum(1), m.sum(1)                                   # (N, n_star)
    B, M = (aF + eps[None]*mF).T, mF.T
    n_kin, n_star = D["y_h"].shape[1], B.shape[0]
    ngh, mus = meff_draws(n_kin, n_star, n_gh, n_boot)
    ok = D["e_h"] < 1e9
    pert = np.where(ok[None], D["e_h"][None]*ngh, 0.0)            # (n_gh, 4, n_kin)
    yh = D["y_h"][None] + pert
    ones, zeros = np.ones((1, n_star)), np.zeros((1, n_star))
    # batch: joint data | joint GH-perturbed | joint star-bootstrap | GH-only data | GH-only GH-perturbed
    Yh = np.concatenate([D["y_h"][None], yh, np.repeat(D["y_h"][None], n_boot, 0), D["y_h"][None], yh])
    MU = np.concatenate([ones, np.ones((n_gh, n_star)), mus, zeros, np.zeros((n_gh, n_star))])
    nb = len(MU)
    t0 = time.time()
    w_start = AS.solve(D)
    f32 = lambda q: jnp.asarray(q, jnp.float32)                   # noqa: E731
    W, hist, res = solve_nnls_admm_logsplit(
        f32(D["A_Rzphi"]), f32(D["A_xy"]), *[f32(D[f"A_h{k}"]) for k in (1, 2, 3, 4)], f32(D["y_Rzphi_n"]),
        f32(D["gamma_kin"]), f32(D["sig_Rzphi_n"]), f32(D["sig_xy_n"]), *[f32(D["e_h"][k]) for k in range(4)],
        f32(B), f32(M), f32(np.repeat(D["y_xy_n"][None], nb, 0)), *[f32(Yh[:, k]) for k in range(4)], f32(MU),
        f32(w_start), lambda_reg=lam, n_outer=outer, n_inner=inner)
    W, hist, res = np.asarray(W, np.float64), np.asarray(hist), np.asarray(res)
    t_solve = time.time() - t0
    i_gh = slice(1, 1+n_gh)
    i_st = slice(1+n_gh, 1+n_gh+n_boot)
    j0 = 1+n_gh+n_boot
    j_gh = slice(j0+1, j0+1+n_gh)
    A_h = [D[f"A_h{k}"] for k in (1, 2, 3, 4)]
    me = {k: np.asarray(v) for k, v in meff_terms(W[0], W[i_gh], W[i_st], ngh, D["y_h"], D["e_h"], mus, A_h,
                                                   D["gamma_kin"], aF.T, mF.T, eps).items()}
    me0 = {k: np.asarray(v) for k, v in meff_terms(W[j0], W[j_gh], W[j0][None], ngh, D["y_h"], D["e_h"], ones,
                                                    A_h, D["gamma_kin"], aF.T, mF.T, eps).items()}
    w, w_g = W[0], W[j0]
    lp = lnP(w, aF, mF, eps)
    b = AS.boot_bias(w, aF, mF, L["unit"][cols], L["tail"][cols].astype(int), eps, 100, rng_boot)
    ne = neff(w[:, None]*aF)
    c2k, c2d = float(chi2_kin(D, w)), float(chi2_dens(D, w))
    out = dict(lam=lam, xi=float(L["xi"][xj]), M_bh=L["params"]["M_bh"], n_col=int(cols.sum()), t_solve=t_solve,
               F_hist=(hist[0] - hist[0, -1]).tolist(), res=res[0].tolist(),
               chi2_kin=c2k, chi2_dens=c2d, lnL=float(lp.sum()), bias=float(b.sum()), lnL_c=float((lp+b).sum()),
               n_eff_by_R=by_radius(ne, st["R_as"]), n_eff_weights=float(w.sum()**2/(w**2).sum()),
               m_eff_kin=float(me["m_eff_kin"]), m_eff_kin_err=float(me["m_eff_kin_draws"].std()/np.sqrt(n_gh)),
               m_eff_star=float(me["m_eff_star"]), m_eff_star_err=float(me["m_eff_star_draws"].std()/np.sqrt(n_boot)),
               gh_only=dict(chi2_kin=float(chi2_kin(D, w_g)), chi2_dens=float(chi2_dens(D, w_g)),
                            m_eff_kin=float(me0["m_eff_kin"]),
                            m_eff_kin_err=float(me0["m_eff_kin_draws"].std()/np.sqrt(n_gh)),
                            lnL=float(lnP(w_g, aF, mF, eps).sum())))
    out["AIC"] = c2k - 2*out["lnL"] + 2*(out["m_eff_kin"] + out["m_eff_star"])
    out["AIC_c"] = c2k - 2*out["lnL_c"] + 2*(out["m_eff_kin"] + out["m_eff_star"])
    out["gh_only"]["AIC"] = out["gh_only"]["chi2_kin"] + 2*out["gh_only"]["m_eff_kin"]
    print(f"{tag} lambda {lam:g} xi {out['xi']:g} ({t_solve:.0f} s): chi2_kin {c2k:.1f}, chi2_dens {c2d:.1f}, "
          f"ln L {out['lnL']:.1f} (bias {out['bias']:.1f}), m_eff_kin {out['m_eff_kin']:.1f}+-{out['m_eff_kin_err']:.1f}, "
          f"m_eff_star {out['m_eff_star']:.1f}+-{out['m_eff_star_err']:.1f}, AIC_c {out['AIC_c']:.1f}; GH-only: "
          f"chi2_kin {out['gh_only']['chi2_kin']:.1f}, m_eff_kin {out['gh_only']['m_eff_kin']:.1f}, AIC "
          f"{out['gh_only']['AIC']:.1f}; orbits/star {np.median(ne):.0f}; F per pass {np.round(out['F_hist'], 1)}",
          flush=True)
    return out


def main(tags, lam="1,100", xi=0, n_gh=10, n_boot=10, outer=10, inner=200, out="sym"):
    st = star_data.load()
    eps = floor_eps(st)
    path = RESULTS/f"aic_{out}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for tag in tags.split(","):
        for lm in (float(x) for x in str(lam).split(",")):
            r = run(tag, lm, int(xi), int(n_gh), int(n_boot), int(outer), int(inner), st, eps,
                    np.random.default_rng(1))
            res.setdefault(tag, {})[f"lam{lm:g}_xi{r['xi']:g}"] = r
            path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1], **dict(x.split("=", 1) for x in sys.argv[2:]))
