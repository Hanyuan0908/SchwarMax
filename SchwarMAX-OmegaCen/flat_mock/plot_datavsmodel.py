#!/usr/bin/env python3
"""Data vs model maps of one flattened-mock model (a run_model.py result), in the layout of
SchwarMAX-Nbody/plot_datavsmodel_aic.py: rows Sigma, V, sigma, h3, h4; columns Model, Data, Residuals.

One figure per kinematic direction:
  los  - line of sight, in the LOS (MUSE) bins; Sigma in the same bins (NOT fitted: the 2-D constraint is in
         the PM bins);
  pmR  - proper motion, radial component, in the PM (HST) bins; Sigma fitted here;
  pmT  - proper motion, tangential component (SchwarMAX pm_polar=True: positive from +X towards +Y), PM bins.

Data = the dict the model was fitted to (data/mocks_flat/dict_*.npz, bootstrap 0). Errors: eV = eh1 sqrt2 s,
esigma = eh2 sqrt2 s, eh3, eh4 (the inverse of make_dict_data.py); Sigma: Poisson (PM bins: Sigma_pm_err; LOS
bins: from the counts). Residuals = (data - model) / error, clipped at +-5 as in the N-body figure.
The PM V row is drawn but not fitted: the PMs are locally corrected (no mean motion), so the PM h1 rows are
dropped and pass 2 centres the PM GH basis on the model's own mean.
Contours: the projected MGE of the counts (fit_mge_counts.py) at 0.8, 0.6, 0.45, 0.33, 0.25 of its central value.
Usage (astro312, no JAX): python plot_datavsmodel.py RESULT_NPZ
Writes figures/datavsmodel_<result>_{los,pmR,pmT}.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import gridspec  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from make_dict_data import load, HALF, PIX  # noqa: E402

try:
    import cmasher as cmr
    CMAP_SIG, CMAP_V, CMAP_S = cmr.sepia, cmr.iceburn, cmr.amber
except ImportError:
    CMAP_SIG, CMAP_V, CMAP_S = "magma", "RdBu_r", "inferno"
LIM = 330.0                                                     # arcsec shown
RES_SCALE = 5.0


def chi2(d, m, e):
    ok = np.isfinite(d) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    return float(np.sum(((d[ok]-m[ok])/e[ok])**2))


def channels(res, d, meta, tag):
    """Per figure: bin image, and the rows (name, data, model, error, fitted chi2 or None, colour scale)."""
    nL, nP = meta["nLOS"], meta["nPM"]
    c2 = json.loads(str(res["chi2"]))
    maps = WS/"data"/"mocks_flat"/"maps_rot"
    img_los, img_pm = (np.load(maps/f"rotbins_{n}_image.npy") for n in ("los", "pm"))
    pc_as = meta["distance_kpc"]*1e3/206264.806
    area = PIX**2*pc_as**2
    npb_los = np.bincount(img_los[img_los >= 0], minlength=nL)
    n_los = d["Sigma_los"]*npb_los*area*meta["k_hst_over_wide"]           # HST counts per LOS bin
    out = {}
    for key, img, sl, src, comp, Sd, Se, Sm, cname in (
            ("los", img_los, slice(0, nL), "los", None, d["Sigma_los"], d["Sigma_los"]/np.sqrt(np.maximum(n_los, 1)),
             res["surface_density_los"], "los"),
            ("pmR", img_pm, slice(nL, nL+nP), "pm", 0, d["Sigma_pm"], d["Sigma_pm_err"], res["surface_density_pm"], "pm0"),
            ("pmT", img_pm, slice(nL+nP, None), "pm", 1, d["Sigma_pm"], d["Sigma_pm_err"], res["surface_density_pm"], "pm1")):
        g = (lambda k: d[f"{k}_{src}"]) if comp is None else (lambda k: d[f"{k}_{src}"][comp])
        s = g("s")
        rows = [("Sigma", Sd, Sm, Se, c2["xy"] if src == "pm" else None),
                ("V", g("v0"), res["V"][sl], g("eh1")*np.sqrt(2)*s, c2[f"h1_{cname}"] if src == "los" else None),
                ("sigma", s, res["sigma"][sl], g("eh2")*np.sqrt(2)*s, c2[f"h2_{cname}"]),
                ("h3", g("h3"), res["h3"][sl], g("eh3"), c2[f"h3_{cname}"]),
                ("h4", g("h4"), res["h4"][sl], g("eh4"), c2[f"h4_{cname}"])]
        out[key] = (img, rows)
    return out


def labels(key):
    sub = {"los": r"{\rm los}", "pmR": "R", "pmT": "T"}[key]
    return {"Sigma": r"$\Sigma$ [L/pc$^2$]", "V": rf"$V_{sub}$ [km/s]", "sigma": rf"$\sigma_{sub}$ [km/s]",
            "h3": rf"$h_3^{{{sub}}}$", "h4": rf"$h_4^{{{sub}}}$"}


def mge_image(mge, n=331):
    x = np.linspace(-LIM, LIM, n)
    X, Y = np.meshgrid(x, x)
    S = np.zeros_like(X)
    for L, s, q in zip(mge["L"], mge["sigma_arcsec"], mge["q_obs"]):
        S += L/(2*np.pi*s**2*q)*np.exp(-0.5*(X**2+(Y/q)**2)/s**2)
    return x, S


def figure(key, img, rows, res, meta, params, out):
    lab = labels(key)
    mge = json.loads((WS/"data"/"mocks_flat"/f"mge_counts_{meta['tag']}.json").read_text())
    xc, Smge = mge_image(mge)
    lev = np.log10(Smge.max()*np.array([0.8, 0.6, 0.45, 0.33, 0.25]))      # Sigma/Sigma_0 inside the field
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 12})
    n_rows = len(rows)
    fig_w = 12.0
    panel_w = fig_w*0.88/(3.0+2*0.05+0.18)
    fig = plt.figure(figsize=(fig_w, panel_w*n_rows/0.92))
    gs = gridspec.GridSpec(n_rows, 6, width_ratios=[1, 1, 0.05, 0.32, 1, 0.05], hspace=0.0, wspace=0.05,
                           left=0.07, right=0.95, top=0.95, bottom=0.05)
    ext = (-HALF, HALF, -HALF, HALF)

    def pix(v):
        p = np.full(img.shape, np.nan)
        p[img >= 0] = np.asarray(v, float)[img[img >= 0]]
        return p

    for i, (name, dat, mod, err, c2fit) in enumerate(rows):
        dat, mod, err = (np.asarray(a, float) for a in (dat, mod, err))
        both = np.concatenate([dat[np.isfinite(dat)], mod[np.isfinite(mod)]])
        if name == "Sigma":
            cmap, norm = CMAP_SIG, LogNorm(*np.percentile(both[both > 0], [1, 99.5]))
        elif name == "sigma":
            cmap, norm = CMAP_S, plt.Normalize(*np.percentile(both, [1, 99]))
        else:
            v = np.percentile(np.abs(both), 98)
            v = np.ceil(v*(1 if name == "V" else 100))/(1 if name == "V" else 100)
            cmap, norm = CMAP_V, plt.Normalize(-v, v)
        resid = np.clip((dat-mod)/err, -RES_SCALE, RES_SCALE)
        axM, axD, caxM = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1]), fig.add_subplot(gs[i, 2])
        axR, caxR = fig.add_subplot(gs[i, 4]), fig.add_subplot(gs[i, 5])
        imM = axM.imshow(pix(mod), origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        axD.imshow(pix(dat), origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        imR = axR.imshow(pix(resid), origin="lower", extent=ext, cmap="coolwarm", vmin=-RES_SCALE, vmax=RES_SCALE,
                         interpolation="nearest")
        cb = fig.colorbar(imM, cax=caxM); cb.set_label(lab[name], fontsize=14); cb.ax.tick_params(labelsize=10)
        cb = fig.colorbar(imR, cax=caxR); cb.set_label("(data $-$ model) / error", fontsize=11)
        cb.ax.tick_params(labelsize=10)
        for ax in (axM, axD, axR):
            ax.contour(xc, xc, np.log10(Smge), levels=np.sort(lev), colors="dimgrey", linewidths=0.8, alpha=0.6,
                       linestyles="solid")
            ax.set_xlim(LIM, -LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
            if i < n_rows-1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("X [arcsec]", fontsize=14)
        axM.set_ylabel("Y [arcsec]", fontsize=14)
        axD.set_yticklabels([]); axR.set_yticklabels([])
        c2plot = chi2(dat, mod, err)
        note = (rf"$\chi^2 = {c2plot:.0f}$" + ("" if c2fit is not None else r"  (not fitted)"))
        axR.text(0.03, 0.95, note, transform=axR.transAxes, fontsize=12, va="top", ha="left",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="black", alpha=0.7))
        axR.text(0.97, 0.05, f"{len(dat)} bins", transform=axR.transAxes, fontsize=9, ha="right", color="0.3")
        if i == 0:
            axM.set_title("Model", fontsize=14); axD.set_title("Data", fontsize=14)
            axR.set_title("Residuals", fontsize=14)

    tp = meta["truth_params"]
    point = "GROUND TRUTH" if all(np.isclose(params[k], tp[k]) for k in tp) else "MODEL"
    what = {"los": "line of sight (LOS bins)", "pmR": "proper motion, radial (PM bins)",
            "pmT": r"proper motion, tangential, + from +X to +Y (PM bins)"}[key]
    fit = [f"{r[0]} {r[4]:.0f}" for r in rows if r[4] is not None]
    fig.suptitle(f"{point} -- {what}\n"
                 rf"M/L {params['ML']:.3f}, $M_\bullet$ {params['M_bh']:.3g} M$_\odot$, "
                 rf"$M_{{\rm rem}}$ {params['M_rem']:.3g} M$_\odot$, i = {meta['inclination_deg']:g}$^\circ$; "
                 f"{meta['n_orb']} orbits, ADMM {int(res['maxiter']) if 'maxiter' in res.files else '?'} it, "
                 f"{meta['kind']} maps.  Fitted $\\chi^2$: " + ", ".join(fit).replace("sigma", r"$\sigma$")
                 .replace("Sigma", r"$\Sigma$"), fontsize=12, y=0.995)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out.relative_to(WS))


def main(path):
    res = np.load(path)
    meta = json.loads(str(res["meta"]))
    params = json.loads(str(res["params"]))
    d, _ = load(str(res["dict_path"]))
    for key, (img, rows) in channels(res, d, meta, Path(path).stem).items():
        figure(key, img, rows, res, meta, params, WS/"figures"/f"datavsmodel_{Path(path).stem}_{key}.png")
        for name, dat, mod, err, c2fit in rows:
            print(f"  {key:4s} {name:6s} chi2 plotted {chi2(np.asarray(dat), np.asarray(mod), np.asarray(err)):8.1f}"
                  f"  fitted {'-' if c2fit is None else f'{c2fit:.1f}'}  bins {len(dat)}")


if __name__ == "__main__":
    main(sys.argv[1])
