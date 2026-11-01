#!/usr/bin/env python3
"""MGE of the flattened mock from its star counts, in the Schwarzschild-model frame (X major axis, Y minor).

The photometry is what the real data would give:
  - HST counts (F625W < 19 equivalent, 139,498 positions inside the HST footprint) for the centre;
  - the wide sample (300,000 positions within 60') for the outskirts.
Both are folded into one quadrant (the model is symmetric about both axes) and counted in log-radius x
angle cells: 15 deg sectors from the major axis, 12 cells per decade in radius. The HST cells are divided by
the area of the footprint inside them (a mask of the occupied 4" pixels, closed and hole-filled, sampled
at 1"); cells less than half covered are dropped.

Inside R_INNER the 15 deg cells hold too few stars; there the HST counts are averaged over all angles in
1/6-decade annuli (from 1") and the average is given to the fit at every sector angle, i.e. as round
isophotes (the region around the BH is nearly round; the fit's inner flattening is then set by the
outer data).

The two samples have different normalisations: k = Sigma_HST / Sigma_wide is measured where both are
good (60-200", >= 50 stars per cell), and the HST counts are divided by k. Light units are therefore
"wide-sample stars", and the stellar mass-to-light ratio of the truth is M_star(R < 60') / 300,000.
The merged profile uses HST inside R_SWITCH and the wide sample outside. mgefit.mge_fit_sectors fits it in
arcsec, counts per arcsec^2 (so sol[0] is the number of wide-sample stars in each Gaussian), regularised
(mge_fit_sectors_regularized, Cappellari 2002 sec. 2.2.2): the q' range is narrowed until the fit's
absolute deviation rises by 10%, so noisy cells cannot make flat Gaussians that would exclude inclinations.

Usage (astro312): python fit_mge_counts.py [TAG]
Writes data/mocks_flat/mge_counts_<TAG>.json and figures/mge_counts_<TAG>.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402
from mgefit.mge_fit_sectors_regularized import mge_fit_sectors_regularized  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
DATA = WS/"data"/"mocks_flat"
FIG = WS/"figures"
HALF, PIX = 420., 4.                     # the kinematic maps' grid (rotbins images)
R_EDGES = 10**np.arange(np.log10(1.5), np.log10(3600.)+1e-9, 1/12)
A_EDGES = np.arange(0., 90.+1e-9, 15.)
R_SWITCH = 150.                          # arcsec: HST inside, wide sample outside
N_MIN = 20                               # stars per cell
R_INNER = 12.                            # arcsec: azimuthally averaged annuli inside
R_EDGES_IN = 10**np.arange(0., np.log10(R_INNER)+1e-9, 1/6)
QBOUNDS = (0.6, 1.0)                     # starting range for the regularisation


def footprint_mask(X, Y):
    """Occupied 4" pixels of the HST counts, closed and hole-filled: [iy, ix] on +-HALF."""
    n = int(round(2*HALF/PIX))
    ix = np.floor((X+HALF)/PIX).astype(int)
    iy = np.floor((Y+HALF)/PIX).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    H = np.zeros((n, n), bool)
    H[iy[ok], ix[ok]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(H, iterations=2))


def cells(X, Y):
    """Fold into the first quadrant; (radius, angle-from-major-axis) cell indices."""
    R = np.hypot(X, Y)
    A = np.degrees(np.arctan2(np.abs(Y), np.abs(X)))
    return np.digitize(R, R_EDGES)-1, np.minimum(np.digitize(A, A_EDGES)-1, len(A_EDGES)-2)


def count(X, Y, w=None):
    ir, ia = cells(X, Y)
    nr, na = len(R_EDGES)-1, len(A_EDGES)-1
    ok = (ir >= 0) & (ir < nr)
    H = np.zeros((nr, na))
    np.add.at(H, (ir[ok], ia[ok]), 1. if w is None else w[ok])
    return H


def main(tag="v2_cz1.2_k0.85_j70"):
    hst = Table.read(DATA/f"mock_flat_{tag}_rot_counts.fits")
    wide = Table.read(DATA/f"mock_flat_{tag}_rot_counts_wide.fits")
    Xh, Yh = np.asarray(hst["X"], float), np.asarray(hst["Y"], float)
    Xw, Yw = np.asarray(wide["X"], float), np.asarray(wide["Y"], float)

    # areas: full annular sectors (all four quadrants) and the HST footprint inside them
    r1, r2 = R_EDGES[:-1], R_EDGES[1:]
    full = (np.pi*(r2**2-r1**2))[:, None]*(np.diff(A_EDGES)/90.)[None, :]
    mask = footprint_mask(Xh, Yh)
    sub = (np.arange(-HALF, HALF, 1.)+0.5)
    gx, gy = np.meshgrid(sub, sub)
    inside = mask[np.floor((gy+HALF)/PIX).astype(int), np.floor((gx+HALF)/PIX).astype(int)]
    area_hst = count(gx[inside], gy[inside])                      # arcsec^2 (1 per 1" sample)
    N_h, N_w = count(Xh, Yh), count(Xw, Yw)
    cov = area_hst/full
    S_h = np.where(cov > 0.5, N_h/np.maximum(area_hst, 1e-9), np.nan)
    S_w = N_w/full
    rmid = np.sqrt(r1*r2)[:, None]*np.ones_like(full)
    amid = (0.5*(A_EDGES[:-1]+A_EDGES[1:]))[None, :]*np.ones_like(full)

    ov = (rmid >= 60.) & (rmid <= 200.) & (N_h >= 50) & (N_w >= 50) & (cov > 0.5)
    k = float(np.sum(N_h[ov])/np.sum(S_w[ov]*area_hst[ov]))
    ratio = S_h[ov]/S_w[ov]/k
    print(f"k = Sigma_HST / Sigma_wide = {k:.4f} from {ov.sum()} cells (cell scatter {np.std(ratio):.3f})")

    # inner annuli, all angles (footprint fully covers R < 12")
    Rh = np.hypot(Xh, Yh)
    Nin = np.histogram(Rh, R_EDGES_IN)[0]
    rin = np.sqrt(R_EDGES_IN[:-1]*R_EDGES_IN[1:])
    Sin = Nin/(np.pi*np.diff(R_EDGES_IN**2))/k
    ok_in = Nin >= N_MIN
    na = len(A_EDGES)-1
    a_cent = 0.5*(A_EDGES[:-1]+A_EDGES[1:])
    use_h = (rmid >= R_INNER) & (rmid < R_SWITCH) & (N_h >= N_MIN) & (cov > 0.5)
    use_w = (rmid >= R_SWITCH) & (N_w >= N_MIN)
    rad = np.concatenate([np.repeat(rin[ok_in], na), rmid[use_h], rmid[use_w]])
    ang = np.concatenate([np.tile(a_cent, ok_in.sum()), amid[use_h], amid[use_w]])
    sb = np.concatenate([np.repeat(Sin[ok_in], na), S_h[use_h]/k, S_w[use_w]])
    nst = np.concatenate([np.repeat(Nin[ok_in], na)/na, N_h[use_h], N_w[use_w]])
    print(f"inner annuli: {ok_in.sum()} ({rin[ok_in].min():.1f}-{rin[ok_in].max():.1f}\", "
          f"{Nin[ok_in].min()}-{Nin[ok_in].max()} stars)")
    print(f"photometry: {use_h.sum()} HST cells ({rmid[use_h].min():.1f}-{rmid[use_h].max():.0f}\"), "
          f"{use_w.sum()} wide cells (to {rmid[use_w].max():.0f}\")")

    m = mge_fit_sectors_regularized(rad, ang, sb, 0.1, ngauss=16, qbounds=QBOUNDS, plot=False, quiet=True)
    L, sig, q = m.sol
    o = np.argsort(sig)
    L, sig, q = L[o], sig[o], q[o]

    # model surface density of the MGE at the cells, and the residuals in units of the Poisson error
    def mge_sb(r, a):
        x, y = r*np.cos(np.radians(a)), r*np.sin(np.radians(a))
        return np.sum(L[None, :]/(2*np.pi*sig[None, :]**2*q[None, :])
                      * np.exp(-0.5*(x[:, None]**2+(y[:, None]/q[None, :])**2)/sig[None, :]**2), 1)
    mod = mge_sb(rad, ang)
    z = (sb-mod)/(sb/np.sqrt(nst))
    print(f"{len(L)} Gaussians: sigma {sig.min():.1f}-{sig.max():.0f}\", q' {q.min():.3f}-{q.max():.3f}; "
          f"residual rms {np.std(sb/mod-1):.3f} (relative), chi2/n {np.mean(z**2):.2f} (Poisson)")
    print("  L (wide stars)  sigma [\"]  q'")
    for a, b, c in zip(L, sig, q):
        print(f"  {a:12.1f}  {b:9.2f}  {c:.3f}")

    out = dict(tag=tag, units="L: wide-sample stars; sigma: arcsec (major axis); q_obs: projected axis ratio; "
                              "model frame X major, Y minor",
               L=L.tolist(), sigma_arcsec=sig.tolist(), q_obs=q.tolist(), k_hst_over_wide=k,
               N_wide_total=int(len(Xw)), R_switch_arcsec=R_SWITCH, R_inner_arcsec=R_INNER, qbounds=list(QBOUNDS),
               min_inclination_from_axis_deg=float(np.degrees(np.arccos(q.min()))),
               residual_rel_rms=float(np.std(sb/mod-1)), chi2_per_cell=float(np.mean(z**2)), n_cells=int(len(sb)),
               note="HST counts / k are in wide-sample units; the 2-D density data must use the same k")
    (DATA/f"mge_counts_{tag}.json").write_text(json.dumps(out, indent=1))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for j, a in enumerate(0.5*(A_EDGES[:-1]+A_EDGES[1:])):
        s = ang == a
        col = plt.cm.viridis(j/5)
        o2 = np.argsort(rad[s])
        axs[0].errorbar(rad[s][o2], sb[s][o2], yerr=sb[s][o2]/np.sqrt(nst[s][o2]), fmt="o", ms=3, color=col,
                        label=f"{a:.1f} deg")
        rr = np.geomspace(1, 3600, 300)
        axs[0].plot(rr, mge_sb(rr, np.full_like(rr, a)), color=col, lw=1)
        axs[1].plot(rad[s][o2], (sb[s]/mod[s]-1)[o2], "o-", ms=3, lw=0.8, color=col)
    axs[0].set(xscale="log", yscale="log", xlabel="R [arcsec]", ylabel="Sigma [wide-sample stars / arcsec^2]",
               title=f"MGE of the mock counts ({len(L)} Gaussians), by angle from the major axis")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].axvline(R_SWITCH, color="0.6", ls=":", lw=1)
    axs[1].axhline(0, color="0.5", lw=0.8)
    axs[1].set(xscale="log", ylim=(-0.3, 0.3), xlabel="R [arcsec]", ylabel="data / MGE - 1",
               title="residuals (HST inside the dotted line, wide sample outside)")
    axs[1].axvline(R_SWITCH, color="0.6", ls=":", lw=1)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f"mge_counts_{tag}.png", dpi=110)
    print("wrote", DATA/f"mge_counts_{tag}.json")


if __name__ == "__main__":
    main(*sys.argv[1:2])
