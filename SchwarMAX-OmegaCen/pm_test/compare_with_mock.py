#!/usr/bin/env python3
"""Like-for-like check of the library's proper-motion and line-of-sight GH coefficients.

The truth table (gh_bins_ibh20000) comes from least-squares GH fits to histograms, which do not equal the
linear projections SchwarMAX computes. Here the SAME estimator is applied to stars of the same DF model: the
kinematic mock (data/mocks_df/mock_ibh20000_kinematics.fits; true model velocities, no errors, at the real
positions of the observed stars). In each of the 238 HST proper-motion bins and for each component,
h_n = 2 sqrt(pi) s <alpha(y) H_n(y)>, y = v / s, with the same base s as the library:
  - v_R, v_T from the proper-motion stars (~440 per bin);
  - v_LOS from the MUSE stars, placed in the same bins (~130 per bin; vlos_true is relative to the cluster).

Compared quantity: the average over bins of h_n (bins with > 20 mock stars), library minus mock, for each
library realisation (omegacen_pm_maps.py output). Errors: mock, bootstrap over stars; library, half the
even/odd-orbit difference of the same bin-average (one draw of the full library's error).
Writes results/omegacen_pm_vs_mock.json and figures/omegacen_pm_vs_mock.png (per-bin, first library).

Usage: python compare_with_mock.py [LIBRARY_NPZ ...]   (default: omegacen_pm_maps.npz, omegacen_pm_maps_ics_seed7.npz)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS/"library_test"))
from common import OD  # noqa: E402

COMPS = ("vR", "vT", "vlos")
LAB = dict(vR="v_R (PM radial)", vT="v_T (PM tangential)", vlos="v_LOS")


def hermite(y):
    h = [np.ones_like(y), np.sqrt(2)*y]
    for m in (2, 3, 4):
        h.append((np.sqrt(2)*y*h[m-1]-np.sqrt(m-1)*h[m-2])/np.sqrt(m))
    return np.stack(h, -1)


def mock_hn(d, image, sel, v, s, n_boot=200):
    nb = int(image.max())+1
    x, y = np.asarray(d["x"], float)[sel], np.asarray(d["y"], float)[sel]
    ix, iy = np.floor((x+350)/4).astype(int), np.floor((y+350)/4).astype(int)
    ok = (ix >= 0) & (ix < image.shape[1]) & (iy >= 0) & (iy < image.shape[0])
    b = np.full(len(x), -1)
    b[ok] = image[iy[ok], ix[ok]]
    k = (b >= 0) & np.isfinite(v)
    b, v = b[k], v[k]
    yy = v/s[b]
    f = np.sqrt(2)*np.exp(-0.5*yy*yy)[:, None]*hermite(yy)          # 2 sqrt(pi) s alpha(y) H_n(y) / s
    n = np.bincount(b, minlength=nb)
    mean = np.stack([np.bincount(b, f[:, j], nb) for j in range(5)], 1)/np.maximum(n, 1)[:, None]
    sq = np.stack([np.bincount(b, f[:, j]**2, nb) for j in range(5)], 1)/np.maximum(n, 1)[:, None]
    err_bin = np.sqrt(np.maximum(sq-mean**2, 0)/np.maximum(n, 1)[:, None])
    use = n > 20
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(b), len(b))
        nn = np.bincount(b[i], minlength=nb)
        mm = np.stack([np.bincount(b[i], f[i, j], nb) for j in range(5)], 1)/np.maximum(nn, 1)[:, None]
        boots.append(mm[use].mean(0))
    return mean, err_bin, n, use, np.std(boots, 0)


def main(libs):
    d = fits.getdata(WS/"data"/"mocks_df"/"mock_ibh20000_kinematics.fits", 1)
    image = np.load(OD/"maps"/"results"/"pm_bin_image.npy")
    pm, los = np.asarray(d["in_pm_map"], bool), np.asarray(d["in_los"], bool)
    vel = {"vR": (pm, np.asarray(d["vR_true"], float)), "vT": (pm, np.asarray(d["vT_true"], float)),
           "vlos": (los, np.asarray(d["vlos_true"], float))}
    Ls = {lib: np.load(WS/"results"/lib) for lib in libs}
    L0 = Ls[libs[0]]
    mock = {c: mock_hn(d, image, sel, v[sel], L0[f"{c}_s"]) for c, (sel, v) in vel.items()}
    out = {}
    for lib, L in Ls.items():
        out[lib] = {}
        for c in COMPS:
            mean, err_bin, n, use, e_mock = mock[c]
            assert np.allclose(L[f"{c}_s"], L0[f"{c}_s"])
            lib_mean = L[f"{c}_hn_all"][use].mean(0)
            e_lib = 0.5*np.abs(L[f"{c}_hn_even"][use].mean(0)-L[f"{c}_hn_odd"][use].mean(0))
            diff = lib_mean-mean[use].mean(0)
            out[lib][c] = {f"h{j}": dict(diff=float(diff[j]), err_mock=float(e_mock[j]), err_lib_one_draw=float(e_lib[j]),
                                         lib=float(lib_mean[j]), mock=float(mean[use].mean(0)[j])) for j in (1, 2, 3, 4)}
            out[lib][c]["n_bins"], out[lib][c]["mock_stars_per_bin"] = int(use.sum()), float(np.median(n[use]))
    # per-bin figure for the first library
    fig, axs = plt.subplots(3, 4, figsize=(13, 8.5), sharex=True)
    for i, c in enumerate(COMPS):
        mean, err_bin, n, use, _ = mock[c]
        for j in (1, 2, 3, 4):
            ax = axs[i, j-1]
            ax.errorbar(L0["R"][use], mean[use, j], yerr=err_bin[use, j], fmt="o", ms=2.5, color="#8d8c87", lw=0.6,
                        label="DF mock stars, same estimator")
            ax.plot(L0["R"][use], L0[f"{c}_hn_all"][use, j], "o", ms=3, color="#2a78d6", label="library (float32 integrator)")
            ax.axhline(0, color="#d0cfca", lw=0.8, zorder=0)
            ax.set_xscale("log")
            r = out[libs[0]][c][f"h{j}"]
            ax.text(0.02, 0.04, f"bin-mean Δ {r['diff']:+.4f} (mock ±{r['err_mock']:.4f}, library ~{r['err_lib_one_draw']:.4f})",
                    transform=ax.transAxes, fontsize=7.3)
            if i == 0:
                ax.set_title(f"h{j}  (base: v0 = 0, s = model σ_GH)", fontsize=9, loc="left")
            if j == 1:
                ax.set_ylabel(LAB[c])
            if i == 2:
                ax.set_xlabel("bin radius [arcsec]")
    axs[0, 0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("SchwarMAX library GH coefficients vs the same estimator on DF mock stars (238 HST proper-motion bins)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(WS/"figures"/"omegacen_pm_vs_mock.png", dpi=150)
    (WS/"results"/"omegacen_pm_vs_mock.json").write_text(json.dumps(out, indent=1))
    for lib, r in out.items():
        print(f"== {lib}")
        for c in COMPS:
            print(f"   {c:5s} ({r[c]['n_bins']} bins, {r[c]['mock_stars_per_bin']:.0f} mock stars/bin): " + "  ".join(
                f"h{j} {r[c][f'h{j}']['diff']:+.4f} (±{np.hypot(r[c][f'h{j}']['err_mock'], r[c][f'h{j}']['err_lib_one_draw']):.4f})"
                for j in (1, 2, 3, 4)))


if __name__ == "__main__":
    main(sys.argv[1:] or ["omegacen_pm_maps.npz", "omegacen_pm_maps_ics_seed7.npz"])
