#!/usr/bin/env python3
"""Per-pixel errors of the kinematic maps a model is fitted to: 3 directions (LOS, PM radial, PM tangential) x 4
moments (V, sigma, h3, h4).

Every pixel carries the error of its Voronoi bin. The errors are the real data's bootstrap errors in the rotated
bins (mocks_flat/rotated_maps.py: resample the bin's stars, add each star's own measurement error, refit the GH
moments), which the gauss maps reuse unchanged. They are read back from the dict as the fit sees them:
eV = eh1 sqrt2 s, esigma = eh2 sqrt2 s, eh3, eh4 (make_dict_data.py). Each panel has its own colour scale
(1-99th percentile) and states its median.
Usage (astro312, no JAX): python plot_error_maps.py [DICT_NPZ]
Writes figures/errors_<dict>.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from make_dict_data import load, HALF  # noqa: E402

DEFAULT = WS/"data"/"mocks_flat"/"dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz"
LIM = 330.0
CMAP = LinearSegmentedColormap.from_list("blues_trunc", plt.cm.Blues(np.linspace(0.18, 1.0, 256)))


def main(path=DEFAULT):
    d, meta = load(path)
    maps = WS/"data"/"mocks_flat"/"maps_rot"
    img = {n: np.load(maps/f"rotbins_{n}_image.npy") for n in ("los", "pm")}
    dirs = [("LOS", "los", None), ("PM radial", "pm", 0), ("PM tangential", "pm", 1)]
    mom = [("V", "eV [km/s]"), ("sigma", r"e$\sigma$ [km/s]"), ("h3", r"e$h_3$"), ("h4", r"e$h_4$")]
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 11})
    fig, axs = plt.subplots(3, 4, figsize=(15.5, 13.2))
    for i, (dname, src, comp) in enumerate(dirs):
        g = (lambda k: d[f"{k}_{src}"]) if comp is None else (lambda k: d[f"{k}_{src}"][comp])
        s = g("s")
        errs = dict(V=g("eh1")*np.sqrt(2)*s, sigma=g("eh2")*np.sqrt(2)*s, h3=g("eh3"), h4=g("eh4"))
        im_b = img[src]
        for j, (m, lab) in enumerate(mom):
            e = np.asarray(errs[m], float)
            pix = np.full(im_b.shape, np.nan)
            pix[im_b >= 0] = e[im_b[im_b >= 0]]
            ax = axs[i, j]
            lo, hi = np.percentile(e, [1, 99])
            im = ax.imshow(pix, origin="lower", extent=(-HALF, HALF, -HALF, HALF), cmap=CMAP, vmin=lo, vmax=hi,
                           interpolation="nearest")
            ax.set_xlim(LIM, -LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.07,
                              aspect=28)
            cb.set_label(lab, fontsize=11); cb.ax.tick_params(labelsize=9)
            ax.text(0.03, 0.97, f"median {np.median(e):.3g}\n{len(e)} bins", transform=ax.transAxes, va="top",
                    fontsize=9.5, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.4",
                                            alpha=0.85))
            if j == 0:
                ax.set_ylabel(f"{dname}\n\nY [arcsec]", fontsize=12)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title({"V": "mean velocity V", "sigma": r"dispersion $\sigma$", "h3": r"$h_3$",
                              "h4": r"$h_4$"}[m], fontsize=13)
    fig.suptitle(f"Per-bin errors of the fitted kinematic maps ({meta['tag']}, {meta['kind']} maps = the data's "
                 "bootstrap errors in the rotated bins)\nPM tangential positive from +X to +Y; each pixel shows "
                 "its Voronoi bin's error; colour scale per panel (1st-99th percentile); X, Y in arcsec", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = WS/"figures"/f"errors_{Path(path).stem}.png"
    fig.savefig(out, dpi=120)
    print("wrote", out.relative_to(WS))
    for dname, src, comp in dirs:
        g = (lambda k: d[f"{k}_{src}"]) if comp is None else (lambda k: d[f"{k}_{src}"][comp])
        s = g("s")
        q = [g("eh1")*np.sqrt(2)*s, g("eh2")*np.sqrt(2)*s, g("eh3"), g("eh4")]
        print(f"  {dname:14s} median eV {np.median(q[0]):.2f}  esigma {np.median(q[1]):.2f} km/s  "
              f"eh3 {np.median(q[2]):.3f}  eh4 {np.median(q[3]):.3f};  eV range {q[0].min():.2f}-{q[0].max():.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
