#!/usr/bin/env python3
"""Figure for bh_position.py: minimum BH mass and star-term likelihood versus the assumed BH position.

Left: model-free minimum point mass binding the robust fast stars (v_esc,cl = 62 km/s). Right: delta ln L of
the individual-star term of the 2e4 Msun library (two projection seeds combined) about each trial centre.
Offsets from the AvdM10 centre, x east, y north, arcsec. -> figures/bh_position.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS/"library_test"))
from common import OD  # noqa: E402
sys.path.insert(0, str(OD/"fast_stars"/"scripts"))
from catalogue import clean, load  # noqa: E402
from bh_position import D, H24, offsets  # noqa: E402

SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
C_STAR = "#e34948"


def main():
    m0 = np.load(WS/"results"/"bh_position_maps.npz")
    mc = np.load(WS/"results"/"bh_position_maps_ref_rtol1e-06_N4000+ref_rtol1e-06_N4000_seed7.npz")
    c = load(D)
    cl = clean(c)
    R = np.hypot(c["x"], c["y"])
    fast = cl & (R < 3) & (c["v2d"]-3*c["ev2d"] > 62.)
    near = cl & (R < 3)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.labelcolor": INK})
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.6), facecolor=SURF)
    g = m0["grid"]
    ext = (g[0], g[-1], g[0], g[-1])
    ax = axs[0]
    im = ax.imshow(np.log10(m0["M62"]), origin="lower", extent=ext, cmap="Blues_r", vmin=3.8, vmax=4.8)
    cs = ax.contour(g, g, m0["M62"], levels=[1e4, 2e4, 4e4], colors=INK2, linewidths=1)
    ax.clabel(cs, fmt={1e4: "10⁴", 2e4: "2×10⁴", 4e4: "4×10⁴"}, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85, label="log₁₀ minimum BH mass [M☉]")
    ax.set_title("Mass needed to bind stars A, C, D", loc="left", fontsize=11)
    ax = axs[1]
    gl = mc["grid_lnL"]
    dl = mc["lnL"]-mc["lnL"].max()
    im = ax.imshow(np.clip(dl, -15, 0), origin="lower", extent=(gl[0]-0.075, gl[-1]+0.075, gl[0]-0.075, gl[-1]+0.075),
                   cmap="Blues", vmin=-15, vmax=0)
    fig.colorbar(im, ax=ax, shrink=0.85, label="Δ ln L of the star term (2×10⁴ M☉ library)")
    ax.set_title("Likelihood of the 227 stars inside 3″", loc="left", fontsize=11)
    for ax in axs:
        ax.plot(c["x"][near], c["y"][near], ".", color=INK2, ms=2, alpha=0.5, zorder=2)
        for x, y, pa, pd in zip(c["x"][fast], c["y"][fast], c["pmra"][fast], c["pmdec"][fast]):
            ax.annotate("", xy=(x+pa*0.1, y+pd*0.1), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=C_STAR, lw=1.6, mutation_scale=10), zorder=4)
            ax.plot(x, y, "*", color=C_STAR, ms=12, mec=SURF, mew=0.8, zorder=5)
        ax.plot(0, 0, "+", color=INK, ms=14, mew=2, zorder=6)
        ax.annotate("adopted centre", (0, 0), (0.08, -0.22), fontsize=8.5, color=INK)
        for (name, (ra, de)), mk in zip(H24.items(), ("D", "s")):
            dx, dy = offsets(ra, de)
            ax.plot(dx, dy, mk, color=SURF, mec=INK, mew=1.6, ms=8, zorder=6)
            ax.annotate(name.replace(" (Häberle+24)", "\n(Häberle+24)"), (dx, dy), (dx+0.08, dy+0.1), fontsize=8, color=INK)
        ax.set_xlim(1.5, -1.5)                      # east to the left
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Δ RA (east) [arcsec]")
        ax.set_ylabel("Δ Dec (north) [arcsec]")
        ax.set_facecolor(SURF)
    axs[0].text(1.42, -1.42, "★ robust fast stars (arrows: 100 yr)\n· other clean stars", fontsize=8, color=INK, va="bottom")
    fig.suptitle("Where is the black hole? 1″ = 0.026 pc", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = WS/"figures"/"bh_position.png"
    fig.savefig(out, dpi=170, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main()
