#!/usr/bin/env python3
"""Figure of the library test: float32 library errors against the data errors and the library's own noise.

Left: for each region and moment, sqrt(sum over bins of z^2), z = (A - B)/data error, with the PM
components vR and vT combined in quadrature. Right: |delta ln L| of the individual-star term (635 clean stars
inside 5", data and mock). Series: float32 minus exact; an equally valid exact library (same trajectories,
independent random projections) minus exact; the library's Monte Carlo noise (half split); the black-hole
signal (2e4 Msun minus no BH, DF models).

Usage: python plot_library_test.py TAG   -> figures/library_test_<TAG>.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import WS  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_F32, C_CTRL, C_BH, C_NOISE = "#2a78d6", "#eb6834", "#1baf7a", "#8d8c87"
REGIONS = (("pm", ("vR", "vT"), "PM field, 238 bins"), ("zoom", ("vR", "vT"), "PM central 15\", 30 bins"),
           ("los", ("vlos",), "MUSE LOS, 181 bins"))
MOMS = ("V", "sigma", "h3", "h4")
LABEL = dict(V="V", sigma="σ", h3="h3", h4="h4")


def quad(block, name, comps, m):
    q = [block[f"{name}_{c}_{m}"]["quad_sum"] for c in comps if f"{name}_{c}_{m}" in block]
    return float(np.sqrt(np.sum(np.square(q)))) if q else np.nan


def main(tag):
    o = json.loads((WS/"results"/f"library_test_{tag}.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK, "text.color": INK, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 6.0), gridspec_kw=dict(width_ratios=[1.35, 1]), facecolor=SURF)
    rows, labels = [], []
    for name, comps, title in REGIONS:
        for m in MOMS:
            rows.append((name, comps, m))
            labels.append(f"{title}: {LABEL[m]}")
    y = np.arange(len(rows))[::-1]
    series = [("float32 − exact", o["float32_minus_exact"]["gh"], C_F32, "o", 8),
              ("re-drawn projections − exact (control)", o["control_minus_exact"]["gh"], C_CTRL, "D", 7),
              ("library noise (12,000 orbits)", o["library_noise_half_split"]["gh"], C_NOISE, "|", 11)]
    for lab, block, col, mk, ms in series:
        v = [quad(block, n, c, m) for n, c, m in rows]
        ax.plot(v, y, mk, color=col, ms=ms, mew=2 if mk == "|" else 1.2, mec=SURF if mk != "|" else col, label=lab,
                zorder=3, ls="none")
    vb = [quad(o["bh_signal"], n, c, m) for n, c, m in rows]
    ax.plot(vb, y, "s", color=C_BH, ms=7, mec=SURF, label="BH signal (2×10⁴ M☉ − no BH)", zorder=3, ls="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 12)
    for yy in (3.5, 7.5):
        ax.axhline(yy, color=GRID, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("√Σ z² over bins,  z = difference / data error")
    ax.set_title("Gauss–Hermite moments", loc="left", fontsize=11, color=INK)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # star term
    st = [("data, all 635", "data", "rms_delta_lnP"), ("data, 27 inside 1\"", "data", "rms_delta_lnP_inside_1"),
          ("mock, all 635", "mock", "rms_delta_lnP"), ("mock, 27 inside 1\"", "mock", "rms_delta_lnP_inside_1")]
    yb = np.arange(len(st))[::-1]
    for lab, key, col, mk, ms in (("float32 − exact", "float32_minus_exact", C_F32, "o", 8),
                                  ("control − exact", "control_minus_exact", C_CTRL, "D", 7),
                                  ("library noise", "library_noise_half_split", C_NOISE, "|", 11)):
        v = [abs(o[key]["stars"][s][f]) for _, s, f in st]
        bx.plot(v, yb, mk, color=col, ms=ms, mew=2 if mk == "|" else 1.2, mec=SURF if mk != "|" else col,
                zorder=3, ls="none")
    bx.set_yticks(yb)
    bx.set_yticklabels([s[0] for s in st])
    bx.set_xlim(0, 0.45)
    bx.set_ylim(-0.8, len(st)-0.4)
    bx.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    bx.set_xlabel("rms over stars of Δ ln P(μ_i | R_i)")
    bx.set_title("Central stars: change of each star's ln P", loc="left", fontsize=11, color=INK)
    bx.set_facecolor(SURF)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=4, frameon=False, fontsize=9, numpoints=1,
               handletextpad=0.3, columnspacing=1.6)
    f = o["float32_orbits"]
    fig.suptitle(f"omega Cen library in float32 (DOPRI5, rtol {tag.split('_')[0][4:]}, {tag.split('_')[1][1:]} steps): "
                 f"energy drift median {f['dE_median']:.0e}, 99% < {f['dE_p99']:.0e}; {f['periods_median']:.0f} periods median",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = WS/"figures"/f"library_test_{tag}.png"
    fig.savefig(out, dpi=170, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
