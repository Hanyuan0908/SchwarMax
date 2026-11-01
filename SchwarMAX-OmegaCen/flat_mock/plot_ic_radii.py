#!/usr/bin/env python3
"""Radial distribution of the orbit-library starting points (model_cluster.sample_cluster_ic_positions).

Half the orbits start from the deprojected MGE light, half log-uniform in r over 0.003-50 pc. The sample is
re-drawn here with the dict's seed (and checked against the dict's w0_pos), so each point is labelled by its
origin. Reference: the same number of points drawn from the light alone. Marks the radius where the stars and
remnants enclose M_bh (truth M/L and remnants) and the 3-D ring range (0.05-50 pc).
Usage (astro312, NumPy only): python plot_ic_radii.py [DICT_NPZ]
Writes figures/ic_radii_<dict>.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from make_dict_data import load  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_LIGHT, C_LOG = "#2a78d6", "#eb6834"          # categorical slots 1, 2
DEFAULT = WS/"data"/"mocks_flat"/"dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz"


def redraw(L, S, P, Q, n, seed, frac_log=0.5, r_lo=3e-6, r_hi=0.05):
    """sample_cluster_ic_positions, step for step, also returning the origin label (0 light, 1 log-uniform)."""
    rng = np.random.default_rng(seed)
    n_log = int(round(frac_log*n)); n_mge = n-n_log
    j = rng.choice(len(L), size=n_mge, p=L/L.sum())
    xyz = rng.standard_normal((n_mge, 3))*(S[j, None]*np.stack([np.ones_like(P), P, Q], 1)[j])
    r = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), n_log))
    u = rng.standard_normal((n_log, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    pos = np.concatenate([xyz, r[:, None]*u]); lab = np.r_[np.zeros(n_mge, int), np.ones(n_log, int)]
    perm = rng.permutation(n)
    return pos[perm], lab[perm]


def light_radii(L, S, P, Q, n, seed=1):
    rng = np.random.default_rng(seed)
    j = rng.choice(len(L), size=n, p=L/L.sum())
    xyz = rng.standard_normal((n, 3))*(S[j, None]*np.stack([np.ones_like(P), P, Q], 1)[j])
    return np.sqrt(np.sum(xyz**2, 1))


def main(path=DEFAULT):
    d, meta = load(path)
    L, S, P, Q = (np.asarray(d[k], float) for k in ("mge_L", "mge_S", "mge_P", "mge_Q"))
    n = meta["n_orb"]
    pos, lab = redraw(L, S, P, Q, n, meta["seed"])
    assert np.allclose(pos, d["w0_pos"], rtol=1e-12, atol=0), "re-drawn sample differs from the dict's w0_pos"
    r = np.sqrt(np.sum(pos**2, 1))*1e3                                           # pc
    r_ref = light_radii(L, S, P, Q, 2_000_000)*1e3
    w_ref = n/len(r_ref)

    tp = meta["truth_params"]                                                    # M_bh from stars + remnants
    rg = np.geomspace(1e-3, 10, 400)
    m_star = tp["ML"]*L.sum()*np.searchsorted(np.sort(r_ref), rg)/len(r_ref)
    a = tp["a_rem"]*1e3
    m_enc = m_star+tp["M_rem"]*rg**3/(rg**2+a**2)**1.5
    r_bh = np.interp(tp["M_bh"], m_enc, rg)

    edges = np.linspace(-3.0, 2.6, 57)                                           # log10 r [pc]
    lr = np.log10(r)
    dlog = edges[1]-edges[0]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.labelcolor": INK, "axes.linewidth": 0.8})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=SURF)
    ax = axs[0]
    h_light, _ = np.histogram(lr[lab == 0], edges)
    h_log, _ = np.histogram(lr[lab == 1], edges)
    h_ref, _ = np.histogram(np.log10(r_ref), edges)
    ax.bar(edges[:-1], h_light/dlog, width=dlog, align="edge", color=C_LIGHT, edgecolor=SURF, lw=1,
           label=f"drawn from the MGE light ({(lab == 0).sum()})")
    ax.bar(edges[:-1], h_log/dlog, width=dlog, align="edge", bottom=h_light/dlog, color=C_LOG, edgecolor=SURF,
           lw=1, label=f"log-uniform in r, 0.003–50 pc ({(lab == 1).sum()})")
    ax.stairs(h_ref*w_ref/dlog, edges, color=INK, lw=1.4, ls="--", label=f"all {n} from the light (reference)")
    ax.set_yscale("log"); ax.set_ylim(0.5, 1.5e4)
    ax.set_xlabel(r"$\log_{10}\,r$  [pc]"); ax.set_ylabel(r"orbits per dex,  $dN/d\log_{10} r$")
    ax.set_title("Starting radii of the orbit library", loc="left", fontsize=11)

    ax = axs[1]
    rs = np.sort(r)
    ax.step(rs, np.arange(1, n+1), where="post", color=INK, lw=1.6, label="this library (light + log-uniform)")
    rr = np.sort(r_ref)
    ax.plot(rr[::50], (np.arange(1, len(rr)+1)*w_ref)[::50], color=INK2, lw=1.2, ls="--",
            label="light alone (reference)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(10**edges[0], 10**edges[-1]); ax.set_ylim(0.8, 2*n)
    ax.set_xlabel(r"$r$  [pc]"); ax.set_ylabel(r"orbits starting inside $r$,  $N(<r)$")
    ax.set_title("Cumulative", loc="left", fontsize=11)
    rows = []
    for x in (0.01, 0.1, r_bh, 10.0):
        nn, nr = np.sum(r < x), np.sum(r_ref < x)*w_ref
        rows.append((x, nn, nr))
        ax.plot([x], [max(nn, 0.9)], "o", ms=5, color=INK, mec=SURF, mew=1.5, zorder=5)
        ax.annotate(f"{nn} vs {nr:.1f}", (x, max(nn, 0.9)), xytext=(6, -12), textcoords="offset points",
                    fontsize=8.5, color=INK2)

    for k, ax in enumerate(axs):
        x0, x1 = (0.05, 50.0) if k else (np.log10(0.05), np.log10(50.0))
        xb = r_bh if k else np.log10(r_bh)
        ax.axvspan(x0, x1, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.axvline(xb, color=INK2, ls=":", lw=1)
        if k:                         # labelled on the right panel only; the left one has no free space
            ax.text(xb, 0.97, r" $M_\star+M_{\rm rem}=M_{\rm BH}$" + f"\n {r_bh:.2f} pc",
                    transform=ax.get_xaxis_transform(), va="top", fontsize=8.5, color=INK2)
            ax.text(x1, 0.03, "3-D rings  ", transform=ax.get_xaxis_transform(), ha="right", fontsize=8.5,
                    color=INK2)
        ax.set_facecolor(SURF); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.93) if k else (0.0, 1.0))
    fig.suptitle(f"{meta['tag']}, {n} orbits, i = {meta['inclination_deg']:g}°.  Grey band: the 3-D rings (0.05–50 pc); "
                 f"dotted: stars + remnants enclose M_BH ({r_bh:.2f} pc); labels: N(<r) this library vs light alone",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    out = WS/"figures"/f"ic_radii_{Path(path).stem}.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    print("wrote", out.relative_to(WS))
    print(f"r where stars + remnants enclose M_bh: {r_bh:.3f} pc")
    for x, nn, nr in rows:
        print(f"N(<{x:.3g} pc): {nn:5d} in this library, {nr:8.2f} if all came from the light")
    print(f"median r: {np.median(r):.2f} pc (light alone {np.median(r_ref):.2f}); "
          f"outside the 3-D rings (r > 50 pc): {np.sum(r > 50)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
