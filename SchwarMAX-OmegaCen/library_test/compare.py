#!/usr/bin/env python3
"""Step 3 of the library test: is the float32 library accurate enough for the omega Cen data?

Compares the float32 library (lib_float32.py) with the exact library at the same sample times
(lib_reference.py), in units of the data errors, for every observable the omega Cen fit will use:
  - Gauss-Hermite channels: in the 238 PM Voronoi bins (vR, vT), 181 MUSE bins (v_los) and 30 central zoom
    bins (vR, vT): V, sigma, and h1..h4 about the base Gaussian (0, sigma_data), as SchwarMAX fits them.
    Errors are the data bootstrap errors (ocen_dynamics/maps/results/gh_bootstrap_*.ecsv); for h1 and h2,
    err(V)/(sqrt2 sigma) and err(sigma)/(sqrt2 sigma).
  - Mass per bin (relative), against Poisson errors of the bin's stars; the projected mass profile.
  - Tails: the fraction of stars with |mu| above 2.0, 2.4, 2.68, 3.5 mas/yr in 0-1", 1-3", 3-5", as
    expected counts for the observed number of clean stars.
  - The individual-star term: ln L = sum ln P(mu_i | R_i) over the 635 clean stars inside 5" (real data and
    the ibh20000 mock), with a Gaussian kernel (0.15 in ln R; velocity width^2 = error^2 + 0.05^2 mas/yr) and an
    outlier floor of 1.4e-3 (a 3 mas/yr Gaussian).
Scales for context: the library's own Monte Carlo noise (half the even/odd orbit split difference), and the
black-hole signal (2e4 Msun minus no BH, DF models; ocen_dynamics/mocks/results/significance_*.ecsv).

Usage: python compare.py TAG [TAG ...]    (TAG as rtol1e-06_N4000). Writes results/library_test_<TAG>.json.
"""
import json
import sys

import numpy as np

from common import DATA, OD, Observables, WS, _ecsv

MOMENTS = ("V", "sigma", "h1", "h2", "h3", "h4")
SIG_COLS = dict(pm=("vR", "vT"), zoom=("vR", "vT"), los=("vlos",))
DATA_COL = dict(vR="muR", vT="muT", vlos="vlos")
EPS_FLOOR, SIG_BG, H_LNR, H_V = 1.4e-3, 3.0, 0.15, 0.05


def moments(A, nb, part):
    """V, sigma, h1..h4 and mass per bin from the accumulator (8, 2 nb); part: 'all', 'even', 'odd'."""
    A = A.reshape(8, 2, nb)
    A = A.sum(1) if part == "all" else A[:, 0 if part == "even" else 1]
    S0 = np.maximum(A[0], 1e-300)
    V = A[1]/S0
    sig = np.sqrt(np.maximum(A[2]/S0-V*V, 0))
    h = [2*np.sqrt(np.pi)*A[3+n]/S0 for n in range(5)]
    return dict(V=V, sigma=sig, h1=h[1], h2=h[2], h3=h[3], h4=h[4], mass=A[0])


def gh_errors(tab, comp):
    c = DATA_COL[comp]
    s = np.asarray(tab[f"sigma_{c}"])
    return dict(V=np.asarray(tab[f"eV_{c}"]), sigma=np.asarray(tab[f"esigma_{c}"]),
                h1=np.asarray(tab[f"eV_{c}"])/(np.sqrt(2)*s), h2=np.asarray(tab[f"esigma_{c}"])/(np.sqrt(2)*s),
                h3=np.asarray(tab[f"eh3_{c}"]), h4=np.asarray(tab[f"eh4_{c}"]))


def zstats(z):
    z = z[np.isfinite(z)]
    return dict(max_abs=float(np.max(np.abs(z))), rms=float(np.sqrt(np.mean(z*z))), quad_sum=float(np.sqrt(np.sum(z*z))),
                mean=float(np.mean(z)))


def central_stars():
    """(R arcsec, muR, muT, eR, eT) of the clean stars inside 5": real data and the ibh20000 mock."""
    from astropy.io import fits
    sys.path.insert(0, str(OD/"fast_stars"/"scripts"))
    from catalogue import clean, load
    out = {}
    c = load()
    m = clean(c) & (np.hypot(c["x"], c["y"]) < 5.)
    out["data"] = (c["x"][m], c["y"][m], c["pmra"][m], c["pmdec"][m], c["epmra"][m], c["epmdec"][m])
    d = fits.getdata(WS/"data"/"mocks_df"/"mock_ibh20000_kinematics.fits", 1)
    m = d["in_clean30"] & (np.hypot(d["x"], d["y"]) < 5.)
    out["mock"] = (d["x"][m], d["y"][m], d["pmra"][m], d["pmdec"][m], d["pmra_err"][m], d["pmdec_err"][m])
    res = {}
    for k, (x, y, pa, pd, ea, ed) in out.items():
        x, y, pa, pd, ea, ed = (np.asarray(a, float) for a in (x, y, pa, pd, ea, ed))
        R = np.hypot(x, y)
        muR, muT = (x*pa+y*pd)/R, (x*pd-y*pa)/R
        eR = np.sqrt((x*x*ea*ea+y*y*ed*ed)/R**2)
        eT = np.sqrt((y*y*ea*ea+x*x*ed*ed)/R**2)
        res[k] = (R, muR, muT, eR, eT)
    return res


def star_lnP(H, stars):
    """ln P(mu_i | R_i) per star from the (60, 320, 320) histogram H."""
    R, muR, muT, eR, eT = stars
    lnc = 0.5*(Observables.LNR[1:]+Observables.LNR[:-1])
    muc = 0.5*(Observables.MU[1:]+Observables.MU[:-1])
    K = np.exp(-0.5*((lnc[None, :]-np.log(R)[:, None])/H_LNR)**2)                     # (n, 60)
    sR, sT = np.sqrt(eR**2+H_V**2), np.sqrt(eT**2+H_V**2)
    NA = np.exp(-0.5*((muc[None, :]-muR[:, None])/sR[:, None])**2)/(np.sqrt(2*np.pi)*sR[:, None])
    NB = np.exp(-0.5*((muc[None, :]-muT[:, None])/sT[:, None])**2)/(np.sqrt(2*np.pi)*sT[:, None])
    Hc = H.reshape(60, -1)
    num = np.zeros(len(R))
    for s in range(0, len(R), 64):
        A = (K[s:s+64]@Hc).reshape(-1, 320, 320)
        num[s:s+64] = np.einsum("iab,ia,ib->i", A, NA[s:s+64], NB[s:s+64])
    den = K@H.sum((1, 2))
    p_lib = num/np.maximum(den, 1e-300)
    mu2 = muR**2+muT**2
    p_bg = np.exp(-0.5*mu2/SIG_BG**2)/(2*np.pi*SIG_BG**2)
    return np.log((1-EPS_FLOOR)*p_lib+EPS_FLOOR*p_bg)


N_OBS = dict(zip(("0-1", "1-3", "3-5"), (27, 200, 408)))       # clean stars per annulus


def tail_frac(lib, part=None):
    t = lib["tail"] if part is None else lib["tail"][part:part+1]
    t = t.sum(0)
    return t[:, 1:]/t[:, :1]                                    # (annulus, threshold)


def differences(A, B, obs, stars, part_A=None, part_B=None):
    """Metrics of library A minus library B (each the full library, or one parity half if part_* is 0/1)."""
    which = {None: "all", 0: "even", 1: "odd"}
    res, per_bin = {"gh": {}, "mass": {}}, {}
    for name, cols in SIG_COLS.items():
        nb = obs.sets[name]["nb"]
        tab = obs.tables[name]
        for comp in cols:
            a, b = moments(A[f"{name}_{comp}"], nb, which[part_A]), moments(B[f"{name}_{comp}"], nb, which[part_B])
            err = gh_errors(tab, comp)
            for mmt in MOMENTS:
                z = (a[mmt]-b[mmt])/err[mmt]
                res["gh"][f"{name}_{comp}_{mmt}"] = zstats(z)
                per_bin[f"{name}_{comp}_{mmt}"] = z
        ma = A[f"{name}_mass"].reshape(2, nb)
        mb = B[f"{name}_mass"].reshape(2, nb)
        ma = (ma.sum(0) if part_A is None else ma[part_A])/ma.sum()
        mb = (mb.sum(0) if part_B is None else mb[part_B])/mb.sum()
        ncol = "n_vlos" if name == "los" else "n_muR"
        rel = ma/mb-1
        res["mass"][name] = dict(rel_max=float(np.max(np.abs(rel))), rel_rms=float(np.sqrt(np.mean(rel**2))),
                                 z_poisson=zstats(rel*np.sqrt(np.asarray(tab[ncol], float))))
    fa, fb = tail_frac(A, part_A), tail_frac(B, part_B)
    res["tails"] = {f"{ann}arcsec_mu>{thr}": float(N_OBS[ann]*(fa[j, t]-fb[j, t]))
                    for j, ann in enumerate(N_OBS) for t, thr in enumerate(Observables.THR)}
    HA = A["star"].sum(0) if part_A is None else A["star"][part_A]
    HB = B["star"].sum(0) if part_B is None else B["star"][part_B]
    res["stars"] = {}
    for k, st in stars.items():
        d = star_lnP(HA, st)-star_lnP(HB, st)
        res["stars"][k] = dict(delta_lnL=float(d.sum()), delta_lnL_inside_1=float(d[st[0] < 1].sum()),
                               rms_delta_lnP=float(np.sqrt(np.mean(d*d))), max_abs_delta_lnP=float(np.max(np.abs(d))),
                               rms_delta_lnP_inside_1=float(np.sqrt(np.mean(d[st[0] < 1]**2))),
                               mean_delta_lnP=float(np.mean(d)), sem_delta_lnP=float(np.std(d)/np.sqrt(len(d))))
    return res, per_bin


def main(tag, control_seed=7):
    f64_run = tag.startswith("f64_")
    f32 = np.load(DATA/f"{tag}.npz" if f64_run else DATA/f"f32_{tag}.npz")
    ref = np.load(DATA/(f"ref_{tag}.npz"))
    ctrl_path = DATA/f"ref_{tag}_seed{control_seed}.npz"
    obs = Observables()
    out = dict(tag=tag, n_orbits=int(len(f32["diag_valid"])), valid_fraction=float(np.mean(f32["diag_valid"])))
    p, dE = f32["diag_periods"], f32["diag_dE_max"]
    out["float32_orbits"] = dict(periods_median=float(np.median(p)), periods_p10=float(np.percentile(p, 10)),
                                 periods_min=float(p.min()), dE_median=float(np.median(dE)),
                                 dE_p90=float(np.percentile(dE, 90)), dE_p99=float(np.percentile(dE, 99)),
                                 dE_max=float(dE.max()), frac_le_1e4=float(np.mean(dE <= 1e-4)),
                                 frac_le_1e3=float(np.mean(dE <= 1e-3)))
    out["reference_orbits"] = dict(dE_median=float(np.median(ref["diag_dE_max"])), dE_max=float(ref["diag_dE_max"].max()))
    stars = central_stars()
    fr = tail_frac(ref)
    out["tails_expected_exact"] = {f"{ann}arcsec_mu>{thr}": float(N_OBS[ann]*fr[j, t])
                                   for j, ann in enumerate(N_OBS) for t, thr in enumerate(Observables.THR)}
    out["lnL_exact"] = {k: float(star_lnP(ref["star"].sum(0), st).sum()) for k, st in stars.items()}
    comps = {"float32_minus_exact": (f32, ref, None, None),
             "library_noise_half_split": (ref, ref, 0, 1)}
    if ctrl_path.exists():
        comps["control_minus_exact"] = (np.load(ctrl_path), ref, None, None)
    bins = {}
    for key, (A, B, pa, pb) in comps.items():
        out[key], pb_ = differences(A, B, obs, stars, pa, pb)
        if key == "library_noise_half_split":           # (even - odd)/2 estimates the full library's noise
            out[key] = halve(out[key])
            pb_ = {k: v/2 for k, v in pb_.items()}
        bins.update({f"{key}:{k}": v for k, v in pb_.items()})
    sig_tabs = {"pm": _ecsv(OD/"mocks"/"results"/"significance_full.ecsv"),
                "zoom": _ecsv(OD/"mocks"/"results"/"significance_zoom.ecsv")}
    out["bh_signal"] = {f"{name}_{comp}_{m}": zstats(np.asarray(t[f"z_{m}_{comp}"]))
                        for name, t in sig_tabs.items() for comp in ("vR", "vT") for m in ("V", "sigma", "h3", "h4")}
    for name in SIG_COLS:
        rtab = obs.tables[name] if name == "zoom" else _ecsv(OD/"maps"/"results"/f"{name}_voronoi_bins.ecsv")
        bins[f"{name}_R"] = np.asarray(rtab["R"], float)
    (WS/"results"/f"library_test_{tag}.json").write_text(json.dumps(out, indent=1))
    np.savez(WS/"results"/f"library_test_{tag}_bins.npz", **bins)
    report(out)


def halve(r):
    """Scale the half-split metrics by 1/2 (zstats of z/2; differences/2)."""
    out = {"gh": {k: {a: b/2 for a, b in v.items()} for k, v in r["gh"].items()},
           "mass": {k: dict(rel_max=v["rel_max"]/2, rel_rms=v["rel_rms"]/2, z_poisson={a: b/2 for a, b in v["z_poisson"].items()})
                    for k, v in r["mass"].items()},
           "tails": {k: v/2 for k, v in r["tails"].items()},
           "stars": {k: {a: b/2 for a, b in v.items()} for k, v in r["stars"].items()}}
    return out


def report(o):
    f = o["float32_orbits"]
    print(f"== {o['tag']}: {o['n_orbits']} orbits, valid {o['valid_fraction']:.4f}; periods median {f['periods_median']:.0f} "
          f"(p10 {f['periods_p10']:.0f}, min {f['periods_min']:.0f}); float32 max|dE/E| median {f['dE_median']:.1e}, "
          f"p90 {f['dE_p90']:.1e}, p99 {f['dE_p99']:.1e}, worst {f['dE_max']:.1e}; reference worst {o['reference_orbits']['dE_max']:.1e}")
    keys = [k for k in ("float32_minus_exact", "control_minus_exact", "library_noise_half_split") if k in o]
    print("   per data bin, (A - B)/data error: max|z| / quadrature sum over bins / mean z;  columns: " + " | ".join(keys) + " | BH signal")
    for g in o[keys[0]]["gh"]:
        cells = [f"{o[k]['gh'][g]['max_abs']:.2f} / {o[k]['gh'][g]['quad_sum']:.2f} / {o[k]['gh'][g]['mean']:+.3f}" for k in keys]
        bh = o["bh_signal"].get(g)
        cells.append(f"{bh['max_abs']:.2f} / {bh['quad_sum']:.2f}" if bh else "-")
        print(f"   {g:16s} " + " | ".join(cells))
    for name in o[keys[0]]["mass"]:
        print(f"   mass {name:5s} rel. diff max / rms: " + " | ".join(
            f"{o[k]['mass'][name]['rel_max']:.1e} / {o[k]['mass'][name]['rel_rms']:.1e}" for k in keys))
    for t in o[keys[0]]["tails"]:
        print(f"   tail {t:20s} expected N exact {o['tails_expected_exact'][t]:.3f}; change in N: " +
              " | ".join(f"{o[k]['tails'][t]:+.4f}" for k in keys))
    for s in o[keys[0]]["stars"]:
        print(f"   stars {s:5s} lnL exact {o['lnL_exact'][s]:.2f}; delta lnL (inside 1\") / rms per star: " + " | ".join(
            f"{o[k]['stars'][s]['delta_lnL']:+.3f} ({o[k]['stars'][s]['delta_lnL_inside_1']:+.3f}) / {o[k]['stars'][s]['rms_delta_lnP']:.3f}"
            for k in keys))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
