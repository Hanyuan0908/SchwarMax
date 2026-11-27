#!/usr/bin/env python3
"""dict_data for model_cluster.build_model_cluster_pm from the flattened mock (model frame, PA rotated to 0).

Kinematics: data/mocks_flat/maps_rot/maps_rot_<TAG>_<KIND>_{pmRT,los}.ecsv (KIND = gauss: truth + Gaussian noise
from the data's errors; mock: star-level noise; truth: noise-free). Per bin: v0 = V, s = sigma (km/s), h1 = h2
= 0 by construction, h3, h4; errors eh1 = eV / (sqrt2 s), eh2 = esigma / (sqrt2 s) (first-order GH,
ghmoments.h_to_V_sigma_GH), eh3, eh4. PM components: radial, tangential (pm_polar=True convention).
Bins: rotbins_{pm,los}_image.npy, 4" pixels over +-420", [iy, ix] -> flattened iy*nX + ix with a trailing -1.
Surface density: the HST counts (F625W < 19 mock positions) in each bin's pixels, divided by the bin area and by
k = Sigma_HST / Sigma_wide (fit_mge_counts.py), so it is in the MGE's light unit (wide-sample stars) per pc^2;
Poisson errors.
Initial conditions: positions drawn from the MGE deprojected at INC (half from the light, half log-uniform in r
over 0.003-50 pc), and standard normals for the velocities (model_cluster.sample_cluster_ic_positions).

Central hole (RCUT [arcsec], 7th argument; default 0 = none; ADDED 2026-11-04 for the hybrid fit, whose discrete
star term covers R < RCUT): the maps and bins of rotated_maps.py with the same RCUT (suffix _r<RCUT>); counts at
R < RCUT left out of Sigma; each bin's area = its pixels' area at R >= RCUT (8 x 8 sub-pixels per pixel), stored as
FRACTIONAL pixel counts in {pm,los}_num_per_bin so the model divides by the same area; Sigma_{pm,los}_mge = the MGE
projected into each bin over the same area (the 2-D target of TARGET_2D = 'mge' with the hole); gh_rcut [kpc] for
the model's sample-level mask of its own light at R < RCUT.

Usage (astro312): python make_dict_data.py [N_ORB [KIND [INC [N_REAL [N_BOOT [SEED [RCUT]]]]]]]
Writes data/mocks_flat/dict_<TAG>_<KIND>_N<N_ORB>_i<INC>[_s<SEED>][_r<RCUT>].npz (+ meta JSON inside); the default
seed 20261022 has no suffix.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
from model_cluster import deproject_cluster_mge, sample_cluster_ic_positions  # noqa: E402

TAG = "v2_cz1.2_k0.85_j70"
DATA = WS/"data"/"mocks_flat"
MAPS = DATA/"maps_rot"
HALF, PIX = 420., 4.


def bins(name, sfx=""):
    img = np.load(MAPS/f"rotbins_{name}_image{sfx}.npy")
    nb = int(img.max())+1
    return img, nb, np.bincount(img[img >= 0], minlength=nb)


def counts_per_bin(img, nb, X, Y, rcut=0.0):
    n = img.shape[0]
    ix = np.floor((X+HALF)/PIX).astype(int)
    iy = np.floor((Y+HALF)/PIX).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (np.hypot(X, Y) >= rcut)
    b = img[iy[ok], ix[ok]]
    return np.bincount(b[b >= 0], minlength=nb)


def subpixels(n, sub):
    """Sub-pixel centres [arcsec] of the n x n grid, shape (n*sub, n*sub) as [iy*sub + v, ix*sub + u]."""
    c = -HALF+(np.arange(n*sub)+0.5)*PIX/sub
    return np.meshgrid(c, c)


def hole_bins(img, nb, rcut, mge=None, inc=None, pc_as=None, sub=8):
    """Per bin: the area at R >= rcut in pixels (fractional) and, if mge = (L, S [kpc], Q), the deprojected MGE
    projected back onto the sky (q' = sqrt(Q^2 sin^2 i + cos^2 i)) averaged over that area [light / pc^2]."""
    n = img.shape[0]
    X, Y = subpixels(n, sub)
    out = (np.hypot(X, Y) >= rcut).reshape(n, sub, n, sub)
    frac = out.mean(axis=(1, 3))                               # (n, n)
    m = img >= 0
    npix = np.bincount(img[m], weights=frac[m], minlength=nb)
    if mge is None:
        return npix, None
    L, S, Q = mge
    qp = np.sqrt(Q**2*np.sin(np.radians(inc))**2+np.cos(np.radians(inc))**2)
    Xk, Yk = X*pc_as*1e-3, Y*pc_as*1e-3
    sp = sum(l/(2*np.pi*s**2*q)*np.exp(-0.5*(Xk**2+(Yk/q)**2)/s**2) for l, s, q in zip(L, S, qp))/1e6
    sp = (sp*out.reshape(sp.shape)).reshape(n, sub, n, sub).sum(axis=(1, 3))/sub**2   # light/pc^2 x frac
    return npix, np.bincount(img[m], weights=sp[m], minlength=nb)/np.maximum(npix, 1e-30)


def gh_block(t, comp):
    V, s = np.asarray(t[f"V_{comp}"], float), np.asarray(t[f"sigma_{comp}"], float)
    return dict(v0=V, s=s, h3=np.asarray(t[f"h3_{comp}"], float), h4=np.asarray(t[f"h4_{comp}"], float),
                eh1=np.asarray(t[f"eV_{comp}"], float)/(np.sqrt(2)*s),
                eh2=np.asarray(t[f"esigma_{comp}"], float)/(np.sqrt(2)*s),
                eh3=np.asarray(t[f"eh3_{comp}"], float), eh4=np.asarray(t[f"eh4_{comp}"], float))


def main(n_orb=2000, kind="gauss", inc=None, n_real=1, n_boot=20, seed=20261022, rcut=0.0):
    truth = json.loads((DATA/"truth"/f"truth_flat_{TAG}.json").read_text())
    mge = json.loads((DATA/f"mge_counts_{TAG}.json").read_text())
    D = float(truth["distance_kpc"])
    inc = float(truth["geometry"]["inclination_deg"]) if inc is None else float(inc)
    pc_as = D*1e3/206264.806

    sfx = f"_r{rcut:g}" if rcut > 0 else ""
    pm_img, nPM, pm_npb = bins("pm", sfx)
    los_img, nLOS, los_npb = bins("los", sfx)
    nX = pm_img.shape[1]
    assert los_img.shape == pm_img.shape == (nX, nX)
    pm_map = np.concatenate([pm_img.ravel(), [-1]]).astype(np.int32)
    los_map = np.concatenate([los_img.ravel(), [-1]]).astype(np.int32)

    pmt = Table.read(MAPS/f"maps_rot_{TAG}{sfx}_{kind}_pmRT.ecsv")
    lost = Table.read(MAPS/f"maps_rot_{TAG}{sfx}_{kind}_los.ecsv")
    assert len(pmt) == nPM and len(lost) == nLOS
    pR, pT, lv = gh_block(pmt, "pmR"), gh_block(pmt, "pmT"), gh_block(lost, "vlos")

    hst = Table.read(DATA/f"mock_flat_{TAG}_rot_counts.fits")
    X, Y = np.asarray(hst["X"], float), np.asarray(hst["Y"], float)
    k = mge["k_hst_over_wide"]
    area_pc2 = PIX**2*pc_as**2
    L, S, P, Q = deproject_cluster_mge(mge["L"], mge["sigma_arcsec"], mge["q_obs"], inc, D)
    hole = {}
    if rcut > 0:                       # fractional pixel counts at R >= rcut and the MGE over the same area
        pm_npb, hole["Sigma_pm_mge"] = hole_bins(pm_img, nPM, rcut, (L, S, Q), inc, pc_as)
        los_npb, hole["Sigma_los_mge"] = hole_bins(los_img, nLOS, rcut, (L, S, Q), inc, pc_as)
        hole["gh_rcut"] = np.float64(rcut*pc_as*1e-3)
    N_pm = counts_per_bin(pm_img, nPM, X, Y, rcut)
    N_los = counts_per_bin(los_img, nLOS, X, Y, rcut)
    Sigma_pm = N_pm/(pm_npb*area_pc2)/k
    Sigma_pm_err = np.sqrt(np.maximum(N_pm, 1))/(pm_npb*area_pc2)/k
    Sigma_los = N_los/(los_npb*area_pc2)/k

    pos = sample_cluster_ic_positions(L, S, P, Q, n_orb, seed=seed)
    rng = np.random.default_rng(seed+1)
    ic_normal = rng.standard_normal((n_orb, n_real, 6))
    boot_xy = rng.standard_normal((n_boot, nPM))
    boot_h = rng.standard_normal((n_boot, 4, nLOS+2*nPM))
    boot_xy[0] = 0.
    boot_h[0] = 0.

    half_kpc = HALF*pc_as*1e-3
    out = dict(w0_pos=pos, ic_normal=ic_normal,
               XY_minmax=np.array([[-half_kpc, half_kpc], [-half_kpc, half_kpc]]), nX_nY=np.array([nX, nX]),
               los_bin_mapping=los_map, los_num_per_bin=los_npb, pm_bin_mapping=pm_map, pm_num_per_bin=pm_npb,
               Sigma_los=Sigma_los, Sigma_pm=Sigma_pm, Sigma_pm_err=Sigma_pm_err,
               v0_los=lv["v0"], s_los=lv["s"], h3_los=lv["h3"], h4_los=lv["h4"],
               **{f"eh{j}_los": lv[f"eh{j}"] for j in (1, 2, 3, 4)},
               v0_pm=np.stack([pR["v0"], pT["v0"]]), s_pm=np.stack([pR["s"], pT["s"]]),
               h3_pm=np.stack([pR["h3"], pT["h3"]]), h4_pm=np.stack([pR["h4"], pT["h4"]]),
               **{f"eh{j}_pm": np.stack([pR[f"eh{j}"], pT[f"eh{j}"]]) for j in (1, 2, 3, 4)},
               boot_xy=boot_xy, boot_h=boot_h,
               mge_L=L, mge_S=S, mge_P=P, mge_Q=Q, **hole)
    truth_params = dict(ML=float(truth["stars"]["M_star"])/mge["N_wide_total"], M_bh=float(truth["M_bh"]),
                        M_rem=float(truth["remnants"]["M_rem"]), a_rem=float(truth["remnants"]["a_rem_pc"])*1e-3)
    meta = dict(tag=TAG, kind=kind, inclination_deg=inc, distance_kpc=D, n_orb=n_orb, n_real=n_real, n_boot=n_boot,
                nLOS=int(nLOS), nPM=int(nPM), seed=seed, k_hst_over_wide=k, truth_params=truth_params,
                pm_components="pmR outward, pmT = (X pmY - Y pmX)/R (SchwarMAX pm_polar=True)",
                light_unit="wide-sample stars (MGE); Sigma in L/pc^2", ML_unit="Msun per wide-sample star",
                gh_rcut_arcsec=rcut)
    name = f"dict_{TAG}_{kind}_N{n_orb}_i{inc:g}" + ("" if seed == 20261022 else f"_s{seed}") + sfx + ".npz"
    np.savez(DATA/name, meta=json.dumps(meta), **out)
    print(f"wrote {name}: {nLOS} LOS bins, {nPM} PM bins, {n_orb} orbits x {n_real}; "
          f"Sigma_pm {np.nanmin(Sigma_pm):.1f}-{np.nanmax(Sigma_pm):.1f} L/pc^2 (median N {np.median(N_pm):.0f}); "
          f"LOS bins without HST counts: {np.sum(N_los == 0)}; truth {truth_params}")
    return DATA/name


def load(path):
    """dict_data (NumPy arrays) and meta from a file written by main()."""
    d = dict(np.load(path))
    meta = json.loads(str(d.pop("meta")))
    return d, meta


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if len(a) > 0 else 2000, a[1] if len(a) > 1 else "gauss", float(a[2]) if len(a) > 2 else None,
         int(a[3]) if len(a) > 3 else 1, int(a[4]) if len(a) > 4 else 20, int(a[5]) if len(a) > 5 else 20261022,
         float(a[6]) if len(a) > 6 else 0.0)
