#!/usr/bin/env python3
"""Checks of the hybrid-fit dict with the central hole (flat_mock/make_dict_data.py RCUT = 10, maps of
ocen_dynamics/mocks_flat/rotated_maps.py RCUT = 10):
  data side  - the maps hold no star at R < 10" (star totals vs the full maps); pixels entirely inside are -1;
               the excluded area of the fractional pixel counts adds up to pi 10^2; counts / MGE target per bin;
  model side - a GH fit at the truth (no star term; 2-D target = the MGE in the bins at 1%, as the notebooks) with
               the hole-aware builder (build_model_cluster_pm_star_sym_rcut) on the r10 dict, against the old dict
               with build_model_cluster_pm_star_sym: chi2 per bin of each channel should be alike.
Usage (astro312): python check_r10_dict.py [batch=128]
"""
import json
import sys

import numpy as np
from astropy.table import Table

from common import setup, DATA, WS, parse_batch, star_data
import jax
import jax.numpy as jnp
from model_cluster import (build_model_cluster_pm, build_model_cluster_pm_star_sym,
                           build_model_cluster_pm_star_sym_rcut)

sys.path.insert(0, str(WS/"flat_mock"))
from make_dict_data import hole_bins  # noqa: E402

OLD, NEW = "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132.npz", "dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132_r10.npz"
MAPS = DATA/"maps_rot"
TAG = "v2_cz1.2_k0.85_j70"


def data_checks(d_new, meta):
    pc_as = meta["distance_kpc"]*1e3/206264.806
    for kind, comp in (("pmRT", "pmR"), ("los", "vlos")):
        a = Table.read(MAPS/f"maps_rot_{TAG}_gauss_{kind}.ecsv")
        b = Table.read(MAPS/f"maps_rot_{TAG}_r10_gauss_{kind}.ecsv")
        print(f"{kind}: stars in the bins {int(np.sum(a[f'n_{comp}']))} (full) -> {int(np.sum(b[f'n_{comp}']))} (hole), "
              f"{len(a)} -> {len(b)} bins")
    for nm in ("pm", "los"):
        img = np.load(MAPS/f"rotbins_{nm}_image_r10.npy")
        n = img.shape[0]
        c = -420+(np.arange(n)+0.5)*4
        Xc, Yc = np.meshgrid(c, c)
        far = np.hypot(np.abs(Xc)+2, np.abs(Yc)+2)
        near = np.hypot(np.maximum(np.abs(Xc)-2, 0), np.maximum(np.abs(Yc)-2, 0))
        full_in, cut = far < 10, (near < 10) & (far >= 10)
        npb_int = np.bincount(img[img >= 0], minlength=img.max()+1)
        lost = (npb_int - d_new[f"{nm}_num_per_bin"]).sum()*16
        print(f"{nm} image: pixels entirely inside 10\": {full_in.sum()} (all -1: {np.all(img[full_in] == -1)}); "
              f"pixels cut by the circle: {cut.sum()} (in a bin: {np.sum(img[cut] >= 0)}); area left out of the bins "
              f"{lost:.1f} arcsec^2 + {16*full_in.sum()} (whole pixels) = {lost+16*full_in.sum():.1f} vs pi 10^2 = 314.2")
    r = d_new["Sigma_pm"]/d_new["Sigma_pm_mge"]
    print(f"Sigma_pm counts / MGE target per PM bin: median {np.median(r):.4f}, rms {100*np.std(r):.2f}% "
          f"(Poisson {100*np.median(d_new['Sigma_pm_err']/d_new['Sigma_pm']):.2f}%); pc per arcsec {pc_as:.5f}")


def fit(dict_name, builder, batch):
    d, meta, dens, pot, acc, R, dj, p = setup(dict_name)
    if "Sigma_pm_mge" in d:
        sig = d["Sigma_pm_mge"]
    else:
        img = np.asarray(d["pm_bin_mapping"][:-1]).reshape(d["nX_nY"][1], d["nX_nY"][0])
        sig = hole_bins(img, meta["nPM"], 0.0, (d["mge_L"], d["mge_S"], d["mge_Q"]), meta["inclination_deg"],
                        meta["distance_kpc"]*1e3/206264.806)[1]
    dj = dict(dj, Sigma_pm=jnp.asarray(sig, jnp.float32), Sigma_pm_err=jnp.asarray(0.01*sig, jnp.float32))
    params = {k: jnp.float32(v) for k, v in p.items()}
    nL, nP = meta["nLOS"], meta["nPM"]
    r1 = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=500)
    V = np.asarray(r1["V"][0])
    dj2 = dict(dj, v0_pm=jnp.asarray(np.stack([V[nL:nL+nP], V[nL+nP:]]), jnp.float32))
    st0 = star_data.load()
    n0 = len(st0["v"])
    st = star_data.kernel_inputs({k: (v[:1] if np.ndim(v) and len(v) == n0 else v) for k, v in st0.items()},
                                 (0.0,))                                     # one star: no star term
    res = builder(dens, pot, acc, params, dj2, R, nL, nP, n_orb_batch=batch, nnls_maxiter=500,
                  star_data={k: jnp.asarray(v) for k, v in st.items()}, star_fh=(0.1,), star_block=50,
                  return_design=True)
    res = jax.tree_util.tree_map(np.asarray, res)
    w = res["weights"][0]
    g = np.where(np.abs(res["gamma_kin"]) > 1e-8, res["gamma_kin"], 1.0)
    per = {}
    for k in range(4):
        e = res["e_h"][k]
        mod = (res[f"A_h{k+1}"] @ w)/g
        c2 = np.where(e < 1e9, ((mod-res["y_h"][k])/np.where(e < 1e9, e, 1))**2, np.nan)
        for ch, sl in (("los", slice(0, nL)), ("pm0", slice(nL, nL+nP)), ("pm1", slice(nL+nP, None))):
            per[f"h{k+1}_{ch}"] = c2[sl]
    chi = {k: float(v[0]) for k, v in res["chi2"].items()}
    return nL, nP, per, chi


def main(batch="128"):
    batch = parse_batch(batch)
    d_new, meta_new = dict(np.load(DATA/NEW)), json.loads(str(np.load(DATA/NEW)["meta"]))
    data_checks(d_new, meta_new)
    out = {}
    for name, dn, builder in (("full maps", OLD, build_model_cluster_pm_star_sym),
                              ("hole r10", NEW, build_model_cluster_pm_star_sym_rcut)):
        nL, nP, per, chi = fit(dn, builder, batch)
        kin = {k: np.nanmean(v) for k, v in per.items() if np.isfinite(v).any()}
        out[name] = dict(nLOS=nL, nPM=nP, chi2=chi, chi2_per_bin=kin)
        print(f"{name}: {nL} LOS + {nP} PM bins; chi2 per bin " +
              ", ".join(f"{k} {v:.2f}" for k, v in kin.items()) +
              f"; 3-D {chi['rzphi']:.1f}, 2-D {chi['xy']:.1f} ({nP} bins)", flush=True)
    (WS/"results"/"discrete_test"/"check_r10_dict.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:]))
