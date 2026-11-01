#!/usr/bin/env python3
"""One Schwarzschild model of the flattened mock: model_cluster.build_model_cluster_pm, float32 (the GPU path).

Potential: M/L x the MGE of the mock counts (fit_mge_counts.py), deprojected at the dict's inclination, + Plummer
remnants + softened point-mass BH; default parameters = the mock's truth. Fits the dict's maps (KIND) and prints
the chi2 of every block for the unperturbed data (bootstrap 0), the fraction of valid orbits, the wall time
and the peak memory. A watchdog thread stops the run if the process exceeds MEM_LIMIT_GB.

twopass=1: the HST proper motions are locally corrected (no mean motion), so the PM h1 rows are dropped and the
model's own rotation still widens its distribution about v0_pm = 0. Pass 2 rebuilds the library with v0_pm = the
model's per-bin mean PM from pass 1, so the PM h2..h4 compare both distributions about their own means.

Usage (astro312): python run_model.py DICT_NPZ [ML=.. M_bh=.. M_rem=.. a_rem=.. batch=.. maxiter=.. twopass=1 out=..]
batch: orbits per lax.map batch; 'all' = one vmap over every orbit. Default: 'all' on a GPU, 128 on a CPU
(the full vmap needs several GB per 1000 orbits on CPU). maxiter: ADMM iterations, default 500.
Writes results/flat_mock/<out>.npz (weights of bootstrap 0, model maps, chi2, settings).
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import psutil

MEM_LIMIT_GB = float(os.environ.get("MEM_LIMIT_GB", "6"))


def watchdog():
    proc = psutil.Process()
    peak = 0.
    while True:
        rss = proc.memory_info().rss/2**30
        peak = max(peak, rss)
        watchdog.peak = peak
        if rss > MEM_LIMIT_GB:
            print(f"\nMEMORY GUARD: RSS {rss:.2f} GB > {MEM_LIMIT_GB} GB, stopping", flush=True)
            os._exit(3)
        time.sleep(0.5)


watchdog.peak = 0.
threading.Thread(target=watchdog, daemon=True).start()

import jax  # noqa: E402
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(HERE))
from model_cluster import build_model_cluster_pm, make_cluster_potential  # noqa: E402
from utils import makeRotationMatrix  # noqa: E402
from make_dict_data import load  # noqa: E402


def default_batch():
    """None (every orbit in one vmap) on a GPU; 128-orbit lax.map batches on a CPU, for the laptop's RAM."""
    return None if jax.default_backend() == "gpu" else 128


def parse_batch(v):
    return default_batch() if v is None else (None if str(v) in ("all", "0", "None") else int(v))


def to_jax(d):
    out = {}
    for k, v in d.items():
        if k.startswith("mge_"):
            continue
        out[k] = jnp.asarray(v, jnp.int32 if np.issubdtype(v.dtype, np.integer) else jnp.float32)
    return out


def fit_one(dens, pot, acc, dj, R, meta, p, batch=None, maxiter=500, twopass=True):
    """One model (two passes by default, see the module docstring); returns the result dict as NumPy.
    batch: None = one vmap over every orbit (GPU), an integer = lax.map batches (CPU)."""
    params = {k: jnp.float32(v) for k, v in p.items()}
    nL, nP = meta["nLOS"], meta["nPM"]
    res = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter)
    res = jax.tree_util.tree_map(lambda a: np.asarray(a), res)
    if twopass:
        dj = dict(dj, v0_pm=jnp.asarray(np.stack([res["V"][0][nL:nL+nP], res["V"][0][nL+nP:]]), jnp.float32))
        res = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter)
        res = jax.tree_util.tree_map(lambda a: np.asarray(a), res)
    return res


def main(path, **kw):
    d, meta = load(path)
    p = dict(meta["truth_params"])
    for k in ("ML", "M_bh", "M_rem", "a_rem"):
        if k in kw:
            p[k] = float(kw[k])
    batch = parse_batch(kw.get("batch"))
    maxiter = int(kw.get("maxiter", 500))
    out_name = kw.get("out", Path(path).stem+f"_ML{p['ML']:.3g}_Mbh{p['M_bh']:.3g}")
    t0 = time.time()
    dens, pot, acc = make_cluster_potential(d["mge_L"], d["mge_S"], d["mge_P"], d["mge_Q"])
    R = makeRotationMatrix(0., meta["inclination_deg"], 0.).astype(jnp.float32)
    dj = to_jax(d)
    params = {k: jnp.float32(v) for k, v in p.items()}
    print(f"{jax.default_backend()}: {meta['n_orb']} orbits x {meta['n_real']}, batch {batch or 'all'}, "
          f"ADMM {maxiter} it; params {p}; potential built in "
          f"{time.time()-t0:.1f} s", flush=True)
    t1 = time.time()
    res = build_model_cluster_pm(dens, pot, acc, params, dj, R, meta["nLOS"], meta["nPM"],
                                 n_orb_batch=batch, nnls_maxiter=maxiter)
    res = jax.tree_util.tree_map(lambda a: np.asarray(a), res)
    if int(kw.get("twopass", 0)):
        nL, nP = meta["nLOS"], meta["nPM"]
        chi2_1 = {k: float(v[0]) for k, v in res["chi2"].items()}
        print("pass 1 chi2:", json.dumps({k: round(v, 1) for k, v in chi2_1.items()}), flush=True)
        dj["v0_pm"] = jnp.asarray(np.stack([res["V"][0][nL:nL+nP], res["V"][0][nL+nP:]]), jnp.float32)
        res = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter)
        res = jax.tree_util.tree_map(lambda a: np.asarray(a), res)
    t2 = time.time()
    chi2 = {k: float(v[0]) for k, v in res["chi2"].items()}
    nrow = dict(rzphi=len(res["density_3d"]), xy=meta["nPM"])
    print(f"done in {t2-t1:.0f} s (incl. compilation); valid orbits {float(res['valid_fraction']):.4f}; "
          f"peak RSS {watchdog.peak:.2f} GB")
    print("chi2 (bootstrap 0):", json.dumps({k: round(v, 1) for k, v in chi2.items()}))
    kin = sum(v for k, v in chi2.items() if k.startswith("h") and not k.startswith("h1_pm"))
    print(f"chi2 kinematics (no PM h1) {kin:.1f}; 3-D {chi2['rzphi']:.1f} / {nrow['rzphi']} rings; "
          f"2-D {chi2['xy']:.1f} / {nrow['xy']} bins")
    (WS/"results"/"flat_mock").mkdir(parents=True, exist_ok=True)
    np.savez(WS/"results"/"flat_mock"/f"{out_name}.npz", weights=res["weights"][0], V=res["V"][0],
             sigma=res["sigma"][0], h1=res["h1"][0], h2=res["h2"][0], h3=res["h3"][0], h4=res["h4"][0],
             surface_density_pm=res["surface_density_pm"][0], surface_density_los=res["surface_density_los"][0],
             density_3d=res["density_3d"], dict_path=str(Path(path).resolve()), maxiter=maxiter,
             density_3d_model=res["density_3d_model"][0], sig_3d=res["sig_3d"], n_valid=res["n_valid"],
             T_circ=res["T_circ"], chi2=json.dumps(chi2),
             chi2_boot=json.dumps({k: v.tolist() for k, v in res["chi2"].items()}),
             params=json.dumps(p), meta=json.dumps(meta), seconds=t2-t1, peak_rss_gb=watchdog.peak)
    print("wrote", f"results/flat_mock/{out_name}.npz")


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], **kw)
