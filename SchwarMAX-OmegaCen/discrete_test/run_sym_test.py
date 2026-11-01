#!/usr/bin/env python3
"""One library for the symmetry-copy smoothness test (analyse_sym.py): run_star_test.py with
common.fit_star_sym, i.e. build_model_cluster_pm_star_sym: the dict's orbits plus n_tail tail orbits, each with
its counter-rotating twin column, star kernels from the 4 images per sample (flip axis kept separate, so the
analysis can also rebuild the 2-image, no-twin, no-tail library from the same run).
Saves SCRATCH/<tag>.npz (weights, star_a, star_m, col_twin, col_tail, the design) and results/discrete_test/<tag>.json.
Usage (astro312): python run_sym_test.py DICT [ML= M_bh= ..] [n_tail=500] [tail_seed=20261028] [fh=0.1] [xi=0,3]
                  [batch=128] [block=50] [n_main=N (first N dict orbits only; smoke tests)] [tag=NAME]
"""
import json
import sys
import time

import numpy as np

from common import RESULTS, SCRATCH, setup, fit_star_sym, watchdog, parse_batch
import star_data


def main(dict_name, **kw):
    over = {k: kw[k] for k in ("ML", "M_bh", "M_rem", "a_rem") if k in kw}
    fh = tuple(float(x) for x in kw.get("fh", "0.1").split(","))
    xi = tuple(float(x) for x in kw.get("xi", "0,3").split(","))
    batch = parse_batch(kw.get("batch"))
    block = int(kw.get("block", 50))
    n_tail = int(kw.get("n_tail", 500))
    tail_seed = int(kw.get("tail_seed", 20261028))
    d, meta, dens, pot, acc, R, dj, p = setup(dict_name, **over)
    if "n_main" in kw:
        n = int(kw["n_main"])
        dj = dict(dj, w0_pos=dj["w0_pos"][:n], ic_normal=dj["ic_normal"][:n])
    tag = kw.get("tag", f"{dict_name[:-4]}_Mbh{p['M_bh']:.3g}_sym")
    st = star_data.load()
    t0 = time.time()
    res = fit_star_sym(dens, pot, acc, dj, R, meta, p, star_data.kernel_inputs(st, xi), n_tail=n_tail,
                       tail_seed=tail_seed, star_fh=fh, star_block=block, batch=batch, return_design=True)
    wall = time.time()-t0
    chi2 = {k: float(v[0]) for k, v in res["chi2"].items()}
    chi2_kin = sum(v for k, v in chi2.items() if k.startswith("h") and not (k.startswith("h1_pm")))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    keep = ("weights", "star_a", "star_m", "A_Rzphi", "A_xy", "A_h1", "A_h2", "A_h3", "A_h4", "gamma_kin",
            "y_Rzphi_n", "sig_Rzphi_n", "y_xy_n", "sig_xy_n", "y_h", "e_h", "n_valid", "T_circ", "w0")
    np.savez(SCRATCH/f"{tag}.npz", **{k: np.asarray(res[k], np.float32) for k in keep},
             col_twin=np.asarray(res["col_twin"], np.int8), col_tail=np.asarray(res["col_tail"], np.int8),
             mean_mass_per_orb=float(res["mean_mass_per_orb"]), fh=np.array(fh), xi=np.array(xi),
             params=json.dumps(p), dict_name=dict_name, n_tail=n_tail, tail_seed=tail_seed)
    n_col = int(np.asarray(res["col_twin"]).size)
    summ = dict(tag=tag, dict=dict_name, params=p, fh=fh, xi=xi, block=block, batch=batch, n_tail=n_tail,
                tail_seed=tail_seed, n_col=n_col, wall_s=wall, peak_rss_gb=watchdog.peak,
                n_star=int(st["v"].shape[0]), valid_fraction=float(res["valid_fraction"]), chi2=chi2,
                chi2_kin=chi2_kin, scratch=str(SCRATCH/f"{tag}.npz"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/f"{tag}.json").write_text(json.dumps(summ, indent=1))
    print(f"{tag}: {n_col} columns, {wall:.0f} s, peak RSS {watchdog.peak:.2f} GB, valid "
          f"{summ['valid_fraction']:.4f}, chi2_kin {chi2_kin:.1f}; saved {SCRATCH/f'{tag}.npz'}", flush=True)


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[2:])
    main(sys.argv[1], **a)
