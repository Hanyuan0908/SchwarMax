#!/usr/bin/env python3
"""One library of the flattened mock with the per-star kernels of the discrete sample (star_data.py), for the
smoothness test (analyse_star_test.py).

Two passes (common.fit_star): the GH fit as in the M_bh scan (the dict's maps, two passes, 500 ADMM iterations;
the GH bins still contain the central stars, which does not matter for this test), and in the second pass the
kernels a_jk, m_jk of all stars for every kernel width f_h and velocity smoothing xi at once, from the same
integration as the GH columns. Saves to SCRATCH/<tag>.npz: weights, star_a, star_m (float32), the design
(for the NNLS test), chi2; a summary to results/discrete_test/<tag>.json.
Usage (astro312): python run_star_test.py DICT [ML= M_bh= ..] [fh=0.05,0.1,0.2] [xi=0,3] [batch=128] [block=50]
                  [tag=NAME]
"""
import json
import sys
import time

import numpy as np

from common import RESULTS, SCRATCH, setup, fit_star, watchdog, parse_batch
import star_data


def main(dict_name, **kw):
    over = {k: kw[k] for k in ("ML", "M_bh", "M_rem", "a_rem") if k in kw}
    fh = tuple(float(x) for x in kw.get("fh", "0.05,0.1,0.2").split(","))
    xi = tuple(float(x) for x in kw.get("xi", "0,3").split(","))
    batch = parse_batch(kw.get("batch"))
    block = int(kw.get("block", 50))
    d, meta, dens, pot, acc, R, dj, p = setup(dict_name, **over)
    tag = kw.get("tag", f"{dict_name[:-4]}_Mbh{p['M_bh']:.3g}")
    st = star_data.load()
    t0 = time.time()
    res = fit_star(dens, pot, acc, dj, R, meta, p, star_data.kernel_inputs(st, xi), star_fh=fh, star_block=block,
                   batch=batch, return_design=True)
    wall = time.time()-t0
    chi2 = {k: float(v[0]) for k, v in res["chi2"].items()}
    nL, nP = meta["nLOS"], meta["nPM"]
    chi2_kin = sum(v for k, v in chi2.items() if k.startswith("h") and not (k.startswith("h1_pm")))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    keep = ("weights", "star_a", "star_m", "A_Rzphi", "A_xy", "A_h1", "A_h2", "A_h3", "A_h4", "gamma_kin",
            "y_Rzphi_n", "sig_Rzphi_n", "y_xy_n", "sig_xy_n", "y_h", "e_h", "n_valid", "T_circ")
    np.savez(SCRATCH/f"{tag}.npz", **{k: np.asarray(res[k], np.float32) for k in keep},
             mean_mass_per_orb=float(res["mean_mass_per_orb"]), fh=np.array(fh), xi=np.array(xi),
             params=json.dumps(p), dict_name=dict_name)
    summ = dict(tag=tag, dict=dict_name, params=p, fh=fh, xi=xi, block=block, batch=batch, wall_s=wall,
                peak_rss_gb=watchdog.peak, n_star=int(st["v"].shape[0]), valid_fraction=float(res["valid_fraction"]),
                chi2=chi2, chi2_kin=chi2_kin, nLOS=nL, nPM=nP, scratch=str(SCRATCH/f"{tag}.npz"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/f"{tag}.json").write_text(json.dumps(summ, indent=1))
    print(f"{tag}: {wall:.0f} s, peak RSS {watchdog.peak:.2f} GB, valid {summ['valid_fraction']:.4f}, "
          f"chi2_kin {chi2_kin:.1f}; saved {SCRATCH/f'{tag}.npz'}", flush=True)


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[2:])
    main(sys.argv[1], **a)
