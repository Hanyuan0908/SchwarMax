#!/usr/bin/env python3
"""chi2 of the flattened mock along M/L and M_bh (one process, one compilation; two passes per model).

Grid: M/L x truth in ML_FACTORS at the true M_bh, and M_bh in MBH at the true M/L; remnants and inclination at
the truth. The same IC positions and standard normals for every model (the library rescales with the potential).
Usage (astro312): python scan.py DICT_NPZ [batch=..|all] [maxiter=..] [grid=full|mbh]   (mbh: M_bh = 0 and the truth
only; batch and maxiter as run_model.py: all orbits at once on a GPU, 128 per batch on a CPU; 500 ADMM iterations)
Writes results/flat_mock/scan_<dict>[_<grid>].json.
"""
import json
import sys
import time
from pathlib import Path

import run_model as rm
from run_model import fit_one, load, make_cluster_potential, makeRotationMatrix, parse_batch, to_jax, jnp, np

ML_FACTORS = (0.85, 0.92, 1.0, 1.08, 1.15)
MBH = (0.0, 1e4, 2e4, 4e4)


def main(path, batch=None, which="full", maxiter=500):
    d, meta = load(path)
    dens, pot, acc = make_cluster_potential(d["mge_L"], d["mge_S"], d["mge_P"], d["mge_Q"])
    R = makeRotationMatrix(0., meta["inclination_deg"], 0.).astype(jnp.float32)
    dj = to_jax(d)
    tp = meta["truth_params"]
    grid = [dict(tp, ML=tp["ML"]*f) for f in ML_FACTORS]+[dict(tp, M_bh=m) for m in MBH if m != tp["M_bh"]]
    if which == "mbh":
        grid = [dict(tp), dict(tp, M_bh=0.0)]
    out = []
    t0 = time.time()
    for p in grid:
        res = fit_one(dens, pot, acc, dj, R, meta, p, batch=batch, maxiter=maxiter)
        c = {k: float(v[0]) for k, v in res["chi2"].items()}
        kin = sum(v for k, v in c.items() if k.startswith("h") and not k.startswith("h1_pm"))
        row = dict(params=p, chi2=c, chi2_kin=kin, chi2_total=kin+c["xy"]+c["rzphi"],
                   chi2_boot_kin=[float(sum(res["chi2"][k][b] for k in res["chi2"] if k.startswith("h") and not k.startswith("h1_pm")))
                                  for b in range(len(res["chi2"]["xy"]))],
                   valid=float(res["valid_fraction"]))
        out.append(row)
        print(f"ML {p['ML']/tp['ML']:.2f}x  M_bh {p['M_bh']:7.0f}: chi2 kin {kin:8.1f}  2-D {c['xy']:6.1f}  3-D {c['rzphi']:7.1f}"
              f"  total {row['chi2_total']:8.1f}  valid {row['valid']:.4f}  ({time.time()-t0:.0f} s, peak {rm.watchdog.peak:.2f} GB)",
              flush=True)
    suffix = "" if which == "full" else f"_{which}"
    (rm.WS/"results"/"flat_mock"/f"scan_{Path(path).stem}{suffix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], parse_batch(kw.get("batch")), kw.get("grid", "full"), int(kw.get("maxiter", 500)))
