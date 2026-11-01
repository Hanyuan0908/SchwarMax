#!/usr/bin/env python3
"""Summary of results/discrete_test/aic_sym.json (analyse_aic.py) over IC seeds and M_bh.

Per seed, Delta AIC = AIC(M_bh) - AIC(2e4) of the SAME seed (paired libraries: same dict ICs and tail seed), for
  AIC_c   chi2_kin - 2 ln L_c + 2 (m_eff_kin + m_eff_star)    (orbit-sampling bias corrected)
  AIC     the same with the raw ln L
  AIC_GH  chi2_kin + 2 m_eff_kin of the GH-only fit
then the mean and scatter over seeds; the scatter of the truth's AIC between seeds; and per library the AIC
difference between lambda 100 and lambda 1 (which lambda the AIC prefers).
Usage: python summarise_aic.py [xi=0]
"""
import json
import sys

import numpy as np

from common import RESULTS


def main(xi=0):
    d = json.loads((RESULTS/"aic_sym.json").read_text())
    tags = {(1e4 if "mbh1e4" in t else 3e4 if "mbh3e4" in t else 0.0 if "mbh0" in t else 2e4, t.rsplit("_s", 1)[1]): t
            for t in d}
    seeds = sorted({s for _, s in tags})
    lams = sorted({float(k.split("_")[0][3:]) for v in d.values() for k in v})

    def val(m, s, lam, kind):
        t = tags.get((m, s))
        r = d.get(t, {}).get(f"lam{lam:g}_xi{xi}") if t else None
        if r is None or not np.isfinite(r["AIC_c"]):
            return np.nan
        if kind == "AIC_c":
            return r["AIC_c"]
        if kind == "AIC":
            return r["chi2_kin"] - 2*r["lnL"] + 2*(r["m_eff_kin"] + r["m_eff_star"])
        return r["gh_only"]["AIC"]

    for lam in lams:
        print(f"\nlambda {lam:g}:")
        for kind in ("AIC_c", "AIC", "AIC_GH"):
            tru = np.array([val(2e4, s, lam, kind) for s in seeds])
            print(f"  {kind}: truth scatter between seeds (std) {np.nanstd(tru, ddof=1):.1f}  "
                  f"[{', '.join(f's{s} {x - np.nanmean(tru):+.1f}' for s, x in zip(seeds, tru))}]")
            for m in (0.0, 1e4, 3e4):
                dd = np.array([val(m, s, lam, kind) - val(2e4, s, lam, kind) for s in seeds])
                ok = np.isfinite(dd)
                if ok.sum() == 0:
                    continue
                sc = f", scatter {np.std(dd[ok], ddof=1):.1f}, mean/err {np.mean(dd[ok])/(np.std(dd[ok], ddof=1)/np.sqrt(ok.sum())):+.1f}" \
                    if ok.sum() > 1 else ""
                print(f"    M_bh {m:g} - 2e4: mean {np.mean(dd[ok]):+.1f} over {ok.sum()} seeds{sc}  "
                      f"[{', '.join(f's{s} {x:+.1f}' for s, x in zip(seeds, dd) if np.isfinite(x))}]")
    if len(lams) > 1:
        print(f"\nAIC(lambda {lams[1]:g}) - AIC(lambda {lams[0]:g}) per library (negative: the larger lambda is preferred):")
        for kind in ("AIC_c", "AIC", "AIC_GH"):
            vals = [(f"{m:g}/s{s}", val(m, s, lams[1], kind) - val(m, s, lams[0], kind)) for (m, s) in sorted(tags)]
            v = np.array([x for _, x in vals])
            print(f"  {kind}: mean {np.nanmean(v):+.1f}, range {np.nanmin(v):+.1f} .. {np.nanmax(v):+.1f}  "
                  f"[{', '.join(f'{k} {x:+.0f}' for k, x in vals if np.isfinite(x))}]")
    me = {k: np.array([r[k] for v in d.values() for kk, r in v.items() if kk.startswith(f"lam{lam:g}_") and np.isfinite(r[k])])
          for lam in lams for k in ("m_eff_kin", "m_eff_star")}
    for lam in lams:
        a = [r for v in d.values() for kk, r in v.items() if kk == f"lam{lam:g}_xi{xi}" and np.isfinite(r["AIC_c"])]
        print(f"lambda {lam:g}: m_eff_kin {np.mean([r['m_eff_kin'] for r in a]):.1f} (range "
              f"{min(r['m_eff_kin'] for r in a):.1f}-{max(r['m_eff_kin'] for r in a):.1f}), m_eff_star "
              f"{np.mean([r['m_eff_star'] for r in a]):.1f} ({min(r['m_eff_star'] for r in a):.1f}-"
              f"{max(r['m_eff_star'] for r in a):.1f}), bias {np.mean([r['bias'] for r in a]):.1f} "
              f"({min(r['bias'] for r in a):.1f}-{max(r['bias'] for r in a):.1f})")
    del me


if __name__ == "__main__":
    main(**{k: int(v) for k, v in (x.split("=", 1) for x in sys.argv[1:])})
