#!/usr/bin/env python3
"""Initial conditions for the orbit-library test: orbits drawn from the omega Cen DF with a 2e4 Msun BH.

The library is a weighted sample of the `ibh20000` DF model (the potential of integrator_test/reference.npz).
Radii are drawn by defensive importance sampling: half from the model's mass profile dM/dln r, half
log-uniform in 0.001-99 pc, so the BH sphere of influence is well populated. Each orbit's weight is
p(ln r)/q(ln r), so the weighted, time-averaged library reproduces the DF (in expectation). The position
is (r, 0, 0) and the velocity is drawn from the DF there (exact rejection sampling); the orientation does
not matter, as the projection applies random rotations.

Needs python_script/ocen_dynamics (and the ocen_dm DF code it uses). Units: pc, km/s, Msun.
Writes data/library_test/ics.npz with ic (N, 6), weight (N,), E, T_circ (pc/(km/s)), kind.

Usage: OMP_NUM_THREADS=4 python make_ics.py [N [SEED [OUT_NAME]]]   (an independent realisation: another SEED
       and OUT_NAME, e.g. 12000 7 ics_seed7.npz)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OD = Path(os.environ.get("OCEN_DYNAMICS", HERE.parents[2]/"ocen_dynamics"))
sys.path.insert(0, str(OD/"mocks"))
from make_mocks import MODELS, Sampler, build_df_model, config_for  # noqa: E402

OUT = HERE.parent/"data"/"library_test"
R_LO, R_HI = 1e-3, 99.


def main(n=12000, seed=20261022, out_name="ics.npz"):
    rng = np.random.default_rng(seed)
    model = build_df_model(config_for(MODELS["ibh20000"]))
    sm = Sampler(model)
    lr = sm.lr                                        # ln r grid to 99 pc
    p = np.exp(3*lr+sm.lrho)                          # dM/dln r (unnormalised)
    in_rng = (lr >= np.log(R_LO)) & (lr <= np.log(R_HI))
    p = np.where(in_rng, p, 0.)
    cdf = np.concatenate(([0.], np.cumsum(0.5*(p[1:]+p[:-1])*np.diff(lr))))
    p_norm = p/cdf[-1]
    cdf /= cdf[-1]
    half = n//2
    lr_mass = np.interp(rng.random(half), cdf, lr)
    lr_flat = rng.uniform(np.log(R_LO), np.log(R_HI), n-half)
    lnr = np.concatenate((lr_mass, lr_flat))
    q = 0.5*np.interp(lnr, lr, p_norm)+0.5/np.log(R_HI/R_LO)
    w = np.interp(lnr, lr, p_norm)/q
    w /= w.sum()
    r = np.exp(lnr)
    v = sm.velocity(r, 0*r, rng)
    ic = np.column_stack((r, 0*r, 0*r, v))
    pot = model.potential
    E = pot.potential(ic[:, :3])+0.5*np.sum(v**2, 1)
    T = pot.Tcirc(E)
    kind = np.array(["mass"]*half+["loguniform"]*(n-half))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT/out_name, ic=ic, weight=w, E=E, T_circ=T, kind=kind, seed=seed, model="ibh20000",
             D_kpc=MODELS["ibh20000"]["D"])
    print(f"{n} orbits: r from {r.min():.1e} to {r.max():.1f} pc; T_circ(E) {T.min():.2e}-{T.max():.2e} pc/(km/s); "
          f"effective sample size {1/np.sum(w**2):.0f}; weight inside 0.1 pc {w[r < 0.1].sum():.2e} "
          f"from {np.sum(r < 0.1)} orbits")


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]) if len(a) > 1 else 12000, int(a[2]) if len(a) > 2 else 20261022, a[3] if len(a) > 3 else "ics.npz")
