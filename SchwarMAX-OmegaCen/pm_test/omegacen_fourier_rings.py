#!/usr/bin/env python3
"""The Fourier-ring 3-D target at cluster scale: integrate_adaptive_barred_chunked_fourier_dopri5_pm on omega Cen.

The 12,000 DF orbits of the ibh20000 model (library_test/make_ics.py, importance weights), randomly oriented,
integrated in float32 with the omega Cen settings (rtol 1e-6, N_max 4000, chunk 100). Fourier block:
mmax = 0 (axisymmetric), log rings, nR_f = nZ_f = 20 over 0.001-50 pc in R and |z|, close_inner=True (the
innermost ring and slab run from 0). Proper motions and line of sight in the 238 HST bins, as in
omegacen_pm_maps.py.

Truth: the model's stellar density (truth_ibh20000_profiles.ecsv) integrated over the same (R, |z|) cells
(both signs of z), as a fraction of M_star(< 99 pc), the range the orbits were drawn from. The library's ring
masses (time fractions, weighted) must match within the library's half-split noise.

Usage: python omegacen_fourier_rings.py [ICS_FILE]  (an independent library: ics_seed7.npz)
Writes results/omegacen_fourier_rings[_<ics>].{json,npz} and figures/omegacen_fourier_rings[_<ics>].png.
"""
import json
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS/"library_test"))
sys.path.insert(0, str(HERE))
from integrates import _integrate_adaptive_chunked_fourier_dopri5_pm_vmap  # noqa: E402
from common import D_KPC, OD, _ecsv, load_ics, make_jax_potential  # noqa: E402
from omegacen_pm_maps import rotations  # noqa: E402

B = 400
NR = NZ = 20
LO, HI = 1e-3, 50.          # pc


def truth_cells():
    t = _ecsv(OD/"mocks"/"truth"/"truth_ibh20000_profiles.ecsv")
    r, rho = np.asarray(t["r_pc"], float), np.asarray(t["rho_star"], float)
    Mst = np.asarray(t["M_star_enc"], float)
    M99 = np.interp(99., r, Mst)
    e = np.exp(np.linspace(np.log(LO), np.log(HI), NR+1))
    e[0] = 0.                                                     # close_inner
    M = np.zeros((NZ, NR))
    for i in range(NR):
        R = np.geomspace(max(e[i], 1e-6), e[i+1], 200) if e[i] > 0 else np.geomspace(1e-6, e[1], 200)
        for j in range(NZ):
            z = np.geomspace(max(e[j], 1e-6), e[j+1], 200) if e[j] > 0 else np.geomspace(1e-6, e[1], 200)
            RR, ZZ = np.meshgrid(R, z)
            dens = np.exp(np.interp(np.log(np.hypot(RR, ZZ)), np.log(r), np.log(rho)))
            inner = np.trapezoid(dens*2*np.pi*RR, R, axis=1)
            M[j, i] = 2*np.trapezoid(inner, z)                     # +z and -z
    return M/M99, e


def main(ics="ics.npz"):
    acc, pot = make_jax_potential(jnp, jnp.float32)
    w0, T_orb, weight, _ = load_ics(ics)
    tag = "" if ics == "ics.npz" else "_"+Path(ics).stem
    n = len(w0)
    Rm = rotations(n)
    w0 = np.concatenate([np.einsum("kij,kj->ki", Rm, w0[:, :3]), np.einsum("kij,kj->ki", Rm, w0[:, 3:])], 1)
    image = np.load(OD/"maps"/"results"/"pm_bin_image.npy")
    nb = int(image.max())+1
    mp = jnp.asarray(np.concatenate([image.ravel(), [-1]]), jnp.int32)
    npb = jnp.asarray(np.bincount(image[image >= 0], minlength=nb), jnp.int32)
    h = 350.*D_KPC*1e3/206264.806*1e-3
    nseg = NR*NZ
    acc_r = np.zeros((2, nseg))
    t0 = time.time()
    for s0 in range(0, n, B):
        idx = np.arange(s0, min(s0+B, n))
        pad = np.concatenate([idx, np.full(B-len(idx), idx[-1])])
        out = _integrate_adaptive_chunked_fourier_dopri5_pm_vmap(
            jnp.asarray(w0[pad], jnp.float32), acc, pot, 4000, jnp.asarray(50*T_orb[pad], jnp.float32),
            jnp.asarray(T_orb[pad]/100, jnp.float32), 0.0, 1e-14, 1e-6, 1e-14, 3e-3,
            nb, mp, npb, jnp.asarray([[0, 0.1], [-0.1, 0.1], [-np.pi, np.pi]], jnp.float32),
            jnp.asarray([[-h, h], [-h, h]], jnp.float32), jnp.array([10, 6, 6]), jnp.array([175, 175]), nseg,
            jnp.zeros(nb), jnp.full(nb, 20.), jnp.eye(3, dtype=jnp.float32), 100,
            0, NR, NZ, True, True, LO*1e-3, HI*1e-3, LO*1e-3, HI*1e-3, None, None, True, 4,
            nb, mp, npb, jnp.zeros((2, nb)), jnp.full((2, nb), 20.), True)
        ring = np.asarray(out[0], np.float64)[:len(idx)]
        for par in (0, 1):
            m = (idx % 2) == par
            acc_r[par] += weight[idx][m]@ring[m]
        print(f"{idx[-1]+1}/{n} orbits, {time.time()-t0:.0f} s", flush=True)
    truth, e = truth_cells()
    lib = acc_r.sum(0).reshape(NZ, NR)
    noise = 0.5*np.abs(acc_r[0]-acc_r[1]).reshape(NZ, NR)
    prof_lib, prof_true = lib.sum(0), truth.sum(0)
    prof_noise = 0.5*np.abs((acc_r[0]-acc_r[1]).reshape(NZ, NR).sum(0))
    res = dict(seconds=time.time()-t0, total_lib=float(lib.sum()), total_true=float(truth.sum()),
               ring_R_edges_pc=e.tolist(), profile_lib=prof_lib.tolist(), profile_true=prof_true.tolist(),
               profile_ratio=(prof_lib/prof_true).tolist(), profile_noise_rel=(prof_noise/prof_true).tolist())
    big = truth > 1e-4*truth.max()
    z = (lib-truth)[big]/np.sqrt(noise[big]**2+(0.01*truth[big])**2)
    res["cells"] = dict(n=int(big.sum()), rms_z=float(np.sqrt(np.mean(z**2))), median_ratio=float(np.median(lib[big]/truth[big])))
    np.savez(WS/"results"/f"omegacen_fourier_rings{tag}.npz", lib=lib, truth=truth, edges=e, acc_r=acc_r)
    (WS/"results"/f"omegacen_fourier_rings{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"total mass fraction in the box: library {lib.sum():.4f}, model {truth.sum():.4f}")
    print("R ring [pc]        library/model   (library noise)")
    for i in range(NR):
        print(f"  {e[i]:8.4f}-{e[i+1]:8.4f}   {prof_lib[i]/prof_true[i]:.3f}   ({prof_noise[i]/prof_true[i]:.3f})")
    print(f"cells with > 1e-4 of the peak: {big.sum()}, median ratio {res['cells']['median_ratio']:.3f}, rms z {res['cells']['rms_z']:.2f}")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    Rc = np.sqrt(np.maximum(e[:-1], LO/3)*e[1:])
    ax.errorbar(Rc, prof_lib/prof_true, yerr=prof_noise/prof_true, fmt="o", color="#2a78d6", ms=5, label="library / model")
    ax.axhline(1, color="#8d8c87", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("ring R [pc] (log rings, innermost from 0)")
    ax.set_ylabel("mass in ring: library / model")
    ax.set_title("Fourier 3-D target at cluster scale (mmax = 0, float32)", loc="left", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(WS/"figures"/f"omegacen_fourier_rings{tag}.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ics.npz")
