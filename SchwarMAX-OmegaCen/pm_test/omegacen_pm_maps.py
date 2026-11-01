#!/usr/bin/env python3
"""End-to-end test of the proper-motion integrator on omega Cen (float32, the GPU path).

Library: the 12,000 orbits drawn from the ibh20000 DF (library_test/make_ics.py, importance weights),
each given a random orientation (the potential is spherical). Integrated with
integrates._integrate_adaptive_chunked_dopri5_pm_vmap in float32 with the omega Cen settings (rtol 1e-6,
N_max 4000, chunk 100, atol and dt_min 1e-14, dt_max 3e-3 Gyr, T_total = 50 T_circ(E)), line of sight
along z, both channels binned in the 238 HST proper-motion Voronoi bins (4" pixels, +-350", D = 5.36
kpc, -1 sentinel for samples off the grid). Base Gaussians: v0 = 0 and s = the noise-free model sigma of
each bin and component.

Truth: the noise-free GH maps of the same DF model in the same bins (ocen_dynamics/mocks/results/
gh_bins_ibh20000.ecsv: V, sigma, h3, h4 of v_R, v_T, v_LOS from ~12,000 model stars per bin). The library's
own Monte Carlo noise comes from splitting the orbits into two halves. The library's V and sigma are
the Gauss-Hermite reference-Gaussian values (ghmoments.h_to_V_sigma_GH), as fitted in the truth table.

Writes results/omegacen_pm_maps.json, results/omegacen_pm_maps.npz, figures/omegacen_pm_maps.png.
Usage: python omegacen_pm_maps.py [N_ORBITS (0 = all) [ICS_FILE in data/library_test]]
"""
import json
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS.parent))
sys.path.insert(0, str(WS/"library_test"))
from integrates import _integrate_adaptive_chunked_dopri5_pm_vmap  # noqa: E402
from common import D_KPC, OD, _ecsv, load_ics, make_jax_potential  # noqa: E402

B = 400
COMPS = ("vR", "vT", "vlos")


def rotations(n, seed=7):
    q = np.random.default_rng(seed).standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    a, b, c, d = q.T
    return np.stack([np.stack([a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], -1),
                     np.stack([2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)], -1),
                     np.stack([2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d], -1)], 1)


def h_to_V_sigma_GH(h1, h2, v0, s):                # ghmoments.h_to_V_sigma_GH in NumPy: the GH reference
    return v0+np.sqrt(2)*s*h1, s*(1+np.sqrt(2)*h2)    # Gaussian, as the truth table's least-squares GH fit


def moments(mass, h, s):
    """V, sigma (GH convention), h3, h4 per bin from summed mass (nb,) and summed sw_k (nb, 5)."""
    hn = 2*np.sqrt(np.pi)*s[:, None]*h/np.maximum(mass, 1e-300)[:, None]
    V, sig = h_to_V_sigma_GH(hn[:, 1], hn[:, 2], 0., s)
    return dict(V=V, sigma=sig, h3=hn[:, 3], h4=hn[:, 4], h0=hn[:, 0], hn=hn)


def main(n_lim=None, ics="ics.npz"):
    acc, pot = make_jax_potential(jnp, jnp.float32)
    w0, T_orb, weight, _ = load_ics(ics)
    tag = "" if ics == "ics.npz" else "_"+Path(ics).stem
    if n_lim:
        w0, T_orb, weight = w0[:n_lim], T_orb[:n_lim], weight[:n_lim]
    n = len(w0)
    Rm = rotations(n)
    w0 = np.concatenate([np.einsum("kij,kj->ki", Rm, w0[:, :3]), np.einsum("kij,kj->ki", Rm, w0[:, 3:])], 1)
    image = np.load(OD/"maps"/"results"/"pm_bin_image.npy")
    nX = nY = image.shape[0]
    nb = int(image.max())+1
    mapping = jnp.asarray(np.concatenate([image.ravel(), [-1]]), jnp.int32)
    num_per_bin = jnp.asarray(np.bincount(image[image >= 0], minlength=nb), jnp.int32)
    half = 350.*D_KPC*1e3/206264.806*1e-3                           # kpc
    XY = jnp.asarray([[-half, half], [-half, half]], jnp.float32)
    area = (2*half/nX)**2*1e6
    truth = _ecsv(OD/"mocks"/"results"/"gh_bins_ibh20000.ecsv")
    s_true = {c: np.asarray(truth[f"sigma_{c}"], float) for c in COMPS}
    v0 = jnp.zeros(nb, jnp.float32)
    s_los = jnp.asarray(s_true["vlos"], jnp.float32)
    v0_pm = jnp.zeros((2, nb), jnp.float32)
    s_pm = jnp.asarray(np.stack([s_true["vR"], s_true["vT"]]), jnp.float32)
    Rzphi = jnp.asarray([[0, 0.1], [-0.1, 0.1], [-np.pi, np.pi]], jnp.float32)
    acc_sum = {k: np.zeros((2,)+shape) for k, shape in (("m_los", (nb,)), ("h_los", (nb, 5)), ("m_pm", (nb,)), ("h_pm", (2, nb, 5)))}
    valid_all = np.zeros(n)
    t0 = time.time()
    for s0 in range(0, n, B):
        idx = np.arange(s0, min(s0+B, n))
        pad = np.concatenate([idx, np.full(B-len(idx), idx[-1])])
        out = _integrate_adaptive_chunked_dopri5_pm_vmap(
            jnp.asarray(w0[pad], jnp.float32), acc, pot, 4000, jnp.asarray(50*T_orb[pad], jnp.float32),
            jnp.asarray(T_orb[pad]/100, jnp.float32), 0.0, 1e-14, 1e-6, 1e-14, 3e-3,
            nb, mapping, num_per_bin, Rzphi, XY, jnp.array([10, 6, 6]), jnp.array([nX, nY]), 360,
            v0, s_los, jnp.eye(3, dtype=jnp.float32), 100, 4,
            nb, mapping, num_per_bin, v0_pm, s_pm, True)
        out = [np.asarray(o, np.float64)[:len(idx)] for o in out]
        sd, h0, h1, h2, h3, h4, valid = out[1], out[2], out[3], out[4], out[5], out[6], out[7]
        pm_sd, pm_h = out[10], out[11]
        valid_all[idx] = valid
        w = weight[idx]
        for par in (0, 1):
            m = (idx % 2) == par
            ww = w[m]
            acc_sum["m_los"][par] += ww@sd[m]*np.asarray(num_per_bin)*area
            acc_sum["h_los"][par] += np.einsum("k,kbn->bn", ww, np.stack([h0, h1, h2, h3, h4], -1)[m])
            acc_sum["m_pm"][par] += ww@pm_sd[m]*np.asarray(num_per_bin)*area
            acc_sum["h_pm"][par] += np.einsum("k,kcbn->cbn", ww, pm_h[m])
        print(f"{idx[-1]+1}/{n} orbits, {time.time()-t0:.0f} s", flush=True)
    res = dict(n_orbits=n, valid_fraction=float(valid_all.mean()), seconds=time.time()-t0)
    lib = {}
    for part, sl in (("all", slice(None)), ("even", 0), ("odd", 1)):
        g = (lambda a: a.sum(0)) if part == "all" else (lambda a, i=sl: a[i])
        lib[part] = {"vlos": moments(g(acc_sum["m_los"]), g(acc_sum["h_los"]), s_true["vlos"]),
                     "vR": moments(g(acc_sum["m_pm"]), g(acc_sum["h_pm"])[0], s_true["vR"]),
                     "vT": moments(g(acc_sum["m_pm"]), g(acc_sum["h_pm"])[1], s_true["vT"])}
    R_bin = np.asarray(truth["R"], float)
    store = dict(R=R_bin, **{f"{c}_s": s_true[c] for c in COMPS},
                 **{f"{c}_hn_{part}": lib[part][c]["hn"] for c in COMPS for part in lib})
    for c in COMPS:
        res[c] = {}
        for q in ("V", "sigma", "h3", "h4"):
            t_ = np.asarray(truth[f"{q}_{c}"], float)
            e_t = np.asarray(truth[f"e{q}_{c}"], float)
            L = lib["all"][c][q]
            noise = np.sqrt((0.5*(lib["even"][c][q]-lib["odd"][c][q]))**2+e_t**2)
            z = (L-t_)/noise
            res[c][q] = dict(rms_z=float(np.sqrt(np.mean(z**2))), max_abs_z=float(np.max(np.abs(z))), mean_diff=float(np.mean(L-t_)),
                             mean_diff_err=float(np.sqrt(np.mean(noise**2)/len(z))), median_noise=float(np.median(noise)))
            if q == "sigma":
                res[c][q]["median_ratio"] = float(np.median(L/t_))
            store[f"{c}_{q}_lib"], store[f"{c}_{q}_true"], store[f"{c}_{q}_noise"] = L, t_, noise
        res[c]["h0_median"] = float(np.median(lib["all"][c]["h0"]))
    print(json.dumps(res, indent=1))
    (WS/"results"/f"omegacen_pm_maps{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(WS/"results"/f"omegacen_pm_maps{tag}.npz", **store)


if __name__ == "__main__":
    a = sys.argv
    main((int(a[1]) or None) if len(a) > 1 else None, a[2] if len(a) > 2 else "ics.npz")
