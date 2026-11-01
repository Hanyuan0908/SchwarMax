"""Shared setup of the discrete-star tests: the flattened mock, SchwarMAX in float32 (CPU or GPU).

Importing this module starts flat_mock/run_model.py's memory guard (MEM_LIMIT_GB, default 6).
fit_star(...) = run_model.fit_one's two passes, with the second pass on build_model_cluster_pm_star, so the GH fit
and the star kernels come from the SAME integration (pass 1, plain, only sets v0_pm to the model's mean PM).
Large arrays (per-orbit star kernels) go to SCRATCH (env DISCRETE_SCRATCH; default: outside Dropbox), summaries
to results/discrete_test/.
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(WS/"flat_mock"))
sys.path.insert(0, str(HERE))
from run_model import watchdog, to_jax, parse_batch, load, make_cluster_potential, makeRotationMatrix  # noqa: E402,F401
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from model_cluster import (build_model_cluster_pm, build_model_cluster_pm_star,  # noqa: E402
                           build_model_cluster_pm_star_sym, sample_cluster_ic_tail)
import star_data  # noqa: E402,F401

DATA = WS/"data"/"mocks_flat"
RESULTS = WS/"results"/"discrete_test"
SCRATCH = Path(os.environ.get("DISCRETE_SCRATCH", str(Path.home()/"schwarmax_scratch"/"discrete_test")))


def setup(dict_name, **override):
    """dict_data (NumPy), meta, potential callables, rotation matrix, JAX dict, params (truth + overrides)."""
    d, meta = load(DATA/dict_name)
    p = dict(meta["truth_params"])
    p.update({k: float(v) for k, v in override.items()})
    dens, pot, acc = make_cluster_potential(d["mge_L"], d["mge_S"], d["mge_P"], d["mge_Q"])
    R = makeRotationMatrix(0., meta["inclination_deg"], 0.).astype(jnp.float32)
    return d, meta, dens, pot, acc, R, to_jax(d), p


def fit_star(dens, pot, acc, dj, R, meta, p, star, star_fh=(0.1,), star_hmin=1e-6, star_block=50, batch=None,
             maxiter=500, return_design=False):
    """Two passes (see the module docstring); returns the star builder's result as NumPy."""
    params = {k: jnp.float32(v) for k, v in p.items()}
    nL, nP = meta["nLOS"], meta["nPM"]
    r1 = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter)
    V = np.asarray(r1["V"][0])
    dj2 = dict(dj, v0_pm=jnp.asarray(np.stack([V[nL:nL+nP], V[nL+nP:]]), jnp.float32))
    del r1
    sd = {k: jnp.asarray(v) for k, v in star.items()}
    res = build_model_cluster_pm_star(dens, pot, acc, params, dj2, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter,
                                      star_data=sd, star_fh=tuple(star_fh), star_hmin=star_hmin, star_block=star_block,
                                      return_design=return_design)
    return jax.tree_util.tree_map(lambda a: np.asarray(a), res)


def fit_star_sym(dens, pot, acc, dj, R, meta, p, star, n_tail=500, tail_seed=20261028, star_fh=(0.1,),
                 star_hmin=1e-6, star_block=50, batch=None, maxiter=500, return_design=False, tail_f=(0.3, 0.9)):
    """fit_star with build_model_cluster_pm_star_sym in the second pass: 4 images per sample, twin columns and
    n_tail extra orbits from sample_cluster_ic_tail(seed=tail_seed) (n_tail = 0: none)."""
    params = {k: jnp.float32(v) for k, v in p.items()}
    nL, nP = meta["nLOS"], meta["nPM"]
    r1 = build_model_cluster_pm(dens, pot, acc, params, dj, R, nL, nP, n_orb_batch=batch, nnls_maxiter=maxiter)
    V = np.asarray(r1["V"][0])
    dj2 = dict(dj, v0_pm=jnp.asarray(np.stack([V[nL:nL+nP], V[nL+nP:]]), jnp.float32))
    del r1
    if n_tail:
        pos, nrm, u = sample_cluster_ic_tail(n_tail, n_real=dj["ic_normal"].shape[1], seed=tail_seed)
        dj2.update(tail_pos=jnp.asarray(pos, jnp.float32), tail_normal=jnp.asarray(nrm, jnp.float32),
                   tail_u=jnp.asarray(u, jnp.float32))
    sd = {k: jnp.asarray(v) for k, v in star.items()}
    res = build_model_cluster_pm_star_sym(dens, pot, acc, params, dj2, R, nL, nP, n_orb_batch=batch,
                                          nnls_maxiter=maxiter, star_data=sd, star_fh=tuple(star_fh),
                                          star_hmin=star_hmin, star_block=star_block, return_design=return_design,
                                          tail_f=tuple(tail_f))
    return jax.tree_util.tree_map(lambda a: np.asarray(a), res)


def mge_sigma_at(d, meta, X, Y):
    """The dict's deprojected MGE projected back onto the sky at (X, Y) [kpc]: light per pc^2."""
    inc = np.radians(meta["inclination_deg"])
    qp = np.sqrt(d["mge_Q"]**2*np.sin(inc)**2+np.cos(inc)**2)
    return sum(l/(2*np.pi*s**2*q)*np.exp(-0.5*(X**2+(Y/q)**2)/s**2)
               for l, s, q in zip(d["mge_L"], d["mge_S"], qp))/1e6


def pm_bin_of(d, X, Y):
    """PM Voronoi bin of sky positions (X, Y) [kpc] (-1 outside)."""
    nx, ny = (int(v) for v in d["nX_nY"])
    (x0, x1), (y0, y1) = d["XY_minmax"]
    ix = np.clip(((X-x0)/(x1-x0)*nx).astype(int), 0, nx-1)
    iy = np.clip(((Y-y0)/(y1-y0)*ny).astype(int), 0, ny-1)
    return np.asarray(d["pm_bin_mapping"])[iy*nx+ix]
