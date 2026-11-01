#!/usr/bin/env python3
"""Cost of the proper-motion channels: integrate_adaptive_barred_chunked_dopri5 (line of sight only) against
integrate_adaptive_barred_chunked_dopri5_pm (line of sight + 2 proper-motion components), float32, the same
1,600 omega Cen orbits and settings as omegacen_pm_maps.py: 238 HST bins for every channel, and the
line of sight in the 181 MUSE bins (resampled onto the 4" grid) with the proper motions in the 238 HST bins. Wall time after
compilation, CPU. Usage: python time_pm.py"""
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent/"library_test"))
from integrates import _integrate_adaptive_chunked_dopri5_vmap, _integrate_adaptive_chunked_dopri5_pm_vmap  # noqa: E402
from common import D_KPC, OD, load_ics, make_jax_potential  # noqa: E402

acc, pot = make_jax_potential(jnp, jnp.float32)
w0, T, _, _ = load_ics()
idx = np.arange(0, 12000, 7)[:1600]
w0, T = jnp.asarray(w0[idx], jnp.float32), jnp.asarray(T[idx], jnp.float32)
image = np.load(OD/"maps"/"results"/"pm_bin_image.npy")
nb = int(image.max())+1
mp = jnp.asarray(np.concatenate([image.ravel(), [-1]]), jnp.int32)
npb = jnp.asarray(np.bincount(image[image >= 0], minlength=nb), jnp.int32)
h = 350.*D_KPC*1e3/206264.806*1e-3
args = (w0, acc, pot, 4000, 50*T, T/100, 0.0, 1e-14, 1e-6, 1e-14, 3e-3, nb, mp, npb,
        jnp.asarray([[0, 0.1], [-0.1, 0.1], [-np.pi, np.pi]], jnp.float32), jnp.asarray([[-h, h], [-h, h]], jnp.float32),
        jnp.array([10, 6, 6]), jnp.array([175, 175]), 360, jnp.zeros(nb), jnp.full(nb, 20.), jnp.eye(3), 100, 4)
extra = (nb, mp, npb, jnp.zeros((2, nb)), jnp.full((2, nb), 20.), True)
# separate schemes: line of sight in the 181 MUSE bins (6" pixels, resampled at the 4" pixel centres),
# proper motions in the 238 HST bins
los_img = np.load(OD/"maps"/"results"/"los_bin_image.npy")
c4 = -350.+4.*(np.arange(175)+0.5)
j6 = np.clip(np.floor((c4+350.)/6.).astype(int), 0, los_img.shape[0]-1)
los_on_4 = los_img[j6[:, None], j6[None, :]]
nl = int(los_img.max())+1
mp_los = jnp.asarray(np.concatenate([los_on_4.ravel(), [-1]]), jnp.int32)
npb_los = jnp.asarray(np.bincount(los_on_4[los_on_4 >= 0], minlength=nl), jnp.int32)
args_sep = args[:11]+(nl, mp_los, npb_los)+args[14:19]+(jnp.zeros(nl), jnp.full(nl, 20.))+args[21:]
for name, f, a in (("line of sight only", _integrate_adaptive_chunked_dopri5_vmap, args),
                   ("+ proper motions", _integrate_adaptive_chunked_dopri5_pm_vmap, args+extra),
                   ("+ PM, separate bins", _integrate_adaptive_chunked_dopri5_pm_vmap, args_sep+extra)):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(3):
        t0 = time.time()
        jax.block_until_ready(f(*a))
        ts.append(time.time()-t0)
    print(f"{name:20s}: {min(ts):.2f} s for {len(idx)} orbits x 4000 steps")
