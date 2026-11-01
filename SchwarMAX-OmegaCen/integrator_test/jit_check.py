#!/usr/bin/env python3
"""Check that the new Dormand-Prince integrators are fully jittable, the way the builders call them.

1. Builder call pattern: the module-level vmaps _integrate_adaptive_batch_chunked[_fourier]_dopri5_vmap with
   positional arguments over (n_particles, n_realizations, 6) initial conditions (as build_model_acc_fourier
   does with the BS2(3) vmaps). Their outputs are checked against the BS2(3) wrappers on the same inputs.
2. No retracing: a counter in acc_fn increments only while JAX traces; calls that change only non-static values
   (rtol, T_total, dt_init, Omega) must not trace again.
3. No host round-trips: the jaxpr must contain no callback primitives.
4. Precision: run with --x64 (float64) and without (float32; the regression gate's mode).

Usage: python jit_check.py [--x64]
"""
import sys

import jax
X64 = "--x64" in sys.argv
jax.config.update("jax_enable_x64", X64)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # the package (not compare_dopri5_package:
from constants import KMS_TO_KPCGYR  # noqa: E402                # importing it would switch x64 on)
from potentials import NFW_potential, NFW_acceleration, MiyamotoNagai_potential  # noqa: E402
from utils import logMenc_logc_to_logM_logRs  # noqa: E402
from integrates import (_integrate_adaptive_batch_chunked_dopri5_vmap, _integrate_adaptive_batch_chunked_vmap,  # noqa: E402
                        _integrate_adaptive_batch_chunked_fourier_dopri5_vmap, _integrate_adaptive_batch_chunked_fourier_vmap)
from utils import makeRotationMatrix  # noqa: E402

# the rotating-bar test potential of compare_dopri5_package.py, defined here in the precision chosen above
logM_h, logRs_h = logMenc_logc_to_logM_logRs(10.8, 1.0, r_enc=10.0, Delta=200., rho_crit=277.54)
HALO = dict(logM=logM_h, Rs=10**logRs_h, a=1., b=1., c=1., x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
DISC = dict(logM_disc=10.7, Rs_disc=3.0, Hs_disc=0.3, x_origin=0., y_origin=0., z_origin=0., dirx=0., diry=0., dirz=1.)
VB, RC, QY, QZ, OMEGA = 100.*KMS_TO_KPCGYR, 1.0, 0.7, 0.6, 40.0


def _phi_db(x, y, z):
    return MiyamotoNagai_potential(x, y, z, DISC)+0.5*VB**2*jnp.log(RC**2+x**2+(y/QY)**2+(z/QZ)**2)


_grad_db = jax.grad(lambda q: _phi_db(q[0], q[1], q[2]))


class C:      # namespace standing in for the module
    OMEGA_A = OMEGA

    @staticmethod
    def pot_A(x, y, z):
        return NFW_potential(x, y, z, HALO)+_phi_db(x, y, z)

    @staticmethod
    def acc_A(x, y, z):
        a = NFW_acceleration(x, y, z, HALO)-_grad_db(jnp.array([x, y, z]))
        return a[0], a[1], a[2]

    @staticmethod
    def ics_A(n, seed=3):
        rng = np.random.default_rng(seed)
        R = np.clip(rng.exponential(3.0, n), 0.5, 9.0)
        phi = rng.uniform(0, 2*np.pi, n)
        z = np.clip(rng.normal(0, 0.3, n), -1, 1)
        vc = np.sqrt(R*np.abs(np.array([float(C.acc_A(Ri, 0., 0.)[0]) for Ri in R])))
        vt = vc*rng.uniform(0.7, 1.0, n)+rng.normal(0, 30, n)*KMS_TO_KPCGYR
        vr = rng.normal(0, 40, n)*KMS_TO_KPCGYR
        vz = rng.normal(0, 25, n)*KMS_TO_KPCGYR
        return jnp.asarray(np.column_stack((R*np.cos(phi), R*np.sin(phi), z, vr*np.cos(phi)-vt*np.sin(phi),
                                            vr*np.sin(phi)+vt*np.cos(phi), vz)))


TRACES = {"n": 0}


def acc_fn(x, y, z):
    TRACES["n"] += 1          # Python side effect: runs only while tracing
    return C.acc_A(x, y, z)


def pot_fn(x, y, z):
    return C.pot_A(x, y, z)


def args_common(nV=1600):
    return dict(num_Vbin=nV, bin_mapping=jnp.arange(nV, dtype=jnp.int32), num_per_bin=jnp.ones(nV, dtype=jnp.int32),
                Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]), XY_minmax=jnp.array([[-10., 10.], [-10., 10.]]),
                nRzphi=jnp.array([10, 6, 6]), nXY=jnp.array([40, 40]), v0=jnp.zeros(nV), s=jnp.ones(nV)*150.,
                rot=makeRotationMatrix(25., 65., 45.))


def call(vmap_fn, w0, T_total, dt_init, rtol, N, fourier, new, Omega=C.OMEGA_A):
    a = args_common()
    pos = [w0, acc_fn, pot_fn, N, T_total, dt_init, Omega, 1e-7, rtol, 1e-5, 0.3,
           a["num_Vbin"], a["bin_mapping"], a["num_per_bin"], a["Rzphi_minmax"], a["XY_minmax"],
           a["nRzphi"], a["nXY"], 420 if fourier else 360, a["v0"], a["s"], a["rot"], 100]
    if fourier:
        pos += [6, 10, 6, True, True, 0.1, 10.0, 0.05, 3.0, None, None, False]
    if new:
        pos += [4]
    return vmap_fn(*pos)


def main():
    print("devices:", jax.devices(), "| x64:", X64)
    rng = np.random.default_rng(0)
    w0 = np.asarray(C.ics_A(16))                                    # 16 particles
    w0 = jnp.asarray(np.stack([w0, w0*(1+1e-3*rng.normal(size=w0.shape))], axis=1))   # 2 realisations each
    T_orb = jnp.full((16, 2), 0.2)
    ok = True
    for fourier in (False, True):
        name = "fourier" if fourier else "regular"
        new_vm = _integrate_adaptive_batch_chunked_fourier_dopri5_vmap if fourier else _integrate_adaptive_batch_chunked_dopri5_vmap
        old_vm = _integrate_adaptive_batch_chunked_fourier_vmap if fourier else _integrate_adaptive_batch_chunked_vmap
        TRACES["n"] = 0
        out1 = jax.block_until_ready(call(new_vm, w0, 50*T_orb, T_orb/100, 2e-5, 1800, fourier, True))
        n1 = TRACES["n"]
        out2 = jax.block_until_ready(call(new_vm, w0, 40*T_orb, T_orb/80, 3e-5, 1800, fourier, True, Omega=38.))
        n2 = TRACES["n"]
        finite = all(bool(jnp.all(jnp.isfinite(o))) for o in out1)
        old = jax.block_until_ready(call(old_vm, w0, 50*T_orb, T_orb/100, 1e-7, 30000 if not fourier else 30000, fourier, False))
        shapes_match = all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(out1, old))
        rel = {k: float(jnp.sum(jnp.abs(a-b))/jnp.sum(jnp.abs(b))) for k, a, b in
               zip(("3d", "xy", "h0", "h1", "h2", "h3", "h4"), out1[:7], old[:7])}
        jpr = jax.make_jaxpr(lambda w: call(new_vm, w, 50*T_orb, T_orb/100, 2e-5, 600, fourier, True))(w0)
        text = str(jpr)                                   # includes every nested (scan/while/cond) sub-jaxpr
        prims = {w for w in ("scan", "while", "cond") if w + "[" in text}
        callbacks = sorted({w for w in ("pure_callback", "io_callback", "callback", "host_callback") if w in text})
        print(f"{name}: traced on first call {n1 > 0} ({n1} acc_fn traces); retraced on second call with new rtol/T_total/"
              f"dt_init/Omega: {n2 > n1} | outputs finite {finite}, same shapes/dtypes as BS2(3) {shapes_match} "
              f"(dtype {out1[0].dtype}) | smoke test, 32 orbits, library vs BS2(3) rtol 1e-7 summed: "
              + " ".join(f"{k} {v:.1e}" for k, v in rel.items())
              + f" | callback primitives: {callbacks or 'none'} | scan/while present: {'scan' in prims or 'while' in prims}")
        ok &= (n1 > 0) and (n2 == n1) and finite and shapes_match and not callbacks
    print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
