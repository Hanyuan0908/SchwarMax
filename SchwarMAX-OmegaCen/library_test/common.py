"""Shared pieces of the orbit-library test: the potential, the observables and their accumulation.

NumPy only at import, so it can be used with jax_enable_x64 on (reference) or off (float32 library). The JAX
potential is built by `make_jax_potential(jnp, dtype)` after the caller has set the precision.

Potential: omega Cen DF model with a 2e4 Msun BH (data/integrator_test/reference.npz): tabulated stellar
potential (cubic Hermite in ln r), Plummer remnants, point-mass BH. Package units: kpc, Gyr, kpc/Gyr.

Observables of one library, accumulated from time samples (weight = orbit weight x dt/n_sub / t_final) with
N_IMG random rotations per sample (the same rotations for the same sample in every library), each split
into even/odd orbit index so the library's own Monte Carlo noise can be estimated:
  - PM Voronoi bins (238, maps/results/pm_bin_image.npy): mass, and per component (vR, vT) the sums
    S0, S1, S2 and G_n = sum w alpha(y) H_n(y), n = 0..4, about the base Gaussian (0, sigma_data);
  - MUSE LOS bins (181, los_bin_image.npy): the same for v_los;
  - central 15" zoom bins (30, mocks/results/zoom_bin_image.npy): the same for vR, vT;
  - a 3-D histogram in (ln R, mu_R, mu_T) inside 6" for the individual-star likelihood;
  - tail weights: |mu| above 2.0, 2.4, 2.68, 3.5 mas/yr in 0-1", 1-3", 3-5";
  - the projected mass in 40 log annuli, 0.1"-1000".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
PKG = WS.parent
OD = PKG.parent/"ocen_dynamics"
sys.path.insert(0, str(PKG))
from constants import G as G_KPC, KMS_TO_KPCGYR  # noqa: E402

DATA = WS/"data"/"library_test"
REF = np.load(WS/"data"/"integrator_test"/"reference.npz")
D_KPC = float(REF["D_kpc"])
PC_PER_ARCSEC = D_KPC*1e3/206264.806
KMS_PER_MASYR = 4.740470*D_KPC
SEED = 20261022
N_IMG = 2
N_SUB = 4

# ---------------------------------------------------------------- potential (as integrator_test/float32_check.py)
r_tab = REF["r_tab"]*1e-3
U0, HU = float(np.log(r_tab[0])), float(np.log(r_tab[1]/r_tab[0]))
P_np = REF["phi_star_tab"]*KMS_TO_KPCGYR**2
DP_np = REF["dphi_star_tab"]*KMS_TO_KPCGYR**2*1e3*r_tab
GM_REM, A_REM, GM_BH = G_KPC*float(REF["M_rem"]), float(REF["a_rem"])*1e-3, G_KPC*float(REF["M_bh"])
NT = len(r_tab)


def _herm(xp, r, P, DP, log, floor):
    s = (log(xp.maximum(r, floor))-U0)/HU
    i = xp.clip(xp.floor(s).astype(np.int32), 0, NT-2)
    t = xp.clip(s-i, 0., 1.)
    t2, t3 = t*t, t*t*t
    phi = (2*t3-3*t2+1)*P[i]+(t3-2*t2+t)*DP[i]*HU+(-2*t3+3*t2)*P[i+1]+(t3-t2)*DP[i+1]*HU
    dphi = ((6*t2-6*t)*P[i]+(3*t2-4*t+1)*DP[i]*HU+(-6*t2+6*t)*P[i+1]+(3*t2-2*t)*DP[i+1]*HU)/HU/r
    return phi, dphi


def make_jax_potential(jnp, dtype):
    """(acc_fn(x, y, z) -> (ax, ay, az), pot_fn(x, y, z)) in the given JAX dtype."""
    P_j, DP_j = jnp.asarray(P_np, dtype), jnp.asarray(DP_np, dtype)

    def acc(x, y, z):
        r = jnp.sqrt(x*x+y*y+z*z)+1e-30
        _, ds = _herm(jnp, r, P_j, DP_j, jnp.log, 1e-30)
        g = (ds+GM_REM*r/(r*r+A_REM**2)**1.5+GM_BH/(r*r))/r
        return -g*x, -g*y, -g*z

    def pot(x, y, z):
        r = jnp.sqrt(x*x+y*y+z*z)+1e-30
        ps, _ = _herm(jnp, r, P_j, DP_j, jnp.log, 1e-30)
        return ps-GM_REM/jnp.sqrt(r*r+A_REM**2)-GM_BH/r
    return acc, pot


def phi_np(x, y, z):
    r = np.sqrt(x*x+y*y+z*z)
    ps, _ = _herm(np, r, P_np, DP_np, np.log, 1e-300)
    return ps-GM_REM/np.sqrt(r*r+A_REM**2)-GM_BH/r


def energy_np(s):
    """Energy (package units) of states (..., 6), float64."""
    s = np.asarray(s, np.float64)
    return phi_np(s[..., 0], s[..., 1], s[..., 2])+0.5*np.sum(s[..., 3:]**2, -1)


def load_ics(name="ics.npz"):
    d = np.load(DATA/name)
    ic = d["ic"]
    w0 = np.column_stack((ic[:, :3]*1e-3, ic[:, 3:]*KMS_TO_KPCGYR))      # kpc, kpc/Gyr
    T_orb = d["T_circ"]*1e-3/KMS_TO_KPCGYR                                 # Gyr
    return w0, T_orb, d["weight"], d


# ---------------------------------------------------------------- observables
def _ecsv(path):
    from astropy.table import Table
    return Table.read(path)


class Observables:
    """Bin images, base Gaussians and accumulators for one library."""

    LNR = np.linspace(np.log(0.02), np.log(6.), 61)          # 60 ln R bins (arcsec) for the star term
    MU = np.linspace(-8., 8., 321)                            # 320 bins of 0.05 mas/yr
    ANN = ((0., 1.), (1., 3.), (3., 5.))
    THR = (2.0, 2.4, 2.68, 3.5)
    PROF = np.geomspace(0.1, 1000., 41)

    def __init__(self, seed=SEED):
        self.seed = seed
        self.sets = {}
        pm = _ecsv(OD/"maps"/"results"/"gh_bootstrap_pm.ecsv")
        los = _ecsv(OD/"maps"/"results"/"gh_bootstrap_los.ecsv")
        zoom = _ecsv(OD/"maps"/"results"/"gh_bootstrap_zoom.ecsv")
        self.tables = dict(pm=pm, los=los, zoom=zoom)
        self.sets["pm"] = dict(image=np.load(OD/"maps"/"results"/"pm_bin_image.npy"), half=350., pix=4.,
                               comps=dict(vR=np.asarray(pm["sigma_muR"]), vT=np.asarray(pm["sigma_muT"])))
        self.sets["los"] = dict(image=np.load(OD/"maps"/"results"/"los_bin_image.npy"), half=350., pix=6.,
                                comps=dict(vlos=np.asarray(los["sigma_vlos"])))
        self.sets["zoom"] = dict(image=np.load(OD/"mocks"/"results"/"zoom_bin_image.npy"), half=15., pix=0.5,
                                 comps=dict(vR=np.asarray(zoom["sigma_muR"]), vT=np.asarray(zoom["sigma_muT"])))
        for s in self.sets.values():
            s["nb"] = int(s["image"].max())+1
            s["mass"] = np.zeros(2*s["nb"])
            s["acc"] = {c: np.zeros((8, 2*s["nb"])) for c in s["comps"]}
        self.star = np.zeros((2, 60, 320, 320))
        self.tail = np.zeros((2, len(self.ANN), len(self.THR)+1))
        self.prof = np.zeros((2, 40))
        self.total = np.zeros(2)

    def add(self, states, weights, orbit_index):
        """states (n_orb, n_samp, 6) in kpc, kpc/Gyr; weights (n_orb, n_samp); orbit_index (n_orb,)."""
        n_orb, n_samp = weights.shape
        rots = np.empty((n_orb, n_samp, N_IMG, 4))
        for i, k in enumerate(orbit_index):                      # the same rotations in every library
            rots[i] = np.random.default_rng([self.seed, int(k)]).standard_normal((n_samp, N_IMG, 4))
        keep = weights > 0
        q = rots[keep]                                           # (m, N_IMG, 4)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        st = np.asarray(states[keep], np.float64)
        x, v = st[:, None, :3]*1e3, st[:, None, 3:]/KMS_TO_KPCGYR   # pc, km/s
        w = np.repeat((weights[keep]/N_IMG)[:, None], N_IMG, 1)
        par = np.repeat((np.asarray(orbit_index)[:, None] % 2*np.ones(n_samp, int))[keep][:, None], N_IMG, 1)
        a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        # rows of the rotation matrix of the unit quaternion (a, b, c, d)
        r0 = (a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c))
        r1 = (2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b))
        r2 = (2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d)
        X = (r0[0]*x[..., 0]+r0[1]*x[..., 1]+r0[2]*x[..., 2])/PC_PER_ARCSEC
        Y = (r1[0]*x[..., 0]+r1[1]*x[..., 1]+r1[2]*x[..., 2])/PC_PER_ARCSEC
        vX = r0[0]*v[..., 0]+r0[1]*v[..., 1]+r0[2]*v[..., 2]
        vY = r1[0]*v[..., 0]+r1[1]*v[..., 1]+r1[2]*v[..., 2]
        vZ = r2[0]*v[..., 0]+r2[1]*v[..., 1]+r2[2]*v[..., 2]
        X, Y, vX, vY, vZ, w, par = (u.ravel() for u in (X, Y, vX, vY, vZ, w, par))
        R = np.hypot(X, Y)+1e-300
        vR, vT = (X*vX+Y*vY)/R, (X*vY-Y*vX)/R
        vel = dict(vR=vR, vT=vT, vlos=vZ)
        self.total += np.bincount(par, w, 2)
        for s in self.sets.values():
            n_pix = s["image"].shape[0]
            ix, iy = np.floor((X+s["half"])/s["pix"]).astype(np.int64), np.floor((Y+s["half"])/s["pix"]).astype(np.int64)
            ok = (ix >= 0) & (ix < n_pix) & (iy >= 0) & (iy < n_pix)
            b_ = np.full(len(X), -1)
            b_[ok] = s["image"][iy[ok], ix[ok]]
            m = b_ >= 0
            idx = b_[m]+s["nb"]*par[m]
            wm = w[m]
            s["mass"] += np.bincount(idx, wm, 2*s["nb"])
            for comp, sig in s["comps"].items():
                vv = vel[comp][m]
                y = vv/sig[b_[m]]
                al = np.exp(-0.5*y*y)/np.sqrt(2*np.pi)
                h = (np.ones_like(y), np.sqrt(2)*y, (2*y*y-1)/np.sqrt(2), (2*np.sqrt(2)*y**3-3*np.sqrt(2)*y)/np.sqrt(3),
                     (4*y**4-12*y*y+3)/np.sqrt(24))
                A = s["acc"][comp]
                A[0] += np.bincount(idx, wm, 2*s["nb"])
                A[1] += np.bincount(idx, wm*vv, 2*s["nb"])
                A[2] += np.bincount(idx, wm*vv*vv, 2*s["nb"])
                for n in range(5):
                    A[3+n] += np.bincount(idx, wm*al*h[n], 2*s["nb"])
        # individual-star term and tails (proper motions in mas/yr)
        muR, muT = vR/KMS_PER_MASYR, vT/KMS_PER_MASYR
        m = R < 6.
        lr = np.clip(np.floor((np.log(np.maximum(R[m], 1e-300))-self.LNR[0])/(self.LNR[1]-self.LNR[0])), 0, 59).astype(np.int64)
        ia = np.clip(np.floor((muR[m]+8.)/0.05), 0, 319).astype(np.int64)
        ib = np.clip(np.floor((muT[m]+8.)/0.05), 0, 319).astype(np.int64)
        flat = ((par[m]*60+lr)*320+ia)*320+ib
        self.star += np.bincount(flat, w[m], self.star.size).reshape(self.star.shape)
        mu = np.hypot(muR, muT)
        for j, (lo, hi) in enumerate(self.ANN):
            ma = (R >= lo) & (R < hi)
            self.tail[:, j, 0] += np.bincount(par[ma], w[ma], 2)
            for t, thr in enumerate(self.THR):
                mt = ma & (mu > thr)
                self.tail[:, j, t+1] += np.bincount(par[mt], w[mt], 2)
        ip = np.floor(np.log(R/0.1)/np.log(self.PROF[1]/self.PROF[0])).astype(np.int64)
        mp = (ip >= 0) & (ip < 40)
        self.prof += np.bincount(par[mp]*40+ip[mp], w[mp], 80).reshape(2, 40)

    def save(self, path, **extra):
        out = dict(star=self.star.astype(np.float64), tail=self.tail, prof=self.prof, total=self.total)
        for name, s in self.sets.items():
            out[f"{name}_mass"] = s["mass"]
            for comp, A in s["acc"].items():
                out[f"{name}_{comp}"] = A
        np.savez_compressed(path, **out, **extra)
