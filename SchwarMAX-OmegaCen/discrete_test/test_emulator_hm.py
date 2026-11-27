#!/usr/bin/env python3
"""Synthetic test of emulator_hm.py (the history matching of SchwarMAX_OmegaCen_hybrid_hm.ipynb) on AIC surfaces whose
posterior is known exactly, with the notebook's settings (S2 = 34.3, T = 15 S2, cap = 3 T, I_cut = 3, wave 0 = 256
box points, waves of 230 region + 26 box points) and a noise of 6 AIC units per evaluation.

Surfaces (unit cube, 5 parameters; f = AIC - its minimum, before the noise):
  broad: one bowl, f1 = S2 sum((R (u - c1))_i / s1_i)^2, the posterior sd ~ s1 per axis (s1 like the sobol_v1 posterior,
         a 45-degree valley in axes 2-3 as M_rem-a_rem);
  A (a local minimum): min(f1, f2 + 15), f2 a narrower bowl at u0 = 0.15 (like a no-BH basin), 15 above the global
         minimum, behind a barrier ~125 high;
  B (a narrow, deeper global minimum): min(f1, f3 - 40), f3 a round well of width 0.08 where the broad bowl is 418
         above its own minimum (inside the plausibility threshold T = 515);
  C (the same well farther out): where the broad bowl is 986, outside T, so an emulator that has not seen the well
         can cut it away.
For each: the exact posterior (2^18 Sobol points of the noise-free surface), then after every wave the three
posteriors (emulator on a Sobol set, emcee on the emulator, the design points weighted by exp(-dAIC/2S2)/density),
whether each basin's centre is inside the region, and the posterior mass of the second basin. Baseline: a plain Sobol
design with the same number of evaluations.
Usage (astro312): python test_emulator_hm.py [waves=3] [nq=65536] [scenarios=A,B,C]
"""
import sys
import time

import numpy as np

from emulator_hm import (Emulator, calibrate, select_region, in_region, design_density, box_sobol, qmc_posterior,
                         emcee_posterior, summarize, ess)

S2 = 34.3
T, CAP, I_CUT = 15 * S2, 45 * S2, 3.0
N0, N_WAVE, FRAC_OUT, NOISE = 256, 256, 0.1, 6.0
c1 = np.array([0.75, 0.5, 0.55, 0.5, 0.6])
s1 = np.array([0.22, 0.25, 0.07, 0.12, 0.2])
th = np.pi / 4
R = np.eye(5)
R[2:4, 2:4] = [[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]
c2, s2 = np.array([0.15, 0.5, 0.55, 0.5, 0.6]), np.array([0.08, 0.25, 0.07, 0.12, 0.2])
c3, s3 = np.array([0.2, 0.15, 0.45, 0.62, 0.3]), np.full(5, 0.08)
c4 = np.array([0.1, 0.15, 0.25, 0.5, 0.12])


def f1(U):
    return S2 * np.sum(((U - c1) @ R.T / s1) ** 2, axis=1)


def f2(U):
    return S2 * np.sum(((U - c2) @ R.T / s2) ** 2, axis=1) + 15.0


def f3(U):
    return S2 * np.sum(((U - c3) / s3) ** 2, axis=1) - 40.0


def f4(U):
    return S2 * np.sum(((U - c4) / s3) ** 2, axis=1) - 40.0


SURF = {'A': (lambda U: np.minimum(f1(U), f2(U)), lambda U: f2(U) < f1(U), c2),
        'B': (lambda U: np.minimum(f1(U), f3(U)), lambda U: f3(U) < f1(U), c3),
        'C': (lambda U: np.minimum(f1(U), f4(U)), lambda U: f4(U) < f1(U), c4)}


def show(name, Z, w, exact, basin):
    s = summarize(Z, w, params=('u0', 'u1', 'u2', 'u3', 'u4'))
    dev = max(abs(s[k][1] - exact[k][1]) / (0.5 * (exact[k][2] - exact[k][0])) for k in s)
    wn = (np.ones(len(Z)) if w is None else w) / (len(Z) if w is None else w.sum())
    m2 = float(np.sum(wn[basin(Z)])) if len(Z) else float('nan')
    print('      %-34s max |median - exact| %.2f posterior sd; second-basin mass %.3f; medians %s'
          % (name, dev, m2, np.round([s[k][1] for k in s], 3)), flush=True)
    return dev, m2


def run(scen, waves, nq):
    f, basin, c_other = SURF[scen]
    rng = np.random.default_rng(7)
    Q = box_sobol(nq, seed=20261122)
    Qx = box_sobol(2 ** 18, seed=4242)
    fx = f(Qx)
    wx = np.exp(-(fx - fx.min()) / (2 * S2))
    exact = summarize(Qx, wx, params=('u0', 'u1', 'u2', 'u3', 'u4'))
    m_exact = float(wx[basin(Qx)].sum() / wx.sum())
    print('\n==== scenario %s: exact posterior medians %s; second-basin mass %.3f; f at the second centre %.1f, '
          'broad bowl there %.1f' % (scen, np.round([exact[k][1] for k in exact], 3), m_exact,
                                     f(c_other[None])[0], f1(c_other[None])[0]), flush=True)
    U = box_sobol(N0)
    y = f(U) + NOISE * rng.standard_normal(len(U))
    n_box, regions, out = N0, [], []
    for wave in range(waves + 1):
        t0 = time.time()
        em = Emulator(U, y, T, CAP)
        st, _ = calibrate(em, U, y, I_cut=I_CUT, post_cut=10 * S2)
        I_cut = st['I_cut']
        both = in_region(em, np.vstack([c1, c_other]), I_cut)
        p = qmc_posterior(em, Q, S2)
        V = float(np.mean(in_region(em, Q, I_cut)))
        print('   after wave %d (%d models; %.0f s): CV rms %.1f (dAIC < 10 S2), z rms %.2f, calib x%.2f, I_cut %.1f, '
              'missed %d; region %.3f of the box; centres in region: global %s, second %s; %s'
              % (wave, len(y), time.time() - t0, st['cv_rms_post'], st['z_rms_T'], st['calib'], I_cut, st['n_missed'],
                 V, both[0], both[1], em.describe()), flush=True)
        dq, mq = show('emulator on the Sobol set', Q, p['w'], exact, basin)
        show('  same, averaged over the emulator sd', Q, p['w_marg'], exact, basin)
        start = Q[np.random.default_rng(3).choice(len(Q), 64, p=p['w'])] + 1e-4 * rng.standard_normal((64, 5))
        ch, tau, steps, acc = emcee_posterior(em, S2, np.clip(start, 1e-4, 1 - 1e-4), max_steps=10000)
        de, me = show('emcee (%d steps, tau max %.0f)' % (steps, tau.max()), ch, None, exact, basin)
        # the design density: every wave's region points were drawn uniformly in that wave's region
        q = design_density(U, n_box, [(n, v, in_region(e, U, ic)) for n, v, e, ic in regions])
        wd = np.exp(-(y - y.min()) / (2 * S2)) / q
        dd, md = show('design points (ESS %.0f)' % ess(wd), U, wd, exact, basin)
        out.append(dict(wave=wave, n=len(y), region=V, global_in=bool(both[0]), second_in=bool(both[1]),
                        dev=(dq, de, dd), mass=(mq, me, md), cv=st['cv_rms_post']))
        if wave == waves:
            break
        n_out = int(round(FRAC_OUT * N_WAVE))
        u_in, frac = select_region(em, N_WAVE - n_out, 20261121 + wave + 1, I_cut)
        u_out = box_sobol(n_box + n_out)[n_box:]
        regions.append((len(u_in), V, em, I_cut))
        n_box += n_out
        Un = np.vstack([u_in, u_out])
        U = np.vstack([U, Un])
        y = np.concatenate([y, f(Un) + NOISE * rng.standard_normal(len(Un))])
    # baseline: a plain Sobol design with the same number of evaluations
    Ub = box_sobol(len(y))
    yb = f(Ub) + NOISE * np.random.default_rng(8).standard_normal(len(Ub))
    eb = Emulator(Ub, yb, T, CAP)
    calibrate(eb, Ub, yb, I_cut=I_CUT)
    pb = qmc_posterior(eb, Q, S2)
    print('   baseline: plain Sobol design of %d points' % len(yb), flush=True)
    dqb, mqb = show('emulator on the Sobol set', Q, pb['w'], exact, basin)
    wdb = np.exp(-(yb - yb.min()) / (2 * S2))
    ddb, mdb = show('design points (ESS %.0f)' % ess(wdb), Ub, wdb, exact, basin)
    return dict(exact_mass=m_exact, waves=out, baseline=dict(dev=(dqb, ddb), mass=(mqb, mdb)))


if __name__ == '__main__':
    kw = dict(x.split('=', 1) for x in sys.argv[1:])
    waves, nq = int(kw.get('waves', 3)), int(kw.get('nq', 2 ** 16))
    for s in kw.get('scenarios', 'A,B,C').split(','):
        run(s, waves, nq)
