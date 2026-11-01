#!/usr/bin/env python
"""sigma_dAIC two ways, through the MODEL, on one finished chain.

(1) OUR APPROXIMATION: the notebook's own cell 15, run as written -- a fixed random direction from A,
    scaled by `spread`, lambda held fixed, 24 paired noise realisations, |dAIC| and sigma_dAIC per step,
    and S2_MEASURED = sigma_dAIC where |dAIC| = sigma_dAIC (ADOPT = 'measured').  A = the chain's best
    sample and `spread` = the posterior std, because the minimiser ensemble the notebook uses is on Drive.
(2) THE PAPER WAY: A and B = the two best DISTINCT posterior samples, on the same 24 realisations
    (cell 15's _realisations; A's realisations are cell 15's own).
Kinematic AIC = chi2_kin + 2 m_eff throughout, as in cell 15.

    python daic_pair_compare.py [--nb ...field.ipynb] [--chain ../example/emcee_aic_exp_field.h5]
                                [--min-avail 2.5]
"""
import argparse, json, os, sys, threading, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = argparse.ArgumentParser()
P.add_argument('--nb', default=os.path.join(HERE, 'SchwarMAX_Nbody_AIC_expdisc_field.ipynb'))
P.add_argument('--chain', default=os.path.join(ROOT, 'example', 'emcee_aic_exp_field.h5'))
P.add_argument('--nsamples', type=int, default=7500)
P.add_argument('--cap', type=float, default=9.0, help='abort if this process exceeds this many GB')
P.add_argument('--min-avail', dest='min_avail', type=float, default=2.5,
               help='abort if the SYSTEM has less than this many GB available')
P.add_argument('--out', default=os.path.join(ROOT, 'example', 'daic_pair_compare.json'))
A = P.parse_args()

import psutil


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 3


def _watch():
    while True:
        time.sleep(0.5)
        avail = psutil.virtual_memory().available / 1024.0 ** 3
        if _rss_gb() > A.cap or avail < A.min_avail:
            sys.stderr.write('\n*** WATCHDOG: RSS %.2f GB (cap %.1f), system available %.2f GB (min %.1f) -- ABORTING\n'
                             % (_rss_gb(), A.cap, avail, A.min_avail))
            os._exit(42)


threading.Thread(target=_watch, daemon=True).start()
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
H = open(os.path.join(HERE, 'compare_integrators.py')).read()
HEADER = H[H.index("HEADER = '''") + 12:H.index("''' % (ROOT, ROOT)")] % (ROOT, ROOT)
G = {'__name__': '__main__'}
exec(compile(HEADER, '<header>', 'exec'), G)
cells = [''.join(c['source']) for c in json.load(open(A.nb))['cells']]
for i in (4, 6, 8, 10):
    s = cells[i]
    if i == 10 and 't0 = time.time()' in s:
        s = s[:s.index('t0 = time.time()')]
    s = s.replace('N_ORBIT = 7_500', 'N_ORBIT = %d' % A.nsamples)
    exec(compile(s, '<cell %d>' % i, 'exec'), G)

# ---- the posterior: best and second-best DISTINCT samples (emcee repeats rejected positions)
import emcee
b = emcee.backends.HDFBackend(A.chain, read_only=True)
ch, lp = b.get_chain(), b.get_log_prob()
burn = int(3 * np.nanmax(b.get_autocorr_time(tol=0)))
flat, fl = ch[burn:].reshape(-1, G['NDIM']).astype(float), lp[burn:].reshape(-1)
o = np.argsort(fl)[::-1]
P1 = flat[o[0]]
k2 = next(k for k in o[1:] if not np.allclose(flat[k], P1))
P2 = flat[k2]
sd = flat.std(0)
print('chain %s: burn-in %d, %d samples | logP best %.3f, 2nd distinct %.3f | separation %.2f posterior sigma (rms)'
      % (os.path.basename(A.chain), burn, fl.size, fl[o[0]], fl[k2], np.sqrt(np.mean(((P2 - P1) / sd) ** 2))), flush=True)

# ---- (1) cell 15 as written, anchored at P1, spread = posterior std
G['best'], G['pos'] = P1.copy(), flat
s15 = cells[15]
s15, n = __import__('re').subn(r"^ADOPT\s*=\s*'\w+'", "ADOPT  = 'measured'", s15, flags=__import__('re').M)
assert n == 1, 'cell 15 has no ADOPT line'
t0 = time.time()
exec(compile(s15, '<cell 15>', 'exec'), G)
print('   [cell 15: %.0f s, peak RSS %.2f GB, system available %.1f GB]'
      % (time.time() - t0, _rss_gb(), psutil.virtual_memory().available / 1024.0 ** 3), flush=True)

# ---- (2) the posterior pair, same realisations (cell 15's aA is at P1)
assert np.array_equal(G['thA'], P1)
aA = np.asarray(G['aA'])
c2B, meB = G['_realisations'](P2)
aB = c2B + 2.0 * meB
dP, sP, rP = float(aA.mean() - aB.mean()), float((aA - aB).std(ddof=1)), float(np.corrcoef(aA, aB)[0, 1])
print('\nTHE PAPER WAY -- the two best posterior models (%d paired realisations)' % G['N_CAL'])
print('   dAIC %+.2f   sigma_dAIC %.2f   rho %.6f   |dAIC|/sigma_dAIC %.3f   m_eff %.2f vs %.2f'
      % (dP, sP, rP, abs(dP) / sP, float(G['meA']), meB))
eq_s = np.linalg.norm((P2 - P1) / G['spread']) / np.linalg.norm(G['unit'] / G['spread'])
print('   equivalent cell-15 step s = %.3f (lambda differs by %+.3f dex here; cell 15 holds it fixed)'
      % (eq_s, P2[G['J_LAM']] - P1[G['J_LAM']]))
out = dict(chain=os.path.basename(A.chain), notebook=os.path.basename(A.nb), nsamples=A.nsamples,
           n_cal=int(G['N_CAL']), P1=P1.tolist(), P2=P2.tolist(),
           cell15_rows=np.asarray(G['rows']).tolist(), cell15_S2_measured=float(G['S2_MEASURED']),
           sigma_AIC=float(G['SIG_AIC']), floor=float(G['FLOOR']), sqrt_2Nkin=float(G['S2']),
           pair_dAIC=dP, pair_sigma_dAIC=sP, pair_rho=rP, pair_equiv_s=float(eq_s),
           aA=aA.tolist(), aB=aB.tolist(), peak_rss_gb=_rss_gb())
json.dump(out, open(A.out, 'w'), indent=1)
print('saved -> %s  (peak RSS %.2f GB)' % (os.path.relpath(A.out, HERE), _rss_gb()))
