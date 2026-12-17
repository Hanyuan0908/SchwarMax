"""Shared fixtures.  The tests run the model cells of examples/01_run_model.ipynb themselves, on a small
orbit library, so the notebook and the tests can never describe different models."""
import json
import os
from functools import partial

import pytest

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, 'examples')
N_ORBIT = 600


def pytest_addoption(parser):
    parser.addoption('--logl-tol', type=float, default=12.0,
                     help='tolerance on the pinned log-likelihoods (see test_model.py); use 0.01 to check that a '
                          'change leaves the results identical in one fixed environment')


class Demo:
    """The namespace of the demonstration notebook after its model, data, likelihood and truth cells."""

    def __init__(self, out_dir):
        import matplotlib
        matplotlib.use('Agg')
        import corner, emcee, jax, jax.numpy as jnp, matplotlib.pyplot as plt, numpy as np, pickle, sys, time
        from tqdm import tqdm
        from schwarmax import CylindricalSpline as CS, constants, model, potentials, utils
        self.cells = [''.join(c['source']) for c in json.load(open(os.path.join(EXAMPLES, '01_run_model.ipynb')))['cells']
                      if c['cell_type'] == 'code']
        G = dict(__name__='__main__', os=os, sys=sys, json=json, pickle=pickle, time=time, jax=jax, jnp=jnp, np=np,
                 corner=corner, emcee=emcee, tqdm=tqdm, plt=plt, partial=partial,
                 DATA_DIR=os.path.join(EXAMPLES, 'data'), OUT_DIR=str(out_dir),
                 build_model_acc_meff_fourier=model.build_model_acc_meff_fourier)
        for mod, names in ((utils, ('logMenc_logc_to_logM_logRs', 'load_data_bootstrap', 'makeRotationMatrix')),
                           (constants, ('EPSILON', 'KPCGYR_TO_KMS')),
                           (potentials, ('NFW_potential', 'T3_density', 'T3_potential', 'V4_density', 'V4_potential')),
                           (CS, ('get_phi_m', 'evaluate_phi', 'evaluate_phi_axisymmetric', 'get_acc'))):
            G.update({n: getattr(mod, n) for n in names})
        self.G = G
        self.run('def make_model_funcs')
        self.run('load_data_bootstrap(DATA_DIR', ('N_ORBIT = 7_500', 'N_ORBIT = %d' % N_ORBIT))
        self.run('def run_model', ('N_REALIZATIONS = 4', 'N_REALIZATIONS = 2'), ('N_BOOT_MEFF    = 9', 'N_BOOT_MEFF    = 3'))
        truth = self.cell('ground_truth = [')
        exec(truth[:truth.index('t0 = time.time()')], G)

    def cell(self, marker):
        hits = [s for s in self.cells if marker in s]
        assert len(hits) == 1, 'expected one cell with %r, found %d' % (marker, len(hits))
        return hits[0]

    def run(self, marker, *subs):
        """Execute the cell that contains `marker`, with (old, new) text substitutions."""
        s = self.cell(marker)
        for old, new in subs:
            assert s.count(old) == 1, 'the notebook no longer contains %r' % old
            s = s.replace(old, new)
        exec(compile(s, '<cell: %s>' % marker, 'exec'), self.G)

    def params(self, theta):
        """(halo dict, baryon dict) at a parameter vector, as run_model builds them."""
        G, np = self.G, self.G['np']
        th = dict(zip(G['param_names'], np.asarray(theta, float)))
        lM, lR = G['logMenc_logc_to_logM_logRs'](th['logM_10kpc'], th['logC_halo'], r_enc=10.0, Delta=200., rho_crit=277.54)
        Rd, hz, Lb = 10 ** th['logRd_disk'], 10 ** th['loghz_disk'], 10 ** th['logL_bar']
        ang = {k: float(np.degrees(th[k])) for k in ('alpha', 'beta', 'gamma')}
        lMd, lMb, _, _ = G['stellar_masses'](th['f_bar'], th['log_mass_to_light_ratio'], Rd, hz, Lb, Lb / 5, hz, *ang.values())
        common = dict(x_origin=0.0, y_origin=0.0, z_origin=0.0, dirx=0.0, diry=0.0, dirz=1.0)
        return (dict(logM=float(lM), Rs=float(10 ** lR), a=1.0, b=1.0, c=1.0, **common),
                dict(logM_disc=float(lMd), Rd_disc=Rd, hz_disc=hz, logM_bar=float(lMb), L_bar=Lb, a_bar=Lb / 5, b_bar=hz,
                     mass_to_light_ratio=10 ** th['log_mass_to_light_ratio'], Omega_bar=10 ** th['log_Omega'], **ang, **common))


@pytest.fixture(scope='session')
def demo(tmp_path_factory):
    return Demo(tmp_path_factory.mktemp('outputs'))
