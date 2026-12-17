"""The forward model of the demonstration notebook: its closures, and its likelihood against pinned values."""
import numpy as np
import pytest

# 600 orbits, 2 perturbed copies, 3 noise realisations; macOS arm64 CPU, float32, jax 0.7.2, numpy 2.4.3.
# Orbits near the bar are chaotic, so rounding alone moves ln L of this small library: relative changes of 3e-7 in
# the parameters scatter it by 2.5 (1 sigma).  The default tolerance is therefore about 5 sigma.  In one fixed
# environment the values are reproducible to 1e-5: pin your own and pass --logl-tol 0.01 when you change the code.
PINNED = (-59.50556, -57.69824)


def test_likelihood_is_pinned(demo, request):
    """logL at the truth and at beta + 0.03 rad, evaluated together as the samplers do."""
    G = demo.G; jax, jnp = G['jax'], G['jnp']
    th = np.asarray(G['theta_true']); thB = th.copy(); thB[G['param_names'].index('beta')] += 0.03
    f = jax.jit(jax.vmap(lambda t: G['model_likelihood'](t, G['dict_data'], G['NUM_VBIN'], G['RZ_TOT'], jnp.sqrt(G['S2']))))
    logL = np.asarray(f(jnp.asarray(np.stack([th, thB]))))
    print('logL', logL, 'pinned', PINNED)
    assert np.all(np.abs(logL - PINNED) <= request.config.getoption('--logl-tol'))


def test_stellar_masses_invert(demo):
    """At the M/L that gives the generating stellar mass, the disc and bar masses are the generating ones."""
    G = demo.G; th = dict(zip(G['param_names'], np.asarray(G['theta_true'])))
    Rd, hz, Lb = 10 ** th['logRd_disk'], 10 ** th['loghz_disk'], 10 ** th['logL_bar']
    ang = [np.degrees(th[k]) for k in ('alpha', 'beta', 'gamma')]
    p_box = float(G['stellar_masses'](th['f_bar'], 0.0, Rd, hz, Lb, Lb / 5, hz, *ang)[3])
    log_ml = np.log10((G['_Md'] + 2 * G['_Mb']) * p_box / G['L_BOX'])
    lMd, lMb = [float(v) for v in G['stellar_masses'](th['f_bar'], log_ml, Rd, hz, Lb, Lb / 5, hz, *ang)[:2]]
    assert lMd == pytest.approx(np.log10(G['_Md']), abs=1e-4) and lMb == pytest.approx(np.log10(G['_Mb']), abs=1e-4)


def test_acceleration_is_minus_grad_potential(demo):
    G = demo.G; jax, jnp = G['jax'], G['jnp']
    ph, pb = demo.params(G['theta_true'])
    _, pot, acc, _, _ = G['make_model_funcs'](pb, ph)
    grad = jax.grad(lambda q: pot(q[0], q[1], q[2], pb, ph))
    pts = np.random.default_rng(1).uniform(-8, 8, size=(30, 3)); pts[:, 2] *= 0.3
    g = np.array([np.asarray(grad(jnp.asarray(p, jnp.float32))) for p in pts])
    a = np.array([np.asarray(acc(*p, pb, ph)) for p in pts])
    assert np.max(np.abs(a + g)) < 1e-3 * np.median(np.max(np.abs(g), axis=1))


def test_axisymmetric_closures(demo):
    """potential_axi is the azimuthal average of the full potential."""
    G = demo.G; jnp = G['jnp']
    ph, pb = demo.params(G['theta_true'])
    _, pot, _, pot_axi, _ = G['make_model_funcs'](pb, ph)
    ang = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    for R, z in ((0.5, 0.0), (1.0, 0.0), (2.0, 0.2), (3.0, 0.5), (6.0, 1.0), (9.0, 2.0)):
        mean = float(jnp.mean(pot(jnp.asarray(R * np.cos(ang)), jnp.asarray(R * np.sin(ang)), jnp.full(256, z), pb, ph)))
        assert float(pot_axi(R, 0.0, z, pb, ph)) == pytest.approx(mean, rel=0.02)
