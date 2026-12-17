"""Cylindrical-spline potentials against analytic ones."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from schwarmax.CylindricalSpline import get_acc, get_phi_m, get_phi_m_even
from schwarmax.potentials import T3_density, T3_potential

BAR = (3e10, 1.0, 0.5, 4.0, 1.0)                  # T3 bar: M, a, b, L, gamma
GRID = (50, 30, 1e-3, 50., 0.02, 20.)             # NR, NZ, Rmin, Rmax, Zmin, Zmax


def rho(x, y, z, p):
    return T3_density(x, y, z, *p)


@pytest.fixture(scope='module')
def points():
    r = np.random.default_rng(3); R, ph = r.uniform(0.2, 12, 4000), r.uniform(0, 2 * np.pi, 4000)
    return [jnp.asarray(v, jnp.float32) for v in (R * np.cos(ph), R * np.sin(ph), r.normal(0, 0.6, 4000))]


def rel(a, b):
    return np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)


def test_even_spline_against_the_analytic_bar(points):
    """The force of a barred density, N_int = 1e4, against -grad of the T3 bar's own potential."""
    truth = -np.asarray(jax.vmap(jax.grad(lambda q: T3_potential(q[0], q[1], q[2], *BAR)))(jnp.stack(points, -1))).T
    e = rel(np.asarray(get_acc(*points, get_phi_m_even(rho, BAR, *GRID, 12, 48, 10000))), truth)
    print('force error: median %.2e, 99%% %.2e, max %.2e' % (np.median(e), np.percentile(e, 99), e.max()))
    assert np.median(e) < 0.002 and np.percentile(e, 99) < 0.015


def test_plain_even_build_equals_get_phi_m(points):
    full = get_phi_m(rho, BAR, *GRID, 6, 32, 2500)
    even = get_phi_m_even(rho, BAR, *GRID, 6, 32, 2500, subtract_singular=False, direct_density=False)
    assert np.asarray(even['m']).tolist() == [0, 2, 4, 6]
    assert np.max(rel(np.asarray(get_acc(*points, even)), np.asarray(get_acc(*points, full)))) < 1e-4


def test_parameters_can_be_traced_and_batched(points):
    f = lambda M: get_acc(*points, get_phi_m_even(rho, (M,) + BAR[1:], *GRID, 4, 16, 2500))
    both = np.asarray(jax.jit(jax.vmap(f))(jnp.array([1e10, 3e10])))
    assert np.median(rel(both[1], 3 * both[0])) < 1e-3


def test_unsupported_settings_raise():
    with pytest.raises(ValueError):
        get_phi_m_even(rho, BAR, *GRID, 4, 16, 2500, direct_density=False)
    for build in (get_phi_m, get_phi_m_even):
        with pytest.raises(ValueError):
            build(rho, BAR, *GRID, 14, 64, 2500)
