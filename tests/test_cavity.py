import numpy as np
import pytest

from cavity import centerline_error, ghia, solve
from cavity.solver import laplacian, poisson, velocity, wall_vorticity


def manufactured(n):
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    psi = np.sin(np.pi * X) * np.sin(np.pi * Y)
    return psi, 2 * np.pi**2 * psi, 1 / (n - 1)


def test_poisson_is_second_order():
    errs = []
    for n in (33, 65):
        psi, omega, h = manufactured(n)
        errs.append(np.max(np.abs(poisson(omega, h) - psi)))
    assert errs[1] < 1e-3
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.05)


def test_poisson_inverts_the_discrete_laplacian():
    rng = np.random.default_rng(0)
    omega = rng.standard_normal((17, 17))
    psi = poisson(omega, 1 / 16)
    assert np.allclose(laplacian(psi, 1 / 16), -omega[1:-1, 1:-1])


def test_boundary_conditions():
    psi, _, h = manufactured(33)
    u, v = velocity(psi, h)
    assert np.all(u[-1, 1:-1] == 1.0) and np.all(u[0] == 0) and np.all(v[:, 0] == 0)
    omega = np.zeros_like(psi)
    wall_vorticity(omega, np.zeros_like(psi), h)
    assert np.allclose(omega[-1, 1:-1], -2 / h)        # lid only
    assert np.allclose(omega[0], 0) and np.allclose(omega[1:-1, 0], 0)


def test_ghia_table():
    y, u = ghia("u", 100)
    assert len(y) == 17 and u[0] == 1 and u[-1] == 0
    with pytest.raises(ValueError):
        ghia("u", 123)


def test_re100_matches_ghia():
    r = solve(100, 65)
    assert r.converged
    err = centerline_error(r)
    assert err["u"] < 0.005 and err["v"] < 0.005
    assert r.psi.min() == pytest.approx(-0.1034, abs=0.002)   # primary vortex strength
