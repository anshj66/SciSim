"""Finite differences, finite elements and partial differential equations."""

import numpy as np
import pytest
import sympy as sp

from scisim.solvers import fd, fem, pde


@pytest.mark.parametrize("derivative,accuracy", [(1, 2), (1, 4), (2, 2), (2, 4), (2, 6)])
def test_stencils_equal_sympy(derivative, accuracy):
    w = fd.central_weights(derivative, accuracy)
    half = len(w) // 2
    exact = sp.finite_diff_weights(derivative, list(range(-half, half + 1)), 0)[derivative][-1]
    np.testing.assert_allclose(w, [float(e) for e in exact], atol=1e-13)


def test_one_sided_and_uneven_stencils():
    nodes = np.array([0.0, 0.3, 0.7, 1.6])
    w = fd.fd_weights(0.2, nodes, 1)
    for k in range(4):  # exact for cubics
        assert w @ nodes**k == pytest.approx(k * 0.2 ** (k - 1) if k else 0, abs=1e-12)


@pytest.mark.parametrize("bc", ["dirichlet", "periodic"])
def test_laplacian_eigenvalues(bc):
    n, L = 60, 1.0
    h = {"dirichlet": L / (n + 1), "periodic": L / n}[bc]
    ev = np.sort(np.linalg.eigvals(-fd.diff_matrix(n, h, bc=bc).toarray()).real)[:4]
    exact = {"dirichlet": np.array([1, 4, 9, 16]) * np.pi**2, "periodic": np.array([0, 4, 4, 16]) * np.pi**2}[bc]
    np.testing.assert_allclose(ev, exact, rtol=0.02, atol=1e-8)


def test_poisson_direct_and_iterative_agree():
    n = 31
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    exact = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    problem = fd.PoissonProblem2D(n, n, source=5 * np.pi**2 * exact)
    u = problem.solve()
    np.testing.assert_allclose(u, exact, atol=0.02)
    sweeps = {}
    for method in ("jacobi", "gauss-seidel", "sor"):
        v, history = problem.iterate(method, tol=1e-9, max_iter=20_000)
        np.testing.assert_allclose(v, u, atol=1e-6)
        sweeps[method] = len(history)
    assert sweeps["sor"] < sweeps["gauss-seidel"] / 5 < sweeps["jacobi"] / 5


def test_poisson_with_neumann_side():
    """u = x on the unit square with du/dn = 1 on the right and insulated top and bottom."""
    problem = fd.PoissonProblem2D(
        21, 17, sides={"right": ("neumann", 1.0), "bottom": ("neumann", 0.0), "top": ("neumann", 0.0)}
    )
    np.testing.assert_allclose(problem.solve(), problem.X, atol=1e-10)


@pytest.mark.parametrize("degree", [1, 2])
def test_finite_elements_1d(degree):
    """-u'' = pi^2 sin(pi x); the L2 error falls with order degree + 1."""
    errors = []
    for n in (8, 16, 32):
        f = fem.FEM1D(0, 1, n, degree)
        u, _ = f.evaluate(f.solve(lambda x: np.pi**2 * np.sin(np.pi * x)))
        errors.append(np.sqrt(np.sum(f.wq * (u - np.sin(np.pi * f.xq)) ** 2)))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(orders, degree + 1, atol=0.2)


def test_finite_elements_2d_patch():
    """Linear functions are reproduced exactly on any mesh (the patch test)."""
    mesh = fem.annulus_mesh(0.5, 1.5, 6, 24)
    problem = fem.FEM2D(mesh)
    linear = 2 * mesh.nodes[:, 0] - 3 * mesh.nodes[:, 1] + 1
    inner = np.setdiff1d(np.arange(len(mesh.nodes)), np.concatenate(list(mesh.boundary.values())))
    np.testing.assert_allclose((problem.stiffness() @ linear)[inner], 0, atol=1e-10)
    polygon = 24 / 2 * np.sin(2 * np.pi / 24) * (1.5**2 - 0.5**2)  # the mesh has straight sides
    assert problem.mass().sum() == pytest.approx(polygon, rel=1e-12)


@pytest.mark.parametrize("method", ["ftcs", "btcs", "crank-nicolson"])
def test_heat_equation(method):
    x = np.linspace(0, 1, 101)
    dx, dt, steps = x[1], 4e-5, 2500
    u = pde.heat(np.sin(np.pi * x), dx, dt, steps, method=method)
    u = u[-1] if np.ndim(u) == 2 else u
    np.testing.assert_allclose(u, np.exp(-(np.pi**2) * dt * steps) * np.sin(np.pi * x), atol=2e-4)


def test_explicit_heat_is_unstable_above_the_limit():
    x = np.linspace(0, 1, 41)
    with np.errstate(all="ignore"):
        u = np.asarray(
            pde.heat(np.sin(np.pi * x) + 1e-6 * np.cos(40 * np.pi * x), x[1], 0.55 * x[1] ** 2, 2000, method="ftcs")
        )
    assert not np.isfinite(u).all() or np.abs(u).max() > 10


def test_advection_transports_the_profile():
    n = 200
    x = np.arange(n) / n
    u0 = np.exp(-200 * (x - 0.5) ** 2)
    u = np.asarray(pde.advection(u0, 0.5, 2 * n, "lax-wendroff"))  # exactly one period
    u = u[-1] if u.ndim == 2 else u
    assert np.abs(u - u0).max() < 0.05
    np.testing.assert_allclose(u.sum(), u0.sum(), rtol=1e-12)


def test_burgers_exact_solution_satisfies_the_equation():
    x, nu, e = np.linspace(-0.9, 0.9, 41), 0.1, 1e-4
    f = lambda x, t: pde.burgers_exact(x, t, nu)  # noqa: E731
    u = f(x, 0.3)
    ut = (f(x, 0.3 + e) - f(x, 0.3 - e)) / (2 * e)
    ux = (f(x + e, 0.3) - f(x - e, 0.3)) / (2 * e)
    uxx = (f(x + e, 0.3) - 2 * u + f(x - e, 0.3)) / e**2
    np.testing.assert_allclose(ut + u * ux, nu * uxx, atol=2e-4)
