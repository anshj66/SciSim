"""Time integrators: order, structure, coefficients, error control, compiled loops."""

import math
from fractions import Fraction

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from scisim import simulate
from scisim.catalog import SYSTEMS, get_system
from scisim.core.accel import HAVE_NUMBA
from scisim.core.system import DynamicalSystem
from scisim.solvers import fast
from scisim.solvers.guide import advise
from scisim.solvers.ode import SOLVERS, SolverNotApplicable, get_solver

FIXED = [s for s, o in SOLVERS.items() if not o.adaptive and o.family != "reference"]
SYMPLECTIC = [s for s, o in SOLVERS.items() if o.symplectic]


# Right-hand sides typed in again, to compare whole trajectories with SciPy.
INDEPENDENT = {
    "lorenz": lambda t, y: [10 * (y[1] - y[0]), y[0] * (28 - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]],
    "rossler": lambda t, y: [-y[1] - y[2], y[0] + 0.2 * y[1], 0.2 + y[2] * (y[0] - 5.7)],
    "simple-pendulum": lambda t, y: [y[1], -9.81 * math.sin(y[0])],
    "henon-heiles": lambda t, y: [y[2], y[3], -y[0] - 2 * y[0] * y[1], -y[1] - y[0] ** 2 + y[1] ** 2],
    "kepler": lambda t, y: [
        y[2],
        y[3],
        -4 * math.pi**2 * y[0] / math.hypot(y[0], y[1]) ** 3,
        -4 * math.pi**2 * y[1] / math.hypot(y[0], y[1]) ** 3,
    ],
}


@pytest.mark.parametrize("sid", INDEPENDENT)
@pytest.mark.parametrize("solver", ["rk45", "rk4", "yoshida6", "gauss4"])
def test_trajectories_match_scipy(sid, solver):
    s = get_system(sid)
    if solver == "yoshida6" and "separable" not in s.traits:
        pytest.skip("needs a separable Hamiltonian")
    y0 = s.prepare(s.space.default())
    T = 0.2 * s.default_t_end if sid != "lorenz" else 5.0
    mine = simulate(
        s, y0, t_end=T, solver=solver, dt=s.default_dt / 4, rtol=1e-11, atol=1e-13, samples=40, error="none"
    )
    ref = solve_ivp(INDEPENDENT[sid], (0, T), y0, method="LSODA", t_eval=mine.t, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(mine.y, ref.y, atol=2e-4 * np.abs(ref.y).max(), rtol=0)


@pytest.mark.parametrize("sid", FIXED)
def test_order_of_accuracy(sid):
    """Error against the harmonic oscillator's closed solution falls as h^p."""
    s, order = (
        get_system("damped-oscillator", c=0.0, k=1.0)
        if not SOLVERS[sid].needs_separable
        else get_system("coupled-oscillators", n=2, k=1.0, kc=0.0),
        SOLVERS[sid].order,
    )
    solver, T = get_solver(sid), 2.0
    y0 = np.array([1.0, 0.0, 0.0]) if s.id == "damped-oscillator" else np.array([1.0, 0.0, 0.0, 0.0])
    v = 1 if s.id == "damped-oscillator" else 2
    steps = {1: (100, 200, 400), 2: (50, 100, 200), 4: (16, 32, 64), 6: (8, 12, 16), 8: (10, 13, 17)}[order]
    errors = []
    for n in steps:
        step, y, h = solver.make_step(s, solver.rate(s)), y0.copy(), T / n
        for i in range(n):
            y = step(i * h, y, h)
        errors.append(math.hypot(y[0] - math.cos(T), y[v] + math.sin(T)))
    slope = np.polyfit(np.log([T / n for n in steps]), np.log(errors), 1)[0]
    assert slope == pytest.approx(order, abs=0.35)


@pytest.mark.parametrize("sid", ["euler", "midpoint", "rk4", "rk45", "rk23"])
def test_tableau_satisfies_order_conditions(sid):
    """Row sums and the quadrature conditions sum b c^k = 1/(k+1), checked with exact fractions."""
    tab = SOLVERS[sid].tableau
    exact = lambda x: Fraction(float(x)).limit_denominator(10**6)  # noqa: E731
    A, b, c = [[exact(v) for v in row] for row in tab.A], [exact(v) for v in tab.b], [exact(v) for v in tab.c]
    for row, node in zip(A, c):
        assert abs(sum(row) - node) < Fraction(1, 10**9)
    for k in range(SOLVERS[sid].order):
        assert abs(sum(w * n**k for w, n in zip(b, c)) - Fraction(1, k + 1)) < Fraction(1, 10**8)
    # and one condition that involves A: sum b_i a_ij c_j = 1/6 from order 3 on
    if SOLVERS[sid].order >= 3:
        s = len(b)
        assert float(sum(b[i] * A[i][j] * c[j] for i in range(s) for j in range(s))) == pytest.approx(1 / 6, abs=1e-9)


@pytest.mark.parametrize("sid", ["yoshida4", "yoshida6", "yoshida8"])
def test_composition_weights(sid):
    w = np.array(SOLVERS[sid].weights)
    assert w.sum() == pytest.approx(1, abs=1e-13)
    np.testing.assert_allclose(w, w[::-1], atol=0)  # symmetric, hence even order
    assert (w**3).sum() == pytest.approx(0, abs=1e-12)
    if SOLVERS[sid].order >= 6:
        assert (w**5).sum() == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("sid", SYMPLECTIC)
def test_symplectic_map(sid):
    """The Jacobian M of one step satisfies M^T J M = J at a random state."""
    solver = get_solver(sid)
    s = get_system("henon-heiles") if solver.needs_separable else get_system("double-pendulum")
    step = solver.make_step(s, solver.rate(s))
    y0, h, e = np.array([0.1, 0.3, 0.4, -0.2]), 0.1, 1e-5
    M = np.column_stack([(step(0, y0 + e * d, h) - step(0, y0 - e * d, h)) / (2 * e) for d in np.eye(4)])
    J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    np.testing.assert_allclose(M.T @ J @ M, J, atol=2e-8)


def test_rk4_is_not_symplectic():
    s = get_system("henon-heiles")
    step = get_solver("rk4").make_step(s, s.rhs)
    y0, h, e = np.array([0.1, 0.3, 0.4, -0.2]), 0.5, 1e-5
    M = np.column_stack([(step(0, y0 + e * d, h) - step(0, y0 - e * d, h)) / (2 * e) for d in np.eye(4)])
    assert abs(np.linalg.det(M) - 1) > 1e-5


def test_symplectic_solvers_are_reversible():
    s = get_system("kepler")
    y0 = np.array([0.5, 0.0, 0.0, 10.0])
    for sid in ("verlet", "yoshida4", "implicit-midpoint"):
        solver = get_solver(sid)
        step, y = solver.make_step(s, solver.rate(s)), y0
        for _ in range(100):
            y = step(0, y, 0.002)
        for _ in range(100):
            y = step(0, y, -0.002)
        np.testing.assert_allclose(y, y0, rtol=1e-9, atol=1e-9)


def test_error_falls_with_the_tolerance():
    s = get_system("simple-pendulum")
    err = [
        simulate(s, {"theta": 1.0}, t_end=10, solver="rk45", rtol=tol, atol=tol / 100).error.maximum
        for tol in (1e-4, 1e-6, 1e-8, 1e-10)
    ]
    assert all(b < a / 20 for a, b in zip(err, err[1:]))


def test_dense_output_between_steps():
    s = get_system("simple-pendulum")
    few = simulate(s, {"theta": 1.0}, t_end=5, solver="rk45", rtol=1e-9, atol=1e-11, samples=997)
    assert few.stats["steps"] < 500 and few.error.maximum < 1e-6


@pytest.mark.skipif(not HAVE_NUMBA, reason="Numba is not installed")
@pytest.mark.parametrize("sid", [s for s in SYSTEMS if s != "schwarzschild-orbit"])
@pytest.mark.parametrize("solver", ["rk4", "verlet", "yoshida6", "gauss4", "euler"])
def test_compiled_and_numpy_loops_agree(sid, solver):
    s, o = get_system(sid), get_solver(solver)
    if o.needs_separable and "separable" not in s.traits:
        pytest.skip("solver does not apply")
    if not fast.supports(o, s) or type(s).stop is not DynamicalSystem.stop:
        pytest.skip("no compiled version")
    y0 = s.prepare(s.space.default())
    kw = dict(t_end=200 * s.default_dt, dt=s.default_dt, solver=solver, error="none")
    a, b = simulate(s, y0, accelerate=True, **kw), simulate(s, y0, accelerate=False, **kw)
    assert a.stats["compiled"] and not b.stats["compiled"]
    np.testing.assert_allclose(a.y, b.y, rtol=1e-9, atol=1e-9 * max(1, np.abs(b.y).max()))


@pytest.mark.parametrize("solver", ["verlet", "symplectic-euler", "yoshida4"])
def test_solvers_refuse_problems_they_cannot_solve(solver):
    for sid in ("double-pendulum", "lorenz", "damped-oscillator", "restricted-three-body"):
        with pytest.raises(SolverNotApplicable):
            simulate(get_system(sid), t_end=0.1, solver=solver)


def test_advice_agrees_with_what_runs():
    for sid in SYSTEMS:
        s = get_system(sid)
        rows = {r["id"]: r for r in advise(s)}
        assert set(rows) == set(SOLVERS) and all(r["reason"] for r in rows.values())
        assert rows[s.default_solver]["rating"] in ("recommended", "suitable")
        for solver, row in rows.items():
            runs = True
            try:
                get_solver(solver).check(s)
            except SolverNotApplicable:
                runs = False
            assert runs == (row["rating"] != "unsuitable"), (sid, solver)


def test_user_defined_model():
    """The documented way to add a model: one class with a right-hand side."""
    from scisim.core.parameters import Param
    from scisim.core.state import StateVar

    class Decay(DynamicalSystem):
        id, title, lab = "decay", "Decay", "mechanics"
        params = (Param("k", 0.7, "1/s", "Rate", "k", 0, 10),)
        states = (StateVar("N", 1.0, "1", "Amount", "N", 0, 10),)
        default_t_end, default_dt, default_solver = 4.0, 0.01, "rk4"

        def rhs(self, t, y):
            return -self.p.k * y

    r = simulate(Decay(k=0.7))
    assert r.y[0, -1] == pytest.approx(math.exp(-2.8), rel=1e-8)
    assert r.error.maximum < 1e-8


def test_stability_function_of_rk4_is_the_taylor_polynomial():
    z = sp.symbols("z")
    A, b = (
        sp.Matrix(SOLVERS["rk4"].tableau.A).applyfunc(sp.nsimplify),
        sp.Matrix(SOLVERS["rk4"].tableau.b).applyfunc(lambda v: sp.nsimplify(v, rational=True, tolerance=1e-12)),
    )
    n = len(b)
    R = sp.expand(1 + z * (b.T * (sp.eye(n) - z * A).inv() * sp.ones(n, 1))[0])
    assert sp.simplify(R - sum(z**k / sp.factorial(k) for k in range(5))) == 0
    from scisim.numerics.stability import amplification

    assert float(amplification("rk4", -1 + 2j)) == pytest.approx(abs(complex(R.subs(z, -1 + 2 * sp.I))), rel=1e-12)
