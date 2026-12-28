"""Equations of motion derived again with SymPy, from Lagrangians, potentials and the metric.

Nothing here uses formulas of the package: each test starts from first principles and
compares the result with the package's right-hand side at random states.
"""

import numpy as np
import pytest
import sympy as sp

from scisim.catalog import get_system


def test_simple_pendulum_from_lagrangian(rng):
    t, m, L, g = sp.symbols("t m L g", positive=True)
    q = sp.Function("q")(t)
    x, y = L * sp.sin(q), -L * sp.cos(q)
    lag = m * (x.diff(t) ** 2 + y.diff(t) ** 2) / 2 - m * g * y
    eom = sp.diff(lag.diff(q.diff(t)), t) - lag.diff(q)
    acc = sp.solve(eom, q.diff(t, 2))[0]
    a, w = sp.symbols("a w")
    f = sp.lambdify((a, w, m, L, g), acc.subs(q.diff(t), w).subs(q, a))
    s = get_system("simple-pendulum", m=1.7, L=0.8, g=9.81)
    for th, om in rng.uniform(-3, 3, (10, 2)):
        np.testing.assert_allclose(s.rhs(0.0, np.array([th, om])), [om, f(th, om, 1.7, 0.8, 9.81)], rtol=1e-12)


def test_double_pendulum_from_lagrangian(rng):
    t = sp.symbols("t")
    m1, m2, L1, L2, g = sp.symbols("m1 m2 L1 L2 g", positive=True)
    q1, q2 = sp.Function("q1")(t), sp.Function("q2")(t)
    x1, y1 = L1 * sp.sin(q1), -L1 * sp.cos(q1)
    x2, y2 = x1 + L2 * sp.sin(q2), y1 - L2 * sp.cos(q2)
    T = m1 * (x1.diff(t) ** 2 + y1.diff(t) ** 2) / 2 + m2 * (x2.diff(t) ** 2 + y2.diff(t) ** 2) / 2
    V = m1 * g * y1 + m2 * g * y2
    a, b, u, v, P1, P2 = sp.symbols("a b u v P1 P2")
    plain = lambda e: e.subs({q1.diff(t): u, q2.diff(t): v}).subs({q1: a, q2: b})  # noqa: E731
    lag = plain(sp.expand(T - V))
    p1, p2 = lag.diff(u), lag.diff(v)
    rates = sp.solve([p1 - P1, p2 - P2], [u, v], dict=True)[0]
    # Hamilton's equations: dq/dt from the momenta, dp/dt = dL/dq at the same velocities
    right = [rates[u], rates[v], lag.diff(a).subs(rates), lag.diff(b).subs(rates)]
    f = sp.lambdify((a, b, P1, P2, m1, m2, L1, L2, g), right, "numpy")
    energy = sp.lambdify((a, b, P1, P2, m1, m2, L1, L2, g), (rates[u] * P1 + rates[v] * P2 - lag.subs(rates)), "numpy")
    par = dict(m1=1.3, m2=0.7, L1=0.9, L2=1.4, g=9.81)
    s = get_system("double-pendulum", **par)
    ref = energy(0, 0, 0, 0, *par.values())
    for y in rng.uniform(-3, 3, (12, 4)):
        np.testing.assert_allclose(s.rhs(0.0, y), f(*y, *par.values()), rtol=1e-10, atol=1e-10)
        ours = s.energy(0.0, y) - s.energy(0.0, np.zeros(4))
        assert ours == pytest.approx(energy(*y, *par.values()) - ref, rel=1e-10)


def test_driven_duffing_from_potential(rng):
    x, v, t = sp.symbols("x v t")
    m, k, c, beta, F0, w = 1.2, 4.0, 0.3, 0.8, 0.9, 1.4
    potential = k * x**2 / 2 + beta * x**4 / 4
    f = sp.lambdify((x, v, t), (-potential.diff(x) - c * v + F0 * sp.cos(w * t)) / m)
    s = get_system("driven-oscillator", m=m, k=k, c=c, beta=beta, F0=F0, w=w)
    for a, b, time in rng.uniform(-2, 2, (10, 3)):
        out = s.rhs(time, np.array([a, b, 0.0]))
        np.testing.assert_allclose(out[:2], [b, f(a, b, time)], rtol=1e-12)
        assert out[2] == pytest.approx((F0 * np.cos(w * time) - c * b) * b, rel=1e-12)  # power put in minus power lost


def test_coupled_oscillators_from_energy(rng):
    n, m, k, kc = 4, 1.5, 7.0, 2.0
    q = sp.symbols(f"q0:{n}")
    V = sum(k * a**2 / 2 for a in q) + sum(kc * (q[i + 1] - q[i]) ** 2 / 2 for i in range(n - 1))
    f = sp.lambdify(q, [-V.diff(a) / m for a in q])
    s = get_system("coupled-oscillators", n=n, m=m, k=k, kc=kc)
    y = rng.normal(size=2 * n)
    np.testing.assert_allclose(s.rhs(0.0, y)[n:], f(*y[:n]), rtol=1e-12)


@pytest.mark.parametrize("n", [-2.0, -1.5, 0.0, 1.0])
def test_central_force_from_potential(rng, n):
    x, y = sp.symbols("x y", real=True)
    k, r0, m = 1.4, 0.7, 2.0
    r = sp.sqrt(x**2 + y**2)
    U = k * r0 / (n + 1) * (r / r0) ** (n + 1) if n != -1 else k * r0 * sp.log(r)
    f = sp.lambdify((x, y), [-U.diff(x) / m, -U.diff(y) / m])
    s = get_system("central-force", n=n, k=k, r0=r0, m=m)
    state = np.array([0.8, -0.5, 0.3, 0.2])
    np.testing.assert_allclose(s.rhs(0.0, state)[2:], f(0.8, -0.5), rtol=1e-11)


def test_restricted_three_body_from_rotating_frame(rng):
    """Lagrangian in the frame that turns with the two bodies: v = r' + omega x r."""
    t, mu = sp.symbols("t mu", positive=True)
    X, Y = sp.Function("X")(t), sp.Function("Y")(t)
    vx, vy = X.diff(t) - Y, Y.diff(t) + X
    r1, r2 = sp.sqrt((X + mu) ** 2 + Y**2), sp.sqrt((X - 1 + mu) ** 2 + Y**2)
    lag = (vx**2 + vy**2) / 2 + (1 - mu) / r1 + mu / r2
    eq = [sp.diff(lag.diff(q.diff(t)), t) - lag.diff(q) for q in (X, Y)]
    acc = sp.solve(eq, [X.diff(t, 2), Y.diff(t, 2)], dict=True)[0]
    x, y, u, v = sp.symbols("x y u v")
    f = sp.lambdify(
        (x, y, u, v, mu), [acc[q.diff(t, 2)].subs({X.diff(t): u, Y.diff(t): v}).subs({X: x, Y: y}) for q in (X, Y)]
    )
    s = get_system("restricted-three-body", mu=0.0121)
    for state in rng.uniform(-1.4, 1.4, (10, 4)):
        np.testing.assert_allclose(s.rhs(0.0, state)[2:], f(*state, 0.0121), rtol=1e-10)


def test_henon_heiles_from_potential(rng):
    x, y = sp.symbols("x y")
    V = (x**2 + y**2) / 2 + sp.Rational(7, 10) * (x**2 * y - y**3 / 3)
    f = sp.lambdify((x, y), [-V.diff(x), -V.diff(y)])
    s = get_system("henon-heiles", lam=0.7)
    for state in rng.uniform(-1, 1, (10, 4)):
        np.testing.assert_allclose(s.rhs(0.0, state), [state[2], state[3], *f(state[0], state[1])], rtol=1e-12)


@pytest.mark.parametrize("kappa", [1.0, 0.0])
def test_schwarzschild_geodesic_from_metric(rng, kappa):
    """Christoffel symbols of the Schwarzschild metric (M = 1), equatorial plane."""
    T, r, phi, th = coords = sp.symbols("T r phi theta", positive=True)
    f = 1 - 2 / r
    g = sp.diag(-f, 1 / f, r**2 * sp.sin(th) ** 2, r**2)
    ginv = g.inv()

    def gamma(a, b, c):
        return (
            sum(
                ginv[a, d] * (g[d, b].diff(coords[c]) + g[d, c].diff(coords[b]) - g[b, c].diff(coords[d]))
                for d in range(4)
            )
            / 2
        )

    ut, ur, up = sp.symbols("ut ur up")
    vel = (ut, ur, up, 0)
    acc_r = -sum(gamma(1, b, c) * vel[b] * vel[c] for b in range(4) for c in range(4)).subs(th, sp.pi / 2)
    fn = sp.lambdify((r, ut, ur, up), sp.simplify(acc_r))
    s = get_system("schwarzschild-orbit", kappa=kappa, L=3.9, E=0.97)
    names = list(s.space.names)
    for radius, u in zip(rng.uniform(4, 30, 8), rng.uniform(-0.2, 0.2, 8)):
        L = 3.9
        energy = np.sqrt(u**2 + (1 - 2 / radius) * (kappa + L**2 / radius**2))  # normalisation of the four-velocity
        s = get_system("schwarzschild-orbit", kappa=kappa, L=L, E=float(energy))
        y = np.zeros(4)
        y[names.index("r")], y[names.index("u")] = radius, u
        out = dict(zip(names, s.rhs(0.0, y)))
        assert out["phi"] == pytest.approx(L / radius**2, rel=1e-12)
        assert out["t"] == pytest.approx(energy / (1 - 2 / radius), rel=1e-12)
        assert out["r"] == pytest.approx(u, rel=1e-12)
        assert out["u"] == pytest.approx(float(fn(radius, energy / (1 - 2 / radius), u, L / radius**2)), rel=1e-9)


def test_solar_system_forces_pair_by_pair(rng):
    """Newton's law written out as a plain double loop."""
    s = get_system("n-body", scene="cluster", n=7, softening=0.05)
    m, n, G = np.asarray(s.masses(), float), 7, s.p.G
    pos, vel = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    acc = np.zeros((n, 3))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = pos[j] - pos[i]
                acc[i] += G * m[j] * d / (d @ d + 0.05**2) ** 1.5
    out = s.rhs(0.0, np.concatenate([pos.ravel(), vel.ravel()]))
    np.testing.assert_allclose(out[: 3 * n], vel.ravel())
    np.testing.assert_allclose(out[3 * n :], acc.ravel(), rtol=1e-11)


def test_weak_field_precession_from_first_order_perturbation():
    """u'' + u = 1/p + eps u^2 perturbed once: the secular term gives 2 pi * 3 M / p."""
    e, p, M, phi = sp.symbols("e p M phi", positive=True)
    u0 = (1 + e * sp.cos(phi)) / p
    resonant = (
        sp.integrate(sp.expand(3 * M * u0**2) * sp.cos(phi), (phi, 0, 2 * sp.pi)) / sp.pi
    )  # coefficient of cos(phi)
    advance = sp.simplify(2 * sp.pi * resonant / (2 * e / p))
    from scisim.relativity import schwarzschild as sch

    assert sch.precession_weak_field(1000.0) == pytest.approx(float(advance.subs({M: 1, p: 1000})), rel=1e-12)
