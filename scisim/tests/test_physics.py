"""Independent checks of the physics labs. Every reference value is computed here with SciPy
or plain formulas, not taken from the package."""

import math

import numpy as np
import pytest
from scipy import constants as C
from scipy import integrate, optimize, special

from scisim import simulate
from scisim.catalog import get_system

# -- mechanics and nonlinear dynamics ---------------------------------------------------------


@pytest.mark.parametrize("theta0", [0.1, 1.5, 3.0])
def test_pendulum_period(theta0):
    """T = 4 sqrt(L/g) K(sin^2(theta0/2)); the angle returns after one period."""
    T = 4 * math.sqrt(1 / 9.81) * special.ellipk(math.sin(theta0 / 2) ** 2)
    r = simulate(
        get_system("simple-pendulum"),
        {"theta": theta0, "omega": 0.0},
        t_end=T,
        solver="yoshida8",
        dt=T / 4000,
        error="none",
    )
    assert r.y[0, -1] == pytest.approx(theta0, abs=1e-8)
    assert r.y[0, len(r.t) // 2] == pytest.approx(-theta0, abs=0.01 * theta0)


def test_kepler_against_kepler_equation():
    e, mu = 0.6, 4 * math.pi**2
    r = simulate(
        get_system("kepler"),
        {"x": 1 - e, "y": 0, "vx": 0, "vy": math.sqrt(mu * (1 + e) / (1 - e))},
        t_end=1.7,
        solver="dop853",
        rtol=1e-12,
        atol=1e-13,
        samples=30,
        error="none",
    )
    for t, x, y in zip(r.t, r.y[0], r.y[1]):
        M = 2 * math.pi * t
        E = optimize.brentq(lambda E: E - e * math.sin(E) - M, M - 1, M + 1, xtol=1e-14)
        assert (x, y) == pytest.approx((math.cos(E) - e, math.sqrt(1 - e * e) * math.sin(E)), abs=1e-8)


def test_lagrange_points_are_equilibria():
    s = get_system("restricted-three-body")
    points = s.equilibria()
    assert len(points) == 5
    for name, state in points.items() if isinstance(points, dict) else points:
        np.testing.assert_allclose(s.rhs(0.0, np.asarray(state, float)), 0, atol=1e-10, err_msg=str(name))


@pytest.mark.parametrize("r,period", [(2.8, 1), (3.2, 2), (3.5, 4), (3.55, 8), (3.835, 3)])
def test_logistic_periods(r, period):
    from scisim.nonlinear import logistic

    x = 0.3
    for _ in range(50_000):
        x = r * x * (1 - x)
    orbit = [x]
    for _ in range(63):
        orbit.append(r * orbit[-1] * (1 - orbit[-1]))
    mine = next(k for k in range(1, 64) if abs(orbit[k] - orbit[0]) < 1e-8)
    assert mine == period == logistic.period(r)


def test_logistic_exponent_at_four_is_ln_two():
    from scisim.nonlinear import logistic

    assert float(np.ravel(logistic.lyapunov(4.0, n=200_000))[0]) == pytest.approx(math.log(2), abs=0.003)


def test_lorenz_exponents_sum_to_the_divergence():
    from scisim.nonlinear.lyapunov import kaplan_yorke, lyapunov_spectrum

    r = lyapunov_spectrum(get_system("lorenz"), t_total=200, transient=20)
    assert r.exponents.sum() == pytest.approx(-(10 + 1 + 8 / 3), rel=1e-4)
    assert r.largest == pytest.approx(0.906, abs=0.05)
    assert kaplan_yorke([0.9, 0.0, -14.57]) == pytest.approx(2 + 0.9 / 14.57)


def test_linear_system_exponents_are_real_parts_of_eigenvalues():
    from scisim.nonlinear.lyapunov import lyapunov_spectrum

    s = get_system("damped-oscillator", k=1.0, c=3.0, m=1.0)  # over-damped: two real rates
    r = lyapunov_spectrum(s, {"x": 1.0}, t_total=200, transient=0)
    np.testing.assert_allclose(r.exponents[:2], np.roots([1, 3, 1]).real[::-1], atol=0.02)


def test_poincare_section_of_an_integrable_flow_is_a_curve():
    """With lam = 0 the Henon-Heiles system is two uncoupled oscillators: y^2 + py^2 is constant on the section."""
    from scisim.nonlinear.poincare import poincare_section

    s = get_system("henon-heiles", lam=0.0)
    points, _ = poincare_section(s, np.array([0.0, 0.2, 0.5, 0.1]), index=0, crossings=60)
    np.testing.assert_allclose(points[1] ** 2 + points[3] ** 2, 0.2**2 + 0.1**2, rtol=1e-6)
    np.testing.assert_allclose(points[0], 0, atol=1e-9)


# -- electromagnetism and waves ----------------------------------------------------------------------


def test_coulomb_field_by_direct_sum(rng):
    from scisim.em import electrostatics as es

    q, pos = rng.normal(size=4) * 1e-9, rng.normal(size=(4, 3))
    c = es.Charges(q, pos)
    p = np.array([2.0, -1.0, 3.0])
    d = p - pos
    E = (q[:, None] * d / np.linalg.norm(d, axis=1)[:, None] ** 3).sum(0) / (4 * math.pi * C.epsilon_0)
    np.testing.assert_allclose(np.ravel(c.field(p[None])), E, rtol=1e-6)


def test_loop_field_by_quadrature():
    """Off-axis field of a current loop against numerical integration of Biot-Savart."""
    from scisim.em import magnetostatics as ms

    R, I, p = 0.05, 3.0, np.array([0.03, 0.0, 0.02])

    def integrand(phi, k):
        dl = np.array([-R * math.sin(phi), R * math.cos(phi), 0.0])
        d = p - np.array([R * math.cos(phi), R * math.sin(phi), 0.0])
        return np.cross(dl, d)[k] / np.linalg.norm(d) ** 3

    B = [
        C.mu_0 * I / (4 * math.pi) * integrate.quad(integrand, 0, 2 * math.pi, args=(k,), epsabs=1e-12)[0]
        for k in range(3)
    ]
    np.testing.assert_allclose(np.ravel(ms.coils_field([ms.loop(R, n=2000)], I, p[None])), B, rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(np.ravel(ms.loop_field_exact(I, R, 0.03, 0.02)), [B[0], B[2]], rtol=1e-4)


def test_wave_equation_conserves_energy_and_reflects():
    from scisim.em import waves

    run = waves.wave1d(L=1.0, c=1.0, nx=401, t_end=2.0, courant=0.9, left="fixed", right="fixed", centre=0.3)
    energy = np.asarray(run.energy)
    assert np.ptp(energy) / energy[0] < 1e-10
    np.testing.assert_allclose(run.u[-1], run.u[0], atol=0.01)  # period 2L/c


def test_two_slit_fringes():
    from scisim.em import optics

    lam, d, z = 500e-9, 0.2e-3, 1.0
    y = np.linspace(-4e-3, 4e-3, 4001)
    I = np.asarray(optics.fraunhofer(np.arctan(y / z), lam, 0.02e-3, d, 2))
    peaks = y[1:-1][(I[1:-1] > I[:-2]) & (I[1:-1] > I[2:])]
    assert np.diff(peaks).mean() == pytest.approx(lam * z / d, rel=0.01)


# -- quantum mechanics ------------------------------------------------------------------------------------


def test_harmonic_levels():
    from scisim.quantum import potentials, stationary

    s = stationary.solve_tise(potentials.harmonic, -9, 9, n=1201, states=6, method="fd4")
    np.testing.assert_allclose(s.E, np.arange(6) + 0.5, atol=1e-5)


def test_finite_well_levels_from_the_matching_conditions():
    """k tan(k a/2) = kappa (even) and -k cot(k a/2) = kappa (odd), solved here by bracketing."""
    from scisim.quantum import potentials

    V0, a = 20.0, 2.0
    top = math.sqrt(2 * V0)
    even = lambda k: k * math.sin(k * a / 2) - math.sqrt(2 * V0 - k * k) * math.cos(k * a / 2)  # noqa: E731
    odd = lambda k: k * math.cos(k * a / 2) + math.sqrt(2 * V0 - k * k) * math.sin(k * a / 2)  # noqa: E731
    levels = []
    ks = np.linspace(1e-6, top - 1e-9, 4000)
    for f in (even, odd):
        v = [f(k) for k in ks]
        levels += [optimize.brentq(f, ks[i], ks[i + 1]) ** 2 / 2 for i in range(len(ks) - 1) if v[i] * v[i + 1] < 0]
    np.testing.assert_allclose(potentials.finite_well_energies(V0, a), sorted(levels), rtol=1e-9)


def test_transmission_by_direct_integration():
    """Integrate Schrödinger's equation backwards through a smooth barrier and split the waves."""
    from scisim.quantum import tunnelling

    V = lambda x: 3.0 * math.exp(-x * x)  # noqa: E731
    for E in (1.0, 2.5, 4.0):
        k = math.sqrt(2 * E)
        start = np.array([np.exp(1j * k * 8), 1j * k * np.exp(1j * k * 8)])
        sol = integrate.solve_ivp(lambda x, y: [y[1], 2 * (V(x) - E) * y[0]], (8, -8), start, rtol=1e-11, atol=1e-12)
        psi, dpsi = sol.y[:, -1]
        incoming = (psi + dpsi / (1j * k)) / 2
        T = float(tunnelling.transfer_matrix([E], *tunnelling.layers(lambda x: 3 * np.exp(-(x**2)), -8, 8, 2000))[0][0])
        assert T == pytest.approx(1 / abs(incoming) ** 2, rel=1e-3)


# -- relativity --------------------------------------------------------------------------------------------------


def test_mercury_precession_with_constants():
    from scisim.relativity import astro

    GM, a, e = 1.32712440018e20, 5.790905e10, 0.20563
    per_orbit = 6 * math.pi * GM / (C.c**2 * a * (1 - e * e))
    orbits = 100 * 365.25 * 86400 / (2 * math.pi * math.sqrt(a**3 / GM))
    arcsec = math.degrees(per_orbit * orbits) * 3600
    assert arcsec == pytest.approx(42.98, abs=0.01)
    assert astro.advance_per_century("Mercury", "weak") == pytest.approx(arcsec, rel=2e-4)


def test_deflection_by_quadrature():
    """Exact bending angle: 2 int_0^u0 du / sqrt(1/b^2 - u^2 + 2u^3) - pi, with M = 1."""
    from scisim.relativity import schwarzschild as sch

    for b in (6.0, 10.0, 100.0):
        r0 = max(np.roots([1, 0, -b * b, 2 * b * b]).real)
        f = lambda s: (
            2 / r0 * 2 * s / math.sqrt(max(1 / b**2 - ((1 - s * s) / r0) ** 2 + 2 * ((1 - s * s) / r0) ** 3, 1e-300))
        )  # noqa: E731
        angle = integrate.quad(f, 0, 1, epsabs=1e-10, limit=400)[0] - math.pi
        assert float(sch.deflection_integral(b)) == pytest.approx(angle, rel=1e-5)
        assert sch.trace_ray(b).deflection == pytest.approx(angle, rel=1e-5)


def test_innermost_stable_orbit():
    """V_eff has an inflection point at r = 6 for L^2 = 12."""
    from scisim.relativity import schwarzschild as sch

    r, e = 6.0, 1e-3
    V = lambda x: float(sch.effective_potential(x, math.sqrt(12)))  # noqa: E731
    assert (V(r + e) - V(r - e)) / (2 * e) == pytest.approx(0, abs=1e-8)
    assert (V(r + e) - 2 * V(r) + V(r - e)) / e**2 == pytest.approx(0, abs=1e-7)


def test_satellite_clock():
    from scisim.relativity import astro

    GM, r, R = 3.986004418e14, 26_561_700.0, 6_371_000.0
    rate = lambda pot, v: math.sqrt(1 - 2 * pot / C.c**2 - v**2 / C.c**2)  # noqa: E731
    gain = rate(GM / r, math.sqrt(GM / r)) / rate(GM / R, 465.1) - 1
    out = astro.gps_offset()
    net = out["net"] if isinstance(out, dict) else out[-1]
    assert net == pytest.approx(gain * 86400e6, rel=0.002)


# -- machine learning ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", ["decay", "oscillator", "pendulum", "heat", "burgers", "advection", "poisson"])
def test_network_loss_gradient_by_finite_differences(problem):
    from scisim.ml import pinn
    from scisim.ml.network import JetMLP

    p = pinn.PROBLEMS[problem]()
    X = pinn.collocation_points(p, 24, 0)
    net = JetMLP((len(p.inputs), 6, 6, 1), p.low, p.high, p.first, p.second)
    theta = np.concatenate(
        [net.init(3), 0.2 * np.ones(len(p.unknown))]
    )  # the equation's coefficients are trainable too
    for constraint in ("hard", "soft") if getattr(p, "hard", True) else ("soft",):
        loss = pinn.Loss(p, net, X, constraint, data=(X[:7], np.ones(7)), unknown=p.unknown)
        value, grad = loss(theta)
        d = np.random.default_rng(1).normal(size=theta.size)
        e = 1e-6
        numeric = (loss(theta + e * d)[0] - loss(theta - e * d)[0]) / (2 * e)
        assert grad @ d == pytest.approx(numeric, rel=1e-5), constraint
        assert np.isfinite(value)


def test_physics_informed_network_solves_decay():
    from scisim.ml import pinn

    r = pinn.train(pinn.PROBLEMS["decay"](), adam=200, lbfgs=600, seed=1)
    t = np.linspace(0, r.problem.high[0], 50)[:, None]
    assert np.abs(np.ravel(r.predict(t)) - np.exp(-t[:, 0])).max() < 1e-3


def test_sparse_regression_finds_the_lorenz_equations():
    from scisim.ml import sysid

    f = lambda t, y: [10 * (y[1] - y[0]), y[0] * (28 - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]]  # noqa: E731
    t = np.arange(0, 20, 0.002)
    X = integrate.solve_ivp(f, (0, 20), [-8, 7, 27], t_eval=t, rtol=1e-10, atol=1e-12).y.T
    m = sysid.sindy(X, 0.002, names=("x", "y", "z"))
    found = {
        (lab, n): m.coefficients[i, j]
        for i, lab in enumerate(m.labels)
        for j, n in enumerate("xyz")
        if m.coefficients[i, j]
    }
    truth = {
        ("x", "x"): -10,
        ("y", "x"): 10,
        ("x", "y"): 28,
        ("y", "y"): -1,
        ("x z", "y"): -1,
        ("z", "z"): -8 / 3,
        ("x y", "z"): 1,
    }
    assert found.keys() == truth.keys()
    assert all(found[k] == pytest.approx(truth[k], rel=0.01) for k in truth)


def test_parameter_estimation_recovers_the_truth():
    from scisim.ml import estimation

    s = get_system("damped-oscillator", m=1.0, k=9.0, c=0.5)
    t = np.linspace(0, 6, 80)
    w = math.sqrt(9 - 0.0625)
    clean = np.exp(-0.25 * t) * (np.cos(w * t) + 0.25 / w * np.sin(w * t))
    data = clean + np.random.default_rng(0).normal(0, 0.02, t.size)
    est = estimation.fit_least_squares(s, ("k", "c"), t, data[None], {"k": 7.0, "c": 1.0}, np.array([1.0, 0.0, 0.0]))
    for name, true in (("k", 9.0), ("c", 0.5)):
        assert abs(est.values[name] - true) < 4 * est.stderr[name]
        assert est.stderr[name] < 0.05 * true


def test_torch_gradients_equal_numpy():
    from scisim.ml import pinn, torch_backend
    from scisim.ml.network import JetMLP

    if not torch_backend.available():
        pytest.skip("PyTorch is not installed")
    p = pinn.PROBLEMS["burgers"]()
    X, net = pinn.collocation_points(p, 32, 0), JetMLP((2, 8, 8, 1), p.low, p.high, p.first, p.second)
    theta = net.init(0)
    a, b = pinn.Loss(p, net, X, "hard", 10.0)(theta), torch_backend.TorchLoss(p, net, X, "hard", 10.0)(theta)
    assert a[0] == pytest.approx(b[0], rel=1e-10)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-8, atol=1e-10)


# -- numerical methods lab ------------------------------------------------------------------------------------------------


def test_order_estimate_ignores_round_off_and_saturation():
    from scisim.numerics.convergence import estimate_order

    h = 2.0 ** -np.arange(1, 14)
    e = np.minimum(3 * h**4, 0.5) + 1e-14
    assert estimate_order(h, e).order == pytest.approx(4, abs=0.05)


def test_measured_stability_limits():
    from scisim.numerics import stability

    assert stability.oscillator_limit("verlet") == pytest.approx(2, abs=1e-3)
    assert stability.oscillator_limit("rk4") == pytest.approx(2 * math.sqrt(2), abs=1e-3)
    assert stability.real_axis_limit("rk4") == pytest.approx(2.785, abs=1e-2)
    assert stability.oscillator_limit("euler") < 1e-3
    assert stability.heat_limit("ftcs") == pytest.approx(0.5, abs=0.01)


def test_uncertainty_spreads_as_the_tangent_flow():
    from scisim.numerics.propagation import uncertainty_growth

    _, ensemble, linear = uncertainty_growth(
        get_system("simple-pendulum"), {"theta": 1.0}, t_end=3.0, relative=1e-4, members=2000
    )
    np.testing.assert_allclose(linear, ensemble, atol=0.08 * ensemble.max(), rtol=0)
