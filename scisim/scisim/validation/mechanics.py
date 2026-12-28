"""Classical mechanics checks."""

import numpy as np

from ..catalog import get_system
from ..core.simulation import simulate
from ..mechanics.orbits import KeplerOrbit
from ..nonlinear.stability import equilibrium_analysis, floquet_multipliers
from .registry import check

LAB = "mechanics"


@check(LAB, "Simple pendulum", "analytic", "Swinging trajectory against Jacobi elliptic functions", 1e-9)
def pendulum_swing():
    r = simulate("simple-pendulum", {"theta": 2.5}, t_end=10, dt=0.002, solver="yoshida6", error="exact")
    return r.error.maximum, 0.0


@check(LAB, "Simple pendulum", "analytic", "Rotating trajectory against Jacobi elliptic functions", 1e-9)
def pendulum_rotation():
    r = simulate("simple-pendulum", {"theta": 0.3, "omega": -7.0}, t_end=10, dt=0.002, solver="yoshida6", error="exact")
    return r.error.maximum, 0.0


@check(LAB, "Simple pendulum", "limit", "Period at 0.01 rad tends to the harmonic value", 1e-5)
def pendulum_small_angle():
    s = get_system("simple-pendulum")
    r = simulate(
        s, {"theta": 0.01}, t_end=3 * s.small_angle_period(), dt=0.001, solver="yoshida4", samples=6000, error="none"
    )
    up = np.nonzero((r["theta"][:-1] < 0) & (r["theta"][1:] >= 0))[0]
    cross = r.t[up] - r["theta"][up] * (r.t[up + 1] - r.t[up]) / (r["theta"][up + 1] - r["theta"][up])
    return float(np.diff(cross).mean()), s.small_angle_period()


@check(LAB, "Simple pendulum", "conservation", "Verlet energy error stays below (omega h)^2 over 1000 periods", 1.0)
def pendulum_energy():
    h = 0.02
    r = simulate("simple-pendulum", {"theta": 2.0}, t_end=2000, dt=h, solver="verlet", error="none")
    return r.conservation[0].max_drift / (9.81 * h**2), 0.0


@check(LAB, "Double pendulum", "limit", "Small-angle normal frequencies equal sqrt((2 -+ sqrt 2) g/L)", 1e-9)
def double_modes():
    eq = equilibrium_analysis(get_system("double-pendulum"))[0]
    w = np.sort(np.abs(eq.eigenvalues.imag))[::2]
    return w, np.sqrt((2 + np.array([-1, 1]) * np.sqrt(2)) * 9.81)


@check(LAB, "Double pendulum", "conservation", "Without gravity the total angular momentum is constant", 1e-12)
def double_free():
    r = simulate(
        get_system("double-pendulum", g=0.0),
        {"theta1": 0.5, "theta2": 1.5, "p1": 4.0, "p2": 1.0},
        t_end=20,
        dt=0.005,
        error="none",
    )
    return r.invariant("Angular momentum").max_drift, 0.0


@check(LAB, "Double pendulum", "cross-check", "Chaotic motion for 5 s: Gauss-Legendre 4 against SciPy DOP853", 1e-6)
def double_cross():
    r = simulate("double-pendulum", t_end=5, dt=0.001, solver="gauss4", error="reference")
    return r.error.maximum, 0.0


@check(LAB, "Coupled oscillators", "analytic", "Eight masses against the normal-mode solution", 1e-8)
def coupled_exact():
    r = simulate(
        get_system("coupled-oscillators", n=8, k=0.5, kc=40.0), t_end=20, dt=0.002, solver="yoshida6", error="exact"
    )
    return r.error.maximum, 0.0


@check(LAB, "Coupled oscillators", "analytic", "Mode frequencies against (k + 2 kc (1 - cos(j pi/N)))/m", 1e-12)
def coupled_frequencies():
    s = get_system("coupled-oscillators", n=6, m=2.0, k=3.0, kc=5.0)
    return s.normal_modes()[0], np.sqrt((3.0 + 10.0 * (1 - np.cos(np.arange(6) * np.pi / 6))) / 2.0)


@check(
    LAB,
    "Damped harmonic oscillator",
    "analytic",
    "Under-, critically and over-damped motion against closed forms",
    1e-8,
)
def damped_exact():
    return max(
        simulate(get_system("damped-oscillator", c=c), t_end=6, dt=0.001, solver="rk4", error="exact").error.maximum
        for c in (0.6, 10.0, 40.0)
    ), 0.0


@check(LAB, "Damped harmonic oscillator", "conservation", "Energy lost equals heat produced", 1e-9)
def damped_balance():
    return simulate("damped-oscillator", t_end=15, dt=0.002, solver="rk4", error="none").conservation[0].max_drift, 0.0


@check(LAB, "Driven oscillator", "analytic", "Steady amplitude against the resonance formula", 1e-6)
def driven_amplitude():
    s = get_system("driven-oscillator", c=0.5)
    r = simulate(s, t_end=120, dt=0.002, solver="rk4", samples=60000, error="none")
    tail = r["x"][r.t > 100]
    return float((tail.max() - tail.min()) / 2), s.steady_state()[0]


@check(LAB, "Driven oscillator", "limit", "Slow drive gives the static displacement F0/k", 1e-3)
def driven_static():
    return get_system("driven-oscillator", w=0.05).steady_state()[0], 0.25


@check(LAB, "Driven oscillator", "conservation", "Energy gained equals net work, with the cubic spring on", 1e-7)
def driven_balance():
    return simulate(
        get_system("driven-oscillator", k=-1.0, beta=1.0, F0=0.5, w=1.2),
        {"x": 1.0},
        t_end=100,
        dt=0.005,
        solver="rk4",
        error="none",
    ).conservation[0].max_drift, 0.0


@check(
    LAB,
    "Central-force motion",
    "analytic",
    "Apsidal angle of near-circular orbits is pi/sqrt(n+3) for n = -2.5 ... 2",
    1e-4,
)
def central_apsides():
    measured, exact = [], []
    for n in (-2.5, -2.0, -1.0, 0.0, 1.0, 2.0):
        s = get_system("central-force", n=n)
        r = simulate(s, {"vy": 1.004}, t_end=40, dt=0.002, solver="yoshida4", samples=20000, error="none")
        rad = np.hypot(r["x"], r["y"])
        phi = np.unwrap(np.arctan2(r["y"], r["x"]))
        i = (
            np.nonzero(
                (rad[1:-1] > rad[:-2]) & (rad[1:-1] >= rad[2:]) | (rad[1:-1] < rad[:-2]) & (rad[1:-1] <= rad[2:])
            )[0]
            + 1
        )
        # refine each turning point with a parabola through three samples
        d = 0.5 * (rad[i - 1] - rad[i + 1]) / (rad[i - 1] - 2 * rad[i] + rad[i + 1])
        at = phi[i] + d * (phi[i + 1] - phi[i - 1]) / 2
        measured.append(float((at[-1] - at[0]) / (len(at) - 1)))
        exact.append(np.pi / np.sqrt(n + 3))
    return measured, exact


@check(LAB, "Kepler orbit", "analytic", "Eccentric orbit (e = 0.7) against Kepler's equation", 1e-9)
def kepler_exact():
    r = simulate("kepler", KeplerOrbit.initial_state(1.0, 0.7), t_end=5, dt=0.0005, solver="yoshida8", error="exact")
    return r.error.maximum, 0.0


@check(LAB, "Kepler orbit", "analytic", "Kepler's third law: T = a^(3/2) years for a = 0.387, 1 and 5.2 AU", 1e-7)
def kepler_third_law():
    out = []
    for a in (0.387, 1.0, 5.2):
        y0 = KeplerOrbit.initial_state(a, 0.3)
        r = simulate("kepler", y0, t_end=1.2 * a**1.5, dt=a**1.5 / 4000, solver="yoshida6", samples=4800, error="none")
        phi = np.unwrap(np.arctan2(r["y"], r["x"]))
        k = int(np.argmax(phi >= 2 * np.pi))
        # Newton step from the sample next to one full turn
        rate = (r["x"][k] * r["vy"][k] - r["y"][k] * r["vx"][k]) / (r["x"][k] ** 2 + r["y"][k] ** 2)
        out.append(r.t[k] - (phi[k] - 2 * np.pi) / rate)
    return np.array(out) / np.array([0.387, 1.0, 5.2]) ** 1.5, np.ones(3)


@check(LAB, "Kepler orbit", "conservation", "Eccentricity vector, energy and angular momentum are constant", 1e-9)
def kepler_invariants():
    r = simulate("kepler", KeplerOrbit.initial_state(1.0, 0.5), t_end=20, dt=0.0005, solver="yoshida6", error="none")
    return max(c.max_drift for c in r.conservation), 0.0


@check(LAB, "N-body gravity", "limit", "Two bodies follow the Kepler solution with mu = G(m1+m2)", 1e-9)
def nbody_two():
    s = get_system("three-body", m1=1.0, m2=0.5, m3=0.001)
    # remove the third body's influence by giving it no mass
    s.p.m3 = 0.0
    k = KeplerOrbit()
    k.p.mu = 1.5
    rel = np.array([1.0, 0.0, 0.1, 1.1])
    y0 = np.concatenate([-rel[:2] / 3, 2 * rel[:2] / 3, [50.0, 50.0], -rel[2:] / 3, 2 * rel[2:] / 3, [0.0, 0.0]])
    r = simulate(s, y0, t_end=20, dt=0.002, solver="yoshida6", error="none")
    got = np.vstack([r.y[2:4] - r.y[0:2], r.y[8:10] - r.y[6:8]])
    ref = k.exact(r.t, rel)
    return np.max(np.abs(got - ref)) / np.max(np.abs(ref)), 0.0


@check(LAB, "N-body gravity", "conservation", "Solar system for 10 years: energy, momentum and angular momentum", 1e-7)
def nbody_solar():
    r = simulate(get_system("n-body", scene="solar"), t_end=10, dt=0.001, solver="yoshida4", error="none")
    return max(c.max_drift for c in r.conservation), 0.0


@check(
    LAB,
    "N-body gravity",
    "published",
    "Orbital period of Jupiter from the simulation (years)",
    2e-3,
    source="JPL mean elements: 11.862 yr",
)
def nbody_jupiter():
    r = simulate(get_system("n-body", scene="outer"), t_end=13, dt=0.005, solver="yoshida4", samples=2600, error="none")
    phi = np.unwrap(np.arctan2(r["y2"] - r["y1"], r["x2"] - r["x1"]))
    return float(np.interp(phi[0] + 2 * np.pi, phi, r.t)), 11.862


@check(
    LAB,
    "Three-body problem",
    "published",
    "The figure-eight orbit closes after T = 6.32591398",
    1e-6,
    absolute=True,
    source="Chenciner and Montgomery 2000",
)
def figure_eight():
    s = get_system("three-body")
    r = simulate(s, t_end=6.32591398, dt=0.001, solver="yoshida6", error="none")
    return np.max(np.abs(r.y[:, -1] - r.y[:, 0])), 0.0


@check(LAB, "Three-body problem", "analytic", "Equilateral triangle rotates rigidly", 1e-9)
def lagrange_triangle():
    return simulate(
        get_system("three-body", scene="lagrange", m1=3.0, m2=2.0), t_end=4, dt=0.001, solver="yoshida6", error="exact"
    ).error.maximum, 0.0


@check(
    LAB,
    "Three-body problem",
    "published",
    "Pythagorean problem: the lightest body has positive two-body energy at t = 70, the other two form a binary",
    0.0,
    absolute=True,
    source="Szebehely and Peters 1967",
)
def pythagorean():
    s = get_system("three-body", scene="pythagorean", m1=3.0, m2=4.0, m3=5.0)
    r = simulate(s, t_end=70, solver="rk45", rtol=1e-13, atol=1e-13, error="none")
    y, m = r.y[:, -1], np.array([3.0, 4.0, 5.0])
    x, v = y[:6].reshape(3, 2), y[6:].reshape(3, 2)
    pair = (m[1] * x[1] + m[2] * x[2]) / 9, (m[1] * v[1] + m[2] * v[2]) / 9
    outer = 0.5 * ((v[0] - pair[1]) ** 2).sum() - 12 / np.linalg.norm(x[0] - pair[0])
    inner = 0.5 * ((v[1] - v[2]) ** 2).sum() - 9 / np.linalg.norm(x[1] - x[2])
    return float(outer > 0 and inner < 0), 1.0


@check(
    LAB,
    "Restricted three-body problem",
    "analytic",
    "Earth-Moon points L1, L2, L3 against the roots of Euler's quintic equations",
    1e-9,
)
def lagrange_points():
    mu = 0.0121505843
    root = lambda *c: next(z.real for z in np.roots(c) if abs(z.imag) < 1e-12 and z.real > 0)  # noqa: E731
    exact = [
        1 - mu - root(1, mu - 3, 3 - 2 * mu, -mu, 2 * mu, -mu),
        1 - mu + root(1, 3 - mu, 3 - 2 * mu, -mu, -2 * mu, -mu),
        -mu - root(1, 2 + mu, 1 + 2 * mu, mu - 1, 2 * mu - 2, mu - 1),
    ]
    p = get_system("restricted-three-body", mu=mu).lagrange_points()
    return [p["L1"][0], p["L2"][0], p["L3"][0]], exact


@check(
    LAB,
    "Restricted three-body problem",
    "analytic",
    "L4 loses stability at the Routh mass ratio (1 - sqrt(23/27))/2",
    1e-6,
)
def routh():
    lo, hi = 0.03, 0.05
    for _ in range(40):
        mid = (lo + hi) / 2
        s = get_system("restricted-three-body", mu=mid)
        growth = np.max(np.linalg.eigvals(s.jacobian(0, s.equilibria()[3][1])).real)
        lo, hi = (mid, hi) if growth < 1e-6 else (lo, mid)
    return lo, (1 - np.sqrt(23 / 27)) / 2


@check(LAB, "Restricted three-body problem", "conservation", "Jacobi constant over 20 time units", 1e-9)
def jacobi_constant():
    return simulate(
        "restricted-three-body", t_end=20, solver="rk45", rtol=1e-12, atol=1e-12, error="none"
    ).conservation[0].max_drift, 0.0


@check(
    LAB,
    "Three-body problem",
    "cross-check",
    "Floquet multipliers of the figure-eight multiply to 1 (symplectic map)",
    1e-6,
)
def figure_eight_monodromy():
    s = get_system("three-body")
    w, _, M = floquet_multipliers(s, s.initial(), 6.32591398)
    return float(np.linalg.det(M)), 1.0


@check(LAB, "Coupled oscillators", "limit", "Without coupling every mass swings at sqrt(k/m)", 1e-12)
def coupled_free():
    return get_system("coupled-oscillators", n=4, m=2.0, k=3.0, kc=0.0).normal_modes()[0], np.full(4, np.sqrt(1.5))


@check(LAB, "Coupled oscillators", "conservation", "Energy of eight masses over 100 s", 1e-9)
def coupled_energy():
    s = get_system("coupled-oscillators", n=8, k=0.5, kc=40.0)
    return simulate(s, t_end=100, dt=0.002, solver="yoshida6", error="none").conservation[0].max_drift, 0.0


@check(LAB, "Damped harmonic oscillator", "limit", "Without friction the motion is x0 cos(sqrt(k/m) t)", 1e-8)
def damped_free():
    s = get_system("damped-oscillator", c=0.0)
    r = simulate(s, {"x": 1.0, "v": 0.0}, t_end=20, dt=0.001, solver="rk4", error="none")
    return r["x"], np.cos(np.sqrt(s.p.k / s.p.m) * r.t)


@check(LAB, "Central-force motion", "limit", "An inverse-square force gives the Kepler ellipse", 1e-9)
def central_kepler():
    s, orbit = get_system("central-force", n=-2.0), KeplerOrbit()
    orbit.p.mu = s.p.k / s.p.m
    y0 = np.array([1.0, 0.0, 0.0, 1.2])
    r = simulate(s, y0, t_end=20, dt=0.001, solver="yoshida8", error="none")
    return r.y, orbit.exact(r.t, y0)


@check(LAB, "Central-force motion", "conservation", "Energy and angular momentum for n = 1.5", 1e-9)
def central_invariants():
    r = simulate(get_system("central-force", n=1.5), {"vy": 0.6}, t_end=100, dt=0.002, solver="yoshida6", error="none")
    return max(c.max_drift for c in r.conservation), 0.0


@check(LAB, "Kepler orbit", "limit", "At e = 0 the orbit is a circle with speed sqrt(mu/r)", 1e-10)
def kepler_circle():
    s = get_system("kepler")
    r = simulate(s, KeplerOrbit.initial_state(1.0, 0.0), t_end=5, dt=0.001, solver="yoshida8", error="none")
    radius, speed = np.hypot(r["x"], r["y"]), np.hypot(r["vx"], r["vy"])
    return [radius.min(), radius.max(), speed.min() / np.sqrt(s.p.mu), speed.max() / np.sqrt(s.p.mu)], np.ones(4)


@check(
    LAB,
    "Three-body problem",
    "limit",
    "A third body without mass moves as in the restricted three-body problem",
    1e-8,
)
def three_to_restricted():
    mu, start = 0.0121505843, np.array([0.5, 0.0, 0.1, 0.9])  # position and velocity in the rotating frame
    accurate = dict(t_end=3, solver="dop853", rtol=1e-12, atol=1e-12, error="none")
    small = simulate(get_system("restricted-three-body", mu=mu), start, **accurate)
    s = get_system("three-body", m1=1 - mu, m2=mu, m3=0.001)
    s.p.m3 = 0.0
    x, y, vx, vy = start
    y0 = np.array([-mu, 0, 1 - mu, 0, x, y, 0, -mu, 0, 1 - mu, vx - y, vy + x])
    full = simulate(s, y0, **accurate)
    X, Y = full.y[4:6, -1]
    c, sn = np.cos(3.0), np.sin(3.0)
    return [c * X + sn * Y, -sn * X + c * Y], small.y[:2, -1]


@check(LAB, "Three-body problem", "conservation", "Energy, momentum and angular momentum of the figure-eight", 1e-8)
def three_invariants():
    r = simulate(get_system("three-body"), t_end=50, dt=0.001, solver="yoshida6", error="none")
    return max(c.max_drift for c in r.conservation), 0.0


@check(
    LAB,
    "Restricted three-body problem",
    "limit",
    "For a light second body L1 and L2 lie at the distance (mu/3)^(1/3)",
    2e-3,
)
def hill_radius():
    mu = 1e-7
    p = get_system("restricted-three-body", mu=mu).lagrange_points()
    return [1 - mu - p["L1"][0], p["L2"][0] - (1 - mu)], [(mu / 3) ** (1 / 3)] * 2
