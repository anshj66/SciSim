"""Nonlinear dynamics checks."""

import numpy as np

from ..catalog import get_system
from ..core.simulation import simulate
from ..nonlinear import bifurcation, logistic, lyapunov, poincare
from ..nonlinear.stability import equilibrium_analysis
from .registry import check

LAB = "nonlinear"


@check(LAB, "Logistic map", "analytic", "Exponent at r = 4 equals ln 2", 2e-3)
def logistic_ln2():
    x0 = np.random.default_rng(0).uniform(0.1, 0.9, 200)
    return float(np.mean([logistic.lyapunov(4.0, x, n=5000) for x in x0])), np.log(2)


@check(LAB, "Logistic map", "analytic", "Orbit at r = 4 equals sin^2(2^n arcsin sqrt(x0)) for 15 steps", 1e-9)
def logistic_exact():
    n = np.arange(16)
    return logistic.iterate(4.0, 0.3, 15), np.sin(2.0**n * np.arcsin(np.sqrt(0.3))) ** 2


@check(LAB, "Logistic map", "analytic", "Period doubles at r = 3 and r = 1 + sqrt 6", 1e-4)
def logistic_doubling():
    out = []
    for lo, hi, below in ((2.9, 3.1, 1), (3.4, 3.5, 2)):
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if logistic.period(mid, 8, transient=200_000, tol=1e-6) == below else (lo, mid)
        out.append((lo + hi) / 2)
    return out, [3.0, 1 + np.sqrt(6)]


@check(LAB, "Logistic map", "published", "Feigenbaum's delta from superstable cycles", 1e-6, source="4.669201609")
def feigenbaum():
    return logistic.feigenbaum_estimates(10)[1][-1], logistic.FEIGENBAUM_DELTA


@check(LAB, "Logistic map", "analytic", "The period-3 window opens at 1 + sqrt 8", 1e-6)
def period_three():
    lo, hi = 3.8, 3.84  # f^3(x) = x gains solutions through a tangency: look at min of f^3(x) - x near x = 0.51
    x = np.linspace(0.45, 0.56, 20001)

    def gap(r):
        y = x
        for _ in range(3):
            y = r * y * (1 - y)
        return np.min(y - x)

    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return lo, 1 + np.sqrt(8)


@check(
    LAB,
    "Lorenz system",
    "published",
    "Largest exponent at the classic parameters",
    0.015,
    source="Sprott 2003: 0.9056",
    slow=True,
)
def lorenz_exponent():
    return lyapunov.lyapunov_spectrum(
        get_system("lorenz"), t_total=10000 if lyapunov.fast.HAVE_NUMBA else 600
    ).largest, 0.90564


@check(LAB, "Lorenz system", "published", "Kaplan-Yorke dimension", 0.003, source="Sprott 2003: 2.0622", slow=True)
def lorenz_dimension():
    return lyapunov.lyapunov_spectrum(
        get_system("lorenz"), t_total=5000 if lyapunov.fast.HAVE_NUMBA else 600
    ).dimension, 2.06215


@check(LAB, "Lorenz system", "conservation", "Exponents add up to the divergence -(sigma + 1 + beta)", 1e-4)
def lorenz_sum():
    r = lyapunov.lyapunov_spectrum(get_system("lorenz"), t_total=100, transient=10)
    return r.exponents.sum(), -(10 + 1 + 8 / 3)


@check(
    LAB, "Lorenz system", "cross-check", "Tangent equations and two nearby trajectories give the same exponent", 0.05
)
def lorenz_two_ways():
    s = get_system("lorenz")
    return (
        lyapunov.largest_exponent_two_trajectories(s, t_total=800, dt=0.01),
        lyapunov.lyapunov_spectrum(s, t_total=800, dt=0.01, n_exponents=1).largest,
    )


@check(LAB, "Lorenz system", "analytic", "Steady states lose stability at rho = 470/19", 1e-9)
def lorenz_hopf():
    lo, hi = 20.0, 28.0
    for _ in range(45):
        mid = (lo + hi) / 2
        lo, hi = (
            (mid, hi)
            if equilibrium_analysis(get_system("lorenz", rho=mid))[1].eigenvalues.real.max() < 0
            else (lo, mid)
        )
    return lo, 470 / 19


@check(LAB, "Lorenz system", "limit", "Below rho = 1 every trajectory decays to the origin", 1e-6, absolute=True)
def lorenz_decay():
    return float(
        np.max(
            np.abs(simulate(get_system("lorenz", rho=0.5), {"x": 5, "y": -3, "z": 8}, t_end=60, error="none").y[:, -1])
        )
    ), 0.0


@check(
    LAB,
    "Rössler system",
    "published",
    "Largest exponent at a = b = 0.2, c = 5.7",
    0.05,
    source="Sprott 2003: 0.0714",
    slow=True,
)
def rossler_exponent():
    return lyapunov.lyapunov_spectrum(
        get_system("rossler"), t_total=40000 if lyapunov.fast.HAVE_NUMBA else 1500, transient=300, dt=0.02
    ).largest, 0.0714


@check(
    LAB,
    "Rössler system",
    "published",
    "First period doubling at c = 2.8324",
    3e-3,
    source="Wilczak and Zgliczyński 2009",
)
def rossler_doubling():
    c = np.linspace(2.80, 2.86, 25)
    x, peaks = bifurcation.local_maxima(get_system("rossler"), "c", c, transient=1500, record=60, dt=0.02)
    spread = np.array([np.ptp(peaks[x == v]) for v in c])
    # beyond the doubling the two peak heights separate like a square root; extrapolate to zero
    use = spread > 0.15
    slope, icpt = np.polyfit(c[use], spread[use] ** 2, 1)
    return -icpt / slope, 2.832445


@check(
    LAB,
    "Driven oscillator",
    "published",
    "Ueda's case: largest exponent of x'' + 0.05 x' + x^3 = 7.5 cos t",
    0.03,
    source="Sprott 2003: 0.1034",
    slow=True,
)
def ueda():
    s = get_system("driven-oscillator", k=0.0, beta=1.0, c=0.05, F0=7.5, w=1.0)
    return lyapunov.lyapunov_spectrum(
        s, {"x": 2.5}, t_total=100000 if lyapunov.fast.HAVE_NUMBA else 3000, transient=500, dt=0.02, n_exponents=1
    ).largest, 0.1034


@check(LAB, "Hénon-Heiles system", "analytic", "Escape saddles sit at energy 1/6", 1e-12)
def henon_escape():
    s = get_system("henon-heiles")
    return [s.energy(0, y) for name, y in s.equilibria() if "Saddle" in name], [1 / 6] * 3


@check(LAB, "Hénon-Heiles system", "conservation", "Section points lie on the energy surface", 1e-6)
def henon_section():
    s = get_system("henon-heiles")
    pts, _ = poincare.poincare_section(s, s.on_section(1 / 12, 0.1, 0.05), index=0, crossings=60, dt=0.02)
    return s.energy(0, pts), np.full(pts.shape[1], 1 / 12)


@check(
    LAB,
    "Regular and chaotic motion",
    "cross-check",
    "Exponent of a Kepler orbit vanishes while the double pendulum's does not (ratio below 0.05)",
    0.05,
    absolute=True,
)
def regular_vs_chaotic():
    a = lyapunov.lyapunov_spectrum(get_system("kepler"), t_total=300, transient=0, dt=0.002, n_exponents=1).largest
    b = lyapunov.lyapunov_spectrum(
        get_system("double-pendulum"), t_total=300, transient=10, dt=0.005, n_exponents=1
    ).largest
    return abs(a) / b, 0.0


@check(LAB, "Logistic map", "limit", "Below r = 1 the population dies out and the exponent is ln r", 1e-6)
def logistic_extinction():
    return logistic.lyapunov(0.5, 0.3, n=5000, transient=200), np.log(0.5)


@check(LAB, "Rössler system", "limit", "Both equilibria merge at x = c/2 when c^2 tends to 4 a b", 1e-3)
def rossler_equilibria():
    c = 2 * 0.4 * (1 + 1e-8)
    return [y[0] for _, y in get_system("rossler", a=0.4, b=0.4, c=c).equilibria()], [c / 2] * 2


@check(
    LAB,
    "Rössler system",
    "cross-check",
    "The three exponents add up to the mean divergence a + <x> - c along the orbit",
    1e-2,
)
def rossler_divergence():
    s = get_system("rossler")
    start = simulate(s, t_end=300, dt=0.02, solver="rk4", error="none").y[:, -1]
    total = 4000 if lyapunov.fast.HAVE_NUMBA else 400
    spectrum = lyapunov.lyapunov_spectrum(s, start, t_total=total, transient=0, dt=0.02)
    r = simulate(s, start, t_end=total, dt=0.02, solver="rk4", samples=int(total / 0.02), error="none")
    return float(spectrum.exponents.sum()), s.p.a + float(r["x"].mean()) - s.p.c


@check(LAB, "Hénon-Heiles system", "limit", "Small motions are harmonic with frequency 1", 5e-3)
def henon_small():
    s = get_system("henon-heiles")
    r = simulate(s, np.array([1e-4, 0.0, 0.0, 1e-4]), t_end=20, dt=0.01, solver="yoshida4", error="none")
    return 1e4 * r.y[:2], np.stack([np.cos(r.t), np.sin(r.t)])
