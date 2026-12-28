r"""Convergence-order estimation: if error = C h^p, then log(error) is linear in log(h)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..solvers import fd, pde
from ..solvers.fem import FEM1D, FEM2D, rectangle_mesh
from ..solvers.ode import SOLVERS, SolverNotApplicable, get_solver


@dataclass
class OrderEstimate:
    """Fitted order with its standard error, and the order between successive refinements."""

    h: np.ndarray
    error: np.ndarray
    order: float
    stderr: float
    pairwise: np.ndarray
    used: np.ndarray  # mask of the points used in the fit


def estimate_order(h, error, floor=1e-13, ceiling=0.3) -> OrderEstimate:
    """Least-squares slope of log(error) against log(h).

    Points at round-off level or outside the asymptotic range (error above ``ceiling``,
    not finite, or where a finer step stopped helping) are left out of the fit.
    """
    h, error = np.asarray(h, dtype=float), np.asarray(error, dtype=float)
    order = np.argsort(-h)
    h, error = h[order], error[order]
    good = np.isfinite(error) & (error > floor) & (error < ceiling)
    with np.errstate(all="ignore"):
        pairwise = np.log(error[:-1] / error[1:]) / np.log(h[:-1] / h[1:])
    for i in range(1, len(h)):  # drop the round-off plateau at small h
        if good[i] and good[i - 1] and pairwise[i - 1] < 0.3 * np.nanmax(pairwise[:i]) and error[i] < 1e-8:
            good[i:] = False
            break
    if good.sum() < 2:
        return OrderEstimate(h, error, np.nan, np.nan, pairwise, good)
    x, y = np.log(h[good]), np.log(error[good])
    if good.sum() == 2:
        return OrderEstimate(h, error, float((y[0] - y[1]) / (x[0] - x[1])), np.nan, pairwise, good)
    (slope, _), cov = np.polyfit(x, y, 1, cov=True)
    return OrderEstimate(h, error, float(slope), float(np.sqrt(cov[0, 0])), pairwise, good)


def ode_error(system, solver, y0, t_end, h) -> float:
    """Final-time error of a fixed-step run against the analytic solution."""
    solver = get_solver(solver)
    solver.check(system)
    n = max(1, int(round(t_end / h)))
    h = t_end / n
    step = solver.make_step(system, solver.rate(system))
    y = np.asarray(y0, dtype=float)
    with np.errstate(all="ignore"):
        for i in range(n):
            y = step(i * h, y, h)
    exact = system.exact(np.array([0.0, t_end]), np.asarray(y0, dtype=float))[:, -1]
    size = np.max(np.abs(exact)) or 1.0
    return float(np.max(np.abs(y - exact)) / size)


#: Steps used for the order fit, chosen inside the asymptotic range of each order.
_STEP_COUNTS = {1: (80, 160, 320, 640, 1280), 6: (20, 30, 40, 60, 80), 8: (14, 17, 20, 24, 29)}


def ode_convergence(system=None, y0=None, t_end=None, steps=None, solvers=None) -> dict:
    """Order of every fixed-step solver on a problem with a known solution."""
    from ..mechanics.pendulum import SimplePendulum

    system = system or SimplePendulum()
    y0 = system.space.pack(y0)
    t_end = t_end or 2.0
    out = {}
    for sid in solvers or [s for s, obj in SOLVERS.items() if obj.family != "reference"]:
        solver = SOLVERS[sid]
        counts = steps or _STEP_COUNTS.get(solver.order, (20, 40, 80, 160, 320))
        try:
            errors = [ode_error(system, solver, y0, t_end, t_end / n) for n in counts]
        except SolverNotApplicable:
            continue
        out[sid] = estimate_order(t_end / np.asarray(counts), errors)
    return out


def stencil_convergence(derivative=2, accuracy=2, x0=0.7) -> OrderEstimate:
    """Order of a centred difference stencil on f(x) = exp(sin x)."""
    h = 0.4 / 2.0 ** np.arange({2: 8, 4: 6}.get(accuracy, 4))  # stop before round-off takes over
    w = fd.central_weights(derivative, accuracy)
    k = np.arange(len(w)) - len(w) // 2
    f = lambda x: np.exp(np.sin(x))  # noqa: E731
    s, c = np.sin(x0), np.cos(x0)
    exact = {1: f(x0) * c, 2: f(x0) * (c * c - s)}[derivative]
    err = [abs((w * f(x0 + k * q)).sum() / q**derivative - exact) / abs(exact) for q in h]
    return estimate_order(h, err, floor=1e-10)


def fem_convergence(degree=1, dimension=1) -> dict:
    """L2 and H1 orders for -u'' = f (1D) or -laplacian(u) = f (2D) with a sine solution."""
    pi = np.pi
    h, l2, h1 = [], [], []
    for n in (4, 8, 16, 32, 64) if dimension == 1 else (4, 8, 16, 32):
        if dimension == 1:
            fem = FEM1D(0, 1, n, degree)
            u = fem.solve(lambda x: pi**2 * np.sin(pi * x))
            a, b = fem.errors(u, lambda x: np.sin(pi * x), lambda x: pi * np.cos(pi * x))
        else:
            fem = FEM2D(rectangle_mesh(n, n))
            u = fem.solve(
                lambda x, y: 2 * pi**2 * np.sin(pi * x) * np.sin(pi * y),
                {k: 0.0 for k in ("left", "right", "top", "bottom")},
            )
            a, b = fem.errors(
                u,
                lambda x, y: np.sin(pi * x) * np.sin(pi * y),
                lambda x, y: (pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y)),
            )
        h.append(1 / n)
        l2.append(a)
        h1.append(b)
    return {"L2": estimate_order(h, l2, ceiling=10), "H1": estimate_order(h, h1, ceiling=10)}


def heat_convergence(method="crank-nicolson") -> OrderEstimate:
    """Order in space with dt proportional to dx (implicit) or dx^2 (explicit)."""
    h, err = [], []
    for n in (11, 21, 41, 81, 161):
        x = np.linspace(0, 1, n)
        dx = x[1]
        dt = 0.4 * dx**2 if method == "ftcs" else 0.5 * dx
        steps = int(np.ceil(0.1 / dt))
        u = pde.heat(np.sin(np.pi * x), dx, 0.1 / steps, steps, method=method)
        h.append(dx)
        err.append(np.max(np.abs(u - np.exp(-(np.pi**2) * 0.1) * np.sin(np.pi * x))) / np.exp(-(np.pi**2) * 0.1))
    return estimate_order(h, err)


def wave_convergence() -> OrderEstimate:
    """Order of the leapfrog wave solver at a fixed Courant number."""
    from ..em.waves import wave1d

    h, err = [], []
    for nx in (51, 101, 201, 401):
        run = wave1d(nx=nx, t_end=0.7, shape="mode", mode=2, courant=0.8, frames=1)
        err.append(np.max(np.abs(run.u[-1] - np.cos(2 * np.pi * 0.7) * np.sin(2 * np.pi * run.x))))
        h.append(run.x[1])
    return estimate_order(h, err)


def poisson_convergence() -> OrderEstimate:
    h, err = [], []
    for n in (9, 17, 33, 65):
        p = fd.PoissonProblem2D(n, n, sides={"top": ("dirichlet", np.sin(np.pi * np.linspace(0, 1, n)))})
        exact = np.sin(np.pi * p.X) * np.sinh(np.pi * p.Y) / np.sinh(np.pi)
        h.append(p.hx)
        err.append(np.max(np.abs(p.solve() - exact)))
    return estimate_order(h, err)


def schrodinger_convergence(method="fd2") -> OrderEstimate:
    """Order of the ground-state energy of a harmonic oscillator."""
    from ..quantum.stationary import solve_tise

    h, err = [], []
    for n in (41, 61, 81, 121, 161):
        s = solve_tise(lambda x: 0.5 * x**2, -8, 8, n, 1, method)
        h.append(s.dx)
        err.append(abs(s.E[0] - 0.5) / 0.5)
    return estimate_order(h, err)


def splitting_convergence() -> OrderEstimate:
    """Order in time of the split-step Fourier method (coherent state in a harmonic well)."""
    from ..quantum import dynamics

    x = np.linspace(-10, 10, 256, endpoint=False)
    psi0 = dynamics.gaussian_packet(x, 1.5, 0.0, 0.9)
    runs = [dynamics.evolve(psi0, 0.5 * x**2, x, 2.0 / n, 2.0, frames=1).psi[-1] for n in (10, 20, 40, 80, 1280)]
    err = [np.sqrt((np.abs(r - runs[-1]) ** 2).sum() * (x[1] - x[0])) for r in runs[:-1]]
    return estimate_order(2.0 / np.array([10, 20, 40, 80]), err)


#: Everything the summary table contains: name, theoretical order, function returning an estimate.
SUITE = [
    ("First derivative, 3-point", 2, lambda: stencil_convergence(1, 2)),
    ("Second derivative, 3-point", 2, lambda: stencil_convergence(2, 2)),
    ("Second derivative, 5-point", 4, lambda: stencil_convergence(2, 4)),
    ("Second derivative, 7-point", 6, lambda: stencil_convergence(2, 6)),
    ("FEM 1D linear, L2 error", 2, lambda: fem_convergence(1)["L2"]),
    ("FEM 1D linear, H1 error", 1, lambda: fem_convergence(1)["H1"]),
    ("FEM 1D quadratic, L2 error", 3, lambda: fem_convergence(2)["L2"]),
    ("FEM 1D quadratic, H1 error", 2, lambda: fem_convergence(2)["H1"]),
    ("FEM 2D triangles, L2 error", 2, lambda: fem_convergence(1, 2)["L2"]),
    ("Poisson 2D, five-point", 2, poisson_convergence),
    ("Heat, FTCS (dt ~ dx^2)", 2, lambda: heat_convergence("ftcs")),
    ("Heat, BTCS (dt ~ dx)", 1, lambda: heat_convergence("btcs")),
    ("Heat, Crank-Nicolson (dt ~ dx)", 2, heat_convergence),
    ("Wave equation, leapfrog", 2, wave_convergence),
    ("Schrödinger, 3-point energy", 2, schrodinger_convergence),
    ("Schrödinger, 5-point energy", 4, lambda: schrodinger_convergence("fd4")),
    ("Schrödinger, linear FEM energy", 2, lambda: schrodinger_convergence("fem")),
    ("Schrödinger, Numerov energy", 4, lambda: schrodinger_convergence("numerov")),
    ("Schrödinger, split-step in time", 2, splitting_convergence),
]
