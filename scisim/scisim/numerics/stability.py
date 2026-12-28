"""Linear stability: amplification factors, stability regions and measured limits."""

from __future__ import annotations

import numpy as np

from ..solvers import pde
from ..solvers.ode import SOLVERS


def amplification(solver_id, z):
    """|growth factor| of one step on y' = lambda y with z = h lambda."""
    solver = SOLVERS[solver_id]
    if solver.tableau is None:
        raise ValueError(f"{solver.name} has no stability function in this form")
    return np.abs(solver.tableau.stability_function(z))


def region(solver_id, re=(-5, 2), im=(-4, 4), n=161):
    """Grid of amplification factors over the complex plane."""
    x, y = np.linspace(*re, n), np.linspace(*im, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return x, y, amplification(solver_id, X + 1j * Y)


def real_axis_limit(solver_id, z_max=60.0) -> float:
    """Largest z such that decay at rate z/h stays stable (infinite for A-stable methods)."""
    z = np.linspace(1e-3, z_max, 60001)
    bad = amplification(solver_id, -z) > 1 + 1e-12
    return float(z[np.argmax(bad)]) if bad.any() else np.inf


def oscillator_matrix(solver_id, wh):
    """One-step matrix of a solver on q'' = -q with step ``wh`` (state q, v)."""
    from ..core.system import SecondOrderSystem
    from ..core.state import StateVar

    class Unit(SecondOrderSystem):
        id = title = "unit oscillator"
        states = (StateVar("q", 1.0), StateVar("v", 0.0))

        def accel(self, q):
            return -q

    system, solver = Unit(), SOLVERS[solver_id]
    step = solver.make_step(system, solver.rate(system))
    return np.stack([step(0.0, np.array(e), wh) for e in ([1.0, 0.0], [0.0, 1.0])], axis=1)


def spectral_radius(solver_id, wh) -> float:
    """Amplitude factor per step on an undamped oscillator."""
    if SOLVERS[solver_id].tableau is not None:
        return float(amplification(solver_id, 1j * wh))
    return float(np.max(np.abs(np.linalg.eigvals(oscillator_matrix(solver_id, wh)))))


def oscillator_limit(solver_id, wh_max=20.0) -> float:
    """Largest omega*h with bounded solutions on an undamped oscillator; 0 if there is none."""
    grid = np.linspace(0.02, wh_max, 500)
    tol = 1e-9
    stable = np.array([spectral_radius(solver_id, w) <= 1 + tol for w in grid])
    if stable.all():
        return np.inf
    first = int(np.argmin(stable))
    if first == 0:
        return 0.0
    lo, hi = grid[first - 1], grid[first]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if spectral_radius(solver_id, mid) <= 1 + tol else (lo, mid)
    return float(lo)


def growth_per_step(solver_id, wh) -> float:
    """Relative change of the oscillation amplitude per step."""
    return spectral_radius(solver_id, wh) - 1


def heat_limit(method="ftcs", n=41, steps=3000) -> float:
    """Largest r = alpha dt/dx^2 for which a rough initial profile does not grow."""
    x = np.linspace(0, 1, n)
    u0 = np.sin(np.pi * x) + 1e-3 * (-1.0) ** np.arange(n)
    dx = x[1]

    def stable(r):
        u = pde.heat(u0, dx, r * dx**2, steps, method=method)
        return bool(np.isfinite(u).all() and np.max(np.abs(u)) <= 1.01)

    if stable(50.0):
        return np.inf
    lo, hi = 0.0, 50.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


def advection_growth(method, courant, n=64) -> float:
    """Largest amplification factor over all grid wavelengths for an advection scheme."""
    best = 0.0
    for k in range(1, n // 2 + 1):
        u = np.exp(2j * np.pi * k * np.arange(n) / n)
        real, imag = pde.advection(u.real, courant, 1, method), pde.advection(u.imag, courant, 1, method)
        best = max(best, float(np.abs((real + 1j * imag)[0] / u[0])))
    return best


def summary() -> list[dict]:
    """Theoretical and measured limits of all fixed-step solvers."""
    rows = []
    for sid, solver in SOLVERS.items():
        if solver.family == "reference":
            continue
        limit = oscillator_limit(sid)
        rows.append(
            {
                "solver": solver.name,
                "id": sid,
                "oscillator limit": limit,
                "decay limit": real_axis_limit(sid) if solver.tableau is not None else None,
                "growth at omega h = 0.1": growth_per_step(sid, 0.1),
            }
        )
    return rows
