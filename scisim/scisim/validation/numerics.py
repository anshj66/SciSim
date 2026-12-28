"""Checks of the numerical methods themselves."""

import numpy as np

from ..numerics import convergence, propagation, stability
from ..solvers.ode import SOLVERS
from .registry import check

LAB = "numerics"


def _ode_order(sid, solver):
    def order():
        return convergence.ode_convergence(solvers=[sid])[sid].order, float(solver.order)

    order.__name__ = f"order_{sid.replace('-', '_')}"
    tol = {"rk45": 0.4}.get(sid, 0.12)
    check(
        LAB,
        solver.name,
        "convergence",
        f"Order {solver.order} on a large pendulum swing with exact solution",
        tol,
        absolute=True,
    )(order)


for _sid, _solver in SOLVERS.items():
    if _solver.family != "reference":
        _ode_order(_sid, _solver)


def _suite(k, name, theory, fn):
    def order():
        return fn().order, float(theory)

    order.__name__ = f"suite_{k}"
    check(LAB, name.split(",")[0], "convergence", f"{name}: order {theory}", 0.15, absolute=True)(order)


for _k, (_name, _theory, _fn) in enumerate(convergence.SUITE):
    _suite(_k, _name, _theory, _fn)


@check(LAB, "Stability limits", "analytic", "Oscillator limits: RK4 2 sqrt 2, Verlet 2, symplectic Euler 2", 1e-6)
def oscillator_limits():
    return [stability.oscillator_limit(s) for s in ("rk4", "verlet", "symplectic-euler")], [2 * np.sqrt(2), 2, 2]


@check(
    LAB,
    "Stability limits",
    "analytic",
    "Amplitude growth per step at omega h = 0.1: Euler (wh)^2/2, midpoint (wh)^4/8, RK4 -(wh)^6/144",
    0.01,
)
def growth_rates():
    w = 0.1
    m = [stability.growth_per_step(s, w) for s in ("euler", "midpoint", "rk4")]
    return np.array(m) / [w**2 / 2, w**4 / 8, -(w**6) / 144], np.ones(3)


@check(LAB, "Stability limits", "analytic", "Explicit heat scheme is stable up to alpha dt/dx^2 = 1/2", 0.005)
def heat_limit():
    return stability.heat_limit("ftcs"), 0.5


@check(
    LAB,
    "Stability limits",
    "analytic",
    "Upwind scheme: stable at Courant number 1, unstable at 1.05",
    1e-9,
    absolute=True,
)
def advection_cfl():
    return [stability.advection_growth("upwind", 1.0), stability.advection_growth("upwind", 1.05)], [1.0, 1.1]


@check(
    LAB,
    "Error propagation",
    "cross-check",
    "Monte Carlo spread against linear propagation for small uncertainties",
    0.15,
)
def linear_propagation():
    from ..catalog import get_system

    _, mc, lin = propagation.uncertainty_growth(get_system("kepler"), relative=1e-6, t_end=2.0, dt=0.002, members=2000)
    return mc[:, -1] / lin[:, -1], np.ones(4)


@check(
    LAB,
    "Error propagation",
    "limit",
    "In single precision, more Euler steps stop helping before 10^6 steps",
    0.0,
    absolute=True,
)
def roundoff_floor():
    n, e = propagation.roundoff_sweep("euler", "single")
    return float(e[-1] > 3 * e.min() and np.argmin(e) < len(n) - 1), 1.0
