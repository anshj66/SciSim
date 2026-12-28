"""How errors propagate: round-off against truncation, and uncertain initial conditions."""

from __future__ import annotations

import numpy as np

from ..solvers.ode import SOLVERS


def roundoff_sweep(method="euler", precision="double", steps=None, t_end=1.0):
    r"""Total error of y' = -y + cos t against the number of steps.

    Truncation error falls like h^p while accumulated round-off grows as more steps are
    taken, so the total has a minimum. Single precision makes the effect visible quickly.
    """
    dtype = {"single": np.float32, "double": np.float64}[precision]
    steps = (
        steps
        if steps is not None
        else np.unique(np.logspace(0.5, 6.3 if precision == "single" else 5.7, 24).astype(int))
    )
    exact = 0.5 * (np.cos(t_end) + np.sin(t_end) + np.exp(-t_end))  # y(0) = 1
    errors = []
    for n in steps:
        errors.append(abs(float(_linear_problem(int(n), t_end, dtype, method)) - exact) / abs(exact))
    return np.asarray(steps), np.array(errors)


def _linear_problem(n, t_end, dtype, method):
    """Vector-free loop in the requested precision; every operation is rounded to ``dtype``."""
    h = dtype(t_end / n)
    half, sixth, two = dtype(0.5) * h, h / dtype(6), dtype(2)
    t = (np.arange(n) * (t_end / n)).astype(dtype)
    c0, c1, c2 = np.cos(t), np.cos(t + half), np.cos(t + h)
    y = dtype(1)
    if method == "euler":
        for a in c0:
            y = y + h * (a - y)
    elif method == "midpoint":
        for a, b in zip(c0, c1):
            y = y + h * (b - (y + half * (a - y)))
    elif method == "rk4":
        for a, b, c in zip(c0, c1, c2):
            k1 = a - y
            k2 = b - (y + half * k1)
            k3 = b - (y + half * k2)
            k4 = c - (y + h * k3)
            y = y + sixth * (k1 + two * k2 + two * k3 + k4)
    else:
        raise ValueError(f"unknown method {method!r}")
    return y


def uncertainty_growth(
    system, y0=None, *, relative=1e-3, t_end=None, dt=None, members=400, samples=200, seed=0, solver="rk4"
):
    """Spread of an ensemble with uncertain initial conditions, against linear theory.

    The Monte Carlo spread is compared with the linear prediction
    ``C(t) = M(t) C(0) M(t)^T`` where M is the tangent map. They agree while the spread is
    small and part ways once nonlinearity matters.
    """
    y0 = system.space.pack(y0)
    core = system.n_core
    dt, t_end = float(dt or system.default_dt), float(t_end or system.default_t_end)
    size = relative * np.maximum(np.abs(y0), 0.1 * np.max(np.abs(y0)))
    size[core:] = 0
    rng = np.random.default_rng(seed)
    Y = y0[:, None] + size[:, None] * rng.normal(size=(system.n, members))
    M, y = np.eye(system.n), y0.copy()
    step = SOLVERS[solver].make_step(system, system.rhs)
    n = int(np.ceil(t_end / dt))
    every = max(1, n // samples)
    times, mc, linear = [0.0], [Y[:core].std(axis=1)], [size[:core]]

    def tangent_step(t, y, M, h):
        f, J = system.rhs, system.jvp
        k1, d1 = f(t, y), J(t, y, M)
        k2, d2 = f(t + h / 2, y + h / 2 * k1), J(t + h / 2, y + h / 2 * k1, M + h / 2 * d1)
        k3, d3 = f(t + h / 2, y + h / 2 * k2), J(t + h / 2, y + h / 2 * k2, M + h / 2 * d2)
        k4, d4 = f(t + h, y + h * k3), J(t + h, y + h * k3, M + h * d3)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), M + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)

    for i in range(n):
        Y = step(i * dt, Y, dt)
        y, M = tangent_step(i * dt, y, M, dt)
        if (i + 1) % every == 0:
            times.append((i + 1) * dt)
            mc.append(Y[:core].std(axis=1))
            linear.append(np.sqrt(((M * size) ** 2).sum(axis=1))[:core])
    return np.array(times), np.array(mc).T, np.array(linear).T
