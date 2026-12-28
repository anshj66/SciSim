"""Poincaré and stroboscopic sections."""

from __future__ import annotations

import numpy as np

from ..solvers import fast
from ..solvers.ode import get_solver


def _hermite(theta, y0, y1, f0, f1, h):
    """Cubic Hermite interpolant between two steps (fourth-order accurate locally)."""
    a, b = theta * theta * (3 - 2 * theta), theta * (theta - 1)
    return (1 - a) * y0 + a * y1 + h * b * ((theta - 1) * f0 + theta * f1)


def poincare_section(
    system,
    y0,
    *,
    index,
    value=0.0,
    direction=1,
    crossings=400,
    dt=None,
    transient=0.0,
    solver=None,
    max_time=1e5,
    progress=None,
):
    """Points where component ``index`` crosses ``value`` in the given direction.

    ``y0`` may hold several initial states as columns ``(n, m)``; they are integrated
    together. Returns ``(points, ids)``: an array ``(n, k)`` and the column each point
    came from. Crossing times are found on the cubic interpolant by bisection, after
    which one short step of the integrator lands on the plane itself.
    """
    Y = np.asarray(y0, dtype=float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    m = Y.shape[1]
    solver = get_solver(solver or ("yoshida4" if "separable" in system.traits else "rk4"))
    solver.check(system)
    h = float(dt or system.default_dt)
    step = solver.make_step(system, solver.rate(system))
    t = 0.0
    for _ in range(int(np.ceil(transient / h))):
        Y = step(t, Y, h)
        t += h
    if m == 1 and fast.supports(solver, system):
        return _single_section(system, solver, Y[:, 0], t, h, index, value, direction, crossings, max_time, progress)
    counts, points, ids = np.zeros(m, dtype=int), [], []
    g0, F0 = Y[index] - value, system.rhs(t, Y)
    i = 0
    while counts.min() < crossings and t < max_time:
        new = step(t, Y, h)
        g1, F1 = new[index] - value, system.rhs(t + h, new)
        hit = (g0 < 0) & (g1 >= 0) if direction > 0 else (g0 > 0) & (g1 <= 0) if direction < 0 else (g0 * g1 < 0)
        hit &= counts < crossings
        if hit.any():
            points.append(_refine(system, t, h, index, value, Y[:, hit], new[:, hit], F0[:, hit], F1[:, hit]))
            ids.append(np.nonzero(hit)[0])
            counts[hit] += 1
        Y, g0, F0 = new, g1, F1
        t += h
        i += 1
        if progress is not None and i % 500 == 0:
            progress(counts.min() / crossings)
        if not np.isfinite(Y).all():
            raise FloatingPointError(f"{system.title}: a trajectory escaped to infinity while computing the section")
    if not points:
        return np.empty((system.n, 0)), np.empty(0, dtype=int)
    return np.concatenate(points, axis=1), np.concatenate(ids)


def _refine(system, t, h, index, value, a, b, fa, fb):
    """Move from the step ``a -> b`` onto the plane: bisection on the interpolant, then one short step."""
    s = np.sign(b[index] - a[index])
    lo, hi = np.zeros(a.shape[1]), np.ones(a.shape[1])
    for _ in range(50):
        mid = (lo + hi) / 2
        before = s * (_hermite(mid, a[index], b[index], fa[index], fb[index], h) - value) < 0
        lo, hi = np.where(before, mid, lo), np.where(before, hi, mid)
    z = _hermite(hi, a, b, fa, fb, h)
    rate = system.rhs(t, z)
    return z - (z[index] - value) / rate[index] * rate


def _single_section(system, solver, y, t, h, index, value, direction, crossings, max_time, progress):
    """One trajectory with compiled integration, processed in blocks of 20000 steps."""
    points, count, block = [], 0, 20_000
    while count < crossings and t < max_time:
        path = fast.integrate(solver, system, y, t, h, block, 1)
        if not np.isfinite(path[:, -1]).all():
            raise FloatingPointError(f"{system.title}: the trajectory escaped to infinity while computing the section")
        g = path[index] - value
        up, down = (g[:-1] < 0) & (g[1:] >= 0), (g[:-1] > 0) & (g[1:] <= 0)
        hit = np.nonzero(up if direction > 0 else down if direction < 0 else up | down)[0]
        if hit.size:
            a, b = path[:, hit], path[:, hit + 1]
            points.append(_refine(system, t, h, index, value, a, b, system.rhs(t, a), system.rhs(t, b)))
            count += hit.size
        y, t = path[:, -1], t + block * h
        if progress is not None:
            progress(min(1.0, count / crossings))
    out = np.concatenate(points, axis=1)[:, :crossings] if points else np.empty((system.n, 0))
    return out, np.zeros(out.shape[1], dtype=int)


def stroboscopic_section(
    system, y0=None, *, periods=2000, transient=200, steps_per_period=100, phase=0.0, progress=None
):
    """State of a periodically forced system once per forcing period."""
    T = system.period
    if T is None:
        raise ValueError(f"{system.title} is not periodically forced; use poincare_section")
    y = system.space.pack(y0)
    h, t = T / steps_per_period, phase * T
    rk4 = get_solver("rk4")
    if fast.supports(rk4, system):
        return fast.integrate(rk4, system, y, t, h, (transient + periods - 1) * steps_per_period, steps_per_period)[
            :, transient:
        ]
    step = rk4.make_step(system, system.rhs)
    out = np.empty((system.n, periods))
    for k in range(transient + periods):
        if k >= transient:
            out[:, k - transient] = y
        for j in range(steps_per_period):
            y = step(t + (k * steps_per_period + j) * h, y, h)
        if progress is not None and k % 50 == 0:
            progress(k / (transient + periods))
    return out


def count_distinct(values, tol=1e-3) -> int:
    """Number of separate clusters in a 1D sample: the period of a section, if small.

    Two values belong to different clusters when they differ by more than ``tol`` times
    the largest absolute value in the sample.
    """
    v = np.sort(np.asarray(values, dtype=float))
    size = float(np.max(np.abs(v))) or 1.0
    return int(np.sum(np.diff(v) > tol * size) + 1)
