"""Bifurcation diagrams for maps and flows, and general parameter sweeps."""

from __future__ import annotations

import numpy as np

from ..solvers.ode import get_solver
from .lyapunov import batch_system


def local_maxima(
    system, name, values, *, component=0, y0=None, transient=200.0, record=100.0, dt=None, keep=80, progress=None
):
    """Successive local maxima of one component for many values of a parameter.

    A periodic orbit gives a few distinct maxima, a chaotic one a continuous band. Peaks
    are located by fitting a parabola through three samples. Returns ``(parameter, peak)``.
    """
    clone = batch_system(system, name, values)
    m, h = len(values), float(dt or system.default_dt)
    y = np.repeat(system.space.pack(y0)[:, None], m, axis=1)
    step = get_solver("rk4").make_step(clone, clone.rhs)
    n0, n = int(np.ceil(transient / h)), int(np.ceil(record / h))
    a = b = None
    xs, peaks = [], []
    with np.errstate(all="ignore"):
        for i in range(n0 + n):
            y = step(i * h, y, h)
            c = y[component]
            if i >= n0 and a is not None:
                top = (b > a) & (b >= c)
                if top.any():
                    curve = a[top] - 2 * b[top] + c[top]
                    shift = 0.5 * (a[top] - c[top]) / curve
                    xs.append(np.nonzero(top)[0])
                    peaks.append(b[top] - 0.25 * (a[top] - c[top]) * shift)
            a, b = b, c.copy()
            if progress is not None and i % 1000 == 0:
                progress(i / (n0 + n))
    if not xs:
        return np.empty(0), np.empty(0)
    idx, pk = np.concatenate(xs), np.concatenate(peaks)
    good = np.isfinite(pk)
    idx, pk = idx[good], pk[good]
    order = np.argsort(idx, kind="stable")
    idx, pk = idx[order], pk[order]
    first = np.searchsorted(idx, idx, side="left")
    sel = np.arange(idx.size) - first < keep
    return np.asarray(values)[idx[sel]], pk[sel]


def stroboscopic_diagram(
    system, name, values, *, component=0, y0=None, transient=150, record=60, steps_per_period=80, progress=None
):
    """Bifurcation diagram of a periodically forced system, sampled once per drive period."""
    clone = batch_system(system, name, values)
    m = len(values)
    y = np.repeat(system.space.pack(y0)[:, None], m, axis=1)
    h = np.broadcast_to(np.asarray(clone.period), (m,)) / steps_per_period
    step = get_solver("rk4").make_step(clone, clone.rhs)
    out = np.empty((record, m))
    for k in range(transient + record):
        if k >= transient:
            out[k - transient] = y[component]
        for j in range(steps_per_period):
            y = step((k * steps_per_period + j) * h, y, h)
        if progress is not None and k % 10 == 0:
            progress(k / (transient + record))
    return np.tile(np.asarray(values, dtype=float), record), out.ravel()


def parameter_sweep(system, name, values, observable, *, solver=None, progress=None, **simulate_options):
    """Run a full simulation for each value and collect ``observable(result, system)``."""
    from ..core.simulation import simulate

    simulate_options.setdefault("error", "none")
    out = []
    for i, value in enumerate(values):
        clone = system.with_params(**{name: value})
        out.append(observable(simulate(clone, solver=solver, **simulate_options), clone))
        if progress is not None:
            progress((i + 1) / len(values))
    return np.array(out)
