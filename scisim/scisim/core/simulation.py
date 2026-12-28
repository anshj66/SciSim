"""The simulation driver: run a system with a solver, then check the result."""

from __future__ import annotations

import math
import time

import numpy as np

from ..solvers import fast
from ..solvers.ode import CountedFunction, get_solver
from .results import ConservationReport, ErrorReport, SimulationResult
from .system import DynamicalSystem

#: Above this many right-hand-side evaluations the compiled loops are used, when available.
ACCELERATE_ABOVE = 150_000


def _resolve(system) -> DynamicalSystem:
    if isinstance(system, str):
        from ..catalog import get_system

        return get_system(system)
    if isinstance(system, type):
        return system()
    return system


def simulate(
    system,
    y0=None,
    *,
    t_end=None,
    t0=0.0,
    dt=None,
    solver=None,
    rtol=1e-8,
    atol=1e-10,
    samples=1500,
    error="auto",
    accelerate="auto",
    max_steps=5_000_000,
    progress=None,
) -> SimulationResult:
    """Integrate ``system`` from ``t0`` to ``t_end`` and verify the trajectory.

    Parameters
    ----------
    system : DynamicalSystem, class or id
    y0 : mapping, sequence or None
        Initial conditions; ``None`` uses the model's defaults.
    dt : float
        Step for fixed-step solvers. It is reduced slightly if needed so that a whole
        number of steps ends exactly at ``t_end``.
    rtol, atol : float
        Tolerances for adaptive solvers.
    samples : int
        Approximate number of saved time points (the solver may take many more steps).
    error : {"auto", "exact", "reference", "richardson", "none"}
        How to estimate the global error. ``auto`` uses the analytic solution when the
        model has one and otherwise SciPy's DOP853 at a relative tolerance of 1e-12.
    accelerate : {"auto", True, False}
        Use compiled loops for long fixed-step runs.
    """
    system = _resolve(system)
    solver = get_solver(solver or system.default_solver)
    solver.check(system)
    y0 = system.prepare(system.space.pack(y0))
    t_end = float(system.default_t_end if t_end is None else t_end)
    dt = float(system.default_dt if dt is None else dt)
    if not t_end > t0:
        raise ValueError("t_end must be later than t0")
    if not dt > 0:
        raise ValueError("the time step must be positive")
    with np.errstate(all="ignore"):
        if not np.isfinite(np.asarray(system.rhs(t0, y0), dtype=float)).all():
            raise ValueError(
                "the equations are singular at this starting state (for example, a body on top of the centre); choose another one"
            )

    started = time.perf_counter()
    with np.errstate(all="ignore"):
        if solver.adaptive:
            run = _run_adaptive(system, solver, y0, t0, t_end, rtol, atol, samples, max_steps, progress)
        else:
            run = _run_fixed(system, solver, y0, t0, t_end, dt, samples, accelerate, max_steps, progress)
    t, y, status, stats, steps = run
    stats["wall_time_s"] = time.perf_counter() - started

    settings = {"t0": t0, "t_end": t_end}
    settings.update({"rtol": rtol, "atol": atol} if solver.adaptive else {"dt": stats["h_max"]})
    result = SimulationResult(
        system.id,
        solver.id,
        t,
        y,
        system.space.names,
        system.space.units,
        system.time_unit,
        system.p.to_dict(),
        settings,
        status,
        stats,
        steps=steps,
    )
    result.conservation = conservation(system, t, y)
    if error != "none" and t.size > 1:
        result.error = estimate_error(system, solver, result, y0, dt, kind=error)
    return result


def _run_fixed(system, solver, y0, t0, t_end, dt, samples, accelerate, max_steps, progress):
    n = max(1, math.ceil((t_end - t0) / dt - 1e-9))
    if n > max_steps:
        raise ValueError(f"{n:,} steps requested, above the limit of {max_steps:,}; increase dt or shorten the run")
    every = max(1, math.ceil(n / samples))
    n = every * math.ceil(n / every)
    h = (t_end - t0) / n
    has_stop = type(system).stop is not DynamicalSystem.stop
    use_fast = (
        fast.supports(solver, system)
        and not has_stop
        and (accelerate is True or (accelerate == "auto" and n * solver.evals_per_step >= ACCELERATE_ABOVE))
    )
    stats = {"steps": n, "rejected": 0, "h_min": h, "h_max": h, "compiled": bool(use_fast)}
    times = t0 + h * every * np.arange(n // every + 1)

    if use_fast:
        y = fast.integrate(solver, system, y0, t0, h, n, every)
        stats["rhs_evaluations"] = n * solver.evals_per_step
        good = np.isfinite(y).all(axis=0)
        if not good.all():
            last = max(1, int(np.argmin(good)))
            return times[:last], y[:, :last], f"diverged at t = {times[last]:g}", stats, {}
        return times, y, "completed", stats, {}

    f = CountedFunction(solver.rate(system))
    step = solver.make_step(system, f)
    out = np.empty((y0.size, n // every + 1))
    out[:, 0] = y = y0
    saved, status, end = 1, "completed", None
    for i in range(n):
        y = step(t0 + i * h, y, h)
        if has_stop:
            reason = system.stop(t0 + (i + 1) * h, y)
            if reason:
                status = f"stopped: {reason} at t = {t0 + (i + 1) * h:g}"
                stats["steps"], end = i + 1, (t0 + (i + 1) * h, y)
                break
        if (i + 1) % every == 0:
            if not np.isfinite(y).all():
                status = f"diverged at t = {t0 + (i + 1) * h:g}"
                stats["steps"] = i + 1
                break
            out[:, saved] = y
            saved += 1
            if progress is not None and saved % 50 == 0:
                progress((i + 1) / n)
    stats["rhs_evaluations"] = f.calls
    return *_with_end(times[:saved], out[:, :saved], end), status, stats, {}


def _run_adaptive(system, solver, y0, t0, t_end, rtol, atol, samples, max_steps, progress):
    if not (0 < rtol < 1) or not atol > 0:
        raise ValueError("tolerances must be positive, with rtol below 1")
    f = CountedFunction(system.fast_rhs())
    times = np.linspace(t0, t_end, samples + 1)
    has_stop = type(system).stop is not DynamicalSystem.stop
    y, filled, status, rejected, log = (
        solver.integrate(
            f,
            y0,
            t0,
            t_end,
            times,
            rtol,
            atol,
            stop=system.stop if has_stop else None,
            jac=system.jacobian,
            progress=progress,
        )
        if solver.family == "reference"
        else solver.integrate(
            f,
            y0,
            t0,
            t_end,
            times,
            rtol,
            atol,
            stop=system.stop if has_stop else None,
            max_steps=max_steps,
            progress=progress,
        )
    )
    end = log.pop("end", None)
    stats = {
        "steps": int(len(log["t"])) if log else None,
        "rejected": rejected,
        "rhs_evaluations": f.calls,
        "h_min": float(log["h"].min()) if log and len(log["h"]) else None,
        "h_max": float(log["h"].max()) if log and len(log["h"]) else None,
        "compiled": False,
    }
    return *_with_end(times[:filled], y[:, :filled], end), status, stats, log


def _with_end(t, y, end):
    """Append the state at which an end condition stopped the run."""
    if end is None or not np.isfinite(end[1]).all() or end[0] <= t[-1]:
        return t, y
    return np.append(t, end[0]), np.column_stack([y, end[1]])


def conservation(system, t, y) -> list[ConservationReport]:
    """Evaluate every invariant of ``system`` along a trajectory."""
    reports = []
    with np.errstate(all="ignore"):
        for inv in system.invariants():
            values = np.broadcast_to(np.asarray(inv.func(t, y), dtype=float), t.shape).copy()
            initial = float(values[0])
            scale = float(inv.scale(y[:, 0])) if inv.scale is not None else abs(initial)
            if not scale > 0:
                scale = max(float(np.max(np.abs(values))), 1.0)
            reports.append(ConservationReport(inv.name, inv.unit, inv.symbol, values, initial, scale, inv.note))
    return reports


def scaled_error(y, y_ref) -> np.ndarray:
    """Largest component error at each time, relative to that component's own size."""
    size = np.max(np.abs(y_ref), axis=1, keepdims=True)
    size[size == 0] = 1.0
    return np.max(np.abs(y - y_ref) / size, axis=0)


def reference_solution(system, y0, t, rtol=1e-12):
    """DOP853 solution at the times ``t`` (independent of SciSim's own integrators)."""
    from scipy.integrate import solve_ivp

    scale = np.maximum(np.abs(y0), 1e-3 * (np.max(np.abs(y0)) or 1.0))
    sol = solve_ivp(system.fast_rhs(), (t[0], t[-1]), y0, method="DOP853", t_eval=t, rtol=rtol, atol=1e-14 * scale)
    return sol.y if sol.success else None


def estimate_error(system, solver, result, y0, dt, kind="auto") -> ErrorReport | None:
    t = result.t
    with np.errstate(all="ignore"):
        if kind in ("auto", "exact"):
            exact = system.exact(t, y0)
            if exact is not None:
                return ErrorReport("exact", "difference from the analytic solution", scaled_error(result.y, exact))
            if kind == "exact":
                raise ValueError(f"{system.title} has no analytic solution for these initial conditions")
        if kind in ("auto", "reference"):
            ref = reference_solution(system, y0, t)
            if ref is None or ref.shape != result.y.shape:
                return None
            return ErrorReport(
                "reference", "difference from SciPy DOP853 at relative tolerance 1e-12", scaled_error(result.y, ref)
            )
        if kind == "richardson":
            if solver.adaptive:
                raise ValueError("Richardson estimates need a fixed-step solver")
            h = result.stats["h_max"]
            every = max(1, round((t[1] - t[0]) / h))
            if t.size > 2 and not np.isclose(t[-1] - t[-2], t[1] - t[0]):
                raise ValueError("Richardson estimates need a run that was not stopped early; use error='reference'")
            _, fine, _, _, _ = _run_fixed(system, solver, y0, t[0], t[-1], h / 2, len(t) - 1, "auto", 10**8, None)
            m = min(fine.shape[1], t.size)
            factor = 2**solver.order / (2**solver.order - 1)
            return ErrorReport(
                "richardson",
                f"step-doubling estimate from h and h/2 (order {solver.order}, {every} steps per sample)",
                factor * scaled_error(result.y[:, :m], fine[:, :m]),
            )
    raise ValueError(f"unknown error estimate {kind!r}")
