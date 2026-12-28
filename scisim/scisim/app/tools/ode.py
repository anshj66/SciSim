"""Every ODE model as an explorer tool, with analyses that use the current settings."""

from __future__ import annotations

import numpy as np

from ...catalog import SYSTEMS
from ...core.simulation import simulate
from ...nonlinear import lyapunov, stability
from ...solvers.guide import advise
from ...solvers.ode import SOLVERS, get_solver
from . import core

ANALYSES = {
    "sensitivity": ("Nearby start", "Run a second trajectory that starts slightly off and watch the distance grow."),
    "lyapunov": ("Lyapunov exponents", "Average growth rates of small deviations. A positive one means chaos."),
    "equilibria": ("Equilibria", "Eigenvalues of the linearised equations at every known equilibrium."),
    "convergence": (
        "Step-size test",
        "Repeat the run with smaller and smaller steps and measure the order of the error.",
    ),
    "compare": ("Compare solvers", "Run every applicable solver with the current step and tolerance."),
}


#: Unit of the scale bar in the animated view.
LENGTH_UNIT = {
    "simple-pendulum": "m",
    "double-pendulum": "m",
    "damped-oscillator": "m",
    "driven-oscillator": "m",
    "central-force": "m",
    "kepler": "AU",
    "n-body": "AU",
    "three-body": "m",
    "restricted-three-body": "(separation of the two bodies = 1)",
    "schwarzschild-orbit": "GM/c²",
    "henon-heiles": "",
}


def _system(cls, request):
    system = cls(**(request.get("params") or {}))
    state = request.get("state") or None
    if state and getattr(cls, "hide_state", False):
        state = None
    return system, system.space.pack(state)


def _options(request, system) -> dict:
    s = request.get("solver") or {}
    solver = get_solver(s.get("id") or system.default_solver)
    number = lambda key, default: default if s.get(key) is None else float(s[key])  # noqa: E731
    out = {"solver": solver.id, "t_end": number("t_end", system.default_t_end)}
    if solver.adaptive:
        out |= {"rtol": number("rtol", 1e-8), "atol": number("atol", 1e-10)}
    else:
        out["dt"] = number("dt", system.default_dt)
    return out


def run_model(cls):
    def run(values, request, progress):
        system, y0 = _system(cls, request)
        name = request.get("analysis")
        if name:
            return _ANALYSIS[name](system, y0, _options(request, system), request, progress)
        opts = _options(request, system)
        r = simulate(system, y0, samples=1500, progress=lambda f: progress(0.8 * f), max_steps=2_000_000, **opts)
        return present(system, r)

    return run


def present(system, r) -> dict:
    """Turn a SimulationResult into panels for the browser."""
    keep = np.unique(np.linspace(0, r.t.size - 1, min(r.t.size, 1500)).astype(int))
    t, y = r.t[keep], r.y[:, keep]
    panels, unit = [], "" if r.time_unit == "1" else r.time_unit
    labels = [v.label or v.name for v in system.space]
    units = ["" if u == "1" else u for u in r.units]
    geo = system.geometry(y)
    if geo is not None:
        if system.id in LENGTH_UNIT:
            geo["unit"] = LENGTH_UNIT[system.id]
        pts = np.asarray(geo["points"], dtype=float)
        panels.append(
            {
                "type": "scene",
                "title": "Motion",
                **{k: v for k, v in geo.items() if k != "points"},
                "points": core.pack(pts),
            }
        )
    names = list(r.names)
    three = {"lorenz": ("x", "y", "z"), "rossler": ("x", "y", "z")}.get(system.id)
    if system.id == "n-body":
        n = len(system.masses())
        panels.append(
            {
                "type": "space",
                "title": "Orbits in space",
                "labels": ["x (AU)", "y (AU)", "z (AU)"],
                "paths": [{"name": system.body_names()[b], "xyz": core.pack(y[3 * b : 3 * b + 3])} for b in range(n)],
            }
        )
    elif three:
        i = [names.index(n) for n in three]
        panels.append(
            {
                "type": "space",
                "title": "Attractor",
                "labels": list(three),
                "paths": [{"name": "trajectory", "xyz": core.pack(y[i])}],
            }
        )
    pairs = system.phase_pairs or ((names[0], names[min(system.n // 2, system.n - 1)]),)
    if not getattr(system, "hide_state", False) or system.n <= 12:
        panels.append(
            {"type": "phase", "title": "Phase portrait", "x": names.index(pairs[0][0]), "y": names.index(pairs[0][1])}
        )
    shown = names if system.n <= 8 else names[:6]
    panels.append(
        {
            "type": "states",
            "title": "Time series",
            "show": [names.index(n) for n in shown if n not in ("Q", "W", "phi", "t")] or [0],
        }
    )
    for label, (values, u) in system.observables(r.t, r.y).items():
        panels.append(
            core.line(
                label,
                [{"name": label, "x": t, "y": np.asarray(values)[keep]}],
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel=f"{label} ({u})",
                clock=True,
            )
        )
    checks = [
        {"name": c.name + " drift", "x": t, "y": np.maximum(np.abs(c.relative[keep]), 1e-17)} for c in r.conservation
    ]
    if r.error is not None and r.error.values.size == r.t.size:
        checks.append(
            {
                "name": "Global error",
                "x": t,
                "y": np.maximum(r.error.values[keep], 1e-17),
                "dash": "dash" if checks else None,
            }
        )
    if checks:
        panels.append(
            core.line(
                "Conservation and error" if r.conservation else "Global error",
                checks,
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel="Relative size",
                ylog=True,
                clock=True,
                note=(
                    r.error.description[0].upper()
                    + r.error.description[1:]
                    + "; each component relative to its own largest value."
                )
                if r.error
                else "",
            )
        )
    if r.steps and len(r.steps["t"]) > 2:
        k = np.unique(np.linspace(0, len(r.steps["t"]) - 1, 1500).astype(int))
        panels.append(
            core.line(
                "Step size chosen by the solver",
                [{"name": "step", "x": r.steps["t"][k], "y": r.steps["h"][k]}],
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel="Step",
                ylog=True,
                clock=True,
            )
        )
    metrics = []
    for c in r.conservation:
        metrics.append(core.metric(f"{c.name}, largest drift", c.max_drift, note=c.note))
    if r.error is not None:
        metrics.append(core.metric("Global error, largest", r.error.maximum, note=r.error.description))
    metrics += [
        core.metric("Steps", r.stats["steps"] if r.stats["steps"] is not None else "not reported"),
        core.metric("Function evaluations", r.stats["rhs_evaluations"]),
        core.metric("Solver time", r.stats["wall_time_s"], "s"),
    ]
    if r.stats.get("rejected"):
        metrics.append(core.metric("Rejected steps", r.stats["rejected"]))
    trust = [{"name": c.name, "values": core.pack(np.maximum(np.abs(c.relative[keep]), 1e-17))} for c in r.conservation]
    if r.error is not None and r.error.values.size == r.t.size:
        trust.append(
            {"name": "Global error", "values": core.pack(np.maximum(r.error.values[keep], 1e-17)), "main": True}
        )
    notes = []
    if r.error is not None and r.error.values.size == r.t.size and np.any(r.error.values > 0.1):
        k = int(np.argmax(r.error.values > 0.1))
        notes.append(
            f"From t = {r.t[k]:.4g}{' ' + unit if unit else ''} on, the global error exceeds a tenth of the motion itself. Positions after that depend on the solver and the step, not only on the model. "
            "A smaller step or tolerance moves this moment later."
        )
    out = core.result(panels, metrics=metrics, notes=notes, clock=t, clock_unit=unit, trust=trust, status=r.status)
    out["states"] = {
        "names": names,
        "labels": labels,
        "units": units,
        "symbols": [v.symbol for v in system.space],
        "values": core.pack(y),
    }
    out["_result"] = r
    return out


# -- analyses ------------------------------------------------------------------------------------


def _dt(opts, system):
    return min(opts.get("dt", system.default_dt), system.default_dt)


def sensitivity(system, y0, opts, request, progress):
    delta = float((request.get("options") or {}).get("delta", 1e-6))
    if not 1e-14 <= delta <= 1:
        raise ValueError("the starting offset must be between 1e-14 and 1")
    y0 = system.prepare(y0)
    s = lyapunov.separation_growth(
        system,
        y0,
        delta=delta,
        t_end=opts["t_end"],
        dt=_dt(opts, system),
        solver="yoshida4" if "separable" in system.traits else "rk4",
    )
    unit = "" if system.time_unit == "1" else system.time_unit
    series = [{"name": "distance", "x": s["t"], "y": np.maximum(s["separation"], 1e-17)}]
    metrics = [core.metric("Starting distance", delta), core.metric("Final distance", float(s["separation"][-1]))]
    notes = []
    if np.isfinite(s["rate"]):
        a, b = s["fit"]
        series.append(
            {
                "name": f"fit, rate {s['rate']:.3g}",
                "x": s["t"][[a, b - 1]],
                "y": s["separation"][a] * np.exp(s["rate"] * (s["t"][[a, b - 1]] - s["t"][a])),
                "dash": "dash",
            }
        )
        metrics.append(
            core.metric(
                "Exponential rate on this path",
                s["rate"],
                f"1/{unit}" if unit else "",
                note="the Lyapunov exponent is its average over a very long time",
            )
        )
        metrics.append(core.metric("Time gained per extra correct digit", np.log(10) / s["rate"], unit))
    elif np.isfinite(s["power"]):
        notes.append(
            f"No exponential growth: the distance grew roughly as time to the power {s['power']:.1f}, as it does in regular motion."
        )
    else:
        notes.append(
            "The distance grew too little for a fit. That is typical of regular motion; a longer simulated time can tell."
        )
    i = int(np.argmax(np.ptp(s["paths"][:, : system.n_core, 0], axis=0)))
    name = system.space.names[i]
    return core.result(
        [
            core.line(
                "Distance between two trajectories",
                series,
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel="Distance",
                ylog=True,
            ),
            core.line(
                f"Both trajectories: {system.space.vars[i].label or name}",
                [
                    {"name": "original", "x": s["t"], "y": s["paths"][:, i, 0]},
                    {"name": "shifted start", "x": s["t"], "y": s["paths"][:, i, 1], "dash": "dash"},
                ],
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel=name,
            ),
        ],
        metrics=metrics,
        notes=notes,
    )


def lyapunov_spectrum(system, y0, opts, request, progress):
    y0 = system.prepare(y0)
    dt = _dt(opts, system)
    k = min(system.n_core, 6)
    t_total = min(max(opts["t_end"] * 10, 2000 * dt * 10), 400_000 * dt if lyapunov.fast.HAVE_NUMBA else 30_000 * dt)
    if system.id == "schwarzschild-orbit":
        raise ValueError(
            "exponents are not computed for geodesics: coordinate time grows along the orbit and is not a bounded variable"
        )
    r = lyapunov.lyapunov_spectrum(
        system,
        y0,
        t_total=t_total,
        transient=min(opts["t_end"], 0.2 * t_total) if "dissipative" in system.traits else 0.0,
        dt=dt,
        n_exponents=k,
        renorm_time=max(20 * dt, 0.1),
    )
    keep = np.unique(np.geomspace(1, len(r.times), 400).astype(int)) - 1
    unit = "" if system.time_unit == "1" else f"1/{system.time_unit}"
    tol = 3 * max(r.stderr[0], np.log(max(t_total, 10)) / t_total)
    verdict = (
        "chaotic: nearby trajectories separate exponentially"
        if r.largest > tol
        else "regular: no exponential separation within the error"
        if r.largest > -tol
        else "contracting: trajectories converge"
    )
    panels = [
        core.line(
            "Running average of the exponents",
            [{"name": f"exponent {i + 1}", "x": r.times[keep], "y": r.history[keep, i]} for i in range(k)],
            xlabel="Averaging time",
            ylabel=f"Exponent ({unit})" if unit else "Exponent",
            xlog=True,
        ),
        core.table(
            "Spectrum",
            ["Exponent", "Value", "Standard error"],
            [(i + 1, float(v), float(e)) for i, (v, e) in enumerate(zip(r.exponents, r.stderr))],
        ),
    ]
    metrics = [core.metric("Largest exponent", r.largest, unit), core.metric("Verdict", verdict)]
    if k == system.n_core:
        metrics.append(
            core.metric(
                "Sum of all exponents",
                float(r.exponents.sum()),
                unit,
                note="zero for Hamiltonian systems; the mean divergence of the flow otherwise",
            )
        )
        if "dissipative" in system.traits:
            metrics.append(core.metric("Kaplan-Yorke dimension", r.dimension))
    notes = (
        [
            f"For regular motion the average falls towards zero only as ln(T)/T, which is {np.log(t_total) / t_total:.2g} after this run. It never reaches zero exactly."
        ]
        if verdict.startswith("regular")
        else []
    )
    return core.result(panels, metrics=metrics, notes=notes)


def _complex(w) -> str:
    """``-0.15 + 2.4i``; parts at round-off level are left out."""
    tiny = 1e-9 * max(1.0, abs(w))
    if abs(w.imag) < tiny:
        return f"{0.0 if abs(w.real) < tiny else w.real:.4g}"
    if abs(w.real) < tiny:
        return f"{w.imag:.4g}i"
    return f"{w.real:.3g} {'+' if w.imag >= 0 else '-'} {abs(w.imag):.4g}i"


def equilibria(system, y0, opts, request, progress):
    rows, pts = [], []
    for e in stability.equilibrium_analysis(system):
        ev = ", ".join(_complex(w) for w in e.eigenvalues[:6])
        rows.append(
            (
                e.name,
                ", ".join(core.number(v, 4) for v in e.state[: system.n_core]),
                e.kind,
                {True: "stable", False: "unstable", None: "neutral"}[e.stable],
                ev,
            )
        )
        pts.append({"name": e.name, "x": e.eigenvalues.real, "y": e.eigenvalues.imag, "mode": "markers"})
    if not rows:
        return core.result(
            [],
            notes=[
                "This model has no equilibrium that is known in closed form. For orbits, use the Lyapunov analysis instead."
            ],
        )
    notes = ["The periodic drive is switched off for this analysis."] if "forced" in system.traits else []
    return core.result(
        [
            core.table("Equilibria", ["Name", "State", "Type", "Linear stability", "Eigenvalues"], rows),
            core.line(
                "Eigenvalues in the complex plane",
                pts,
                xlabel="Growth rate (real part)",
                ylabel="Angular frequency (imaginary part)",
                marks=[{"x": 0}],
            ),
        ],
        notes=notes,
    )


def convergence(system, y0, opts, request, progress):
    from ...numerics.convergence import estimate_order

    solver = SOLVERS[opts["solver"]]
    y0 = system.prepare(y0)
    from ...core.simulation import reference_solution, scaled_error

    adaptive = solver.adaptive
    sizes = np.array([10.0**-k for k in range(3, 12)] if adaptive else [opts["dt"] * 2.0**-k for k in range(-2, 5)])
    unit = "" if system.time_unit == "1" else f" {system.time_unit}"
    t_end, against = opts["t_end"], "analytic solution"

    def error_and_run(h):
        r = simulate(
            system,
            y0,
            t_end=t_end,
            solver=solver.id,
            samples=59,
            error="none",
            **({"rtol": h, "atol": h * 1e-2} if adaptive else {"dt": h}),
        )
        return (float(np.max(scaled_error(r.y[:, -1:], ref[:, -1:]))) if r.status == "completed" else float("nan")), r

    middle = sizes[2]
    for attempt in range(
        8
    ):  # errors as large as the motion say nothing about the order: shorten the run until they are small
        grid = np.linspace(0, t_end, 60)
        ref = system.exact(grid, y0)
        if ref is None:
            ref, against = reference_solution(system, y0, grid, 1e-13), "DOP853 at relative tolerance 1e-13"
        if error_and_run(middle)[0] < 0.02 or t_end / 2 < 8 * sizes[0]:
            break
        t_end /= 2
        progress(0.05 * (attempt + 1))
    rows, err = [], []
    for i, h in enumerate(sizes):
        e, r = error_and_run(h)
        err.append(e)
        rows.append(
            (
                core.number(h, 3),
                r.stats["steps"] if r.stats["steps"] is not None else "-",
                r.stats["rhs_evaluations"],
                e,
                r.stats["wall_time_s"],
            )
        )
        progress(min(0.95, 0.4 + 0.6 * (i + 1) / len(sizes)))
    err = np.array(err)
    good = np.isfinite(err)
    series = [
        {
            "name": "error at the end of the run",
            "x": sizes[good],
            "y": np.maximum(err[good], 1e-17),
            "mode": "lines+markers",
        }
    ]
    metrics, notes = [core.metric("Compared with", against)], []
    if t_end < opts["t_end"]:
        notes.append(
            f"Measured over the first {t_end:.3g}{unit}. Over the full {opts['t_end']:.4g}{unit} the errors of the larger steps grow to the size of the motion, and no order can be read from them."
        )
    if not adaptive:
        est = estimate_order(sizes, err, ceiling=0.05)
        metrics += [
            core.metric(
                "Measured order", est.order, note=f"standard error {est.stderr:.2g}" if np.isfinite(est.stderr) else ""
            ),
            core.metric("Order of the method", solver.order),
        ]
        i0 = np.nonzero(good & (err < 0.05) & (err > 1e-12))[0]
        if len(i0) and np.isfinite(est.order):
            j = i0[len(i0) // 2]
            series.append(
                {
                    "name": f"slope {solver.order}",
                    "x": sizes[good],
                    "y": np.maximum(err[j] * (sizes[good] / sizes[j]) ** solver.order, 1e-17),
                    "dash": "dash",
                }
            )
    return core.result(
        [
            core.line(
                "Error against " + ("tolerance" if adaptive else "step size"),
                series,
                xlabel="Relative tolerance" if adaptive else "Step size",
                ylabel="Relative error",
                xlog=True,
                ylog=True,
            ),
            core.table(
                "Runs",
                ["Tolerance" if adaptive else "Step", "Steps", "Function evaluations", "Error", "Time (s)"],
                rows,
            ),
        ],
        metrics=metrics,
        notes=notes,
    )


def compare(system, y0, opts, request, progress):
    from ...solvers.ode import SolverNotApplicable

    y0 = system.prepare(y0)
    rows, series = [], []
    ids = [s for s in SOLVERS if s not in ("radau", "yoshida8")]
    for i, sid in enumerate(ids):
        solver = SOLVERS[sid]
        o = (
            {"rtol": opts.get("rtol", 1e-8), "atol": opts.get("atol", 1e-10)}
            if solver.adaptive
            else {"dt": opts.get("dt", system.default_dt)}
        )
        try:
            r = simulate(system, y0, t_end=opts["t_end"], solver=sid, samples=300, **o)
        except SolverNotApplicable:
            rows.append((solver.name, "does not apply here", "-", "-", "-", "-"))
            continue
        drift = max((c.max_drift for c in r.conservation), default=None)
        e = r.error.maximum if r.error else None
        rows.append(
            (
                solver.name,
                r.status if len(r.status) < 40 else r.status[:37] + "...",
                r.stats["rhs_evaluations"],
                drift,
                e,
                r.stats["wall_time_s"],
            )
        )
        source = r.error.values if r.error is not None and r.error.values.size == r.t.size else None
        if source is not None and len(series) < 8:
            series.append({"name": solver.name, "x": r.t, "y": np.maximum(source, 1e-17)})
        progress((i + 1) / len(ids))
    unit = "" if system.time_unit == "1" else system.time_unit
    return core.result(
        [
            core.line(
                "Global error of each solver",
                series,
                xlabel=f"Time ({unit})" if unit else "Time",
                ylabel="Relative error",
                ylog=True,
            ),
            core.table(
                "Same step for all fixed-step solvers, same tolerance for the adaptive ones",
                ["Solver", "Status", "Function evaluations", "Largest drift", "Largest error", "Time (s)"],
                rows,
            ),
        ]
    )


_ANALYSIS = {
    "sensitivity": sensitivity,
    "lyapunov": lyapunov_spectrum,
    "equilibria": equilibria,
    "convergence": convergence,
    "compare": compare,
}


def tools() -> list[core.Tool]:
    out = []
    for sid, cls in SYSTEMS.items():
        s = cls()
        analyses = dict(ANALYSES)
        if getattr(cls, "hide_state", False) or sid == "schwarzschild-orbit":
            analyses.pop("equilibria")
        if sid == "schwarzschild-orbit":
            analyses.pop("lyapunov")
        hidden = getattr(cls, "derived_states", ()) + ("Q", "W", "t")
        ode = {
            "states": []
            if getattr(cls, "hide_state", False)
            else [v.to_dict() for v in s.space if v.name not in hidden],
            "dynamic_states": sid == "coupled-oscillators",
            "solvers": advise(s),
            "default_solver": s.default_solver,
            "t_end": s.default_t_end,
            "dt": s.default_dt,
            "time_unit": s.time_unit,
            "traits": sorted(s.traits),
            "analyses": [{"id": k, "title": a, "help": b} for k, (a, b) in analyses.items()],
        }
        out.append(
            core.Tool(
                sid,
                s.lab,
                s.title,
                s.summary,
                run_model(cls),
                cls.params,
                s.equations,
                s.derivation,
                s.assumptions,
                s.limits,
                s.references,
                s.regime,
                s.presets,
                True,
                ode,
                headline=3 if sid in ("lorenz", "rossler") else 2,
            )
        )
    return out
