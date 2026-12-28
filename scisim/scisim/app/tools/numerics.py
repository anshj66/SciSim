"""Numerical-methods tools, validation and research studies."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ...catalog import get_system
from ...core.parameters import Param
from ...numerics import benchmark, convergence, propagation, stability
from ...solvers.ode import SOLVERS
from ...validation import registry as validation
from . import core

FIXED = [s for s, o in SOLVERS.items() if o.family != "reference"]


def _orders(p, request, progress):
    if p.what == "ode":
        est = convergence.ode_convergence()
        series, rows = [], []
        for sid, e in est.items():
            series.append(
                {
                    "name": SOLVERS[sid].name,
                    "x": e.h,
                    "y": np.maximum(e.error, 1e-17),
                    "mode": "lines+markers",
                    "geometric": SOLVERS[sid].symplectic,
                }
            )
            rows.append((SOLVERS[sid].name, SOLVERS[sid].order, e.order, e.stderr, float(e.error[-1])))
        plots = [
            core.line(
                f"{kind} methods: error at the end of a large pendulum swing",
                [{k: v for k, v in s.items() if k != "geometric"} for s in series if s["geometric"] == flag],
                xlabel="Step size (s)",
                ylabel="Relative error",
                xlog=True,
                ylog=True,
                height=400,
            )
            for kind, flag in (("Runge-Kutta", False), ("Structure-preserving", True))
        ]
        return core.result(
            [
                *plots,
                core.table(
                    "Order of convergence",
                    ["Solver", "Order in theory", "Measured", "Standard error", "Error at the smallest step"],
                    rows,
                ),
            ],
            metrics=[
                core.metric(
                    "Largest deviation from theory", float(max(abs(e.order - SOLVERS[s].order) for s, e in est.items()))
                )
            ],
        )
    rows, series = [], []
    for i, (name, order, fn) in enumerate(convergence.SUITE):
        e = fn()
        rows.append((name, order, e.order, e.stderr))
        series.append(
            {"name": name, "x": e.h / e.h[0], "y": np.maximum(e.error / e.error[0], 1e-17), "mode": "lines+markers"}
        )
        progress(i / len(convergence.SUITE))
    return core.result(
        [
            core.table(
                "Space and time discretisations", ["Method", "Order in theory", "Measured", "Standard error"], rows
            ),
            core.line(
                "Error, relative to the coarsest grid",
                series[:8],
                xlabel="Grid spacing / coarsest",
                ylabel="Error / coarsest",
                xlog=True,
                ylog=True,
            ),
        ]
    )


def _regions(p, request, progress):
    x, y, g = stability.region(p.solver, (-6, 3), (-5, 5), 121)
    rows = [
        (r["solver"], r["oscillator limit"], r["decay limit"], r["growth at omega h = 0.1"])
        for r in stability.summary()
    ]
    heat = [
        ("Heat equation, explicit (FTCS)", stability.heat_limit("ftcs"), 0.5),
        ("Heat equation, implicit (BTCS)", stability.heat_limit("btcs"), "no limit"),
        ("Heat equation, Crank-Nicolson", stability.heat_limit("crank-nicolson"), "no limit"),
    ]
    w = np.linspace(0.01, 4, 400)
    curves = [
        {"name": SOLVERS[s].name, "x": w, "y": np.array([min(stability.spectral_radius(s, v), 3) for v in w])}
        for s in ("euler", "midpoint", "rk4", "verlet", "implicit-midpoint")
    ]
    return core.result(
        [
            core.heatmap(
                f"Growth factor of {SOLVERS[p.solver].name}",
                x,
                y,
                np.minimum(g, 2.0) - 1,
                xlabel="Real part of step times rate",
                ylabel="Imaginary part",
                unit="growth per step minus 1",
                scale="diverging",
                note="Blue: perturbations decay. Red: they grow. The imaginary axis belongs to undamped oscillations, the negative real axis to decay.",
            ),
            core.line(
                "Amplitude factor per step on an undamped oscillator",
                curves,
                xlabel="Frequency times step",
                ylabel="Factor per step",
                yrange=[0, 3],
                marks=[{"y": 1}],
            ),
            core.table(
                "Measured limits",
                ["Solver", "Largest frequency x step", "Largest decay rate x step", "Growth per step at 0.1"],
                rows,
                note="0 means that no step is stable. A limit of the oscillator test only applies to undamped motion.",
            ),
            core.table("Largest stable diffusion number", ["Scheme", "Measured", "Theory"], heat),
        ]
    )


def _work(p, request, progress):
    s, y0 = get_system("kepler"), None
    from ...mechanics.orbits import KeplerOrbit

    y0 = KeplerOrbit.initial_state(1.0, p.e)
    rows = benchmark.work_precision(s, y0, t_end=p.T, progress=progress)
    ids = list(dict.fromkeys(r["solver"] for r in rows))
    pick = lambda key: [
        {
            "name": SOLVERS[i].name,
            "x": np.array([r[key] for r in rows if r["solver"] == i], float),
            "y": np.array(
                [
                    max(r["error"], 1e-17) if np.isfinite(r["error"]) and r["error"] < 10 else np.nan
                    for r in rows
                    if r["solver"] == i
                ]
            ),
            "mode": "lines+markers",
        }
        for i in ids
    ]  # noqa: E731
    best = []
    for tol in (1e-2, 1e-4, 1e-6, 1e-8):
        ok = [r for r in rows if np.isfinite(r["error"]) and r["error"] <= tol]
        b = min(ok, key=lambda r: r["rhs_evaluations"]) if ok else None
        best.append(
            (
                tol,
                b["name"] if b else "none reached it",
                b["rhs_evaluations"] if b else None,
                b["seconds"] if b else None,
            )
        )
    mem = [
        (r["name"], r["setting"], r["peak_bytes"] / 1024, r["seconds"]) for r in rows if r["setting"] in (3000, 1e-7)
    ]
    return core.result(
        [
            core.line(
                "Error against work",
                pick("rhs_evaluations"),
                xlabel="Function evaluations",
                ylabel="Relative error",
                xlog=True,
                ylog=True,
                height=440,
            ),
            core.line(
                "Error against run time",
                pick("seconds"),
                xlabel="Time (s)",
                ylabel="Relative error",
                xlog=True,
                ylog=True,
                height=440,
            ),
            core.table(
                "Cheapest solver for a required accuracy",
                ["Error at most", "Solver", "Function evaluations", "Time (s)"],
                best,
            ),
            core.table("Memory at medium settings", ["Solver", "Setting", "Peak extra memory (KiB)", "Time (s)"], mem),
        ],
        notes=["Only the final state is stored, so the memory figures show what each method itself needs."],
    )


def _propagation(p, request, progress):
    series = []
    for m in ("euler", "midpoint", "rk4"):
        for prec in ("single", "double"):
            n, e = propagation.roundoff_sweep(m, prec, steps=np.unique(np.logspace(0.5, 5.3, 20).astype(int)))
            series.append(
                {
                    "name": f"{SOLVERS[m].name}, {prec} precision",
                    "x": n,
                    "y": np.maximum(e, 1e-17),
                    "dash": "dash" if prec == "single" else None,
                }
            )
        progress(0.2)
    s = get_system(p.system)
    T = {"lorenz": 25.0, "kepler": 5.0, "simple-pendulum": 40.0, "double-pendulum": 10.0}[p.system]
    t, mc, lin = propagation.uncertainty_growth(
        s, relative=p.spread, t_end=T, dt={"kepler": 0.002}.get(p.system, 0.005), members=300
    )
    i = int(np.argmax(mc[:, -1]))
    name = s.space.names[i]
    grow = [
        {"name": "ensemble of 300 runs", "x": t, "y": np.maximum(mc[i], 1e-17)},
        {"name": "linear theory", "x": t, "y": np.maximum(lin[i], 1e-17), "dash": "dash"},
    ]
    ratio = mc[i] / np.maximum(lin[i], 1e-300)
    bad = np.nonzero(np.abs(ratio - 1) > 0.3)[0]
    return core.result(
        [
            core.line(
                "Total error of y' = -y + cos t",
                series,
                xlabel="Number of steps",
                ylabel="Relative error",
                xlog=True,
                ylog=True,
                note="Falling part: truncation error. Rising part: accumulated round-off.",
            ),
            core.line(
                f"Uncertain start: spread of {name}", grow, xlabel="Time", ylabel="Standard deviation", ylog=True
            ),
        ],
        metrics=[
            core.metric("Initial spread", p.spread),
            core.metric("Final spread / initial", float(mc[i, -1] / mc[i, 0])),
            core.metric(
                "Linear theory fails after",
                float(t[bad[0]]) if len(bad) else "not within this run",
                note="first time the two differ by more than 30 %",
            ),
        ],
    )


def _speed(p, request, progress):
    rows = []
    for i, sid in enumerate(("simple-pendulum", "lorenz", "kepler", "n-body")):
        r = benchmark.compiled_speedup(get_system(sid), steps=p.steps // (10 if sid == "n-body" else 1), solver="rk4")
        progress((i + 1) / 5)
        if r is None:
            return core.result(
                [],
                notes=[
                    "Numba is not installed, so there are no compiled loops to compare. Install it with: pip install numba"
                ],
            )
        rows.append(
            (
                get_system(sid).title,
                r["steps"],
                r["numpy_seconds"],
                r["compiled_seconds"],
                r["speedup"],
                r["largest_difference"],
            )
        )
    mem = benchmark.memory_scaling()
    return core.result(
        [
            core.table(
                "NumPy loop against compiled loop (RK4)",
                ["Model", "Steps", "NumPy (s)", "Compiled (s)", "Speed-up", "Largest difference"],
                rows,
            ),
            core.line(
                "Memory of a one-dimensional Laplacian",
                [
                    {
                        "name": "dense matrix",
                        "x": np.array([m["n"] for m in mem]),
                        "y": np.array([m["dense_bytes"] for m in mem]) / 1024,
                        "mode": "lines+markers",
                    },
                    {
                        "name": "sparse matrix",
                        "x": np.array([m["n"] for m in mem]),
                        "y": np.array([m["sparse_bytes"] for m in mem]) / 1024,
                        "mode": "lines+markers",
                    },
                ],
                xlabel="Grid points",
                ylabel="Memory (KiB)",
                xlog=True,
                ylog=True,
            ),
        ]
    )


def _validate(p, request, progress):
    out = validation.run_checks(None if p.lab == "all" else p.lab, include_slow=p.slow, progress=progress)
    rows = [
        (
            "pass" if o.passed else "FAIL",
            o.model,
            validation.KINDS[o.kind],
            o.statement + (f" ({o.source})" if o.source else "") + (f": {o.message}" if o.message else ""),
            o.measured,
            o.expected,
            o.error,
            o.tolerance,
        )
        for o in out
    ]
    good = sum(o.passed for o in out)
    return core.result(
        [
            core.table(
                "Checks",
                ["Result", "Model", "Type", "What is checked", "Measured", "Expected", "Error", "Allowed"],
                rows,
                note="Errors are relative to the expected value, or absolute where the expected value is zero.",
            )
        ],
        metrics=[
            core.metric("Passed", f"{good} of {len(out)}", good=good == len(out)),
            core.metric("Time", sum(o.seconds for o in out), "s"),
        ],
    )


def data_home() -> Path:
    """Folder for saved experiments and reports made from the interface."""
    return Path(os.environ.get("SCISIM_HOME") or Path.home() / "SciSim")


def _study(name):
    def run(p, request, progress):
        from ...research import common, get_study

        study = get_study(name)
        out = data_home() / "reports" / f"study_{name}_{p.mode}"
        res = study.run(p.mode, progress=lambda f, **k: progress(0.95 * f))
        common.save_results(res, out)
        study.figures(res, out)
        study.report(res, out)
        return core.result(
            [{"type": "report", "title": study.TITLE, "url": f"/reports/user/study_{name}_{p.mode}/report.html"}],
            metrics=[
                core.metric("Run time", res["provenance"]["run_time_s"], "s"),
                core.metric("Configuration", res["provenance"]["config_id"]),
            ],
            notes=[f"Saved in {out}"],
        )

    return run


def tools() -> list[core.Tool]:
    T, lab = core.Tool, "numerics"
    hairer = ("E. Hairer, C. Lubich, G. Wanner, Geometric Numerical Integration, 2nd ed. (Springer, 2006)",)
    out = [
        T(
            "orders",
            lab,
            "Convergence orders",
            "Halve the step and see how much the error shrinks, for every solver and discretisation.",
            _orders,
            (
                Param(
                    "what",
                    "ode",
                    "1",
                    "Methods",
                    choices=(("ode", "Time integrators"), ("pde", "Finite differences, finite elements, PDEs")),
                ),
            ),
            (r"e(h)\approx C\,h^p\quad\Rightarrow\quad p\approx\frac{\ln e(h_1)-\ln e(h_2)}{\ln h_1-\ln h_2}",),
            "The order p is the slope of the error in a double-logarithmic plot. It is fitted only where the step is small enough for the leading term to dominate and large enough to stay above round-off.",
            ("Exact solutions are known for all test problems",),
            (
                "Large steps: the leading term does not dominate yet and the slope is wrong",
                "Very small steps: round-off takes over and the error stops falling",
            ),
            hairer,
            "Numerical analysis",
        ),
        T(
            "regions",
            lab,
            "Stability limits",
            "How large may a step be before errors grow by themselves?",
            _regions,
            (
                Param(
                    "solver",
                    "rk4",
                    "1",
                    "Region of",
                    choices=tuple((s, SOLVERS[s].name) for s in FIXED if SOLVERS[s].tableau is not None),
                ),
            ),
            (r"y'=\lambda y,\qquad y_{n+1}=R(h\lambda)\,y_n,\qquad |R(z)|\le1",),
            "Applied to a linear test equation, one step multiplies the solution by R(z). The method is stable where the size of R is at most one.",
            ("Linear test equations; nonlinear problems can be stricter",),
            (
                r"$h\to0$: every method here reproduces the exact growth factor",
                r"$|z|\to\infty$: explicit methods always become unstable",
            ),
            hairer,
            "Numerical analysis",
            {},
            False,
        ),
        T(
            "work-precision",
            lab,
            "Accuracy against cost",
            "Run time, function calls and memory of eight solvers on a Kepler orbit.",
            _work,
            (
                Param("e", 0.5, "1", "Eccentricity", "e", 0.0, 0.9, 0.1),
                Param("T", 3.0, "yr", "Duration", "T", 1, 50, 1),
            ),
            (),
            "Fixed-step methods get the same budget of function evaluations; adaptive ones are run at several tolerances. Times are the best of repeated runs.",
            ("Run times depend on this computer",),
            (
                "Low accuracy: cheap low-order methods are enough",
                "High accuracy: high order wins, because its error falls faster with the number of steps",
            ),
            hairer,
            "Numerical analysis",
            {},
            False,
        ),
        T(
            "propagation",
            lab,
            "Error propagation",
            "Round-off against truncation, and how an uncertain start spreads.",
            _propagation,
            (
                Param(
                    "system",
                    "lorenz",
                    "1",
                    "System for the ensemble",
                    choices=(
                        ("lorenz", "Lorenz system"),
                        ("kepler", "Kepler orbit"),
                        ("simple-pendulum", "Simple pendulum"),
                        ("double-pendulum", "Double pendulum"),
                    ),
                ),
                Param("spread", 1e-5, "1", "Relative initial spread", "", 1e-10, 0.1, 1e-5, log=True),
            ),
            (r"\mathbf C(t)=\mathbf M(t)\,\mathbf C(0)\,\mathbf M(t)^{\mathsf T}",),
            "The tangent map M turns the initial covariance into the covariance at a later time, as long as deviations stay small. An ensemble of full simulations shows when that stops being true.",
            ("Gaussian, independent initial errors",),
            (
                "Regular motion: the spread grows in proportion to time",
                "Chaotic motion: it grows exponentially until it fills the attractor",
            ),
            ("N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed. (SIAM, 2002)",),
            "Numerical analysis",
            {},
            False,
        ),
        T(
            "speed",
            lab,
            "Speed and memory",
            "NumPy loops against compiled loops, and dense against sparse matrices.",
            _speed,
            (Param("steps", 40000, "1", "Steps", "", 1000, 1000000, 1000),),
            (),
            "The compiled loops implement the same formulas with Numba. Results must agree to round-off.",
            (),
            (),
            (),
            "Numerical analysis",
            {},
            False,
        ),
        T(
            "validation",
            lab,
            "Validation",
            "Run the checks that compare every model with analytic solutions, conservation laws and published values.",
            _validate,
            (
                Param(
                    "lab",
                    "mechanics",
                    "1",
                    "Checks",
                    choices=(("all", "All labs"),) + tuple((v, v.capitalize()) for v in validation.LABS),
                ),
                Param("slow", True, "1", "Include slow checks"),
            ),
            (),
            "",
            (),
            (),
            (),
            "Numerical analysis",
            {},
            False,
        ),
    ]
    # rounded up from the run times of the supplied reports
    duration = {"a": ("20 seconds", "2 minutes"), "b": ("15 seconds", "2 minutes"), "c": ("2 minutes", "20 minutes")}
    from ...research import get_study

    for name in ("a", "b", "c"):
        s = get_study(name)
        quick, full = duration[name]
        size = Param(
            "mode",
            "quick",
            "1",
            "Size",
            choices=(("quick", f"Quick (about {quick})"), ("full", f"Full (about {full})")),
        )
        out.append(
            T(
                f"study-{name}",
                "research",
                s.TITLE,
                s.QUESTION,
                _study(name),
                (size,),
                (),
                "The report is written from the computed numbers. Nothing in it is fixed in advance, so the conclusions can change with the settings.",
                (),
                (),
                (),
                "Research",
                {},
                False,
            )
        )
    return out
