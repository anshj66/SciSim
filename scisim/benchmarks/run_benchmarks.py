"""Measure accuracy, speed and memory of the solvers. See README.md in this folder."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # works without installing SciSim

import numpy as np  # noqa: E402

from scisim.catalog import get_system  # noqa: E402
from scisim.core.results import clean_json, environment  # noqa: E402
from scisim.mechanics.orbits import KeplerOrbit  # noqa: E402
from scisim.numerics import benchmark, convergence, propagation, stability  # noqa: E402
from scisim.solvers.ode import SOLVERS  # noqa: E402
from scisim.viz import style  # noqa: E402


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows),
        ]
    )


def g(v, digits=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "no limit"
    return f"{v:.{digits}g}" if isinstance(v, float) else str(v)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller problems")
    parser.add_argument("-o", "--output", default=str(HERE / "results"))
    a = parser.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    started, data, text = time.perf_counter(), {"environment": environment(), "quick": a.quick}, []

    print("Convergence orders")
    ode = convergence.ode_convergence()
    pde = [(name, order, fn()) for name, order, fn in convergence.SUITE]
    data["convergence"] = [
        {
            "method": SOLVERS[s].name,
            "order": SOLVERS[s].order,
            "measured": e.order,
            "standard_error": e.stderr,
            "h": e.h,
            "error": e.error,
        }
        for s, e in ode.items()
    ]
    data["convergence"] += [
        {"method": n, "order": o, "measured": e.order, "standard_error": e.stderr, "h": e.h, "error": e.error}
        for n, o, e in pde
    ]
    text += [
        "## Convergence orders",
        "",
        "Slope of the error against the step in the range where it is neither saturated nor round-off.",
        "",
        table(
            ("Method", "Theory", "Measured", "Standard error"),
            [(r["method"], r["order"], f"{r['measured']:.3f}", g(r["standard_error"], 2)) for r in data["convergence"]],
        ),
        "",
    ]

    print("Accuracy against cost")
    orbit, years = get_system("kepler"), 3.0 if a.quick else 10.0
    budget = (1000, 3000, 10_000) if a.quick else (1000, 3000, 10_000, 30_000, 100_000)
    rows = benchmark.work_precision(orbit, KeplerOrbit.initial_state(1.0, 0.5), t_end=years, evaluations=budget)
    data["work_precision"] = {"problem": f"Kepler orbit, e = 0.5, {years:g} years, NumPy loops", "rows": rows}
    cheapest = []
    for tol in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        ok = [r for r in rows if np.isfinite(r["error"]) and r["error"] <= tol]
        best = sorted(ok, key=lambda r: r["rhs_evaluations"])[:1]
        fixed = sorted((r for r in ok if not SOLVERS[r["solver"]].adaptive), key=lambda r: r["rhs_evaluations"])[:1]
        cheapest.append(
            (
                f"{tol:.0e}",
                *[
                    f"{r[0]['name']}, {r[0]['rhs_evaluations']:,} evaluations, {1e3 * r[0]['seconds']:.3g} ms"
                    if r
                    else "none reached it"
                    for r in (best, fixed)
                ],
            )
        )
    text += [
        "## Accuracy against cost",
        "",
        f"Kepler orbit with eccentricity 0.5 over {years:g} years, compared with the analytic solution. Run times are those of the NumPy loops.",
        "",
        "![Error against work and time](work_precision.png)",
        "",
        table(("Error at most", "Cheapest solver", "Cheapest fixed-step solver"), cheapest),
        "",
        "All measured points are in `benchmarks.json`. A short run rewards accuracy per evaluation. Over thousands of periods the order changes, because symplectic methods keep the energy: see study A in `reports/`.",
        "",
    ]

    print("Stability limits")
    limits = stability.summary()
    data["stability"] = limits
    text += [
        "## Stability limits",
        "",
        "Largest product of step and rate for which the linear test problem stays bounded, found by bisection.",
        "",
        table(
            ("Method", "Oscillation (ω h)", "Decay (rate times h)"),
            [
                (
                    r["solver"],
                    *(r[k] if isinstance(r[k], str) else g(r[k], 4) for k in ("oscillator limit", "decay limit")),
                )
                for r in limits
            ],
        ),
        "",
    ]

    print("Compiled loops")
    fast = []
    for sid, steps in (
        ("simple-pendulum", 100_000),
        ("lorenz", 100_000),
        ("kepler", 100_000),
        ("double-pendulum", 50_000),
        ("n-body", 5_000),
    ):
        r = benchmark.compiled_speedup(get_system(sid), steps=steps // (5 if a.quick else 1))
        if r:
            fast.append({"system": get_system(sid).title, **r})
    data["compiled"] = fast
    text += [
        "## Compiled loops",
        "",
        "Runge-Kutta 4, same formulas and same step.",
        "",
        table(
            ("Model", "Steps", "NumPy (s)", "Compiled (s)", "Speed-up", "Largest difference"),
            [
                (
                    r["system"],
                    f"{r['steps']:,}",
                    g(r["numpy_seconds"]),
                    g(r["compiled_seconds"]),
                    f"{r['speedup']:.0f}",
                    g(r["largest_difference"], 2),
                )
                for r in fast
            ],
        )
        if fast
        else "Numba is not installed.",
        "",
    ]

    print("Threads")
    threads = benchmark.thread_effect()
    data["blas_threads"] = threads
    text += [
        "## Threads for small matrices",
        "",
        f"Training a network with two layers of 20 units took {g(threads['default_seconds'])} s with the {threads['threads']} BLAS threads that NumPy uses by default and {g(threads['single_seconds'])} s with one. "
        "SciSim therefore trains on one thread."
        if threads
        else "Only one BLAS thread is available, so there is nothing to compare.",
        "",
    ]

    print("Memory")
    memory = benchmark.memory_scaling((100, 200, 400, 800, 1600, 3200))
    data["memory"] = memory
    text += [
        "## Memory",
        "",
        "Storage of the one-dimensional Laplacian.",
        "",
        table(
            ("Grid points", "Sparse (KiB)", "Dense (KiB)"),
            [(f"{r['n']:,}", f"{r['sparse_bytes'] / 1024:,.0f}", f"{r['dense_bytes'] / 1024:,.0f}") for r in memory],
        ),
        "",
    ]

    print("Round-off")
    sweep = []
    for method in ("euler", "midpoint", "rk4"):
        for precision in ("single", "double"):
            n, e = propagation.roundoff_sweep(
                method, precision, steps=np.unique(np.logspace(0.5, 4.5 if a.quick else 5.5, 22).astype(int))
            )
            k = int(np.argmin(e))
            sweep.append(
                {
                    "method": SOLVERS[method].name,
                    "precision": precision,
                    "steps": n,
                    "error": e,
                    "best_steps": int(n[k]),
                    "best_error": float(e[k]),
                }
            )
    data["roundoff"] = sweep
    text += [
        "## Round-off",
        "",
        "Smallest error reached for y' = -y + cos t, and the number of steps where it occurs. With more steps, round-off makes the result worse or no better.",
        "",
        table(
            ("Method", "Precision", "Smallest error", "At steps"),
            [
                (
                    r["method"],
                    r["precision"],
                    g(r["best_error"], 2),
                    f"{r['best_steps']:,}" + (", still falling there" if r["best_steps"] == r["steps"][-1] else ""),
                )
                for r in sweep
            ],
        ),
        "",
    ]

    style.use()
    plt = style.plt
    ids = list(dict.fromkeys(r["solver"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    for i, sid in enumerate(ids):
        sel = [r for r in rows if r["solver"] == sid and np.isfinite(r["error"]) and r["error"] < 5]
        for ax, key, factor in ((axes[0], "rhs_evaluations", 1), (axes[1], "seconds", 1e3)):
            ax.loglog(
                [factor * r[key] for r in sel],
                [r["error"] for r in sel],
                marker=style.MARKERS[i],
                color=style.COLORS[i],
                ls=style.DASHES[i % 4],
                label=SOLVERS[sid].name,
            )
    axes[0].set(xlabel="Function evaluations", ylabel="Relative error at the end")
    axes[1].set(xlabel="Run time (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    style.save(fig, out / "work_precision.png")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for i, (method, dash) in enumerate((("Euler", "-"), ("Explicit midpoint", "--"), ("Runge-Kutta 4", "-."))):
        for r in sweep:
            if r["method"] == method:
                ax.loglog(
                    r["steps"],
                    np.maximum(r["error"], 1e-17),
                    dash,
                    color=style.COLORS[i],
                    alpha=1 if r["precision"] == "double" else 0.45,
                    label=f"{method}, {r['precision']}",
                )
    ax.set(xlabel="Number of steps", ylabel="Relative error", title="Truncation falls, round-off grows")
    fig.legend(loc="outside lower center", ncols=3)
    style.save(fig, out / "roundoff.png")
    text.insert(-1, "\n![Error against the number of steps in single and double precision](roundoff.png)")

    data["run_time_s"] = time.perf_counter() - started
    env = data["environment"]
    head = [
        "# Benchmark results",
        "",
        f"Written by `python benchmarks/run_benchmarks.py{' --quick' if a.quick else ''}` in {data['run_time_s']:.0f} s on {env.get('platform', 'this computer')}, "
        f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, Numba {env.get('numba') or 'not installed'}. Times and speed-ups depend on the machine; orders, errors and limits do not.",
        "",
    ]
    (out / "BENCHMARKS.md").write_text("\n".join(head + text), encoding="utf-8")
    (out / "benchmarks.json").write_text(json.dumps(clean_json(data), indent=1), encoding="utf-8")
    print(f"Written to {out} in {data['run_time_s']:.0f} s")


if __name__ == "__main__":
    main()
