"""Run time, memory and accuracy measurements that can be repeated exactly."""

from __future__ import annotations

import gc
import time
import tracemalloc

import numpy as np

from ..core.simulation import simulate
from ..solvers.ode import SOLVERS


def measure(fn, repeats=3):
    """Best wall time over ``repeats`` runs, and peak extra memory of one more run.

    The minimum is the least noisy estimate of run time on a shared machine. Memory is
    traced in a separate run because tracing slows Python down.
    """
    times, value = [], None
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - t0)
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return value, {"seconds": min(times), "seconds_all": times, "peak_bytes": int(peak)}


def work_precision(
    system,
    y0=None,
    *,
    t_end=None,
    solvers=("euler", "midpoint", "rk4", "verlet", "yoshida4", "yoshida6", "rk45", "dop853"),
    evaluations=(300, 1000, 3000, 10000),
    tolerances=(1e-3, 1e-5, 1e-7, 1e-9, 1e-11),
    repeats=2,
    progress=None,
):
    """Error against cost for several solvers on one problem.

    Fixed-step solvers get the same budgets of right-hand-side evaluations, so the
    comparison is fair to methods with many stages. The system must have an exact solution.
    """
    y0 = system.prepare(system.space.pack(y0))
    t_end = t_end or system.default_t_end
    exact = system.exact(np.array([0.0, t_end]), y0)
    if exact is None:
        raise ValueError(f"{system.title} has no analytic solution to compare with")
    size = np.max(np.abs(exact[:, -1]))
    rows, total = [], len(solvers)
    for k, sid in enumerate(solvers):
        solver = SOLVERS[sid]
        if solver.needs_separable and "separable" not in system.traits:
            continue
        for setting in tolerances if solver.adaptive else evaluations:
            options = (
                {"rtol": setting, "atol": setting * 1e-2}
                if solver.adaptive
                else {"dt": t_end / max(1, setting // solver.evals_per_step)}
            )

            def run(options=options, sid=sid):
                return simulate(
                    system, y0, t_end=t_end, solver=sid, samples=1, error="none", accelerate=False, **options
                )

            result, cost = measure(run, repeats)
            err = (
                float(np.max(np.abs(result.y[:, -1] - exact[:, -1])) / size) if result.status == "completed" else np.nan
            )
            rows.append(
                {
                    "solver": sid,
                    "name": solver.name,
                    "setting": setting,
                    "error": err,
                    "rhs_evaluations": result.stats["rhs_evaluations"],
                    "seconds": cost["seconds"],
                    "peak_bytes": cost["peak_bytes"],
                }
            )
        if progress is not None:
            progress((k + 1) / total)
    return rows


def compiled_speedup(system, y0=None, *, steps=100_000, solver="rk4"):
    """Run time of the NumPy loop against the compiled loop on the same task."""
    from ..solvers import fast

    if not fast.supports(SOLVERS[solver], system):
        return None
    dt = system.default_dt
    run = lambda flag: simulate(
        system, y0, t_end=steps * dt, dt=dt, solver=solver, samples=100, error="none", accelerate=flag
    )  # noqa: E731
    run(True)  # compile first
    a, slow = measure(lambda: run(False), 1)
    b, quick = measure(lambda: run(True), 3)
    return {
        "steps": steps,
        "numpy_seconds": slow["seconds"],
        "compiled_seconds": quick["seconds"],
        "speedup": slow["seconds"] / quick["seconds"],
        "largest_difference": float(np.max(np.abs(a.y[:, :20] - b.y[:, :20]))),
    }


def memory_scaling(sizes=(100, 200, 400, 800)):
    """Memory of dense against sparse storage for the one-dimensional Laplacian."""
    from ..solvers.fd import diff_matrix

    rows = []
    for n in sizes:
        A = diff_matrix(n, 1.0 / n)
        rows.append(
            {
                "n": n,
                "sparse_bytes": int(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes),
                "dense_bytes": int(8 * n * n),
            }
        )
    return rows


def thread_effect(adam=100, lbfgs=200) -> dict | None:
    """Training time of a small network with the default number of BLAS threads and with one.

    Returns ``None`` where only one thread is available or the number cannot be set.
    """
    from ..core.threads import blas_threads
    from ..ml import pinn

    default = max(blas_threads(), default=1)
    if default == 1:
        return None
    problem = pinn.PROBLEMS["heat"]()
    # __wrapped__ is the training function without its limit to one thread
    free = pinn.train.__wrapped__(problem, adam=adam, lbfgs=lbfgs)
    single = pinn.train(problem, adam=adam, lbfgs=lbfgs)
    return {
        "threads": default,
        "default_seconds": free.training_time,
        "single_seconds": single.training_time,
        "slowdown": free.training_time / single.training_time,
        "same_result": abs(free.metrics["relative_l2"] - single.metrics["relative_l2"]),
    }
