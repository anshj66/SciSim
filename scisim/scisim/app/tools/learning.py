"""Scientific machine-learning tools."""

from __future__ import annotations

import numpy as np

from ...core.parameters import Param
from ...ml import estimation, pinn, surrogate, sysid, torch_backend
from . import core


def _pinn(p, request, progress):
    cls = pinn.PROBLEMS[p.problem]
    values = {q.name: getattr(p, f"{p.problem.replace('-', '_')}_{q.name}") for q in cls.params}
    problem = cls(**values)
    if p.backend == "torch" and not torch_backend.available():
        raise ValueError("PyTorch is not installed; run: pip install torch, or choose the NumPy backend")
    constraint = None if p.constraint == "auto" or not getattr(problem, "hard", True) else p.constraint
    r = pinn.train(
        problem,
        width=p.width,
        depth=p.depth,
        adam=p.adam,
        lbfgs=p.lbfgs,
        collocation=p.points or None,
        seed=p.seed,
        constraint=constraint,
        backend=p.backend,
        progress=lambda f, message="", **k: progress(0.85 * f, message=message),
    )
    progress(0.9, message="timing the conventional solver")
    c = pinn.compare(r, repeats=2, max_seconds=0.4)
    m = r.metrics
    panels, d = [], len(problem.inputs)
    if d == 1:
        box = problem.extrapolation_box()
        t = np.linspace(problem.low[0], box[1][0], 500)[:, None]
        panels.append(
            core.line(
                "Solution",
                [
                    {"name": "exact", "x": t[:, 0], "y": problem.exact(t)},
                    {"name": "network", "x": t[:, 0], "y": r.predict(t), "dash": "dash"},
                ],
                xlabel="Time",
                ylabel="u",
                marks=[{"x": float(problem.high[0])}],
                note="Right of the vertical line: beyond the training interval.",
            )
        )
    else:
        g = [np.linspace(a, b, 81) for a, b in zip(problem.low[:2], problem.high[:2])]
        A, B = np.meshgrid(*g, indexing="ij")
        X = np.full((A.size, d), 0.5)
        X[:, 0], X[:, 1] = A.ravel(), B.ravel()
        u, e = r.predict(X).reshape(81, 81), problem.exact(X).reshape(81, 81)
        xl, yl = problem.inputs[:2]
        suffix = "" if d == 2 else " (slice through the centre)"
        sc = "diverging" if e.min() < -1e-9 else "sequential"
        panels += [
            core.heatmap("Network" + suffix, *g, u, xlabel=xl, ylabel=yl, unit="u", scale=sc, equal=False),
            core.heatmap(
                "Error" + suffix,
                *g,
                u - e,
                xlabel=xl,
                ylabel=yl,
                unit="network minus exact",
                scale="diverging",
                equal=False,
            ),
        ]
        k = [0, 27, 54, 80] if yl == "t" else [20, 40]
        panels.append(
            core.line(
                "Profiles",
                [
                    s
                    for j in k
                    for s in (
                        {"name": f"exact, {yl} = {g[1][j]:.2f}", "x": g[0], "y": e[:, j], "dash": "dash"},
                        {"name": f"network, {yl} = {g[1][j]:.2f}", "x": g[0], "y": u[:, j]},
                    )
                ],
                xlabel=xl,
                ylabel="u",
            )
        )
    h = r.history
    keep = np.unique(np.geomspace(1, len(h), 400).astype(int)) - 1
    panels.append(
        core.line(
            "Training",
            [{"name": "loss", "x": h[keep, 0], "y": np.maximum(h[keep, 2], 1e-16)}],
            xlabel="Loss evaluations",
            ylabel="Loss",
            ylog=True,
            marks=[{"x": p.adam}],
            note="Vertical line: change from Adam to L-BFGS.",
        )
    )
    curves = [
        {
            "name": name,
            "x": np.array([q["seconds"] for q in rows]),
            "y": np.array([max(q["relative_l2"], 1e-16) for q in rows]),
            "mode": "lines+markers",
        }
        for name, rows in c["curves"].items()
    ]
    curves.append(
        {
            "name": "network (training time)",
            "x": np.array([r.training_time]),
            "y": np.array([m["relative_l2"]]),
            "mode": "markers",
            "big": True,
        }
    )
    panels.append(
        core.line("Accuracy against time", curves, xlabel="Time (s)", ylabel="Relative error", xlog=True, ylog=True)
    )
    rows = [
        ("Relative L2 error", m["relative_l2"]),
        ("Largest error", m["max_error"]),
        ("Residual of the equation (RMS)", m["residual_rms"]),
        ("Error beyond the training time", m.get("extrapolation_error")),
        ("Training time (s)", m["training_time_s"]),
        ("Loss evaluations", m["loss_evaluations"]),
        ("Residual evaluations", m["residual_point_evaluations"]),
        ("Network parameters", m["parameters"]),
        (f"Time to evaluate {m['test_points']:,} points (s)", m["inference_time_s"]),
    ]
    panels.append(core.table("Measurements", ["Quantity", "Value"], rows))
    return core.result(
        panels,
        metrics=[
            core.metric("Relative error", m["relative_l2"]),
            core.metric("Training time", r.training_time, "s"),
            core.metric(
                "Conventional solver, same accuracy",
                c["match"]["seconds"] * 1e3 if c["match"] else "not reached",
                "ms" if c["match"] else "",
            ),
            core.metric("Time ratio", c["time_ratio"] if c["time_ratio"] else "-"),
        ],
        notes=[f"{problem.title}: ${problem.equation}$", c["verdict"]]
        + (
            [
                "The loss is small but the solution is wrong. This is a known failure of physics-informed training: several functions nearly satisfy the equation."
            ]
            if m["relative_l2"] > 0.1
            else []
        ),
    )


def _estimate(p, request, progress):
    e = estimation.oscillator_experiment(
        p.omega,
        p.gamma,
        p.T,
        p.samples,
        p.noise,
        p.seed,
        progress=lambda f, message="", **k: progress(f, message=message),
    )
    rows = []
    for est in e["estimates"]:
        for k, v in est.values.items():
            rows.append(
                (
                    est.method,
                    {"omega": "frequency", "gamma": "damping rate"}[k],
                    e["truth"][k],
                    v,
                    est.stderr[k] if est.stderr else None,
                    abs(v / e["truth"][k] - 1),
                    est.seconds,
                )
            )
    s = [
        {"name": "measurements", "x": e["t"], "y": e["data"], "mode": "markers"},
        {"name": "true motion", "x": e["t"], "y": e["clean"]},
    ]
    for est, dash in zip(e["estimates"], ("dash", "dot")):
        s.append({"name": est.method, "x": e["t"], "y": est.prediction[0], "dash": dash})
    ls, nn = e["estimates"]
    return core.result(
        [
            core.line("Fit to noisy data", s, xlabel="Time (s)", ylabel="Position"),
            core.table(
                "Estimates",
                ["Method", "Parameter", "True value", "Estimate", "Standard error", "Relative error", "Time (s)"],
                rows,
            ),
        ],
        metrics=[
            core.metric("Least squares", ls.seconds, "s"),
            core.metric("Inverse PINN", nn.seconds, "s"),
            core.metric("Time ratio", nn.seconds / ls.seconds),
        ],
        notes=["Both methods start from the same wrong guess: frequency 40 % too high, damping three times too large."],
    )


def _identify(p, request, progress):
    r = sysid.lorenz_experiment(
        noise=p.noise,
        dt=p.dt,
        T=p.T,
        threshold=p.threshold,
        degree=p.degree,
        window=p.window or None,
        seed=p.seed,
        progress=progress,
    )
    sp, tr = r["sparse"], r["truth"]
    active = np.nonzero(np.any((sp.coefficients != 0) | (tr != 0), axis=1))[0]
    rows = [
        (
            sp.labels[i],
            *[
                f"{core.number(sp.coefficients[i, j], 4)}  ({core.number(tr[i, j], 4)})"
                if sp.coefficients[i, j] or tr[i, j]
                else ""
                for j in range(3)
            ],
        )
        for i in active
    ]
    names = list(r["scores"])
    score = [
        (
            n,
            *[
                r["scores"][n][k]
                for k in (
                    "vector field error, on attractor",
                    "vector field error, off attractor",
                    "valid prediction time",
                    "training time",
                )
            ],
        )
        for n in names
    ]
    t = np.arange(len(r["test"])) * r["test_dt"]
    s = [{"name": "true system", "x": t, "y": r["test"][:, 0]}]
    for n, dash in zip(names, ("dash", "dot")):
        path = r["scores"][n]["path"]
        s.append({"name": n, "x": t[: len(path)], "y": np.clip(path[:, 0], -60, 60), "dash": dash})
    k = np.unique(np.linspace(0, len(r["noisy"]) - 1, 3000).astype(int))
    return core.result(
        [
            {
                "type": "space",
                "title": "Training data",
                "labels": ["x", "y", "z"],
                "paths": [{"name": "measured", "xyz": core.pack(r["noisy"][k].T)}],
            },
            core.line("Prediction from a new starting point", s, xlabel="Time", ylabel="x"),
            core.table("Terms found, with the true value in brackets", ["Term", "dx/dt", "dy/dt", "dz/dt"], rows),
            core.table(
                "Comparison",
                ["Model", "Error on the attractor", "Error away from it", "Valid prediction time", "Training time (s)"],
                score,
            ),
        ],
        metrics=[
            core.metric("Correct terms and no others", r["structure_correct"], good=r["structure_correct"]),
            core.metric("Largest coefficient error", r["coefficient_error"]),
            core.metric("Terms kept", sp.active),
        ],
        notes=["Equations found: " + r" $\quad$ ".join(_tex(e) for e in sp.equations())],
    )


def _tex(equation: str) -> str:
    """``dx/dt = -9.99 x +10 y`` as a formula."""
    left, right = equation.split("=", 1)
    terms = right.replace("+", " + ").replace("-", " - ").strip().removeprefix("+").strip()
    return rf"$\dot{{{left.strip()[1]}}}={terms}$"


def _surrogate(p, request, progress):
    r = surrogate.experiment(p.samples, p.theta_max, p.seed, tuple([p.width] * 2), progress=progress)
    direct = r["scores"][0]
    rows = []
    for s in r["scores"]:
        saving = (direct.query_time - s.query_time) / 1000
        be = (r["data_time"] + s.training_time) / saving if saving > 0 and s is not direct else None
        rows.append(
            (
                s.name,
                s.error_inside,
                s.max_inside,
                s.error_outside,
                s.training_time,
                1e3 * s.query_time,
                f"{be:,.0f}" if be else "-",
            )
        )
    th = np.linspace(0.1, 3.05, 400)
    P = np.stack([th, np.ones_like(th)], 1)
    ex = surrogate.exact_period(P)
    curves, errs = [{"name": "exact", "x": th, "y": ex}], []
    for n, f in r["models"].items():
        y = f(P)
        curves.append({"name": n, "x": th, "y": y, "dash": "dash"})
        errs.append({"name": n, "x": th, "y": np.maximum(np.abs(y / ex - 1), 1e-9)})
    edge = [{"x": p.theta_max}]
    return core.result(
        [
            core.line(
                "Period of a 1 m pendulum",
                curves,
                xlabel="Amplitude (rad)",
                ylabel="Period (s)",
                marks=edge,
                note="Right of the vertical line: outside the training range.",
            ),
            core.line("Relative error", errs, xlabel="Amplitude (rad)", ylabel="Relative error", ylog=True, marks=edge),
            core.line(
                "Training simulations",
                [{"name": "samples", "x": r["X"][:, 0], "y": r["X"][:, 1], "mode": "markers"}],
                xlabel="Amplitude (rad)",
                ylabel="Rod length (m)",
            ),
            core.table(
                "Comparison",
                [
                    "Model",
                    "Error inside",
                    "Largest inside",
                    "Error outside",
                    "Training (s)",
                    "Time per 1000 queries (ms)",
                    "Pays off after (queries)",
                ],
                rows,
            ),
        ],
        metrics=[core.metric("Training simulations", p.samples), core.metric("Time for them", r["data_time"], "s")],
    )


def _problem_params():
    out = []
    for pid, cls in pinn.PROBLEMS.items():
        for q in cls.params:
            out.append(
                Param(
                    f"{pid.replace('-', '_')}_{q.name}",
                    q.default,
                    q.unit,
                    q.label,
                    q.symbol,
                    q.minimum,
                    q.maximum,
                    q.step,
                    help=q.help,
                    log=q.log,
                    when={"problem": (pid,)},
                )
            )
    return tuple(out)


def tools() -> list[core.Tool]:
    T, lab = core.Tool, "machine learning"
    eq = tuple(rf"\text{{{c.title}: }}\ {c.equation}" for c in pinn.PROBLEMS.values())
    backends = (("numpy", "NumPy (built in)"), ("torch", "PyTorch (if installed)"))
    return [
        T(
            "pinn",
            lab,
            "Physics-informed networks",
            "Train a network to satisfy a differential equation, then measure it against a conventional solver.",
            _pinn,
            (Param("problem", "decay", "1", "Equation", choices=tuple((k, c.title) for k, c in pinn.PROBLEMS.items())),)
            + _problem_params()
            + (
                Param("width", 20, "1", "Neurons per layer", "", 4, 100, 4),
                Param("depth", 2, "1", "Hidden layers", "", 1, 5, 1),
                Param("adam", 300, "1", "Adam steps", "", 0, 20000, 100),
                Param("lbfgs", 1000, "1", "L-BFGS iterations", "", 0, 20000, 100),
                Param("points", 0, "1", "Collocation points (0: automatic)", "", 0, 20000, 32),
                Param(
                    "constraint",
                    "auto",
                    "1",
                    "Initial and boundary data",
                    choices=(("auto", "Automatic"), ("hard", "Built into the ansatz"), ("soft", "Penalty in the loss")),
                ),
                Param("seed", 0, "1", "Random seed", "", 0, 9999, 1),
                Param("backend", "numpy", "1", "Backend", choices=backends),
            ),
            pinn.METHOD_EQUATIONS + eq,
            "The network's derivatives with respect to its inputs are propagated exactly through every layer. Its weights are adjusted until the equation holds at a set of points; no data from a solver are used.",
            (
                "Small networks in double precision on the CPU",
                "The loss measures the residual, not the error: a small loss does not guarantee a good solution",
            ),
            (
                "Smooth, slowly varying solutions: accurate",
                "High frequencies, fast transport, thin layers: training often fails",
            ),
            (
                "M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378, 686 (2019)",
                "A. Krishnapriyan et al., NeurIPS 34, 26548 (2021)",
                "T. G. Grossmann et al., IMA J. Appl. Math. 89, 143 (2024)",
            ),
            "Machine learning",
            {
                "Exponential decay": {"params": {"problem": "decay"}},
                "Oscillator": {"params": {"problem": "oscillator"}},
                "Oscillator, too fast": {"params": {"problem": "oscillator", "oscillator_omega": 20.0}},
                "Heat equation": {"params": {"problem": "heat"}},
                "Burgers equation": {"params": {"problem": "burgers"}},
                "Advection, easy": {"params": {"problem": "advection"}},
                "Advection, fails": {"params": {"problem": "advection", "advection_beta": 30.0}},
                "Poisson in 4 dimensions": {"params": {"problem": "poisson-nd", "poisson_nd_d": 4, "width": 32}},
            },
            False,
            headline=len(pinn.METHOD_EQUATIONS),
        ),
        T(
            "estimation",
            lab,
            "Parameter estimation",
            "Recover frequency and damping of an oscillator from noisy measurements, with least squares and with an inverse PINN.",
            _estimate,
            (
                Param("omega", 3.0, "1/s", "True frequency", r"\omega", 0.5, 8, 0.1),
                Param("gamma", 0.25, "1/s", "True damping rate", r"\gamma", 0.02, 2, 0.01),
                Param("noise", 0.05, "1", "Noise (share of the signal)", "", 0, 1, 0.01),
                Param("samples", 40, "1", "Measurements", "", 5, 400, 5),
                Param("T", 4.0, "s", "Duration", "", 1, 10, 0.5),
                Param("seed", 0, "1", "Random seed", "", 0, 9999, 1),
            ),
            estimation.EQUATIONS,
            "Least squares solves the differential equation for every trial value and compares with the data. The inverse PINN treats the unknown coefficients as extra trainable weights.",
            estimation.ASSUMPTIONS,
            (
                "No noise: both return the true values",
                "Large noise: the standard error grows with the noise and shrinks as one over the square root of the number of measurements",
            ),
            ("M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378, 686 (2019)",),
            "Machine learning",
            {},
            False,
        ),
        T(
            "identification",
            lab,
            "System identification",
            "Discover the Lorenz equations from a time series by sparse regression, next to a black-box network.",
            _identify,
            (
                Param("noise", 0.1, "1", "Measurement noise", r"\sigma", 0, 5, 0.05),
                Param("T", 20.0, "1", "Length of the record", "", 2, 100, 1),
                Param("dt", 0.005, "1", "Sampling interval", "", 0.001, 0.05, 0.001),
                Param("threshold", 0.1, "1", "Threshold", r"\lambda", 0.001, 2, 0.01),
                Param("degree", 2, "1", "Polynomial degree of the library", "", 1, 4, 1),
                Param("window", 0, "1", "Smoothing window in samples (0: automatic)", "", 0, 201, 2),
                Param("seed", 0, "1", "Random seed", "", 0, 9999, 1),
            ),
            sysid.EQUATIONS,
            "Derivatives are estimated from the smoothed record. A least-squares fit to a library of candidate terms is repeated after removing small coefficients, until only the essential terms are left.",
            sysid.ASSUMPTIONS,
            ("Clean data: exact equations",),
            ("S. L. Brunton, J. L. Proctor, J. N. Kutz, PNAS 113, 3932 (2016)",),
            "Machine learning",
            {},
            False,
        ),
        T(
            "surrogate",
            lab,
            "Surrogate models",
            "Replace a simulation by a fast approximation and find out where it can be trusted.",
            _surrogate,
            (
                Param("samples", 60, "1", "Training simulations", "N", 8, 1000, 4),
                Param("theta_max", 2.2, "rad", "Largest training amplitude", "", 0.5, 2.9, 0.1),
                Param("width", 20, "1", "Neurons per layer", "", 4, 64, 4),
                Param("seed", 0, "1", "Random seed", "", 0, 9999, 1),
            ),
            surrogate.EQUATIONS,
            "Every model is trained on the same simulations: a polynomial whose degree is chosen by cross-validation, radial basis functions and a network. The exact period is known, so errors are measured, not estimated.",
            surrogate.ASSUMPTIONS,
            (
                "Inside the range: errors fall with more simulations",
                "Outside: every surrogate fails near the divergence at pi",
            ),
            ("A. I. J. Forrester, A. Sóbester, A. J. Keane, Engineering Design via Surrogate Modelling (Wiley, 2008)",),
            "Machine learning",
            {},
            False,
        ),
    ]
