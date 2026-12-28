"""Maps, bifurcation diagrams and Poincaré sections."""

from __future__ import annotations

import numpy as np

from ...catalog import get_system
from ...core.parameters import Param
from ...core.simulation import simulate
from ...nonlinear import bifurcation, logistic, lyapunov, poincare
from . import core


def _logistic(p, request, progress):
    x = logistic.iterate(p.r, p.x0, p.n)
    k = np.linspace(0, 1, 301)
    cob_x, cob_y = [x[0]], [0.0]
    for a, b in zip(x[:-1], x[1:]):
        cob_x += [a, b]
        cob_y += [b, b]
    lam = float(logistic.lyapunov(p.r))
    period = logistic.period(p.r)
    fixed = 1 - 1 / p.r if p.r > 1 else 0.0
    regime = f"period {period}" if period else "chaotic" if lam > 1e-3 else "at a transition"
    return core.result(
        [
            core.line(
                "Cobweb diagram",
                [
                    {"name": "f(x) = r x (1 - x)", "x": k, "y": p.r * k * (1 - k)},
                    {"name": "y = x", "x": k, "y": k, "dash": "dash"},
                    {"name": "orbit", "x": np.array(cob_x[:601]), "y": np.array(cob_y[:601]), "width": 1},
                ],
                xlabel="x (now)",
                ylabel="x (next)",
                equal=True,
            ),
            core.line(
                "Orbit",
                [{"name": "x", "x": np.arange(x.size), "y": x, "mode": "lines+markers"}],
                xlabel="Iteration",
                ylabel="x",
                yrange=[0, 1],
            ),
        ],
        metrics=[
            core.metric("Regime", regime),
            core.metric("Lyapunov exponent", lam, "per iteration"),
            core.metric("Fixed point 1 - 1/r", fixed),
            core.metric("Slope there, 2 - r", 2 - p.r, note="stable if the size is below 1"),
        ],
    )


def _logistic_diagram(p, request, progress):
    if p.r_max <= p.r_min:
        raise ValueError("the upper limit must be larger than the lower limit")
    r, x = logistic.bifurcation(p.r_min, p.r_max, 900, 1500, 500)
    progress(0.4)
    H, ex, ey = np.histogram2d(
        r, x, bins=[900, 520], range=[[p.r_min, p.r_max], [max(0, x.min() - 0.01), min(1, x.max() + 0.01)]]
    )
    img = np.log1p(H / np.maximum(H.max(axis=1, keepdims=True), 1) * 200)
    rr = np.linspace(p.r_min, p.r_max, 1500)
    lam = logistic.lyapunov(rr, n=4000)
    R, d = logistic.feigenbaum_estimates(10)
    rows = [
        (
            n,
            float(R[n]),
            float(d[n - 2]) if n >= 2 else None,
            float(abs(d[n - 2] - logistic.FEIGENBAUM_DELTA)) if n >= 2 else None,
        )
        for n in range(0, 11)
    ]
    return core.result(
        [
            core.heatmap(
                "Bifurcation diagram",
                0.5 * (ex[1:] + ex[:-1]),
                0.5 * (ey[1:] + ey[:-1]),
                img,
                xlabel="Parameter r",
                ylabel="Long-term values of x",
                unit="visits (log scale)",
                equal=False,
            ),
            core.line(
                "Lyapunov exponent",
                [{"name": "exponent", "x": rr, "y": np.maximum(lam, -2)}],
                xlabel="Parameter r",
                ylabel="Exponent per iteration",
                marks=[{"y": 0}],
                note="Above zero: chaos. Values below -2 are cut off.",
            ),
            core.table(
                "Period doubling: parameters where x = 1/2 is part of the cycle",
                ["n (period 2^n)", "r", "Ratio of spacings", "Distance from Feigenbaum's 4.669202"],
                rows,
            ),
        ],
        metrics=[
            core.metric("Share of chaotic parameters", float((lam > 1e-3).mean())),
            core.metric("Feigenbaum ratio, best estimate", float(d[-1])),
            core.metric("Onset of chaos", logistic.R_INFINITY),
        ],
    )


_FLOWS = {
    "lorenz-rho": ("lorenz", "rho", {}, 2, "Local maxima of z", (1.0, 1.0, 10.0), 0.005),
    "rossler-c": ("rossler", "c", {}, 0, "Local maxima of x", (1.0, 1.0, 0.0), 0.02),
    "duffing-force": (
        "driven-oscillator",
        "F0",
        {"k": -1.0, "beta": 1.0, "c": 0.3, "w": 1.2},
        0,
        "x once per drive period",
        (1.0, 0.0, 0.0),
        None,
    ),
    "duffing-frequency": (
        "driven-oscillator",
        "w",
        {"k": -1.0, "beta": 1.0, "c": 0.3, "F0": 0.5},
        0,
        "x once per drive period",
        (1.0, 0.0, 0.0),
        None,
    ),
}


def _flow_diagram(p, request, progress):
    sid, name, fixed, comp, ylabel, y0, dt = _FLOWS[p.system]
    lo, hi = {
        "lorenz-rho": (p.lorenz_min, p.lorenz_max),
        "rossler-c": (p.rossler_min, p.rossler_max),
        "duffing-force": (p.force_min, p.force_max),
        "duffing-frequency": (p.freq_min, p.freq_max),
    }[p.system]
    if hi <= lo:
        raise ValueError("the upper limit must be larger than the lower limit")
    system = get_system(sid, **fixed)
    values = np.linspace(lo, hi, p.points)
    sub = lambda a, b: lambda f, **k: progress(a + (b - a) * f)  # noqa: E731
    if sid == "driven-oscillator":
        x, y = bifurcation.stroboscopic_diagram(
            system, name, values, y0=y0, transient=200, record=80, progress=sub(0, 0.6)
        )
    else:
        x, y = bifurcation.local_maxima(
            system,
            name,
            values,
            component=comp,
            y0=y0,
            transient=150 if sid == "lorenz" else 400,
            record=60 if sid == "lorenz" else 350,
            dt=dt,
            keep=70,
            progress=sub(0, 0.6),
        )
    dt_l = dt or 0.02
    lam = lyapunov.lyapunov_sweep(
        system,
        name,
        values,
        y0=y0,
        t_total=60 if sid == "lorenz" else 400,
        transient=60 if sid == "lorenz" else 300,
        dt=dt_l * (2 if sid == "lorenz" else 1),
        progress=sub(0.6, 1),
    )
    label = next(q.label for q in system.params if q.name == name)
    return core.result(
        [
            core.line(
                "Bifurcation diagram",
                [{"name": ylabel, "x": x, "y": y, "mode": "points"}],
                xlabel=label,
                ylabel=ylabel,
                note="Few separate branches mean periodic motion, a filled band means chaos.",
            ),
            core.line(
                "Largest Lyapunov exponent",
                [{"name": "exponent", "x": values, "y": lam}],
                xlabel=label,
                ylabel="Exponent",
                marks=[{"y": 0}],
            ),
        ],
        metrics=[
            core.metric("Parameter values", p.points),
            core.metric("Share with exponent above 0.01", float((lam > 0.01).mean())),
            core.metric("Largest exponent", float(lam.max())),
        ],
    )


def _section(p, request, progress):
    if p.system == "henon-heiles":
        s = get_system("henon-heiles")
        E = p.energy
        grid = [s.on_section(E, y, py) for y, py in zip(np.linspace(-0.42, 0.75, p.orbits), np.zeros(p.orbits))] + [
            s.on_section(E, 0.0, v) for v in np.linspace(-0.4, 0.4, max(2, p.orbits // 2))
        ]
        Y = np.stack([g for g in grid if g is not None], axis=1)
        pts, ids = poincare.poincare_section(s, Y, index=0, crossings=p.crossings, dt=0.05, progress=progress)
        lam = lyapunov.lyapunov_batch(s, Y, t_total=600, transient=0, dt=0.05)
        series = [
            {
                "name": f"orbit {k + 1}" + (" (chaotic)" if lam[k] > 0.02 else ""),
                "x": pts[1, ids == k],
                "y": pts[3, ids == k],
                "mode": "points",
            }
            for k in range(Y.shape[1])
        ]
        drift = float(np.max(np.abs(s.energy(0, pts) - E)))
        return core.result(
            [
                core.line(
                    f"Section at x = 0, energy {E:.4g}",
                    series,
                    xlabel="y",
                    ylabel="Momentum of y",
                    equal=True,
                    note="Blue closed curves: regular orbits. Orange scattered points: chaotic orbits.",
                )
            ],
            metrics=[
                core.metric("Orbits", Y.shape[1]),
                core.metric("Chaotic orbits", int((lam > 0.02).sum())),
                core.metric("Escape energy", 1 / 6),
                core.metric("Largest energy error", drift),
            ],
        )
    if p.system == "rossler":
        s = get_system("rossler", c=p.c)
        pts, _ = poincare.poincare_section(
            s,
            s.space.default(),
            index=1,
            value=0.0,
            direction=1,
            crossings=min(p.crossings * 4, 3000),
            dt=0.02,
            transient=300,
            progress=progress,
        )
        x = pts[0]
        n = poincare.count_distinct(x[-200:], 2e-3)
        return core.result(
            [
                core.line(
                    "Section at y = 0",
                    [{"name": "crossings", "x": x, "y": pts[2], "mode": "points"}],
                    xlabel="x",
                    ylabel="z",
                ),
                core.line(
                    "Return map",
                    [{"name": "next crossing", "x": x[:-1], "y": x[1:], "mode": "points"}],
                    xlabel="x at one crossing",
                    ylabel="x at the next",
                    equal=True,
                    note="A single-humped curve: the flow behaves like a one-dimensional map, such as the logistic map.",
                ),
            ],
            metrics=[
                core.metric("Crossings", x.size),
                core.metric("Distinct points", n if n < 20 else "many (chaotic)"),
            ],
        )
    s = get_system(
        "driven-oscillator",
        **(
            {"k": -1.0, "beta": 1.0, "c": 0.3, "F0": p.force, "w": 1.2}
            if p.system == "duffing"
            else {"k": 0.0, "beta": 1.0, "c": 0.05, "F0": 7.5, "w": 1.0}
        ),
    )
    pts = poincare.stroboscopic_section(
        s, {"x": 1.0}, periods=min(p.crossings * 10, 8000), transient=200, progress=progress
    )
    n = poincare.count_distinct(pts[0, -200:], 2e-3)
    return core.result(
        [
            core.line(
                "State once per drive period",
                [{"name": "samples", "x": pts[0], "y": pts[1], "mode": "points"}],
                xlabel="Position",
                ylabel="Velocity",
            )
        ],
        metrics=[
            core.metric("Samples", pts.shape[1]),
            core.metric("Distinct points", n if n < 20 else "many (chaotic)"),
        ],
    )


#: Two examples of the same model, one regular and one chaotic, and what differs between them.
MOTION = {
    "henon-heiles": (
        "Energy 1/8, regular",
        "Energy 1/8, chaotic",
        "Same equations and same energy: only the starting point differs.",
    ),
    "double-pendulum": ("Regular, small angles", "Chaotic", "Same pendulum: only the size of the first swing differs."),
    "driven-oscillator": (
        "Duffing, periodic",
        "Duffing, chaotic",
        "Same double-well oscillator: only the strength of the drive differs.",
    ),
    "rossler": ("Period 1", "Chaotic band", "Same equations: only the parameter c differs."),
    "lorenz": ("Steady convection", "Strange attractor", "Same equations: only the Rayleigh number differs."),
}


def _side_by_side(p, request, progress):
    delta, runs = 1e-9, []
    first, second, difference = MOTION[p.system]
    for i, (kind, name) in enumerate((("regular", first), ("chaotic", second))):
        preset = get_system(p.system).presets[name]
        s = get_system(p.system, **preset.get("params", {}))
        y0, T, h = s.prepare(s.space.pack(preset.get("state"))), preset.get("t_end", s.default_t_end), s.default_dt
        settle = T if "dissipative" in s.traits else 0.0
        solver = "yoshida4" if "separable" in s.traits else "rk4"
        growth = lyapunov.separation_growth(s, y0, delta=delta, t_end=p.length * T, dt=h, solver=solver)
        progress((i + 0.3) / 2)
        exponent = lyapunov.lyapunov_spectrum(s, y0, t_total=40 * T, transient=settle, dt=h, n_exponents=1)
        progress((i + 0.7) / 2)
        n = 4096  # equally spaced samples, ten steps apart, for the spectrum
        long = simulate(
            s,
            y0,
            t_end=settle + 10 * h * n,
            dt=h,
            solver=solver,
            samples=int(np.ceil(settle / (10 * h))) + n,
            error="none",
        )
        a, b = (long.names.index(v) for v in s.phase_pairs[0])
        kept = long.y[:, long.t >= settle]
        x = kept[a, -n:] - kept[a, -n:].mean()
        power = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        lost = np.nonzero(growth["separation"] > 0.1 * growth["size"])[0]
        runs.append(
            {
                "kind": kind,
                "name": name,
                "system": s,
                "growth": growth,
                "exponent": exponent,
                "pair": (a, b),
                "path": kept[:, : min(kept.shape[1], 2500)],
                "frequency": np.fft.rfftfreq(x.size, 10 * h),
                "power": np.maximum(power / max(power.max(), 1e-300), 1e-14)
                if np.ptp(x) > 1e-9
                else np.full(power.shape, 1e-14),
                "lost": float(growth["t"][lost[0]]) if lost.size else None,
            }
        )
        progress((i + 1) / 2)
    unit = "" if runs[0]["system"].time_unit == "1" else runs[0]["system"].time_unit
    of = lambda text, u: f"{text} ({u})" if u else text  # noqa: E731
    curves = lambda f: [{"name": r["kind"], "slot": i, **f(r)} for i, r in enumerate(runs)]  # noqa: E731
    keep = np.unique(np.geomspace(1, len(runs[0]["exponent"].times), 400).astype(int)) - 1
    portraits = []
    for i, r in enumerate(runs):
        va, vb = (r["system"].space.vars[k] for k in r["pair"])
        portraits.append(
            {
                **core.line(
                    f"Phase portrait: {r['kind']}",
                    [
                        {
                            "name": r["kind"],
                            "slot": i,
                            "x": r["path"][r["pair"][0]],
                            "y": r["path"][r["pair"][1]],
                            "width": 1,
                        }
                    ],
                    xlabel=of(va.label or va.name, "" if va.unit == "1" else va.unit),
                    ylabel=of(vb.label or vb.name, "" if vb.unit == "1" else vb.unit),
                    height=360,
                ),
                "half": True,
            }
        )
    top = runs[0]["frequency"][-1] / 3

    def law(g):
        if np.isfinite(g["rate"]):
            return f"exponential, rate {g['rate']:.3g}"
        if np.isfinite(g["power"]):
            return f"roughly time to the power {g['power']:.1f}"
        return "stays small" if g["separation"][-1] < 100 * delta else "slow"

    table = core.table(
        "Comparison",
        ["", "Regular", "Chaotic"],
        [
            (
                "Largest exponent" + (f" (1/{unit})" if unit else ""),
                *(f"{round(r['exponent'].largest, 4) + 0.0:.4f} ± {r['exponent'].stderr[0]:.4f}" for r in runs),
            ),
            ("Growth of a small error", *(law(r["growth"]) for r in runs)),
            (
                "An error of 10⁻⁹ reaches a tenth of the motion after",
                *(
                    f"{r['lost']:.3g} {unit}".strip()
                    if r["lost"]
                    else f"not within {r['growth']['t'][-1]:.4g} {unit}".strip()
                    for r in runs
                ),
            ),
            ("Example", *(r["name"] for r in runs)),
        ],
    )
    return core.result(
        [
            core.line(
                "Distance between two runs that start 10⁻⁹ apart",
                curves(lambda r: {"x": r["growth"]["t"], "y": np.maximum(r["growth"]["separation"], 1e-17)}),
                xlabel=of("Time", unit),
                ylabel="Distance",
                ylog=True,
                height=340,
            ),
            *portraits,
            core.line(
                "Running average of the largest Lyapunov exponent",
                curves(lambda r: {"x": r["exponent"].times[keep], "y": r["exponent"].history[keep, 0]}),
                xlabel=of("Averaging time", unit),
                ylabel=of("Exponent", f"1/{unit}" if unit else ""),
                xlog=True,
                marks=[{"y": 0}],
                note="Regular motion: the average falls towards zero or below. Chaotic motion: it settles at a positive value.",
            ),
            core.line(
                "Power spectrum",
                curves(lambda r: {"x": r["frequency"][r["frequency"] <= top], "y": r["power"][r["frequency"] <= top]}),
                xlabel=of("Frequency", f"1/{unit}" if unit else ""),
                ylabel="Power (largest = 1)",
                ylog=True,
                note="Regular motion: a few sharp lines, or nothing if the system comes to rest. Chaotic motion: a broad band.",
            ),
            table,
        ],
        notes=[difference],
    )


def tools() -> list[core.Tool]:
    T = core.Tool
    return [
        T(
            "logistic-map",
            "nonlinear",
            "Logistic map",
            "The simplest route to chaos: one multiplication and one parameter.",
            _logistic,
            (
                Param("r", 3.7, "1", "Growth parameter", "r", 0.0, 4.0, 0.01),
                Param("x0", 0.2, "1", "Starting value", "x_0", 0.0, 1.0, 0.01),
                Param("n", 120, "1", "Iterations", "n", 5, 2000, 5),
            ),
            logistic.EQUATIONS,
            logistic.DERIVATION,
            logistic.ASSUMPTIONS,
            logistic.LIMITS,
            logistic.REFERENCES,
            "Reduced model",
            {
                "Steady state": {"params": {"r": 2.8}},
                "Period 2": {"params": {"r": 3.2}},
                "Period 4": {"params": {"r": 3.5}},
                "Period 3 window": {"params": {"r": 3.835}},
                "Chaos": {"params": {"r": 4.0}},
            },
        ),
        T(
            "logistic-diagram",
            "nonlinear",
            "Logistic bifurcation diagram",
            "Long-term behaviour of the logistic map for a whole range of r, with Feigenbaum's constant measured from it.",
            _logistic_diagram,
            (
                Param("r_min", 2.8, "1", "Lower limit", "", 0.0, 3.99, 0.01),
                Param("r_max", 4.0, "1", "Upper limit", "", 0.1, 4.0, 0.01),
            ),
            logistic.EQUATIONS + (r"\delta=\lim_{n\to\infty}\frac{r_n-r_{n-1}}{r_{n+1}-r_n}=4.669201609\ldots",),
            logistic.DERIVATION,
            logistic.ASSUMPTIONS,
            logistic.LIMITS,
            logistic.REFERENCES,
            "Reduced model",
            {
                "Whole range": {"params": {"r_min": 2.8, "r_max": 4.0}},
                "Period-3 window": {"params": {"r_min": 3.82, "r_max": 3.86}},
                "Onset of chaos": {"params": {"r_min": 3.54, "r_max": 3.6}},
            },
        ),
        T(
            "flow-diagram",
            "nonlinear",
            "Bifurcation diagrams of flows",
            "Sweep a parameter of the Lorenz, Rössler or Duffing system and watch periodic motion turn chaotic.",
            _flow_diagram,
            (
                Param(
                    "system",
                    "rossler-c",
                    "1",
                    "Sweep",
                    choices=(
                        ("rossler-c", "Rössler: c"),
                        ("lorenz-rho", "Lorenz: Rayleigh number"),
                        ("duffing-force", "Duffing: drive amplitude"),
                        ("duffing-frequency", "Duffing: drive frequency"),
                    ),
                ),
                Param("rossler_min", 2.0, "1", "From", "", 1.0, 30.0, 0.1, when={"system": ("rossler-c",)}),
                Param("rossler_max", 7.0, "1", "To", "", 1.1, 40.0, 0.1, when={"system": ("rossler-c",)}),
                Param("lorenz_min", 20.0, "1", "From", "", 1.0, 300.0, 1.0, when={"system": ("lorenz-rho",)}),
                Param("lorenz_max", 200.0, "1", "To", "", 2.0, 350.0, 1.0, when={"system": ("lorenz-rho",)}),
                Param("force_min", 0.2, "N", "From", "", 0.0, 5.0, 0.01, when={"system": ("duffing-force",)}),
                Param("force_max", 0.65, "N", "To", "", 0.01, 6.0, 0.01, when={"system": ("duffing-force",)}),
                Param("freq_min", 0.6, "1/s", "From", "", 0.2, 5.0, 0.01, when={"system": ("duffing-frequency",)}),
                Param("freq_max", 1.6, "1/s", "To", "", 0.3, 6.0, 0.01, when={"system": ("duffing-frequency",)}),
                Param("points", 300, "1", "Parameter values", "", 40, 900, 20),
            ),
            (r"\lambda(p)=\lim_{t\to\infty}\frac1t\ln\frac{|\delta\mathbf x(t)|}{|\delta\mathbf x(0)|}",),
            "For each parameter value the transient is discarded. Then the local maxima of one variable, or its value once per drive period, are plotted. A periodic orbit leaves a few points, a chaotic one a band.",
            (
                "One initial state per parameter value: coexisting attractors are not shown",
                "Long transients can look like sustained chaos",
            ),
            (
                r"Rössler, $c<2.8$: a simple loop, one maximum per turn",
                r"Lorenz, $\rho<24.06$: steady convection is the only attractor",
                "Duffing without a drive: the mass comes to rest in one well",
            ),
            ("S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015)",),
            "Reduced model",
            {},
            False,
        ),
        T(
            "regular-chaotic",
            "nonlinear",
            "Regular against chaotic motion",
            "The same model twice, once regular and once chaotic: growth of small errors, exponents, phase portraits and spectra.",
            _side_by_side,
            (
                Param(
                    "system",
                    "henon-heiles",
                    "1",
                    "Model",
                    choices=(
                        ("henon-heiles", "Hénon-Heiles system"),
                        ("double-pendulum", "Double pendulum"),
                        ("driven-oscillator", "Duffing oscillator"),
                        ("rossler", "Rössler system"),
                        ("lorenz", "Lorenz system"),
                    ),
                ),
                Param("length", 2.0, "1", "Length of the error test (1: as in the example)", "", 0.2, 5, 0.1),
            ),
            (
                r"|\delta\mathbf x(t)|\sim e^{\lambda t}\ \text{(chaotic)},\qquad |\delta\mathbf x(t)|\sim t^{\,p},\ p\le2\ \text{(regular)}",
            ),
            "Both runs use the same solver and step. A second trajectory starts one part in a billion away, and the distance is followed. The exponent is averaged over forty times the length of the example, and the spectrum uses 4096 equally spaced samples.",
            (
                "One regular and one chaotic example per model; other starting points can behave differently",
                "Finite averaging time: a very weakly chaotic orbit can look regular",
            ),
            (
                r"$\lambda>0$: errors grow exponentially, prediction is limited in time",
                r"$\lambda=0$: periodic or quasi-periodic motion",
                r"$\lambda<0$: the system comes to rest or locks onto its drive",
            ),
            (
                "S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015)",
                "J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003)",
            ),
            "Newtonian and reduced models",
        ),
        T(
            "poincare",
            "nonlinear",
            "Poincaré sections",
            "Replace a flow by the points where it crosses a plane. Order shows up as curves, chaos as scattered points.",
            _section,
            (
                Param(
                    "system",
                    "henon-heiles",
                    "1",
                    "System",
                    choices=(
                        ("henon-heiles", "Hénon-Heiles"),
                        ("rossler", "Rössler"),
                        ("duffing", "Duffing oscillator"),
                        ("ueda", "Ueda oscillator"),
                    ),
                ),
                Param("energy", 0.125, "1", "Energy", "H", 0.01, 0.1666, 0.001, when={"system": ("henon-heiles",)}),
                Param("orbits", 12, "1", "Starting points", "", 3, 40, 1, when={"system": ("henon-heiles",)}),
                Param("c", 5.7, "1", "Parameter c", "c", 1.0, 40.0, 0.1, when={"system": ("rossler",)}),
                Param("force", 0.5, "N", "Drive amplitude", "F_0", 0.0, 2.0, 0.01, when={"system": ("duffing",)}),
                Param("crossings", 200, "1", "Crossings per orbit", "", 20, 2000, 20),
            ),
            (r"\Sigma=\{\mathbf x:\ g(\mathbf x)=0,\ \dot g>0\},\qquad \mathbf x_{n+1}=P(\mathbf x_n)",),
            "Crossings are located on the cubic interpolant between two steps and then moved onto the plane with one short step.",
            ("Finite number of crossings: thin chaotic layers can look regular",),
            (
                r"$H=1/12$: curves almost everywhere",
                r"$H=1/8$: islands in a chaotic sea",
                r"$H\to1/6$: chaos nearly everywhere",
            ),
            ("M. Hénon, C. Heiles, Astronomical Journal 69, 73 (1964)",),
            "Reduced model",
            {
                "Nearly regular (1/12)": {"params": {"system": "henon-heiles", "energy": 0.0833}},
                "Mixed (1/8)": {"params": {"system": "henon-heiles", "energy": 0.125}},
                "Chaotic (1/6)": {"params": {"system": "henon-heiles", "energy": 0.1666}},
                "Duffing attractor": {"params": {"system": "duffing", "force": 0.5, "crossings": 600}},
                "Ueda attractor": {"params": {"system": "ueda", "crossings": 600}},
                "Rössler return map": {"params": {"system": "rossler"}},
            },
        ),
    ]
