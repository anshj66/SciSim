"""Quantum mechanics tools."""

from __future__ import annotations

import numpy as np

from ...core.parameters import Param
from ...quantum import dynamics, potentials, stationary, tunnelling
from . import core


def _well(p):
    """Potential function, domain and exact energies (if known) for the eigenstate tool."""
    if p.potential == "infinite":
        return potentials.infinite_well, 0.0, p.L, lambda n: potentials.infinite_well_energies(n, p.L)
    if p.potential == "finite":
        half = max(1.5 * p.L, p.L / 2 + 4)
        return (
            (lambda x: potentials.finite_well(x, p.V0, p.L)),
            -half,
            half,
            lambda n: potentials.finite_well_energies(p.V0, p.L)[:n],
        )
    if p.potential == "harmonic":
        half = 1.35 * np.sqrt(2 * (p.states + 0.5) / p.omega) + 2.2 / np.sqrt(p.omega)
        return (
            (lambda x: potentials.harmonic(x, p.omega)),
            -half,
            half,
            lambda n: potentials.harmonic_energies(n, p.omega),
        )
    if p.potential == "double":
        half = p.a * 2.4 + 0.6
        return (lambda x: potentials.double_well(x, p.Vb, p.a)), -half, half, None
    if p.potential == "morse":
        return (
            (lambda x: potentials.morse(x, p.D, p.alpha)),
            -2.2 / p.alpha * 0.8,
            14 / p.alpha * 0.8,
            lambda n: potentials.morse_energies(p.D, p.alpha)[:n],
        )
    if p.high <= p.low:
        raise ValueError("the right wall must be to the right of the left wall")
    return (lambda x: potentials.custom(x, p.formula)), p.low, p.high, None


def _eigen(p, request, progress):
    V, a, b, exact = _well(p)
    s = stationary.solve_tise(V, a, b, p.n, p.states, p.method)
    ref = None if exact is None else exact(p.states)
    gap = float(np.median(np.diff(s.E))) if p.states > 1 else float(s.E[0] - s.V.min()) or 1.0
    amp = 0.8 * gap / np.max(np.abs(s.psi))
    top = s.E[-1] + 1.2 * gap
    k = np.unique(np.linspace(0, p.n - 1, 900).astype(int))
    first = 1 if p.potential == "infinite" else 0  # the usual numbering: the infinite well starts at n = 1
    curves = [{"name": "V(x)", "x": s.x[k], "y": np.minimum(s.V[k], top + gap), "width": 2.2, "ink": True}]
    for j in range(p.states):
        y = s.psi[j] ** 2 / np.max(s.psi[j] ** 2) * 0.8 * gap if p.show == "density" else s.psi[j] * amp
        curves.append(
            {
                "name": f"n = {first + j}",
                "x": s.x[k],
                "y": s.E[j] + y[k],
                "base": float(s.E[j]),
            }
        )
    rows = [
        (
            first + j,
            float(s.E[j]),
            float(ref[j]) if ref is not None and j < len(ref) else None,
            float(s.E[j] / ref[j] - 1) if ref is not None and j < len(ref) else None,
            float(u),
        )
        for j, u in enumerate(s.uncertainty())
    ]
    c = s.checks()
    notes = []
    if ref is not None and len(ref) < p.states:
        notes.append(
            f"Only {len(ref)} states are bound. The higher ones belong to the box formed by the walls of the grid, not to the well."
        )
    if c["largest value at the walls"] > 1e-3 and p.potential != "infinite":
        notes.append(
            "The highest state has not decayed at the walls, so its energy is raised by the finite grid. Widen the domain or ask for fewer states."
        )
    others = []
    for m in stationary.METHODS:
        t = stationary.solve_tise(V, a, b, p.n, p.states, m)
        others.append((stationary.METHODS[m], *[float(e) for e in t.E[:4]]))
    return core.result(
        [
            core.line(
                "States drawn at their energies",
                curves,
                xlabel="Position x",
                ylabel="Energy"
                + (" (states: probability density)" if p.show == "density" else " (states: wavefunction)"),
                yrange=[float(min(s.V.min(), s.E[0]) - 0.3 * gap), float(top)],
                height=460,
            ),
            core.table(
                "Energies",
                ["State", "Energy", "Exact", "Relative error", "Position spread times momentum spread"],
                rows,
                note="Heisenberg's bound is 0.5 in these units.",
            ),
            core.table(
                "Four independent methods on the same grid",
                ["Method"] + [f"State {first + j}" for j in range(min(4, p.states))],
                [r[: 1 + min(4, p.states)] for r in others],
            ),
        ],
        metrics=[
            core.metric("Normalisation error", c["normalisation error"], good=c["normalisation error"] < 1e-9),
            core.metric("Largest overlap between states", c["largest overlap"], good=c["largest overlap"] < 1e-6),
            core.metric("Residual of the equation", c["equation residual"]),
            core.metric("Grid spacing", s.dx),
        ],
        notes=notes,
    )


def _packet_potential(p, x):
    if p.potential == "free":
        return np.zeros_like(x)
    if p.potential == "barrier":
        return potentials.barrier(x, p.V0, p.a)
    if p.potential == "step":
        return potentials.step(x, p.V0)
    if p.potential == "double-barrier":
        return potentials.double_barrier(x, p.V0, p.a, 2.0)
    if p.potential == "harmonic":
        return potentials.harmonic(x, p.omega)
    return potentials.custom(x, p.formula)


def _packet(p, request, progress):
    x = np.linspace(-p.half, p.half, p.n, endpoint=False)
    V = _packet_potential(p, x)
    if abs(p.k0) + 2 / p.sigma > 0.8 * np.pi / (x[1] - x[0]):
        raise ValueError("the grid is too coarse for this momentum: use more points or a smaller domain")
    psi0 = dynamics.gaussian_packet(x, p.x0, p.k0, p.sigma)
    limit, notes = dynamics.resonance_step(x[1] - x[0]), []
    dt = p.dt or max(min(0.005, 0.9 * limit) if p.method == "split-step" else 0.005, p.t_end / 20_000)
    if p.method == "split-step" and dt > limit and p.potential in ("barrier", "step", "double-barrier"):
        notes.append(
            f"The step {dt:.3g} is above the resonance limit {limit:.3g} of this grid. The sharp edges of the potential then create very short waves: hardly any probability, but a visible energy drift."
        )
    absorb = dynamics.absorbing_mask(x) if p.edges == "absorb" else None
    e = dynamics.evolve(psi0, V, x, dt, p.t_end, method=p.method, frames=180, absorb=absorb, progress=progress)
    k = np.unique(np.linspace(0, p.n - 1, 700).astype(int))
    rho = e.density
    top = float(np.percentile(rho.max(axis=1), 95)) * 1.25
    vmax = np.max(np.abs(V)) or 1.0
    amp = np.sqrt(top)
    series = [
        {"name": "probability density", "frames": rho[:, k]},
        {
            "name": "real part of the wavefunction (scaled)",
            "frames": 0.35 * top * np.real(e.psi)[:, k] / amp,
            "faint": True,
        },
    ]
    metrics, trust = [], []
    norm_err = np.abs(e.norm - 1)
    if absorb is None:
        metrics.append(core.metric("Largest norm error", float(norm_err.max()), good=norm_err.max() < 1e-8))
        trust.append({"name": "Norm error", "values": core.pack(np.maximum(norm_err, 1e-17))})
        drift = np.abs(e.energy / e.energy[0] - 1) if e.energy[0] else np.abs(e.energy)
        metrics.append(core.metric("Largest energy drift", float(drift.max())))
        trust.append({"name": "Energy drift", "values": core.pack(np.maximum(drift, 1e-17))})
    else:
        metrics.append(core.metric("Probability absorbed at the edges", float(e.absorbed[-1])))
    exact = None
    if p.potential == "free" and absorb is None:
        exact = np.array([np.abs(dynamics.free_packet_exact(x, t, p.x0, p.k0, p.sigma)) ** 2 for t in e.t])
    if (
        p.potential == "harmonic"
        and absorb is None
        and p.k0 == 0
        and np.isclose(p.sigma, np.sqrt(0.5 / p.omega), rtol=1e-3)
    ):
        exact = np.array([dynamics.coherent_state_density(x, t, p.x0, p.omega) for t in e.t])
    if exact is not None:
        err = np.max(np.abs(rho - exact), axis=1) / np.max(exact)
        series.append({"name": "exact density", "frames": exact[:, k], "dash": "dash"})
        metrics.append(core.metric("Largest difference from the exact density", float(err.max())))
        trust.insert(0, {"name": "Difference from exact", "values": core.pack(np.maximum(err, 1e-17)), "main": True})
    if p.potential in ("barrier", "step", "double-barrier"):
        right = p.a / 2 if p.potential == "barrier" else 1 + p.a if p.potential == "double-barrier" else 0.0
        T, R = e.probability(low=right), e.probability(high=-right)
        metrics += [
            core.metric("Behind the barrier at the end", float(T[-1])),
            core.metric("In front of it", float(R[-1])),
        ]
        if p.potential == "barrier" and p.k0 > 0:
            metrics.append(
                core.metric(
                    "Plane-wave theory, averaged over the packet",
                    tunnelling.packet_average(lambda E: tunnelling.rectangular(E, p.V0, p.a), p.k0, p.sigma),
                )
            )
    unc = e.width * e.p_width
    metrics.append(core.metric("Smallest uncertainty product", float(unc.min()), note="Heisenberg's bound is 0.5"))
    shown = V / vmax * top * 0.9
    return core.result(
        [
            core.moving_lines(
                "Wave packet",
                x[k],
                series,
                xlabel="Position x",
                ylabel="Probability density",
                static=[{"name": "potential (scaled)", "y": shown[k]}],
                yrange=[float(min(-0.45 * top, shown.min())), top],
            ),
            core.line(
                "Mean position and momentum",
                [
                    {"name": "mean position", "x": e.t, "y": e.position},
                    {"name": "mean momentum", "x": e.t, "y": e.momentum},
                ],
                xlabel="Time",
                ylabel="Expectation value",
                clock=True,
            ),
            core.line(
                "Uncertainty",
                [
                    {"name": "position spread", "x": e.t, "y": e.width},
                    {"name": "momentum spread", "x": e.t, "y": e.p_width},
                    {"name": "product", "x": e.t, "y": unc, "dash": "dash"},
                ],
                xlabel="Time",
                ylabel="Spread",
                clock=True,
                marks=[{"y": 0.5}],
            ),
        ],
        metrics=metrics
        + [
            core.metric(
                "Time step", e.dt, note=f"resonance limit of this grid: {limit:.3g}" if p.method == "split-step" else ""
            )
        ],
        notes=notes,
        clock=e.t,
        clock_unit="",
        trust=trust or None,
    )


def _tunnel(p, request, progress):
    E = np.linspace(0.01, 1, 500) * p.E_max
    x = np.linspace(-3 * p.a - 1, 3 * p.a + 1, 1201)
    if p.shape == "rectangular":
        layers, V = ([p.V0], [p.a]), potentials.barrier(x, p.V0, p.a)
    elif p.shape == "gaussian":
        f = lambda s: p.V0 * np.exp(-((s / (p.a / 2)) ** 2))  # noqa: E731
        layers, V = tunnelling.layers(f, x[0], x[-1], 800), f(x)
    else:
        layers, V = ([p.V0, 0.0, p.V0], [p.a / 2, p.gap, p.a / 2]), potentials.double_barrier(x, p.V0, p.a / 2, p.gap)
    T, R = tunnelling.transfer_matrix(E, *layers)
    W = tunnelling.wkb(E, V, x)
    series = [
        {"name": "transfer matrix", "x": E, "y": np.maximum(T, 1e-14)},
        {"name": "WKB approximation", "x": E, "y": np.maximum(W, 1e-14), "dash": "dash"},
    ]
    metrics = [
        core.metric(
            "Largest deviation of T + R from 1",
            float(np.max(np.abs(T + R - 1))),
            good=float(np.max(np.abs(T + R - 1))) < 1e-8,
        )
    ]
    if p.shape == "rectangular":
        ex = tunnelling.rectangular(E, p.V0, p.a)
        series.append({"name": "closed formula", "x": E, "y": np.maximum(ex, 1e-14), "dash": "dot"})
        metrics.append(core.metric("Largest difference from the closed formula", float(np.max(np.abs(T - ex)))))
    notes = []
    if p.shape == "double":
        i = np.nonzero((T[1:-1] > T[:-2]) & (T[1:-1] >= T[2:]) & (E[1:-1] < p.V0))[0] + 1
        if len(i):
            metrics.append(
                core.metric("Resonance energies below the barrier top", ", ".join(core.number(E[j], 4) for j in i[:4]))
            )
            notes.append(
                "Resonant tunnelling: at these energies the wave fits between the barriers and passes almost unhindered."
            )
    k = np.sqrt(2 * p.E0)
    evo = None
    panels = [
        core.line(
            "Transmission probability",
            series,
            xlabel="Energy",
            ylabel="Transmission",
            ylog=p.log,
            marks=[{"x": p.V0}],
            note="Vertical line: height of the barrier.",
        ),
        core.line(
            "Barrier",
            [{"name": "V(x)", "x": x, "y": V}],
            xlabel="Position x",
            ylabel="Energy",
            marks=[{"y": p.E0}],
            note="Horizontal line: energy of the test packet.",
        ),
    ]
    if p.shape == "rectangular":
        evo, t, r = tunnelling.simulate_packet(
            k0=float(k), sigma=3.0, V0=p.V0, a=p.a, n=2048, frames=2, progress=progress
        )
        avg = tunnelling.packet_average(lambda e: tunnelling.rectangular(e, p.V0, p.a), float(k), 3.0)
        panels.append(
            core.table(
                "Time-dependent check: a packet sent at the barrier",
                ["Quantity", "Value"],
                [
                    ("Mean energy of the packet", p.E0),
                    ("Transmitted, simulation", t),
                    ("Transmitted, formula averaged over the packet's energies", avg),
                    ("Transmitted, formula at the mean energy", float(tunnelling.rectangular(p.E0, p.V0, p.a))),
                    ("Transmitted plus reflected", t + r),
                ],
            )
        )
    return core.result(panels, metrics=metrics, notes=notes)


def tools() -> list[core.Tool]:
    T, lab = core.Tool, "quantum"
    book = (
        "D. J. Griffiths, D. F. Schroeter, Introduction to Quantum Mechanics, 3rd ed. (Cambridge University Press, 2018)",
    )
    pot = lambda *v: {"potential": v}  # noqa: E731
    return [
        T(
            "eigenstates",
            lab,
            "Bound states",
            "Energies and wavefunctions of a particle in a potential, by four independent methods.",
            _eigen,
            (
                Param(
                    "potential",
                    "finite",
                    "1",
                    "Potential",
                    choices=(
                        ("infinite", "Infinite square well"),
                        ("finite", "Finite well"),
                        ("harmonic", "Harmonic oscillator"),
                        ("double", "Double well"),
                        ("morse", "Morse (molecular bond)"),
                        ("custom", "Your own formula"),
                    ),
                ),
                Param("L", 2.0, "1", "Well width", "L", 0.2, 20, 0.1, when=pot("infinite", "finite")),
                Param("V0", 20.0, "1", "Well depth", "V_0", 0.5, 500, 0.5, when=pot("finite")),
                Param("omega", 1.0, "1", "Frequency", r"\omega", 0.1, 10, 0.1, when=pot("harmonic")),
                Param("Vb", 8.0, "1", "Barrier height", "V_b", 0, 100, 0.5, when=pot("double")),
                Param("a", 1.6, "1", "Half distance of the wells", "a", 0.5, 5, 0.1, when=pot("double")),
                Param("D", 12.0, "1", "Bond energy", "D", 1, 200, 1, when=pot("morse")),
                Param("alpha", 0.6, "1", "Bond stiffness", r"\alpha", 0.2, 3, 0.05, when=pot("morse")),
                Param(
                    "formula",
                    "0.5*x**2 + 6*exp(-3*x**2)",
                    "1",
                    "V(x) =",
                    when=pot("custom"),
                    help="Use x, numbers, + - * / **, and functions such as exp, sin, cos, sqrt, abs, tanh, step.",
                ),
                Param("low", -6.0, "1", "Left wall", "", -100, 100, 0.5, when=pot("custom")),
                Param("high", 6.0, "1", "Right wall", "", -100, 100, 0.5, when=pot("custom")),
                Param("states", 5, "1", "Number of states", "", 1, 12, 1),
                Param(
                    "show", "wave", "1", "Show", choices=(("wave", "Wavefunction"), ("density", "Probability density"))
                ),
                Param("method", "fd4", "1", "Method", choices=tuple(stationary.METHODS.items())),
                Param("n", 801, "1", "Grid points", "n", 51, 4001, 50),
            ),
            stationary.EQUATIONS,
            "Writing the second derivative as a finite difference turns the Schrödinger equation into an eigenvalue problem for a symmetric banded matrix. Its lowest eigenvectors are the stationary states.",
            stationary.ASSUMPTIONS,
            (
                r"Infinite well: $E_n=n^2\pi^2/2L^2$",
                r"Oscillator: $E_n=(n+\tfrac12)\,\omega$",
                r"$V_0\to\infty$: the finite well becomes the infinite one",
            ),
            book,
            "Non-relativistic quantum mechanics",
            {
                "Finite well": {"params": {"potential": "finite"}},
                "Infinite well": {"params": {"potential": "infinite", "L": 1.0}},
                "Harmonic oscillator": {"params": {"potential": "harmonic"}},
                "Tunnel splitting in a double well": {"params": {"potential": "double", "states": 6}},
                "Your own potential": {"params": {"potential": "custom"}},
            },
        ),
        T(
            "wave-packet",
            lab,
            "Wave-packet motion",
            "Solve the time-dependent Schrödinger equation: spreading, reflection, tunnelling and oscillation.",
            _packet,
            (
                Param(
                    "potential",
                    "barrier",
                    "1",
                    "Potential",
                    choices=(
                        ("free", "None (free particle)"),
                        ("barrier", "Barrier"),
                        ("step", "Step"),
                        ("double-barrier", "Double barrier"),
                        ("harmonic", "Harmonic well"),
                        ("custom", "Your own formula"),
                    ),
                ),
                Param("V0", 5.0, "1", "Height", "V_0", -50, 100, 0.5, when=pot("barrier", "step", "double-barrier")),
                Param("a", 0.8, "1", "Barrier width", "a", 0.1, 10, 0.1, when=pot("barrier", "double-barrier")),
                Param("omega", 0.5, "1", "Frequency", r"\omega", 0.05, 5, 0.05, when=pot("harmonic")),
                Param("formula", "0.02*x**2 + 4*exp(-x**2)", "1", "V(x) =", when=pot("custom")),
                Param("x0", -12.0, "1", "Starting position", "x_0", -100, 100, 0.5),
                Param("k0", 2.8, "1", "Momentum", "k_0", -20, 20, 0.1),
                Param("sigma", 1.8, "1", "Packet width", r"\sigma", 0.2, 10, 0.1),
                Param("t_end", 9.0, "1", "Duration", "", 0.1, 200, 0.5),
                Param("method", "split-step", "1", "Method", choices=tuple(dynamics.METHODS.items())),
                Param("dt", 0.0, "1", "Time step (0: automatic)", r"\Delta t", 0, 0.1, 0.0005),
                Param("n", 2048, "1", "Grid points", "", 128, 8192, 128),
                Param("half", 40.0, "1", "Half width of the domain", "", 5, 200, 5),
                Param(
                    "edges",
                    "none",
                    "1",
                    "Edges",
                    choices=(("none", "Periodic or walls (conserves the norm)"), ("absorb", "Absorbing")),
                ),
            ),
            dynamics.EQUATIONS,
            "The split-step method applies the potential in position space and the kinetic energy in momentum space, where each is a simple phase. Crank-Nicolson uses a rational approximation of the evolution operator. Both are exactly unitary.",
            dynamics.ASSUMPTIONS,
            (
                r"Free packet: $\sigma(t)=\sigma\sqrt{1+(t/2\sigma^2)^2}$",
                "Harmonic well: a displaced ground state keeps its shape",
            ),
            book,
            "Non-relativistic quantum mechanics",
            {
                "Tunnelling": {"params": {"potential": "barrier"}},
                "Free spreading": {"params": {"potential": "free", "k0": 1.0, "sigma": 1.0, "t_end": 12.0}},
                "Over a step": {"params": {"potential": "step", "V0": 3.0, "k0": 3.0}},
                "Coherent state": {
                    "params": {
                        "potential": "harmonic",
                        "omega": 0.5,
                        "x0": 6.0,
                        "k0": 0.0,
                        "sigma": 1.0,
                        "t_end": 25.0,
                        "half": 20.0,
                        "n": 1024,
                    }
                },
                "Resonant double barrier": {
                    "params": {
                        "potential": "double-barrier",
                        "V0": 6.0,
                        "a": 0.4,
                        "sigma": 4.0,
                        "x0": -20.0,
                        "k0": 1.35,
                        "t_end": 26.0,
                        "half": 60.0,
                    }
                },
            },
        ),
        T(
            "tunnelling",
            lab,
            "Tunnelling probability",
            "Transmission through barriers: exact, semiclassical and from a wave packet.",
            _tunnel,
            (
                Param(
                    "shape",
                    "rectangular",
                    "1",
                    "Barrier",
                    choices=(("rectangular", "Rectangular"), ("gaussian", "Gaussian"), ("double", "Double barrier")),
                ),
                Param("V0", 6.0, "1", "Height", "V_0", 0.5, 100, 0.5),
                Param("a", 1.0, "1", "Width", "a", 0.1, 10, 0.1),
                Param("gap", 2.0, "1", "Gap between barriers", "", 0.2, 10, 0.1, when={"shape": ("double",)}),
                Param("E_max", 15.0, "1", "Largest energy", "", 1, 200, 1),
                Param("E0", 4.5, "1", "Energy of the test packet", "E_0", 0.5, 100, 0.5),
                Param("log", False, "1", "Logarithmic scale"),
            ),
            tunnelling.EQUATIONS,
            "Inside each layer of constant potential the wave is known exactly. Matching value and slope at the interfaces gives a product of 2x2 matrices and from it the transmitted amplitude.",
            tunnelling.ASSUMPTIONS,
            (r"Thick barrier: $T\propto e^{-2\kappa a}$", r"$E>V_0$ with $ka=n\pi$: perfect transmission"),
            book,
            "Non-relativistic quantum mechanics",
        ),
    ]
