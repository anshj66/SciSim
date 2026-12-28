"""Writes the reference documents (models and solvers) from the code itself.

``python -m scisim docs`` runs this. Because equations, units, assumptions and checks are
read from the objects that the program uses, the documents cannot disagree with it; a test
compares the files in ``docs/`` with fresh output.
"""

from __future__ import annotations

from pathlib import Path

from .app.tools import LABS, all_tools
from .catalog import SYSTEMS
from .solvers.guide import advise
from .solvers.ode import SOLVERS
from .validation import registry

#: Model names used by the validation checks, for every page of the explorer.
CHECKED_BY = {
    "simple-pendulum": ("Simple pendulum",),
    "double-pendulum": ("Double pendulum",),
    "coupled-oscillators": ("Coupled oscillators",),
    "damped-oscillator": ("Damped harmonic oscillator",),
    "driven-oscillator": ("Driven oscillator",),
    "central-force": ("Central-force motion",),
    "kepler": ("Kepler orbit",),
    "n-body": ("N-body gravity",),
    "three-body": ("Three-body problem",),
    "restricted-three-body": ("Restricted three-body problem",),
    "lorenz": ("Lorenz system",),
    "rossler": ("Rössler system",),
    "henon-heiles": ("Hénon-Heiles system",),
    "logistic-map": ("Logistic map",),
    "logistic-diagram": (),
    "flow-diagram": (),
    "regular-chaotic": ("Regular and chaotic motion",),
    "poincare": (),
    "charges": ("Charge distributions",),
    "conductors": ("Potentials",),
    "magnets": ("Magnetic fields",),
    "string": ("Waves in one dimension",),
    "resonance": (),
    "ripples": ("Waves in two dimensions",),
    "diffraction": ("Diffraction",),
    "coupled-strings": ("Coupled waves",),
    "maxwell": ("Maxwell equations, 1D",),
    "eigenstates": ("Infinite square well", "Finite well", "Harmonic oscillator", "Morse potential", "Eigenstates"),
    "wave-packet": ("Wave packet",),
    "tunnelling": ("Tunnelling",),
    "schwarzschild-orbit": ("Orbit around a black hole",),
    "precession": ("Orbital precession",),
    "light": ("Photon trajectories",),
    "lensing": ("Gravitational lensing",),
    "time-dilation": ("Time dilation",),
    "stability": ("Escape and stability",),
    "pinn": ("Network derivatives", "PINN loss", "PINN"),
    "estimation": ("Parameter estimation",),
    "identification": ("System identification",),
    "surrogate": ("Surrogate models",),
}
#: Pages whose method is checked on another page.
SEE_ALSO = {
    "logistic-diagram": "logistic-map",
    "flow-diagram": "lorenz",
    "poincare": "henon-heiles",
    "resonance": "string",
}

_POWERS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _unit(u) -> str:
    if not u or u == "1":
        return ""
    out, i = u.replace("*", " "), 0
    while "^" in out:
        i = out.index("^")
        j = i + 1
        while j < len(out) and (out[j].isdigit() or out[j] == "-"):
            j += 1
        out = out[:i] + out[i + 1 : j].translate(_POWERS) + out[j:]
    return out


def _num(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, (int, float)):
        return f"{v:.6g}"
    return str(v)


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(head, rows) -> str:
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *("| " + " | ".join(_cell(c) for c in r) + " |" for r in rows),
        ]
    )


def _parameter_table(params) -> str:
    rows = []
    for p in params:
        if p["kind"] == "choice":
            allowed = ", ".join(str(t) for _, t in p["choices"])
            default = next(str(t) for v, t in p["choices"] if v == p["default"])
        else:
            allowed = f"{_num(p['minimum'])} to {_num(p['maximum'])}" if p["minimum"] is not None else ""
            default = _num(p["default"])
        rows.append(
            (
                p["label"],
                f"${p['symbol']}$" if p["symbol"] else "",
                default,
                _unit(p["unit"]) if "(" not in p["label"] else "",
                allowed,
            )
        )
    return _table(("Parameter", "Symbol", "Default", "Unit", "Allowed"), rows)


def models_markdown() -> str:
    registry._load()
    checks = list(registry.CHECKS.values())
    tools = all_tools()
    out = [
        "# Models and methods",
        "",
        "Governing equations, units, assumptions, limiting cases and checks for every page of the explorer. This file is written by `python -m scisim docs` from the code, so it matches what the program computes.",
        "",
        "Conventions: quantities have SI units unless a table says otherwise. Orbits use astronomical units, years and solar masses. Quantum models use natural units with ħ = m = 1. Relativistic orbits use G = c = 1 and lengths in GM/c². "
        "The unit system is checked by the program: every right-hand side and every conserved quantity is evaluated once with dimensioned numbers, and adding metres to seconds is an error. Fields, waves, quantum states and the relativity formulas are computed twice, the second time in other units, and must agree.",
        "",
        "The last column of each check table is the largest error the check accepts. [VALIDATION.md](VALIDATION.md) lists the errors that were measured.",
        "",
        "## Contents",
        "",
    ]
    for lab, title in LABS:
        if lab in ("research", "numerics"):
            continue
        out.append(
            f"- **{title}**: "
            + ", ".join(
                f"[{t.title}](#{t.title.lower().replace(' ', '-').replace(chr(39), '')})"
                for t in tools.values()
                if t.lab == lab
            )
        )
    for lab, title in LABS:
        if lab in ("research", "numerics"):
            continue
        out += ["", f"## {title}"]
        for t in tools.values():
            if t.lab != lab:
                continue
            d = t.describe()
            out += ["", f"### {t.title}", "", d["summary"], "", f"Level of theory: {d['regime']}.", ""]
            for eq in d["equations"]:
                out += ["$$", eq, "$$", ""]
            if d["derivation"]:
                out += [
                    f"**{'Where it comes from' if lab in ('mechanics', 'nonlinear') else 'How it works'}.** {d['derivation']}",
                    "",
                ]
            out += [
                "**Assumptions**",
                "",
                *(f"- {a}" for a in d["assumptions"]),
                "",
                "**Limiting cases**",
                "",
                *(f"- {a}" for a in d["limits"]),
                "",
            ]
            if d["params"]:
                out += [_parameter_table(d["params"]), ""]
            if d["ode"] and d["ode"]["states"]:
                out += [
                    "State variables: "
                    + "; ".join(
                        f"{s['label'] or s['name']} ${s['symbol']}$"
                        + (f" in {_unit(s['unit'])}" if _unit(s["unit"]) and "(" not in s["label"] else "")
                        for s in d["ode"]["states"]
                    )
                    + ".",
                    "",
                ]
            if t.id in SYSTEMS:
                s = SYSTEMS[t.id]()
                kept = [i.name.lower() for i in s.invariants()]
                best = [r["name"] for r in advise(s) if r["rating"] == "recommended"]
                out += [
                    f"Conservation check during every run: {', '.join(kept) if kept else 'none; the flow is dissipative'}. Recommended solvers: {', '.join(best)}.",
                    "",
                ]
            mine = [c for c in checks if c.model in CHECKED_BY.get(t.id, ())]
            if mine:
                out += [
                    _table(
                        ("Check", "Kind", "Error allowed"),
                        [
                            (
                                c.statement + (f" ({c.source})" if c.source else ""),
                                registry.KINDS[c.kind].lower(),
                                f"{c.tolerance:g}" + (" (absolute)" if c.absolute else ""),
                            )
                            for c in mine
                        ],
                    ),
                    "",
                ]
            elif t.id in SEE_ALSO:
                out += [f"Checked together with *{tools[SEE_ALSO[t.id]].title}*.", ""]
            if d["references"]:
                out += ["References: " + "; ".join(d["references"]) + ".", ""]
    return "\n".join(out).rstrip() + "\n"


_CHOICE = """## How to choose

| Problem | Use | Why |
|---|---|---|
| Conservative motion over many periods (pendulum, orbits, Hénon-Heiles) | Störmer-Verlet or Yoshida 4 | Symplectic: the energy error stays bounded instead of growing with time |
| Conservative, but forces depend on momentum (double pendulum) | Implicit midpoint or Gauss-Legendre 4 | Symplectic for every Hamiltonian, at the price of solving equations in each step |
| Friction or a periodic drive (damped, driven and Duffing oscillators) | Runge-Kutta 4 | No energy to conserve, so accuracy per evaluation decides |
| Close encounters, very uneven motion (three-body, restricted three-body) | Adaptive RK 5(4) | The step shrinks where the motion is fast; a fixed step would miss the encounter |
| Chaotic flows (Lorenz, Rössler) | Runge-Kutta 4 or adaptive RK 5(4) | No solver keeps the exact trajectory for long; averages, exponents and attractors are still reliable |
| Stiff decay (very different time scales) | Radau IIA or implicit midpoint | Explicit methods would need tiny steps only for stability |
| One trajectory as accurate as possible | SciPy DOP853 with a tight tolerance | Order 8 with error control |
| Showing what goes wrong | Euler | Gains energy on every oscillation |

Adaptive Runge-Kutta methods control the error of each step, not the energy. Over long conservative runs their energy error grows steadily, which is why they are not the first choice there even at tight tolerances. Study A in `reports/` measures this.
"""

_ERRORS = """## How errors are estimated

- **Analytic solution.** Used whenever the model has one (pendulum, linear oscillators, Kepler orbits and others).
- **Reference solution.** Otherwise the run is compared with SciPy's DOP853 at a relative tolerance of 1e-12, a separate implementation of a different method. If the trajectory is chaotic, this reference is itself reliable only until its own error has grown to the size of the motion.
- **Step doubling.** `simulate(..., error="richardson")` repeats the run with half the step and scales the difference with the order of the method.
- **Conservation.** The drift of every conserved quantity is reported relative to its natural size, for example the sum of kinetic and potential energy. A small drift is necessary for a good solution but not sufficient: a symplectic method can keep the energy well and still be late along the orbit.

The reported global error is the largest deviation of any state variable, divided by the largest value that this variable takes. Adaptive solvers use a proportional-integral controller on the root-mean-square local error and reject steps above the tolerance.
"""

_GRIDS = r"""## Fields on grids

| Equation | Discretisation | Order | Stable for | Boundary conditions | Code |
|---|---|---|---|---|---|
| Poisson, 2D | Five-point stencil, sparse direct solver; also Jacobi, Gauss-Seidel, SOR | 2 | always | Dirichlet, Neumann, electrodes inside | `solvers/fd.py` |
| Poisson, 1D and 2D | Finite elements: linear and quadratic in 1D, linear triangles in 2D | 2 or 3 | always | Dirichlet, Neumann | `solvers/fem.py` |
| Wave equation, 1D | Leapfrog | 2 | $c\,\Delta t/\Delta x\le1$ | fixed, free, absorbing (Mur), periodic | `em/waves.py` |
| Wave equation, 2D | Leapfrog with damped layers | 2 | $c\,\Delta t/h\le1/\sqrt2$ | absorbing layers | `em/waves.py` |
| Coupled waves | Leapfrog for both strings | 2 | $\Delta t\le2/\omega_{\max}$ | fixed | `em/waves.py` |
| Maxwell, 1D | Staggered (Yee) scheme | 2 | $c\,\Delta t/\Delta x\le1$ | absorbing | `em/waves.py` |
| Heat equation | FTCS, BTCS, Crank-Nicolson | 1 or 2 in time, 2 in space | FTCS: $\alpha\Delta t/\Delta x^2\le1/2$; others always | Dirichlet | `solvers/pde.py` |
| Advection | Upwind, Lax-Wendroff | 1, 2 | $c\,\Delta t/\Delta x\le1$ | periodic | `solvers/pde.py` |
| Burgers | Finite differences with Runge-Kutta in time | 2 | convective and diffusive limits, chosen automatically | Dirichlet | `solvers/pde.py` |
| Schrödinger, stationary | Finite differences (order 2 or 4), finite elements, Numerov shooting | 2 or 4 | always | hard walls | `quantum/stationary.py` |
| Schrödinger, time-dependent | Split-step Fourier | 2 in time, spectral in space | norm: always; energy: see below | periodic, absorbing mask | `quantum/dynamics.py` |
| Schrödinger, time-dependent | Crank-Nicolson | 2 | always | hard walls | `quantum/dynamics.py` |

**A limit of the split-step method.** The scheme conserves the norm for any step, but it sees kinetic energies only modulo $2\pi\hbar/\Delta t$. If the step exceeds $4mh^2/(\pi\hbar)$ on a grid of spacing $h$, waves near the grid's shortest wavelength become resonant with the packet, and a potential with sharp edges feeds them. The density hardly changes, but the energy does. In the validation run at a square barrier the drift is about 2e-5 at 0.9 of the limit and more than 1e-2 at 1.1. The program picks its step below the limit and says so when a chosen step is above it. Smooth potentials are not affected.

**Boundary conditions.** Dirichlet fixes the value (a string end, a grounded conductor). Neumann fixes the normal derivative and is applied through a mirrored ghost node, which keeps second order. Absorbing ends use Mur's first-order condition in one dimension, exact at the Courant number 1, and damped layers in two dimensions, which reflect about one per cent.
"""


def solvers_markdown() -> str:
    out = [
        "# Solvers",
        "",
        "Which method the program offers, how each one works, where it is stable and which model it suits. The tables of methods and ratings are written by `python -m scisim docs` from the code.",
        "",
        _CHOICE,
        "## Time integrators",
        "",
        _table(
            ("Method", "Id", "Order", "Evaluations per step", "Symplectic", "Adaptive"),
            [
                (
                    s.name,
                    f"`{i}`",
                    s.order,
                    s.evals_per_step or "varies",
                    "yes" if s.symplectic else "no",
                    "yes" if s.adaptive else "no",
                )
                for i, s in SOLVERS.items()
            ],
        ),
        "",
        "Implicit methods solve their equations by iteration, so their numbers of evaluations are typical values. Adaptive methods also spend evaluations on rejected steps.",
        "",
    ]
    for s in SOLVERS.values():
        d = s.to_dict()
        out += [f"### {s.name}", "", d["summary"], ""]
        if d["formula"]:
            out += ["$$", d["formula"], "$$", ""]
        text = d["stability"]
        for tex, plain in (("\\omega h", "ωh"), ("\\omega", "ω"), ("\\sqrt{2}", "√2"), ("\\le", "≤"), ("\\", "")):
            text = text.replace(tex, plain)
        out += [f"Stability: {text}", ""]
    out += [
        "## Which solver for which model",
        "",
        "The same ratings appear in the explorer next to the solver menu, with a reason for each.",
        "",
    ]
    rows = []
    for cls in SYSTEMS.values():
        s = cls()
        by = {}
        for r in advise(s):
            by.setdefault(r["rating"], []).append(r["name"])
        rows.append(
            (
                s.title,
                ", ".join(by.get("recommended", [])),
                ", ".join(by.get("caution", [])),
                ", ".join(by.get("unsuitable", [])) or "none",
            )
        )
    out += [
        _table(("Model", "Recommended", "With caution", "Does not apply"), rows),
        "",
        _ERRORS,
        _GRIDS,
        "## Compiled loops",
        "",
        "Fixed-step runs with more than 150,000 evaluations use loops compiled with Numba if it is installed. They implement the same formulas, and tests compare both versions. Set the environment variable `SCISIM_NUMBA=0` to switch them off.",
        "",
    ]
    return "\n".join(out).rstrip() + "\n"


def write_docs(folder) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, text in (("MODELS.md", models_markdown()), ("SOLVERS.md", solvers_markdown())):
        path = folder / name
        path.write_text(text, encoding="utf-8")
        out.append(path)
    return out
