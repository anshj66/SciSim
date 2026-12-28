"""Study A: integration error and long-term energy conservation in Hamiltonian systems."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..catalog import get_system
from ..core.accel import HAVE_NUMBA
from ..core.simulation import simulate
from ..solvers import fast
from ..solvers.ode import SOLVERS
from . import common

TITLE = "How does integration error affect long-term energy conservation?"
QUESTION = "How does numerical integration error affect long-term energy conservation in Hamiltonian systems?"

SYSTEMS = {
    "Pendulum": {"id": "simple-pendulum", "y0": [2.0, 0.0], "time": 2.0061, "note": "regular, one degree of freedom"},
    "Kepler, e = 0.5": {
        "id": "kepler",
        "y0": [0.5, 0.0, 0.0, 2 * np.pi * np.sqrt(3.0)],
        "time": 1.0,
        "note": "regular, integrable",
    },
    "Hénon-Heiles, chaotic": {
        "id": "henon-heiles",
        "y0": [0.0, -0.25, 0.42056, 0.0],
        "time": 6.283,
        "note": "chaotic, separable",
    },
    "Double pendulum, chaotic": {
        "id": "double-pendulum",
        "y0": [2.0, 2.5, 0.0, 0.0],
        "time": 2.0061,
        "note": "chaotic, not separable",
        "budget": 4,
    },
}
# "budget" multiplies the cost per period: the double pendulum has much faster internal motion than its small-angle period.
#: Methods compared at the same number of right-hand-side evaluations per unit time.
EXPLICIT = ("euler", "midpoint", "rk4")
SYMPLECTIC = ("symplectic-euler", "verlet", "yoshida4")
IMPLICIT = ("implicit-midpoint", "gauss4")

CONFIG = {
    "quick": {
        "periods": 1000,
        "budget": 240,
        "samples": 8000,
        "refine": [60, 120, 240, 480, 960],
        "refine_periods": 50,
        "adaptive_periods": 100,
        "roundoff_periods": 2000,
        "roundoff_steps": 200,
        "roundoff_members": 16,
    },
    "full": {
        "periods": 100000,
        "budget": 240,
        "samples": 50000,
        "refine": [60, 120, 240, 480, 960, 1920],
        "refine_periods": 200,
        "adaptive_periods": 1000,
        "roundoff_periods": 20000,
        "roundoff_steps": 200,
        "roundoff_members": 32,
    },
}
#: Beyond this relative error the orbit has become a different one, and the energy counts as lost.
LOST = 0.1


def methods_for(system):
    return EXPLICIT + (SYMPLECTIC if "separable" in system.traits else IMPLICIT)


def energy_run(system, y0, solver_id, h, steps, samples):
    """Energy drift of a long fixed-step run, with compiled loops when available."""
    every = max(1, steps // samples)
    steps = every * max(1, steps // every)
    solver = SOLVERS[solver_id]
    started = time.perf_counter()
    if fast.supports(solver, system):
        y = fast.integrate(solver, system, y0, 0.0, h, steps, every)
    else:
        y = simulate(
            system, y0, t_end=h * steps, dt=h, solver=solver_id, samples=steps // every, error="none", max_steps=10**9
        ).y
    seconds = time.perf_counter() - started
    t = h * every * np.arange(y.shape[1])
    inv = system.invariants()[0]
    with np.errstate(all="ignore"):
        E = inv.func(t, y)
        scale = inv.scale(y0) if inv.scale else abs(E[0])
        drift = (E - E[0]) / scale
    return t, drift, seconds


def energy_history(system, y0, solver_id, h, steps, samples):
    """Like ``energy_run``, with the first hundredth of the run sampled a hundred times more densely."""
    t, drift, seconds = energy_run(system, y0, solver_id, h, steps, samples)
    head, first, _ = energy_run(system, y0, solver_id, h, max(1, steps // 100), samples)
    rest = t > head[-1]
    return np.concatenate([head, t[rest]]), np.concatenate([first, drift[rest]]), seconds


def growth(t, drift, period):
    """Envelope of |drift|, the time at which the energy is lost, and the growth exponent before that.

    The exponent is fitted over the last two decades of time in which the error is still below ``LOST``.
    It is left out if the energy is lost within 20 periods.
    """
    usable = np.isfinite(drift) & (np.abs(drift) < 1e3)
    end = len(t) if usable.all() else int(np.argmin(usable))
    kept = np.abs(drift) <= LOST  # false for NaN as well
    out = {
        "t": [],
        "envelope": [],
        "exponent": float("nan"),
        "stderr": float("nan"),
        "failed_at": None if usable.all() else float(t[end]),
        "lost_at": None if kept.all() else float(t[int(np.argmin(kept))]),
    }
    if end < 3:
        return out
    te, env = common.running_envelope(t[:end], drift[:end], 40, start=min(period, t[end - 1] / 10))
    out.update(t=te.tolist(), envelope=env.tolist())
    before = te if out["lost_at"] is None else te[te < out["lost_at"]]
    if len(before) and before[-1] >= 20 * period:
        late = (te <= before[-1]) & (te >= before[-1] / 100)
        out["exponent"], out["stderr"] = common.fit_power_law(te[late], env[late])
    return out


def variable_step_verlet(y0, mu, periods, steps_per_period, samples=20000):
    """Kepler orbit with Verlet and a step proportional to r^(3/2) taken from the current position."""
    from ..core.accel import jit

    global _VARIABLE
    if _VARIABLE is None:

        @jit
        def loop(y, mu, T, eta, every, out):
            t, k, n = 0.0, 0, 0
            while t < T and k < out.shape[0]:
                r = np.sqrt(y[0] ** 2 + y[1] ** 2)
                h = eta * r**1.5
                a = -mu / r**3
                vx, vy = y[2] + 0.5 * h * a * y[0], y[3] + 0.5 * h * a * y[1]
                y[0] += h * vx
                y[1] += h * vy
                r = np.sqrt(y[0] ** 2 + y[1] ** 2)
                a = -mu / r**3
                y[2], y[3] = vx + 0.5 * h * a * y[0], vy + 0.5 * h * a * y[1]
                t += h
                n += 1
                if n % every == 0:
                    out[k, 0] = t
                    out[k, 1:] = y
                    k += 1
            return k, n

        _VARIABLE = loop
    y = np.array(y0, dtype=float)
    # calibrate eta so that one orbit takes the requested number of steps
    eta = 1.0 / steps_per_period
    probe = np.empty((1, 5))
    _, n = _VARIABLE(y.copy(), mu, 20.0, eta, 10**9, probe)
    eta *= n / 20.0 / steps_per_period
    out = np.empty((2 * samples, 5))  # room to spare: the period changes with the energy
    every = max(1, int(periods * steps_per_period / samples))
    k, n = _VARIABLE(y, mu, float(periods), eta, every, out)
    return out[:k, 0], out[:k, 1:].T, n


_VARIABLE = None


def run(mode="full", progress=None) -> dict:
    """Compute everything the report needs."""
    cfg = CONFIG[mode]
    note = progress or (lambda *a, **k: None)
    results = {"long": {}, "refinement": {}, "variable": {}, "roundoff": {}}
    with common.Timer() as clock:
        # 1. growth of the energy error at equal cost
        for i, (name, spec) in enumerate(SYSTEMS.items()):
            system, y0, T = get_system(spec["id"]), np.array(spec["y0"]), spec["time"]
            rows = {}
            for sid in methods_for(system):
                evals = SOLVERS[sid].evals_per_step
                h = T * evals / (cfg["budget"] * spec.get("budget", 1))
                steps = int(round(cfg["periods"] * T / h))
                if not HAVE_NUMBA:
                    steps = min(steps, 60_000)
                t, d, sec = energy_history(system, y0, sid, h, steps, cfg["samples"])
                g = growth(t, d, T)
                rows[sid] = {
                    **g,
                    "h": h,
                    "steps": steps,
                    "seconds": sec,
                    "final": g["envelope"][-1] if g["envelope"] else None,
                    "steps_per_period": T / h,
                }
            results["long"][name] = rows
            note(0.12 * (i + 1))
        # 2. size of the error against the step
        for i, (name, spec) in enumerate(SYSTEMS.items()):
            system, y0, T = get_system(spec["id"]), np.array(spec["y0"]), spec["time"]
            rows = {}
            for sid in methods_for(system):
                h, err = [], []
                budgets = [b * spec.get("budget", 1) for b in cfg["refine"]]
                for budget in budgets:
                    hh = T * SOLVERS[sid].evals_per_step / budget
                    _, d, _ = energy_run(system, y0, sid, hh, int(round(cfg["refine_periods"] * T / hh)), 4000)
                    peak = float(np.max(np.abs(d))) if np.isfinite(d).all() else float("nan")
                    h.append(hh)
                    err.append(peak)
                h, err = np.array(h), np.array(err)
                ok = np.isfinite(err) & (err < 0.1) & (err > 1e-13)
                order = common.fit_power_law(h[ok], err[ok]) if ok.sum() >= 3 else (float("nan"), float("nan"))
                rows[sid] = {
                    "h": h.tolist(),
                    "error": err.tolist(),
                    "order": order[0],
                    "stderr": order[1],
                    "budget": budgets,
                }
            results["refinement"][name] = rows
            note(0.5 + 0.08 * (i + 1))
        # 3. constant against variable steps on the Kepler orbit
        spec = SYSTEMS["Kepler, e = 0.5"]
        kepler, y0 = get_system("kepler"), np.array(spec["y0"])
        n = cfg["budget"]
        periods = cfg["periods"] if HAVE_NUMBA else 200
        E0, scale = kepler.energy(0, y0), kepler.invariants()[0].scale(y0)
        head, y, _ = variable_step_verlet(y0, kepler.p.mu, periods / 100, n)
        first = (kepler.energy(head, y) - E0) / scale
        t, y, count = variable_step_verlet(y0, kepler.p.mu, periods, n)
        rest = t > head[-1]
        t = np.concatenate([[0.0], head, t[rest]])
        drift = np.concatenate([[0.0], first, ((kepler.energy(0, y) - E0) / scale)[rest]])
        results["variable"]["Verlet, step from current radius"] = {
            **growth(t, drift, 1.0),
            "steps_per_period": count / periods,
        }
        results["variable"]["Verlet, constant step"] = {**results["long"]["Kepler, e = 0.5"]["verlet"]}
        r = simulate(
            kepler,
            y0,
            t_end=float(cfg["adaptive_periods"]),
            solver="rk45",
            rtol=1e-6,
            atol=1e-8,
            samples=6000,
            error="none",
        )
        results["variable"]["Adaptive RK 5(4), tolerance 1e-6"] = {
            **growth(r.t, r.invariant("Specific energy").relative, 1.0),
            "steps_per_period": r.stats["steps"] / cfg["adaptive_periods"],
        }
        note(0.9)
        # 4. round-off: truncation error pushed below 1e-15 with an eighth-order method
        pend = get_system("simple-pendulum")
        m = cfg["roundoff_members"] if HAVE_NUMBA else 2
        rng = np.random.default_rng(1)
        per_period = cfg["roundoff_steps"]
        steps = int((cfg["roundoff_periods"] if HAVE_NUMBA else 300) * per_period)
        paths = []
        for _ in range(m):
            start = np.array([rng.uniform(0.3, 0.6), 0.0])
            t, d, _ = energy_run(pend, start, "yoshida8", 2.05 / per_period, steps, 2000)
            paths.append(d)
        squares = np.array(paths) ** 2
        rms = np.sqrt(squares.mean(axis=0))
        sel = np.unique(np.geomspace(1, len(t) - 1, 40).astype(int))
        late = sel[t[sel] > t[-1] / 100]
        # neighbouring points share their history, so the error is estimated by resampling whole orbits
        again = [
            common.fit_power_law(t[late], np.sqrt(squares[rng.integers(0, m, m)].mean(axis=0))[late])[0]
            for _ in range(300)
        ]
        # what is left of the truncation error shows in the first periods, before round-off has built up
        _, first, _ = energy_run(pend, start, "yoshida8", 2.05 / per_period, 3 * per_period, 3 * per_period)
        results["roundoff"] = {
            "t": t[sel].tolist(),
            "rms": rms[sel].tolist(),
            "exponent": common.fit_power_law(t[late], rms[late])[0],
            "stderr": float(np.std(again)),
            "first_periods": float(np.max(np.abs(first))),
            "members": m,
            "steps": steps,
            "steps_per_period": per_period,
        }
        note(1.0)
    results["provenance"] = common.provenance("a", mode, cfg, clock.seconds)
    return results


def _style(sid):
    from ..viz.style import COLORS, DASHES, MARKERS

    order = ("rk4", "verlet", "yoshida4", "euler", "midpoint", "symplectic-euler", "implicit-midpoint", "gauss4")
    k = order.index(sid)
    return {"color": COLORS[k], "marker": MARKERS[k], "linestyle": DASHES[k % 4]}


def figures(results, out) -> list[Path]:
    from ..viz.style import INK, save, style

    out, paths = Path(out), []
    with style() as plt:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
        for ax, (name, rows) in zip(axes.flat, results["long"].items()):
            T = SYSTEMS[name]["time"]
            for sid, r in rows.items():
                if r["envelope"]:
                    s = _style(sid)
                    ax.plot(
                        np.array(r["t"]) / T,
                        np.maximum(r["envelope"], 1e-16),
                        label=SOLVERS[sid].name,
                        markevery=6,
                        markersize=4,
                        **s,
                    )
            ax.set(xscale="log", yscale="log", title=name)
        for ax in axes[-1]:
            ax.set_xlabel("Time (periods)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Largest relative energy error so far")
        axes[0, 0].set_ylim(1e-7, 1e3)
        handles = {}
        for ax in axes.flat:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4)
        paths.append(save(fig, out / "fig1_growth.png"))

        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
        for ax, (name, rows) in zip(axes.flat, results["refinement"].items()):
            for sid, r in rows.items():
                e = np.array([np.nan if v is None else v for v in r["error"]], dtype=float)
                ax.plot(r["budget"], np.where(e < 1e3, e, np.nan), label=SOLVERS[sid].name, markersize=4, **_style(sid))
            ax.set(xscale="log", yscale="log", title=name)
            ticks = next(iter(rows.values()))["budget"]
            ax.set_xticks(ticks, [f"{b:g}" for b in ticks], minor=False)
            ax.minorticks_off()
        for ax in axes[-1]:
            ax.set_xlabel("Force evaluations per period")
        for ax in axes[:, 0]:
            ax.set_ylabel("Largest relative energy error")
        axes[0, 0].set_ylim(1e-13, 1e3)
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4)
        paths.append(save(fig, out / "fig2_refinement.png"))

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
        ax = axes[0]
        from ..viz.style import COLORS, DASHES

        for k, (name, r) in enumerate(results["variable"].items()):
            ax.plot(r["t"], r["envelope"], color=COLORS[k], linestyle=DASHES[k], label=name)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Time (periods)",
            ylabel="Largest relative energy error",
            title="Kepler orbit: constant and varying steps",
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
        ax = axes[1]
        r = results["roundoff"]
        t, y = np.array(r["t"]) / 2.05, np.array(r["rms"])
        ax.plot(t, y, "o", color=COLORS[0], markersize=4, label=f"measured, {r['members']} orbits")
        mid = len(t) * 2 // 3
        for q, dash in ((0.5, "--"), (1.0, ":")):
            ax.plot(t, y[mid] * (t / t[mid]) ** q, color=INK, linestyle=dash, linewidth=1, label=f"slope {q:g}")
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Time (periods)",
            ylabel="RMS relative energy error",
            title="Round-off alone (Yoshida 8)",
            ylim=(max(1e-17, np.min(y[y > 0]) / 5), np.max(y) * 8),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
        paths.append(save(fig, out / "fig3_steps_and_roundoff.png"))
    return paths


def report(results, out) -> Path:
    """Write the report. Every statement is assembled from the computed numbers."""
    p = results["provenance"]
    cfg = p["config"]
    rows, bounded, lost = [], [], []

    def periods(name, t):
        n = t / SYSTEMS[name]["time"]
        text = f"{n:.1g}" if n < 1 else f"{n:,.0f}"
        return text + (" period" if text == "1" else " periods")

    for name, methods in results["long"].items():
        for sid, r in methods.items():
            q = float("nan") if r["exponent"] is None else r["exponent"]
            if r["lost_at"]:
                verdict = f"energy lost after {periods(name, r['lost_at'])}"
                lost.append((name, sid))
            elif not np.isfinite(q):
                verdict = "no growth law could be fitted"
            elif abs(q) < 0.15:
                verdict = "bounded"
                bounded.append((name, sid))
            else:
                verdict = "grows"
            rows.append(
                (
                    name,
                    SOLVERS[sid].name,
                    "yes" if SOLVERS[sid].symplectic else "no",
                    f"{r['steps_per_period']:.0f}",
                    f"above {LOST:g}" if r["lost_at"] else common.sci(r["final"]),
                    f"{q:.2f} ± {r['stderr']:.2f}" if np.isfinite(q) else "-",
                    verdict,
                )
            )
    sym_total = sum(SOLVERS[s].symplectic for m in results["long"].values() for s in m)
    sym_bounded = sum(SOLVERS[s].symplectic for _, s in bounded)
    non_total = sum(not SOLVERS[s].symplectic for m in results["long"].values() for s in m)
    non_bounded = sum(not SOLVERS[s].symplectic for _, s in bounded)
    lead = {
        name: min(((r["final"], s) for s, r in m.items() if r["final"] and not r["lost_at"]), default=(None, None))
        for name, m in results["long"].items()
    }
    rk4 = {name: m["rk4"] for name, m in results["long"].items() if m["rk4"]["exponent"] is not None}
    order_rows = [
        (
            name,
            SOLVERS[s].name,
            SOLVERS[s].order,
            f"{r['order']:.2f} ± {r['stderr']:.2f}"
            if r["order"] is not None and np.isfinite(r["order"])
            else "not in the asymptotic range",
        )
        for name, m in results["refinement"].items()
        for s, r in m.items()
    ]
    rk_orders = [
        r["order"]
        for m in results["refinement"].values()
        for s, r in m.items()
        if s == "rk4" and r["order"] is not None and np.isfinite(r["order"])
    ]
    v, ro = results["variable"], results["roundoff"]
    crossover = []
    for name, m in results["long"].items():
        ref = next((s for s in ("verlet", "implicit-midpoint") if s in m), None)
        a, b = m["rk4"], m.get(ref)
        if a["envelope"] and b and b["envelope"]:
            ea, eb = (
                np.array(a["envelope"], dtype=float),
                np.interp(np.log(a["t"]), np.log(b["t"]), np.array(b["envelope"], dtype=float)),
            )
            above = np.nonzero(ea > eb)[0]
            T = SYSTEMS[name]["time"]
            if len(above) == 0:
                crossover.append(f"{name}: RK4 stays more accurate than {SOLVERS[ref].name} for the whole run.")
            elif above[0] == 0:
                crossover.append(f"{name}: {SOLVERS[ref].name} is more accurate than RK4 from the first periods on.")
            else:
                crossover.append(
                    f"{name}: RK4 starts out more accurate and falls behind {SOLVERS[ref].name} after about {a['t'][above[0]] / T:.0f} periods."
                )

    exceptions = [
        f"{SOLVERS[s].name} ({name}, {r['steps_per_period']:.0f} steps per period)"
        + (
            f" lost the energy after {periods(name, r['lost_at'])}"
            if r["lost_at"]
            else f" had exponent {r['exponent']:.2f}"
        )
        for name, m in results["long"].items()
        for s, r in m.items()
        if SOLVERS[s].symplectic and (name, s) not in bounded
    ]
    rk4_lost = [f"after {periods(n, r['lost_at'])} ({n})" for n, r in rk4.items() if r["lost_at"]]
    findings = [
        f"**Symplectic methods.** {sym_bounded} of {sym_total} symplectic runs kept a bounded energy error over {cfg['periods']:,} periods (growth exponent below 0.15 and error below {LOST:g})."
        + (f" Exception: {'; '.join(exceptions)}." if exceptions else ""),
        f"**Non-symplectic methods.** {non_bounded} of {non_total} stayed bounded, and {sum(not SOLVERS[s].symplectic for _, s in lost)} lost the energy, meaning an error above {LOST:g}. "
        "The exponents of RK4 before that point were "
        + ", ".join(f"{r['exponent']:.2f} ({n})" for n, r in rk4.items())
        + "; 1 is a steady drift."
        + (f" RK4 lost the energy {', '.join(rk4_lost)}." if rk4_lost else ""),
        "**Most accurate at this cost.** "
        + "; ".join(f"{n}: {SOLVERS[s].name} ({common.sci(e)})" for n, (e, s) in lead.items() if s)
        + ".",
        "**Short against long runs.** " + " ".join(crossover),
        f"**Step-size control.** On the Kepler orbit, Verlet with a constant step had growth exponent {v['Verlet, constant step']['exponent']:.2f}; choosing the step from the current radius changed it to "
        f"{v['Verlet, step from current radius']['exponent']:.2f}. Adaptive Runge-Kutta gave {v['Adaptive RK 5(4), tolerance 1e-6']['exponent']:.2f}.",
        f"**Round-off.** With an eighth-order symplectic method and {ro['steps_per_period']} steps per period, the error in the first periods was only {common.sci(ro['first_periods'])}, so what follows is round-off. "
        f"The RMS energy error of {ro['members']} pendulum orbits grew as time to the power {ro['exponent']:.2f} (± {ro['stderr']:.2f}, from resampling the orbits). "
        "A random walk of independent rounding errors would give 0.5, a systematic bias 1.",
    ]
    sections = [
        f"**Question.** {QUESTION}",
        "## Method\n\n"
        f"Four Hamiltonian systems were integrated for {cfg['periods']:,} characteristic periods. All methods got the same budget of {cfg['budget']} right-hand-side evaluations per period, "
        "so a method with four stages takes steps four times longer than a one-stage method. (The double pendulum gets four times this budget, because its internal motion is much faster than its small-angle period.) The implicit methods are the exception: their budget counts 8 and 16 evaluations per step, close to what the fixed-point iteration uses. "
        "The energy error is the largest deviation from the initial energy so far, divided by the energy scale of the system. "
        f"Its growth is summarised by the exponent q of a power law, error proportional to time to the power q: q = 0 means bounded, q = 1 a steady drift. The fit covers the last two decades of time in which the error is still below {LOST:g}. "
        "Beyond that the orbit has become a different one, and the energy counts as lost; no exponent is given if this happens within 20 periods.",
        "## Findings\n\n" + "\n".join(f"- {f}" for f in findings),
        "## Growth in time\n\n"
        + common.figure(
            "fig1_growth.png",
            "Energy error against time for four systems",
            "Largest relative energy error so far, at equal cost. Lines that end early belong to runs that failed or whose energy error exceeded 1000 times the energy scale.",
        )
        + "\n\n"
        + common.table(
            ["System", "Method", "Symplectic", "Steps per period", "Largest error", "Exponent q", "Verdict"], rows
        ),
        "## Size against step\n\n"
        + common.figure(
            "fig2_refinement.png",
            "Energy error against force evaluations per period",
            f"Largest energy error over {cfg['refine_periods']} periods as the budget grows.",
        )
        + "\n\n"
        + common.table(["System", "Method", "Order of the method", "Measured order of the energy error"], order_rows)
        + (
            f"\n\nFor RK4 the energy error shrank with an average order of {np.mean(rk_orders):.1f}, "
            + (
                "faster than the order 4 of its trajectory error: on an oscillation the leading dissipative error term of RK4 is of fifth order."
                if np.mean(rk_orders) > 4.4
                else "close to the order of the method."
            )
            if rk_orders
            else ""
        ),
        "## Step-size control and round-off\n\n"
        + common.figure(
            "fig3_steps_and_roundoff.png",
            "Constant and varying steps, and round-off growth",
            "Left: Kepler orbit with e = 0.5. Right: pendulum orbits integrated with an eighth-order symplectic method.",
        ),
        "## Related work\n\n"
        "- A symplectic step close to the identity follows the exact flow of a slightly changed Hamiltonian, up to exponentially small terms. This is the usual explanation for bounded energy errors: G. Benettin, A. Giorgilli, J. Stat. Phys. 74, 1117 (1994); E. Hairer, C. Lubich, Numer. Math. 76, 441 (1997).\n"
        "- Whether a variable step spoils a symplectic method was asked by R. D. Skeel, C. W. Gear, Physica D 60, 311 (1992). The run with a radius-dependent step above is an example.\n"
        "- Independent rounding errors make the energy error grow as the square root of time (Brouwer's law): D. Brouwer, Astron. J. 46, 149 (1937). Implicit methods need care to reach it: E. Hairer, R. I. McLachlan, A. Razakarivony, BIT 48, 231 (2008).",
        "## Limits of this study\n\n"
        "- One orbit per system in the main comparison; other initial conditions change the size of the error, and near a separatrix also its growth.\n"
        "- The ± of the exponents q is the standard error of a straight-line fit. The points of a running maximum depend on each other, so the true uncertainty is larger.\n"
        "- Energy is only one measure. A run can conserve energy and still have a large phase error, and in the two chaotic systems no method follows the true trajectory for long.\n"
        "- The budget counts function evaluations, not run time; the implicit methods need extra work per evaluation.",
        common.provenance_section(p),
    ]
    return common.write_report(out, TITLE, sections)
