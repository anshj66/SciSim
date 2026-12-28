"""Study B: how sensitivity to initial conditions depends on parameters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..catalog import get_system
from ..nonlinear import logistic
from ..nonlinear.lyapunov import lyapunov_batch, lyapunov_spectrum, lyapunov_sweep
from ..solvers.ode import SOLVERS
from . import common

TITLE = "How does sensitivity to initial conditions change with parameters?"
QUESTION = "How does initial-condition sensitivity change with parameters in a chaotic system?"

CONFIG = {
    "quick": {
        "logistic_points": 1200,
        "logistic_iterations": 4000,
        "scaling_points": 240,
        "scaling_iterations": 40000,
        "lorenz_points": 120,
        "lorenz_time": 80.0,
        "lorenz_transient": 80.0,
        "rossler_points": 100,
        "rossler_time": 300.0,
        "pendulum_energies": 7,
        "pendulum_members": 16,
        "pendulum_time": 100.0,
        "horizon_members": 16,
        "spectrum_time": 1000.0,
        "onset_points": 24,
        "onset_transient": 300.0,
    },
    "full": {
        "logistic_points": 4000,
        "logistic_iterations": 20000,
        "scaling_points": 1000,
        "scaling_iterations": 160000,
        "lorenz_points": 420,
        "lorenz_time": 300.0,
        "lorenz_transient": 200.0,
        "rossler_points": 320,
        "rossler_time": 1500.0,
        "pendulum_energies": 13,
        "pendulum_members": 64,
        "pendulum_time": 400.0,
        "horizon_members": 64,
        "spectrum_time": 10000.0,
        "onset_points": 60,
        "onset_transient": 2000.0,
    },
}
ZERO = 0.02  # exponents of flows below this size are treated as zero


def classify(lam, tol=ZERO):
    return "chaotic" if lam > tol else "periodic or quasi-periodic" if lam > -tol else "steady state"


def pendulum_shell(system, energy, members, rng):
    """Random states of the double pendulum with the given energy (relative to hanging at rest)."""
    p = system.p
    bottom = -(p.m1 + p.m2) * p.g * p.L1 - p.m2 * p.g * p.L2
    out = []
    while len(out) < members:
        a, b = rng.uniform(-np.pi, np.pi, 2)
        potential = -(p.m1 + p.m2) * p.g * p.L1 * np.cos(a) - p.m2 * p.g * p.L2 * np.cos(b)
        kinetic = energy + bottom - potential
        if kinetic < 0:
            continue
        direction = rng.normal(size=2)
        y = np.array([a, b, *direction])
        w1, w2, _ = system.velocities(y)
        y[2:] *= np.sqrt(kinetic / (0.5 * (y[2] * w1 + y[3] * w2)))
        out.append(y)
    return np.array(out).T


def horizon(system, starts, deltas, dt, t_max, level=0.1):
    """Mean time for a small initial error to reach ``level`` of the attractor's size."""
    step = SOLVERS["rk4"].make_step(system, system.rhs)
    m, k = starts.shape[1], len(deltas)
    rng = np.random.default_rng(4)
    direction = rng.normal(size=(system.n, m))
    direction /= np.linalg.norm(direction, axis=0)
    ref = starts
    pert = starts[:, :, None] + direction[:, :, None] * np.asarray(deltas)[None, None, :]
    times = np.full((m, k), np.nan)
    lo, hi = starts.min(axis=1), starts.max(axis=1)
    size = np.linalg.norm(hi - lo)
    for i in range(int(t_max / dt)):
        both = np.concatenate([ref[:, :, None], pert], axis=2).reshape(system.n, -1)
        both = step(i * dt, both, dt).reshape(system.n, m, k + 1)
        ref, pert = both[:, :, 0], both[:, :, 1:]
        gap = np.linalg.norm(pert - ref[:, :, None], axis=0)
        new = np.isnan(times) & (gap > level * size)
        times[new] = (i + 1) * dt
        if not np.isnan(times).any():
            break
    return times, float(size)


def onset_envelope(points, iterations):
    """Distance above the onset of chaos and largest exponent there, in each of seven intervals.

    The structure of the logistic map repeats every time the distance from onset shrinks by
    Feigenbaum's delta, so the upper envelope is read off in intervals of exactly that ratio.
    """
    edges = 4e-6 * logistic.FEIGENBAUM_DELTA ** np.arange(8)
    at, top = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        eps = np.geomspace(a, b, points, endpoint=False)
        lam = logistic.lyapunov(logistic.R_INFINITY + eps, n=iterations, transient=max(5000, iterations // 8))
        at.append(eps[np.argmax(lam)])
        top.append(lam.max())
    return np.array(at), np.array(top)


def run(mode="full", progress=None) -> dict:
    cfg, note = CONFIG[mode], progress or (lambda *a, **k: None)
    res = {}
    with common.Timer() as clock:
        # logistic map: exponent against r, and its scaling at the onset of chaos
        r = np.linspace(2.8, 4.0, cfg["logistic_points"])
        res["logistic"] = {"r": r.tolist(), "lambda": logistic.lyapunov(r, n=cfg["logistic_iterations"]).tolist()}
        iterations = cfg["scaling_iterations"]
        at, top = onset_envelope(cfg["scaling_points"], iterations)
        q, qe = common.fit_power_law(at, top)
        short = iterations // 8
        res["scaling"] = {
            "epsilon": at.tolist(),
            "lambda": top.tolist(),
            "exponent": q,
            "stderr": qe,
            "iterations": iterations,
            "short_iterations": short,
            "short_exponent": common.fit_power_law(*onset_envelope(cfg["scaling_points"], short))[0],
            "theory": float(np.log(2) / np.log(logistic.FEIGENBAUM_DELTA)),
        }
        note(0.1)
        # Lorenz: exponent against rho
        lorenz = get_system("lorenz")
        rho = np.linspace(0.5, 200.0, cfg["lorenz_points"])
        lam = lyapunov_sweep(
            lorenz,
            "rho",
            rho,
            y0=(1.0, 1.0, 10.0),
            t_total=cfg["lorenz_time"],
            transient=cfg["lorenz_transient"],
            dt=0.004,
        )
        res["lorenz"] = {"rho": rho.tolist(), "lambda": lam.tolist()}
        note(0.35)
        # Lorenz near the onset: the outcome depends on where one starts
        near = np.linspace(22.0, 26.0, cfg["onset_points"])
        clone = lorenz.with_params()
        clone.p.rho = near
        c = np.sqrt(lorenz.p.beta * (near - 1))
        close = np.stack([c + 0.05, c + 0.05, near - 1])
        far = np.repeat(np.array([[1.0], [1.0], [10.0]]), near.size, axis=1)
        outcome = [
            lyapunov_batch(clone, start, t_total=150.0, transient=cfg["onset_transient"], dt=0.01).tolist()
            for start in (far, close)
        ]
        res["onset"] = {
            "rho": near.tolist(),
            "from_far": outcome[0],
            "from_steady": outcome[1],
            "hopf": lorenz.hopf_rho(),
        }
        note(0.5)
        # full spectra at a few values: the exponents must add up to the divergence of the flow
        res["spectra"] = []
        for value in (10.0, 28.0, 60.0, 99.65, 160.0):
            s = lorenz.with_params(rho=value)
            sp = lyapunov_spectrum(s, (1.0, 1.0, 10.0), t_total=cfg["spectrum_time"], transient=100, dt=0.004)
            res["spectra"].append(
                {
                    "rho": value,
                    "exponents": sp.exponents.tolist(),
                    "stderr": sp.stderr.tolist(),
                    "dimension": sp.dimension,
                    "sum": float(sp.exponents.sum()),
                    "divergence": s.divergence(),
                }
            )
        note(0.6)
        c = np.linspace(2.0, 10.0, cfg["rossler_points"])
        lam = lyapunov_sweep(
            get_system("rossler"), "c", c, y0=(1.0, 1.0, 0.0), t_total=cfg["rossler_time"], transient=300, dt=0.02
        )
        res["rossler"] = {"c": c.tolist(), "lambda": lam.tolist()}
        note(0.72)
        # double pendulum: many initial states at each energy
        dp = get_system("double-pendulum")
        energies = np.geomspace(1.0, 200.0, cfg["pendulum_energies"])
        rng = np.random.default_rng(2)
        Y = np.concatenate([pendulum_shell(dp, E, cfg["pendulum_members"], rng) for E in energies], axis=1)
        lam = lyapunov_batch(
            dp, Y, t_total=cfg["pendulum_time"], transient=20.0, dt=0.005 if mode == "full" else 0.01
        ).reshape(len(energies), -1)
        res["pendulum"] = {"energy": energies.tolist(), "lambda": lam.tolist(), "threshold": 0.15}
        note(0.9)
        # prediction horizon at the classic Lorenz parameters
        step = SOLVERS["rk4"].make_step(lorenz, lorenz.rhs)
        Y = np.array([1.0, 1.0, 20.0])[:, None] + np.random.default_rng(6).normal(size=(3, cfg["horizon_members"]))
        for i in range(4000):
            Y = step(0, Y, 0.01)
        deltas = 10.0 ** np.arange(-1, -13, -1)
        times, size = horizon(lorenz, Y, deltas, 0.005, 60.0)
        slope, icpt = np.polyfit(np.log(1 / deltas), np.nanmean(times, axis=0), 1)
        res["horizon"] = {
            "delta": deltas.tolist(),
            "mean": np.nanmean(times, axis=0).tolist(),
            "std": np.nanstd(times, axis=0).tolist(),
            "size": size,
            "slope": float(slope),
            "rate": float(1 / slope),
            "members": cfg["horizon_members"],
        }
        note(1.0)
    res["provenance"] = common.provenance("b", mode, cfg, clock.seconds)
    return res


def figures(res, out) -> list[Path]:
    from ..viz.style import COLORS, INK, MUTED, save, style

    out, paths = Path(out), []
    with style() as plt:
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4))
        panels = [
            ("logistic", "r", "Logistic map", "Parameter r", "per iteration", -1.5),
            ("lorenz", "rho", "Lorenz system", "Rayleigh number ρ", "per time unit", -1.0),
            ("rossler", "c", "Rössler system", "Parameter c", "per time unit", -0.03),
        ]
        for ax, (key, par, title, xlabel, unit, floor) in zip(axes, panels):
            x, lam = np.array(res[key][par]), np.array(res[key]["lambda"], dtype=float)
            ax.axhline(0, color=INK, linewidth=0.9)
            ax.plot(x, np.maximum(lam, floor), color=COLORS[0], linewidth=0.9)
            ax.fill_between(
                x,
                0,
                np.maximum(lam, 0),
                color=COLORS[1],
                alpha=0.35,
                linewidth=0,
                label="sensitive (exponent above zero)",
            )
            ax.set(title=title, xlabel=xlabel, ylabel=f"Largest exponent\n({unit})", xlim=(x[0], x[-1]))
            ax.set_ylim(floor, None)
        axes[0].legend(loc="upper left")
        paths.append(save(fig, out / "fig1_exponents.png"))

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
        ax, o = axes[0], res["onset"]
        ax.axhline(0, color=INK, linewidth=0.9)
        ax.plot(o["rho"], o["from_far"], "o", color=COLORS[1], markersize=4, label="started far away")
        ax.plot(
            o["rho"], o["from_steady"], "s", color=COLORS[0], markersize=3.5, label="started next to the steady state"
        )
        ax.axvline(o["hopf"], color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(
            "steady state\nturns unstable",
            (o["hopf"], 0.3),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=MUTED,
            va="center",
        )
        ax.set(title="Lorenz system near the onset of chaos", xlabel="Rayleigh number ρ", ylabel="Largest exponent")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
        ax, s = axes[1], res["scaling"]
        e = np.array(s["epsilon"])
        ax.plot(e, s["lambda"], "o", color=COLORS[0], label="largest exponent in each interval")
        ax.plot(
            e,
            s["lambda"][-1] * (e / e[-1]) ** s["theory"],
            color=INK,
            linestyle="--",
            linewidth=1,
            label=f"slope {s['theory']:.3f}",
        )
        ax.set(
            xscale="log",
            yscale="log",
            title="Logistic map just above onset",
            xlabel=r"Distance above onset, $r-r_\infty$",
            ylabel="Largest exponent",
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
        paths.append(save(fig, out / "fig2_onset.png"))

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
        ax, p = axes[0], res["pendulum"]
        E, lam = np.array(p["energy"]), np.array(p["lambda"], dtype=float)
        jitter = np.exp(np.random.default_rng(0).uniform(-0.06, 0.06, lam.shape))
        ax.plot(
            (E[:, None] * jitter).ravel(),
            np.maximum(lam, 0).ravel(),
            ".",
            color=COLORS[0],
            markersize=3,
            alpha=0.5,
            label="one starting state",
        )
        ax.plot(E, np.median(lam, axis=1), color=COLORS[1], marker="s", markersize=4, label="median")
        ax.set(xscale="log", title="Double pendulum", xlabel="Energy above rest (J)", ylabel="Largest exponent (1/s)")
        ax.legend(loc="upper left")
        ax, h = axes[1], res["horizon"]
        d = np.array(h["delta"])
        ax.errorbar(
            d,
            h["mean"],
            yerr=h["std"],
            fmt="o",
            color=COLORS[0],
            markersize=4,
            elinewidth=1,
            label=f"mean ± SD, {h['members']} starts",
        )
        fit = np.polyval(np.polyfit(np.log(1 / d), h["mean"], 1), np.log(1 / d))
        ax.plot(
            d,
            fit,
            color=INK,
            linestyle="--",
            linewidth=1,
            label=f"fit: {h['slope'] * np.log(10):.2f} time units per digit",
        )
        ax.set(
            xscale="log",
            title="Lorenz system: how long a forecast lasts",
            xlabel="Initial error",
            ylabel="Time until error is large",
        )
        ax.invert_xaxis()
        ax.legend(loc="upper left")
        paths.append(save(fig, out / "fig3_energy_and_horizon.png"))
    return paths


def windows(x, lam, tol):
    """Intervals of non-chaotic behaviour above the first chaotic parameter value."""
    x, lam = np.asarray(x), np.asarray(lam, dtype=float)
    chaotic = lam > tol
    if not chaotic.any():
        return None, 0, 0.0
    first = int(np.argmax(chaotic))
    inside = ~chaotic[first:]
    starts = int(np.sum(inside[1:] & ~inside[:-1]))
    return float(x[first]), starts, float(inside.mean())


def report(res, out) -> Path:
    from scipy.stats import spearmanr

    p, cfg = res["provenance"], res["provenance"]["config"]
    rows, findings = [], []
    for key, par, title, tol in (
        ("logistic", "r", "Logistic map", 1e-3),
        ("lorenz", "rho", "Lorenz", ZERO),
        ("rossler", "c", "Rössler", ZERO / 4),
    ):
        x, lam = np.array(res[key][par]), np.array(res[key]["lambda"], dtype=float)
        onset, n, share = windows(x, lam, tol)
        sel = lam > tol
        rank = spearmanr(x[sel], lam[sel])[0] if sel.sum() > 5 else float("nan")
        k = int(np.argmax(lam))
        rows.append(
            (
                title,
                f"{x[0]:g} to {x[-1]:g}",
                f"{onset:.4g}" if onset else "none",
                str(n),
                f"{100 * share:.0f} %",
                f"{lam[k]:.3f} at {x[k]:.4g}",
                f"{rank:.2f}",
            )
        )
    findings.append(
        "**No simple trend.** "
        + " ".join(
            f"{r[0]}: above the first chaotic value ({r[2]}), {r[3]} non-chaotic windows were found at this resolution, covering {r[4]} of the range."
            for r in rows
        )
    )
    findings.append(
        "**Growing on average.** Within the chaotic ranges, the rank correlation between parameter and exponent was "
        + ", ".join(f"{r[6]} ({r[0]})" for r in rows)
        + ". A value of 1 would mean that the exponent always rises with the parameter."
    )
    s = res["scaling"]
    dev = abs(s["exponent"] - s["theory"])
    dev_short = abs(s["short_exponent"] - s["theory"])
    findings.append(
        f"**Universal onset.** Just above the onset of chaos in the logistic map, the upper envelope of the exponent followed a power law with exponent {s['exponent']:.4f} ± {s['stderr']:.4f}. "
        f"Renormalisation theory predicts ln 2 / ln δ = {s['theory']:.4f}; the difference is {common.sci(dev)}, "
        + ("within" if dev <= 2 * s["stderr"] else "outside")
        + f" two standard errors. The exponents are averages over {s['iterations']:,} iterations. With {s['short_iterations']:,} the fit gave {s['short_exponent']:.3f}"
        + (
            ": the largest of many noisy averages comes out too high, and more so where the exponent itself is small."
            if s["short_exponent"] < s["theory"] and dev_short > dev
            else "."
        )
    )
    o = res["onset"]
    rho, far, near = np.array(o["rho"]), np.array(o["from_far"], dtype=float), np.array(o["from_steady"], dtype=float)
    both = (far > ZERO) & (near < 0)
    if both.any():
        findings.append(
            f"**The starting point matters, not only the parameter.** In the Lorenz system for ρ between {rho[both].min():.2f} and {rho[both].max():.2f}, a trajectory started far away was still chaotic after "
            f"{cfg['onset_transient']:g} time units while one started next to the steady state settled on it. The steady state loses stability at ρ = {o['hopf']:.4f}."
        )
    else:
        findings.append(
            f"**Onset in the Lorenz system.** No parameter value showed both outcomes at this resolution; the steady state loses stability at ρ = {o['hopf']:.4f}."
        )
    pen = res["pendulum"]
    lam = np.array(pen["lambda"], dtype=float)
    frac = (lam > pen["threshold"]).mean(axis=1)
    med = np.median(lam, axis=1)
    peak = int(np.argmax(med))
    findings.append(
        f"**Energy as the parameter.** For the double pendulum the share of random starting states with an exponent above {pen['threshold']} 1/s was "
        + ", ".join(
            f"{100 * f:.0f} % at {E:.3g} J" for E, f in list(zip(pen["energy"], frac))[:: max(1, len(frac) // 5)]
        )
        + f". The median exponent was largest at {pen['energy'][peak]:.3g} J ({med[peak]:.2f} 1/s)"
        + "."
        + (
            f" At the highest energy {100 * (1 - frac[-1]):.0f} % of the states were regular again. This fits the limit of very high energy: gravity then hardly matters, and without gravity the double pendulum is integrable."
            if frac[-1] < 0.9 * frac.max()
            else ""
        )
    )
    h = res["horizon"]
    classic = next(x for x in res["spectra"] if x["rho"] == 28.0)
    findings.append(
        f"**What an exponent means in practice.** At ρ = 28 each extra correct digit in the initial state extended the forecast by {h['slope'] * np.log(10):.2f} time units. "
        f"That corresponds to a growth rate of {h['rate']:.3f}, against {classic['exponents'][0]:.3f} ± {classic['stderr'][0]:.3f} from the tangent equations."
    )
    spec_rows = [
        (
            f"{x['rho']:g}",
            ", ".join(f"{v:.4f}" for v in x["exponents"]),
            f"{x['stderr'][0]:.4f}",
            f"{x['dimension']:.3f}",
            f"{x['sum']:.5f}",
            f"{x['divergence']:.5f}",
            classify(x["exponents"][0]),
        )
        for x in res["spectra"]
    ]
    pen_rows = [
        (f"{E:.3g}", f"{m:.2f}", f"{np.min(l_):.2f} to {np.max(l_):.2f}", f"{100 * f:.0f} %")
        for E, m, l_, f in zip(pen["energy"], med, lam, frac)
    ]
    sections = [
        f"**Question.** {QUESTION}",
        "## Method\n\nSensitivity is measured by the largest Lyapunov exponent λ, the average rate at which the distance between two nearby trajectories grows. "
        "It is computed from the linearised equations, solved together with the trajectory. λ > 0 means exponential sensitivity, λ = 0 a periodic or quasi-periodic motion, λ < 0 a steady state. "
        f"One map and two flows were swept over a parameter, and the double pendulum over its energy with {cfg['pendulum_members']} random starting states at each value.",
        "## Findings\n\n" + "\n".join(f"- {f}" for f in findings),
        "## Exponents over the whole range\n\n"
        + common.figure(
            "fig1_exponents.png",
            "Largest Lyapunov exponent against the parameter of three systems",
            "Shaded: parameter values with exponential sensitivity. Values below the lower axis limit are cut off.",
        )
        + "\n\n"
        + common.table(
            [
                "System",
                "Range",
                "First chaotic value",
                "Non-chaotic windows",
                "Share of windows",
                "Largest exponent",
                "Rank correlation",
            ],
            rows,
        ),
        "## Onset of chaos\n\n"
        + common.figure(
            "fig2_onset.png",
            "Coexisting outcomes in the Lorenz system and scaling in the logistic map",
            "Left: the same equations and parameter with two starting points. Right: universal scaling above the onset.",
        ),
        "## Check: exponents add up to the divergence\n\nThe Lorenz flow contracts volumes at the constant rate −(σ + 1 + β), so the three exponents must add up to that number. This tests the calculation independently of any published value.\n\n"
        + common.table(
            ["ρ", "Exponents", "Error of the first", "Kaplan-Yorke dimension", "Sum", "Divergence", "Motion"], spec_rows
        ),
        "## Energy and forecasts\n\n"
        + common.figure(
            "fig3_energy_and_horizon.png",
            "Double pendulum exponents against energy and forecast horizon of the Lorenz system",
            "Left: each dot is one random starting state. Right: time until the error reaches one tenth of the attractor's size.",
        )
        + "\n\n"
        + common.table(["Energy (J)", "Median exponent (1/s)", "Range", "Share above threshold"], pen_rows),
        "## Related work\n\n"
        "- The exponent 0.4498 for the growth of λ above a period-doubling cascade was derived by B. A. Huberman, J. Rudnick, Phys. Rev. Lett. 45, 154 (1980).\n"
        "- Below ρ ≈ 24.06 chaos in the Lorenz system is only a transient (S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed., section 9.5). J. L. Kaplan, J. A. Yorke, Commun. Math. Phys. 67, 93 (1979) described these transients, and J. A. Yorke, E. D. Yorke, J. Stat. Phys. 21, 263 (1979) measured how long they last. "
        "A run of finite length mistakes the long ones for sustained chaos. The first chaotic value of the sweep and the lower end of the coexistence interval found here therefore lie below 24.06 and depend on the transient time.\n"
        "- Chaos of the double pendulum at high energy was measured and simulated by T. Shinbrot, C. Grebogi, J. Wisdom, J. A. Yorke, Am. J. Phys. 60, 491 (1992).",
        "## Limits of this study\n\n"
        "- Exponents are finite-time averages. Close to a transition, very long chaotic transients cannot be told from sustained chaos.\n"
        "- Windows narrower than the parameter spacing are missed, so their number is a lower bound.\n"
        "- One starting point per parameter value was used for the maps and flows; other attractors may coexist.",
        common.provenance_section(p),
    ]
    return common.write_report(out, TITLE, sections)
