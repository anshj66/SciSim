"""Study C: physics-informed networks against conventional solvers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.threads import one_blas_thread
from ..ml import estimation, pinn, surrogate, sysid
from . import common

TITLE = "When do physics-informed networks beat conventional solvers?"
QUESTION = "Under which conditions do physics-informed neural networks outperform or underperform conventional numerical solvers?"

CONFIG = {
    "quick": {
        "seeds": 1,
        "baseline_seconds": 0.3,
        "adam": 200,
        "lbfgs": 500,
        "pendulum_T": 2.5,
        "oscillator": [2, 8, 32],
        "advection": [1, 10, 30],
        "burgers": [0.1, 0.01],
        "poisson": [1, 3],
        "dimensions": [1, 2, 3],
        "noise": [0.0, 0.1],
        "samples": [40],
        "surrogate_samples": [16, 64],
        "sindy_noise": [0.0, 0.5],
    },
    "full": {
        "seeds": 3,
        "baseline_seconds": 3.0,
        "adam": 300,
        "lbfgs": 1500,
        "pendulum_T": 2.5,
        "oscillator": [2, 4, 8, 16, 32],
        "advection": [1, 5, 10, 20, 30],
        "burgers": [0.5, 0.1, 0.05, 0.02, 0.01, 0.0032],
        "poisson": [1, 2, 3, 4, 6],
        "dimensions": [1, 2, 3, 4, 5, 6],
        "noise": [0.0, 0.05, 0.2],
        "samples": [8, 40],
        "surrogate_samples": [16, 32, 64, 128, 256],
        "sindy_noise": [0.0, 0.1, 0.5, 1.0],
    },
}
FORWARD = (
    ("decay", {}),
    ("oscillator", {}),
    ("pendulum", {"theta0": 2.0, "Omega": 2.0}),
    ("heat", {}),
    ("burgers", {}),
    ("advection", {}),
    ("poisson", {}),
)


def _train(problem, seed, cfg, **options):
    r = pinn.train(problem, seed=seed, adam=cfg["adam"], lbfgs=cfg["lbfgs"], **options)
    return r


def _budgeted(curves, seconds):
    """Best error a conventional solver reached within a time budget."""
    rows = [r for rows in curves.values() for r in rows if r["seconds"] <= seconds]
    return min((r["relative_l2"] for r in rows), default=None)


@one_blas_thread()
def run(mode="full", progress=None) -> dict:
    cfg, note = CONFIG[mode], progress or (lambda *a, **k: None)
    res = {"forward": [], "difficulty": {}, "dimension": [], "inverse": [], "surrogate": [], "identification": []}
    with common.Timer() as clock:
        # 1. forward problems at moderate difficulty
        for k, (pid, values) in enumerate(FORWARD):
            values = {**values, **({"T": cfg["pendulum_T"]} if pid == "pendulum" else {})}
            for seed in range(cfg["seeds"]):
                problem = pinn.PROBLEMS[pid](**values)
                r = _train(problem, seed, cfg)
                c = pinn.compare(r, max_seconds=cfg["baseline_seconds"])
                res["forward"].append(
                    {
                        "problem": pid,
                        "title": problem.title,
                        "seed": seed,
                        **r.metrics,
                        "time_ratio": c["time_ratio"],
                        "match": c["match"],
                        "best_baseline": min(q["relative_l2"] for rows in c["curves"].values() for q in rows),
                        "budgeted": _budgeted(c["curves"], 0.01 * r.training_time),
                        "constraint": r.constraint,
                    }
                )
            note(0.25 * (k + 1) / len(FORWARD))
        # 2. raise one difficulty parameter at a time
        series = {
            "oscillator": ("omega", cfg["oscillator"]),
            "advection": ("beta", cfg["advection"]),
            "burgers": ("nu", cfg["burgers"]),
            "poisson": ("k", cfg["poisson"]),
        }
        for k, (pid, (name, values)) in enumerate(series.items()):
            rows = []
            for value in values:
                errors, times = [], []
                for seed in range(cfg["seeds"]):
                    problem = pinn.PROBLEMS[pid](**{name: value})
                    r = _train(problem, seed, cfg)
                    errors.append(r.metrics["relative_l2"])
                    times.append(r.training_time)
                curves = pinn.compare(r, repeats=2, max_seconds=cfg["baseline_seconds"])["curves"]
                rows.append(
                    {
                        "value": value,
                        "errors": errors,
                        "times": times,
                        "budgeted": _budgeted(curves, 0.01 * float(np.median(times))),
                    }
                )
            res["difficulty"][pid] = {"parameter": name, "rows": rows}
            note(0.25 + 0.3 * (k + 1) / len(series))
        # 3. more dimensions
        for k, d in enumerate(cfg["dimensions"]):
            problem = pinn.PoissonND(d=d)
            r = _train(problem, 0, cfg, width=32, collocation=1024)
            c = pinn.compare(r, repeats=2, max_seconds=cfg["baseline_seconds"])
            res["dimension"].append(
                {
                    "d": d,
                    "error": r.metrics["relative_l2"],
                    "seconds": r.training_time,
                    "grid": next(iter(c["curves"].values())),
                    "match": c["match"],
                }
            )
            note(0.55 + 0.2 * (k + 1) / len(cfg["dimensions"]))
        # 4. inverse problem: recover two coefficients from noisy samples
        for noise in cfg["noise"]:
            for m in cfg["samples"]:
                for seed in range(cfg["seeds"]):
                    e = estimation.oscillator_experiment(noise=noise, samples=m, seed=seed)
                    for est in e["estimates"]:
                        err = est.relative_errors(e["truth"])
                        res["inverse"].append(
                            {
                                "noise": noise,
                                "samples": m,
                                "seed": seed,
                                "method": est.method,
                                "omega_error": err["omega"],
                                "gamma_error": err["gamma"],
                                "seconds": est.seconds,
                            }
                        )
        note(0.87)
        # 5. surrogates: many queries of a parametrised problem
        for n in cfg["surrogate_samples"]:
            e = surrogate.experiment(samples=n)
            direct = next(s for s in e["scores"] if s.name == "Direct simulation")
            for s in e["scores"]:
                saving = (direct.query_time - s.query_time) / 1000
                cost = e["data_time"] + s.training_time
                res["surrogate"].append(
                    {
                        "samples": n,
                        "method": s.name.split(",")[0].split(" 2")[0],
                        "inside": s.error_inside,
                        "outside": s.error_outside,
                        "training": s.training_time,
                        "query_per_1000": s.query_time,
                        "break_even": cost / saving if saving > 0 and s is not direct else None,
                    }
                )
        note(0.93)
        # 6. identification of unknown dynamics
        for noise in cfg["sindy_noise"]:
            e = sysid.lorenz_experiment(noise=noise)
            for name, s in e["scores"].items():
                res["identification"].append(
                    {
                        "noise": noise,
                        "method": name,
                        "on": s["vector field error, on attractor"],
                        "off": s["vector field error, off attractor"],
                        "valid_time": s["valid prediction time"],
                        "training": s["training time"],
                        "structure": e["structure_correct"] if name == "SINDy" else None,
                    }
                )
        note(1.0)
    res["provenance"] = common.provenance("c", mode, cfg, clock.seconds)
    return res


def figures(res, out) -> list[Path]:
    from ..viz.style import COLORS, INK, MUTED, save, style

    out, paths = Path(out), []
    with style() as plt:
        # time and accuracy of both approaches on the forward problems
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
        titles = list(dict.fromkeys(r["title"] for r in res["forward"]))
        for i, title in enumerate(titles):
            rows = [r for r in res["forward"] if r["title"] == title]
            y = len(titles) - 1 - i
            axes[0].plot(
                [r["relative_l2"] for r in rows],
                [y] * len(rows),
                "o",
                color=COLORS[1],
                markersize=5,
                label="network" if i == 0 else None,
            )
            axes[0].plot(
                [r["budgeted"] for r in rows if r["budgeted"]],
                [y] * sum(bool(r["budgeted"]) for r in rows),
                "s",
                color=COLORS[0],
                markersize=4.5,
                label="conventional solver, 1 % of the time" if i == 0 else None,
            )
            axes[1].plot(
                [r["training_time_s"] for r in rows],
                [y] * len(rows),
                "o",
                color=COLORS[1],
                markersize=5,
                label="network, training" if i == 0 else None,
            )
            hit = [r["match"]["seconds"] for r in rows if r["match"]]
            axes[1].plot(
                hit,
                [y] * len(hit),
                "s",
                color=COLORS[0],
                markersize=4.5,
                label="conventional solver, same accuracy" if i == 0 else None,
            )
        axes[0].set_yticks(range(len(titles)), titles[::-1])
        axes[0].set(xscale="log", xlabel="Relative error", title="Accuracy")
        axes[1].set(xscale="log", xlabel="Time (s)", title="Time to that accuracy")
        for ax in axes:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
            ax.set_ylim(-0.6, len(titles) - 0.4)
        paths.append(save(fig, out / "fig1_forward.png"))

        labels = {
            "oscillator": ("Oscillator", "Frequency ω"),
            "advection": ("Advection", "Speed β"),
            "burgers": ("Burgers equation", "Viscosity ν (harder to the right)"),
            "poisson": ("Poisson equation", "Wavenumber k"),
        }
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
        for ax, (pid, d) in zip(axes.flat, res["difficulty"].items()):
            x = [r["value"] for r in d["rows"]]
            med = [float(np.median(r["errors"])) for r in d["rows"]]
            for r in d["rows"]:
                ax.plot([r["value"]] * len(r["errors"]), r["errors"], ".", color=COLORS[1], alpha=0.5, markersize=5)
            ax.plot(x, med, color=COLORS[1], marker="o", markersize=5, label="network (median; dots: single runs)")
            ax.plot(
                x,
                [r["budgeted"] for r in d["rows"]],
                color=COLORS[0],
                marker="s",
                linestyle="--",
                markersize=4.5,
                label="conventional solver, 1 % of the training time",
            )
            ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
            ax.set(xscale="log", yscale="log", title=labels[pid][0], xlabel=labels[pid][1])
            ax.set_xticks(x, [f"{v:g}" for v in x])
            ax.minorticks_off()
            if pid == "burgers":
                ax.invert_xaxis()
        for ax in axes[:, 0]:
            ax.set_ylabel("Relative error")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        paths.append(save(fig, out / "fig2_difficulty.png"))

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
        ax = axes[0]
        d = [r["d"] for r in res["dimension"]]
        ax.plot(d, [r["error"] for r in res["dimension"]], color=COLORS[1], marker="o", label="network")
        for n, k in ((9, 0), (17, 2)):
            pts = [(r["d"], q["relative_l2"]) for r in res["dimension"] for q in r["grid"] if q["resolution"] == n]
            if pts:
                ax.plot(
                    *zip(*pts),
                    color=COLORS[k],
                    marker="s",
                    linestyle="--",
                    markersize=4.5,
                    label=f"grid, {n} points per direction",
                )
        ax.set(yscale="log", xlabel="Dimensions", ylabel="Relative error", title="Poisson equation in d dimensions")
        ax.set_xticks(d)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax = axes[1]
        names = list(dict.fromkeys(r["method"] for r in res["surrogate"] if r["method"] != "Direct simulation"))
        for k, name in enumerate(names):
            rows = [r for r in res["surrogate"] if r["method"] == name]
            c = COLORS[1] if "Neural" in name else (COLORS[0], COLORS[2])[k % 2]
            mk = "o" if "Neural" in name else "s^"[k % 2]
            ax.plot(
                [r["samples"] for r in rows], [r["inside"] for r in rows], color=c, marker=mk, markersize=5, label=name
            )
            ax.plot(
                [r["samples"] for r in rows],
                [r["outside"] for r in rows],
                color=c,
                marker=mk,
                markersize=5,
                linestyle=":",
                markerfacecolor="white",
            )
        ax.plot([], [], color=INK, linestyle="-", label="inside the training range")
        ax.plot([], [], color=INK, linestyle=":", label="outside it")
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Training simulations",
            ylabel="Relative error",
            title="Surrogates of a pendulum simulation",
        )
        n = sorted({r["samples"] for r in res["surrogate"]})
        ax.set_xticks(n, [str(v) for v in n])
        ax.minorticks_off()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1)
        paths.append(save(fig, out / "fig3_dimension_and_surrogates.png"))
    return paths


def report(res, out) -> Path:
    p, cfg = res["provenance"], res["provenance"]["config"]
    fw = res["forward"]
    matched = [r for r in fw if r["match"]]
    ratios = np.array([r["time_ratio"] for r in matched]) if matched else np.array([np.nan])
    failed = sorted({r["title"] for r in fw if r["relative_l2"] > 0.1})
    med = lambda rows, key: float(np.median([r[key] for r in rows]))  # noqa: E731
    table_rows, titles = [], list(dict.fromkeys(r["title"] for r in fw))
    for t in titles:
        rows = [r for r in fw if r["title"] == t]
        hit = [r for r in rows if r["match"]]
        table_rows.append(
            (
                t,
                common.sci(med(rows, "relative_l2")),
                f"{med(rows, 'training_time_s'):.2g} s",
                f"{1e3 * float(np.median([r['match']['seconds'] for r in hit])):.2g} ms" if hit else "not reached",
                f"{float(np.median([r['time_ratio'] for r in hit])):,.0f}" if hit else "-",
                common.sci(med(rows, "residual_rms")),
                common.sci(med([r for r in rows if "extrapolation_error" in r], "extrapolation_error"))
                if "extrapolation_error" in rows[0]
                else "-",
            )
        )
    findings = []
    if matched:
        findings.append(
            f"**Forward problems, few dimensions: {'conventional solvers were faster' if ratios.min() > 1 else 'mixed result'}.** In {len(matched)} of {len(fw)} runs a conventional solver reached the network's accuracy, "
            f"and it needed {ratios.min():,.0f} to {ratios.max():,.0f} times less time (median {np.median(ratios):,.0f})."
        )
    if len(matched) < len(fw):
        missing = sorted({r["title"] for r in fw if not r["match"]})
        findings.append(f"**Not matched.** For {', '.join(missing)} no tested resolution reached the network's error.")
    findings.append(
        f"**Failures at moderate difficulty.** The network missed the solution by more than 10 % for: {', '.join(failed)}."
        if failed
        else "**No failures at moderate difficulty.** None of these runs had an error above 10 %."
    )
    names = {
        "oscillator": "oscillator frequency",
        "advection": "advection speed",
        "burgers": "viscosity (Burgers)",
        "poisson": "Poisson wavenumber",
    }
    parts = []
    for pid, d in res["difficulty"].items():
        a, b = d["rows"][0], d["rows"][-1]
        parts.append(
            f"{names[pid]} from {a['value']:g} to {b['value']:g}: error {common.sci(float(np.median(a['errors'])))} to {common.sci(float(np.median(b['errors'])))}"
            + (f" (conventional solver at 1 % of the time: {common.sci(b['budgeted'])})" if b["budgeted"] else "")
        )
    text = "; ".join(parts)
    findings.append(f"**Accuracy falls with difficulty.** {text[0].upper()}{text[1:]}.")
    dim = res["dimension"]
    wins = [r["d"] for r in dim if r["match"] is None]
    grid_time = lambda r: r["match"]["seconds"] if r["match"] else None  # noqa: E731
    findings.append(
        "**More dimensions.** "
        + (
            f"The grid method could not match the network in d = {', '.join(map(str, wins))}. "
            if wins
            else "Up to d = "
            f"{dim[-1]['d']} the grid method still matched the network's error, in {grid_time(dim[-1]) * 1e3:.2g} ms against {dim[-1]['seconds']:.0f} s at the highest dimension. "
        )
        + f"The network's error grew from {common.sci(dim[0]['error'])} (d = {dim[0]['d']}) to {common.sci(dim[-1]['error'])} (d = {dim[-1]['d']}) at fixed size and training budget. "
        f"Memory does limit the grid eventually: with 17 points per direction, d = 8 would need {8 * 15**8 / 1e9:.0f} GB per array."
    )
    inv_rows = []
    for noise in cfg["noise"]:
        for m in cfg["samples"]:
            row = [f"{100 * noise:g} %", str(m)]
            for method in ("Least squares with ODE solver", "Inverse PINN"):
                rows = [
                    r for r in res["inverse"] if r["noise"] == noise and r["samples"] == m and r["method"] == method
                ]
                row += [
                    f"{common.sci(100 * med(rows, 'omega_error'))} %",
                    f"{common.sci(100 * med(rows, 'gamma_error'))} %",
                    f"{med(rows, 'seconds'):.2g} s",
                ]
            inv_rows.append(row)
    better = {"ls": 0, "nn": 0, "tie": 0}
    for noise in cfg["noise"]:
        for m in cfg["samples"]:
            g = {
                method: med(
                    [r for r in res["inverse"] if r["noise"] == noise and r["samples"] == m and r["method"] == method],
                    "gamma_error",
                )
                for method in ("Least squares with ODE solver", "Inverse PINN")
            }
            a, b = g["Least squares with ODE solver"], g["Inverse PINN"]
            better["tie" if abs(a - b) <= 0.1 * max(a, b) or max(a, b) < 1e-3 else "ls" if a < b else "nn"] += 1
    ls_t = med([r for r in res["inverse"] if r["method"].startswith("Least")], "seconds")
    nn_t = med([r for r in res["inverse"] if r["method"].startswith("Inverse")], "seconds")
    findings.append(
        f"**Inverse problem.** Over {len(inv_rows)} combinations of noise and sample size, the damping estimate was more accurate with least squares in {better['ls']}, with the network in {better['nn']}, and equal within 10 % (or below 0.1 %) in {better['tie']}. "
        f"Median time: {ls_t:.2g} s against {nn_t:.2g} s."
    )
    sur = res["surrogate"]
    sizes = sorted({r["samples"] for r in sur})
    by = {n: {r["method"]: r for r in sur if r["samples"] == n} for n in sizes}
    is_net = lambda name: "Neural" in name  # noqa: E731
    best_at = {
        n: min(((r["inside"], m) for m, r in rows.items() if m != "Direct simulation"))[1] for n, rows in by.items()
    }
    net_sizes = [n for n in sizes if is_net(best_at[n])]
    other_sizes = [n for n in sizes if not is_net(best_at[n])]
    net = {n: next(r for m, r in rows.items() if is_net(m)) for n, rows in by.items()}
    direct = by[sizes[-1]]["Direct simulation"]
    runner = lambda n: min(((r["inside"], m) for m, r in by[n].items() if m != "Direct simulation" and not is_net(m)))  # noqa: E731
    listing = lambda ns: ", ".join(map(str, ns))  # noqa: E731
    text = "**Many queries of the same problem.** "
    if net_sizes:
        n = net_sizes[-1]
        text += f"The network was the most accurate surrogate with {listing(net_sizes)} training simulations (at {n}: error {common.sci(net[n]['inside'])} against {common.sci(runner(n)[0])} for the {runner(n)[1].lower()}). "
    if other_sizes:
        n = other_sizes[-1]
        text += f"With {listing(other_sizes)} simulations the {best_at[n].lower()} was better (at {n}: {common.sci(runner(n)[0])} against {common.sci(net[n]['inside'])}). "
    n = sizes[-1]
    text += f"Counting training, the network became cheaper than direct simulation after {min(r['break_even'] for r in net.values()):,.0f} to {max(r['break_even'] for r in net.values()):,.0f} queries"
    poly = [
        r["break_even"]
        for rows in by.values()
        for m, r in rows.items()
        if m.startswith("Polynomial") and r["break_even"]
    ]
    text += f", the polynomial after {min(poly):,.0f} to {max(poly):,.0f}. " if poly else ". "
    text += f"Outside the training range the network's error was {common.sci(min(r['outside'] for r in net.values()))} to {common.sci(max(r['outside'] for r in net.values()))}; the simulation's was {common.sci(direct['outside'])}."
    findings.append(text)
    surrogate_choice = (
        (f"network surrogate with {listing(net_sizes)} training runs" if net_sizes else "")
        + ("; " if net_sizes and other_sizes else "")
        + (f"{best_at[other_sizes[-1]].lower()} with {listing(other_sizes)}" if other_sizes else "")
    )
    idn = res["identification"]
    clean = [r for r in idn if r["noise"] == cfg["sindy_noise"][-1]]
    s_, n_ = next(r for r in clean if r["method"] == "SINDy"), next(r for r in clean if r["method"] != "SINDy")
    findings.append(
        f"**Learning unknown dynamics.** At the highest noise level ({s_['noise']:g}), sparse regression reproduced the Lorenz vector field to {100 * s_['on']:.2g} % on the attractor and {100 * s_['off']:.2g} % away from it; "
        f"a network without structure reached {100 * n_['on']:.2g} % and {100 * n_['off']:.2g} %."
    )
    sur_rows = [
        (
            r["samples"],
            r["method"],
            common.sci(r["inside"]),
            common.sci(r["outside"]),
            f"{common.sci(r['training'])} s",
            f"{1e3 * r['query_per_1000']:.2g} ms",
            f"{r['break_even']:,.0f}" if r["break_even"] else "-",
        )
        for r in sur
    ]
    id_rows = [
        (
            f"{r['noise']:g}",
            r["method"],
            f"{common.sci(100 * r['on'])} %",
            f"{common.sci(100 * r['off'])} %",
            f"{r['valid_time']:.2f}",
            {True: "yes", False: "no", None: "-"}[r["structure"]],
        )
        for r in idn
    ]
    dim_rows = [
        (
            r["d"],
            common.sci(r["error"]),
            f"{r['seconds']:.1f} s",
            f"{r['match']['resolution']} per direction" if r["match"] else "none",
            f"{1e3 * r['match']['seconds']:.2g} ms" if r["match"] else "-",
        )
        for r in dim
    ]
    hard = [d["rows"][-1] for d in res["difficulty"].values()]
    hard_all = all(r["budgeted"] is not None and r["budgeted"] < np.median(r["errors"]) for r in hard)
    conditions = [
        (
            "One forward solution, few dimensions",
            "conventional solver" if len(matched) == len(fw) and ratios.min() > 1 else "mixed",
            f"{np.median(ratios):,.0f} times faster at equal accuracy (median)",
        ),
        (
            "Oscillatory, transport-dominated or sharp solutions",
            "conventional solver" if hard_all else "mixed",
            f"network error at the hardest setting: {common.sci(min(float(np.median(r['errors'])) for r in hard))} to {common.sci(max(float(np.median(r['errors'])) for r in hard))}",
        ),
        (
            "Known model, unknown coefficients",
            "least squares" if better["ls"] > better["nn"] else "network" if better["nn"] > better["ls"] else "neither",
            f"similar estimates; {nn_t / ls_t:,.0f} times more computing for the network",
        ),
        (
            "Same problem for thousands of parameter values",
            surrogate_choice,
            f"network errors {common.sci(min(r['inside'] for r in net.values()))} to {common.sci(max(r['inside'] for r in net.values()))} inside the training range",
        ),
        (
            "Prediction outside the training range",
            "simulation" if min(r["outside"] for r in net.values()) > direct["outside"] else "mixed",
            f"surrogate errors of {common.sci(min(r['outside'] for r in net.values()))} or more; the simulation stays at {common.sci(direct['outside'])}",
        ),
    ]
    sections = [
        f"**Question.** {QUESTION}",
        "## Method\n\n"
        f"Networks have two hidden layers of 20 tanh units (32 for the d-dimensional problem) and are trained in double precision with {cfg['adam']} Adam steps followed by up to {cfg['lbfgs']} L-BFGS iterations, {cfg['seeds']} random "
        f"{'seed' if cfg['seeds'] == 1 else 'seeds'} per case. Initial and boundary conditions are built into the ansatz where possible; for advection and the d-dimensional problem they are part of the loss. "
        "Each network is compared with a conventional solver on the same machine, both on one processor core, where networks of this size train fastest. To avoid a weak opponent, second-order schemes are also run with Richardson extrapolation, and the faster variant counts; the polynomial surrogate picks its degree by cross-validation. "
        "“Same accuracy” means the coarsest tested resolution whose relative L2 error is at or below the network's. Errors are against exact solutions.",
        "## Findings\n\n" + "\n".join(f"- {f}" for f in findings),
        "## Summary by condition\n\n" + common.table(["Condition", "Better choice here", "Evidence"], conditions),
        "## Forward problems\n\n"
        + common.figure(
            "fig1_forward.png",
            "Accuracy and time of networks and conventional solvers",
            "Each dot is one training run. Squares: the conventional solver with one per cent of the training time (left) and at the network's accuracy (right).",
        )
        + "\n\n"
        + common.table(
            [
                "Problem",
                "Network error",
                "Training",
                "Conventional solver, same accuracy",
                "Time ratio",
                "Residual (RMS)",
                "Error beyond the training time",
            ],
            table_rows,
        ),
        "## Raising the difficulty\n\n"
        + common.figure(
            "fig2_difficulty.png",
            "Error against difficulty for four problems",
            "Dotted line: an error of 100 %, no better than predicting zero.",
        ),
        "## Dimensions and surrogates\n\n"
        + common.figure(
            "fig3_dimension_and_surrogates.png",
            "Error against dimension, and surrogate error against training simulations",
            "Left: fixed network and training budget. Right: solid lines inside the training range, dotted lines outside it.",
        )
        + "\n\n"
        + common.table(
            ["Dimensions", "Network error", "Training", "Grid with the same accuracy", "Grid time"], dim_rows
        )
        + "\n\n"
        + common.table(
            [
                "Training simulations",
                "Method",
                "Error inside",
                "Error outside",
                "Training",
                "Time per 1000 queries",
                "Break-even queries",
            ],
            sur_rows,
        ),
        "## Inverse problem\n\nTwo coefficients of a damped oscillator were estimated from noisy positions. Values are median relative errors.\n\n"
        + common.table(["Noise", "Samples", "Least squares: ω", "γ", "Time", "Network: ω", "γ", "Time"], inv_rows),
        "## Unknown dynamics\n\n"
        + common.table(
            [
                "Noise",
                "Method",
                "Error on the attractor",
                "Error away from it",
                "Valid prediction time",
                "Correct terms found",
            ],
            id_rows,
        ),
        "## Related work\n\n"
        "- T. G. Grossmann, U. J. Komorowska, J. Latz, C.-B. Schönlieb, IMA J. Appl. Math. 89, 143 (2024) compared physics-informed networks with finite elements on elliptic, reaction-diffusion and Schrödinger problems. The networks did not win in solution time and accuracy there; in some experiments they were faster at evaluating a solution once trained.\n"
        "- A. Krishnapriyan et al., NeurIPS 34, 26548 (2021) showed that such networks can fail on slightly harder convection, reaction and diffusion problems, and that the cause is the optimisation, not the size of the network. They also give remedies, which were not used here.\n"
        "- N. McGreivy, A. Hakim, Nat. Mach. Intell. 6, 1256 (2024) traced overoptimistic claims for machine learning on fluid equations to weak baselines and reporting biases. The extrapolated and cross-validated baselines here are meant to avoid that.",
        "## Limits of this study\n\n"
        "- Small networks and short training on a CPU. Larger networks, longer training, adaptive weights or curriculum training can lower the errors, at a higher cost.\n"
        "- All test problems have smooth or known solutions on simple domains. Complicated geometry, where meshing is the bottleneck, was not tested.\n"
        "- The d-dimensional grid solver exploits the box shape of the domain. On irregular domains the comparison would shift towards the network.\n"
        "- One example of each kind of task; the numbers do not transfer to other problems without testing.",
        common.provenance_section(p),
    ]
    return common.write_report(out, TITLE, sections)
