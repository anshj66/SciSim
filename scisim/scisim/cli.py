"""Command line: ``python -m scisim`` opens the interface; subcommands do one job each."""

from __future__ import annotations

import argparse
import errno
import os
import sys
from pathlib import Path


def _pairs(items) -> dict:
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"write settings as name=value, not {item!r}")
        try:
            out[name] = int(value) if value.lstrip("+-").isdigit() else float(value)
        except ValueError:
            out[name] = value
    return out


def _bar(label):
    def show(fraction, total=None, message=""):
        if sys.stderr.isatty():
            sys.stderr.write(f"\r{label}: {100 * min(1, fraction):3.0f} % {message[:60]:60s}")
            sys.stderr.flush()

    return show


def cmd_serve(a):
    from .app.server import serve

    serve(
        a.host,
        a.port,
        open_browser=not a.no_browser,
        home=a.home,
        allow_hosts=a.allow_host or (),
        read_only=a.read_only,
    )


def cmd_list(a):
    from .catalog import SYSTEMS
    from .solvers.ode import SOLVERS

    print("Models")
    for sid, cls in SYSTEMS.items():
        print(f"  {sid:24s} {cls.title}")
    print("\nSolvers")
    for sid, s in SOLVERS.items():
        print(f"  {sid:24s} {s.name}, order {s.order}")


def cmd_run(a):
    from .catalog import get_system
    from .core.simulation import simulate

    system = get_system(a.model, **_pairs(a.param))
    r = simulate(
        system,
        _pairs(a.state) or None,
        t_end=a.time,
        dt=a.dt,
        solver=a.solver,
        rtol=a.rtol,
        atol=a.rtol / 100,
        error=a.error,
    )
    print(f"{system.title} with {r.solver_id}: {r.status}")
    print(
        f"  steps {r.stats['steps']}, function evaluations {r.stats['rhs_evaluations']}, solver time {r.stats['wall_time_s']:.3f} s"
    )
    for c in r.conservation:
        print(f"  {c.name}: largest relative drift {c.max_drift:.3e}")
    if r.error is not None:
        print(f"  global error at most {r.error.maximum:.3e} ({r.error.description})")
    if a.output and a.output.lower().endswith((".html", ".htm")):
        from .viz import interactive

        print(f"  written to {interactive.write_html(interactive.overview(r), a.output)}")
    elif a.output:
        print(f"  written to {r.export(a.output)}")
    return 0 if r.ok else 1


def cmd_solvers(a):
    from .catalog import get_system
    from .solvers.guide import advise

    system = get_system(a.model)
    print(f"Solvers for {system.title}")
    for row in advise(system):
        print(f"  {row['rating']:12s} {row['name']:20s} {row['reason']}")


def cmd_validate(a):
    from .validation import run_checks, write_report

    outcomes = run_checks(a.lab, include_slow=not a.quick, progress=_bar("Checking"))
    sys.stderr.write("\n" if sys.stderr.isatty() else "")
    for o in outcomes:
        if not o.passed or a.verbose:
            print(
                f"{'pass' if o.passed else 'FAIL'}  {o.model}: {o.statement} (error {o.error:.2e}, allowed {o.tolerance:.2e}) {o.message}"
            )
    good = sum(o.passed for o in outcomes)
    print(f"{good} of {len(outcomes)} checks passed in {sum(o.seconds for o in outcomes):.0f} s")
    if a.report:
        print(f"Report written to {write_report(outcomes, a.report)}")
    return 0 if good == len(outcomes) else 1


def cmd_docs(a):
    from .reference import write_docs

    for path in write_docs(a.output):
        print(f"written: {path}")


def cmd_research(a):
    from .research import STUDIES, common, get_study

    for name in STUDIES if a.study == "all" else [a.study]:
        study = get_study(name)
        out = Path(a.output or "reports") / f"study_{name}"
        mode = "quick" if a.quick else "full"
        print(f"Study {name.upper()}: {study.TITLE} ({mode})")
        results = study.run(mode, progress=_bar(f"Study {name.upper()}"))
        common.save_results(results, out)
        results = common.load_results(out)
        study.figures(results, out)
        print(f"\n  report: {study.report(results, out)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scisim",
        description="SciSim, a computational physics and scientific machine-learning laboratory. Without a subcommand it opens the interface.",
    )
    sub = p.add_subparsers(dest="command")

    def serve_options(q):
        q.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
        q.add_argument("--port", type=int, default=8765)
        q.add_argument("--no-browser", action="store_true", help="do not open a browser window")
        q.add_argument("--home", help="folder for saved experiments (default: SciSim in your home folder)")
        q.add_argument(
            "--allow-host",
            action="append",
            metavar="NAME",
            help="also accept requests addressed to this host name; * works as a wildcard",
        )
        q.add_argument(
            "--read-only", action="store_true", help="switch off saving and long studies, for a public demonstration"
        )

    serve_options(p)
    s = sub.add_parser("serve", help="open the interface")
    serve_options(s)
    s.set_defaults(func=cmd_serve)
    sub.add_parser("list", help="list models and solvers").set_defaults(func=cmd_list)
    s = sub.add_parser("run", help="run one simulation and check it")
    s.add_argument("model")
    s.add_argument("-p", "--param", action="append", metavar="NAME=VALUE")
    s.add_argument("-s", "--state", action="append", metavar="NAME=VALUE", help="initial conditions")
    s.add_argument("--solver")
    s.add_argument("--dt", type=float)
    s.add_argument("--time", type=float, help="simulated time")
    s.add_argument("--rtol", type=float, default=1e-8, help="tolerance for adaptive solvers")
    s.add_argument("--error", default="auto", choices=("auto", "exact", "reference", "richardson", "none"))
    s.add_argument(
        "-o", "--output", help="write the data to a .csv, .json or .npz file, or interactive plots to an .html file"
    )
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("solvers", help="explain which solvers suit a model")
    s.add_argument("model")
    s.set_defaults(func=cmd_solvers)
    s = sub.add_parser("validate", help="compare every model with analytic and published results")
    s.add_argument("--lab")
    s.add_argument("--quick", action="store_true", help="leave out the slow checks")
    s.add_argument("--report", help="write a Markdown report to this file")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_validate)
    s = sub.add_parser("docs", help="write the model and solver reference from the code")
    s.add_argument("-o", "--output", default="docs")
    s.set_defaults(func=cmd_docs)
    s = sub.add_parser("research", help="run a research study and write its report")
    s.add_argument("study", choices=("a", "b", "c", "all"))
    g = s.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="small version")
    g.add_argument("--full", action="store_true", help="full version (default)")
    s.add_argument("-o", "--output", help="folder for the reports (default: reports)")
    s.set_defaults(func=cmd_research)
    return p


def _reader_left(exc: OSError) -> bool:
    """Whether the program that reads our output, such as head or more, has stopped reading."""
    return isinstance(exc, BrokenPipeError) or (os.name == "nt" and exc.errno == errno.EINVAL and not exc.filename)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # Windows consoles may not use UTF-8
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    func = getattr(args, "func", cmd_serve)
    try:
        code = func(args) or 0
        if sys.stdout:
            sys.stdout.flush()
        return code
    except (ValueError, OSError) as exc:
        if isinstance(exc, OSError) and _reader_left(exc):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # nothing is left to write at exit
            return 1
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
