"""Check registry and report writer."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

KINDS = {
    "analytic": "Analytic solution",
    "limit": "Limiting case",
    "conservation": "Conservation law",
    "convergence": "Convergence order",
    "dimensions": "Dimensions and units",
    "cross-check": "Independent method",
    "published": "Published value",
}
LABS = ("engine", "mechanics", "nonlinear", "electromagnetism", "quantum", "relativity", "machine learning", "numerics")


@dataclass(frozen=True)
class Check:
    id: str
    lab: str
    model: str
    kind: str
    statement: str
    tolerance: float
    absolute: bool
    func: Callable
    source: str = ""
    slow: bool = False


@dataclass
class Outcome:
    """Result of one check. ``error`` is relative to the expected value unless ``absolute``."""

    id: str
    lab: str
    model: str
    kind: str
    statement: str
    measured: float
    expected: float
    error: float
    tolerance: float
    absolute: bool
    passed: bool
    seconds: float
    source: str = ""
    message: str = ""

    def to_dict(self):
        return asdict(self)


CHECKS: dict[str, Check] = {}


def check(lab, model, kind, statement, tol, *, absolute=False, source="", slow=False):
    """Register a function that returns ``(measured, expected)``.

    Both may be arrays; the largest discrepancy counts. The error is relative to the
    largest expected value, or absolute if requested or if everything expected is zero.
    """
    assert lab in LABS and kind in KINDS

    def wrap(fn):
        cid = f"{lab.split()[0]}.{fn.__name__}"
        assert cid not in CHECKS, cid
        CHECKS[cid] = Check(cid, lab, model, kind, statement, tol, absolute, fn, source, slow)
        return fn

    return wrap


def run_check(item: Check) -> Outcome:
    started = time.perf_counter()
    try:
        with np.errstate(all="ignore"):
            measured, expected = item.func()
        m, e = np.atleast_1d(np.asarray(measured, dtype=float)), np.atleast_1d(np.asarray(expected, dtype=float))
        diff = np.abs(m - e)
        worst = int(np.argmax(np.where(np.isfinite(diff), diff, np.inf)))
        size = float(np.max(np.abs(e)))
        absolute = item.absolute or size == 0
        error = float(diff.ravel()[worst]) / (1.0 if absolute else size)
        m_out, e_out = (
            float(np.broadcast_to(m, diff.shape).ravel()[worst]),
            float(np.broadcast_to(e, diff.shape).ravel()[worst]),
        )
        passed, message = bool(error <= item.tolerance), ""
    except Exception as exc:  # a crash is a failed check, not a crashed report
        m_out = e_out = error = float("nan")
        absolute, passed, message = item.absolute, False, f"{type(exc).__name__}: {exc}"
    return Outcome(
        item.id,
        item.lab,
        item.model,
        item.kind,
        item.statement,
        m_out,
        e_out,
        error,
        item.tolerance,
        absolute,
        passed,
        time.perf_counter() - started,
        item.source,
        message,
    )


def _load():
    from . import engine, fields, learning, mechanics, nonlinear, numerics, quantum, relativity, units  # noqa: F401


def run_checks(lab=None, include_slow=True, progress=None) -> list[Outcome]:
    if lab is not None and lab not in LABS:
        raise ValueError(f"unknown lab {lab!r}; use one of {', '.join(LABS)}")
    _load()
    items = [c for c in CHECKS.values() if (lab is None or c.lab == lab) and (include_slow or not c.slow)]
    items.sort(key=lambda c: LABS.index(c.lab))
    out = []
    for k, item in enumerate(items):
        if progress is not None:
            progress(k / len(items), message=item.statement)
        out.append(run_check(item))
    return out


def _fmt(v):
    if not np.isfinite(v):
        return "-"
    return f"{v:.6g}" if v == 0 or 1e-3 <= abs(v) < 1e6 else f"{v:.3e}"


def _coverage(outcomes) -> list[str]:
    """Table with the number of checks of each kind for every model."""
    counts: dict[str, dict[str, int]] = {}
    for o in sorted(outcomes, key=lambda o: o.lab == "engine"):  # keep the order of the labs
        if o.lab != "numerics" and o.model != "All models":
            row = counts.setdefault(o.model, {})
            row[o.kind] = row.get(o.kind, 0) + 1
    if not counts:
        return []
    kinds = [k for k in KINDS if any(k in row for row in counts.values())]
    return [
        "## What is covered",
        "",
        "Number of checks of each kind. An empty field means that the kind does not apply or is covered by another row: orders of convergence, for example, are measured once for each numerical method, under *Numerics*.",
        "",
        "| Model | " + " | ".join(KINDS[k] for k in kinds) + " |",
        "|---|" + "---|" * len(kinds),
        *(f"| {model} | " + " | ".join(str(row.get(k, "")) for k in kinds) + " |" for model, row in counts.items()),
        "",
    ]


def write_report(outcomes, path) -> Path:
    """Markdown table of every check with its measured numbers."""
    from ..core.results import environment

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env, good = environment(), sum(o.passed for o in outcomes)
    lines = [
        "# Validation report",
        "",
        f"{good} of {len(outcomes)} checks passed. This file is written by `python -m scisim validate`; every number was computed in that run "
        f"(Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, Numba {env['numba']}).",
        "",
        "An error is relative to the expected value unless marked *abs*. Where a check compares many values, the worst one is shown.",
        "",
        *_coverage(outcomes),
    ]
    for lab in LABS:
        rows = [o for o in outcomes if o.lab == lab]
        if not rows:
            continue
        lines += [
            f"## {lab.capitalize()}",
            "",
            "| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for o in rows:
            statement = (
                o.statement.replace("|", "\\|")
                + (f" ({o.source})" if o.source else "")
                + (f" **{o.message}**" if o.message else "")
            )
            unit = " abs" if o.absolute else ""
            lines.append(
                f"| {o.model} | {KINDS[o.kind]} | {statement} | {_fmt(o.measured)} | {_fmt(o.expected)} | {_fmt(o.error)}{unit} | {_fmt(o.tolerance)} | {'pass' if o.passed else '**FAIL**'} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
