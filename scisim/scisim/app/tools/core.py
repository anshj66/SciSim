"""Building blocks shared by all tools: the tool description and result panels."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ...core.parameters import ParameterSet


def pack(array) -> dict:
    """Encode an array for the browser as base64 float32, with NaN for missing values."""
    a = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    return {"b64": base64.b64encode(a.tobytes()).decode("ascii"), "shape": list(a.shape), "dtype": "f4"}


def pack_bytes(array, low, high) -> dict:
    """Encode image frames with 8 bits per pixel between ``low`` and ``high``."""
    a = np.clip((np.asarray(array, dtype=np.float32) - low) / max(high - low, 1e-300) * 255, 0, 255)
    a = np.ascontiguousarray(np.nan_to_num(a).astype(np.uint8))
    return {
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
        "shape": list(a.shape),
        "dtype": "u1",
        "low": float(low),
        "high": float(high),
    }


def line(
    title,
    series,
    *,
    xlabel="",
    ylabel="",
    xlog=False,
    ylog=False,
    clock=False,
    note="",
    height=None,
    equal=False,
    marks=None,
    xrange=None,
    yrange=None,
) -> dict:
    """Line or point plot. ``series`` holds dicts with name, x, y and optional mode/dash."""
    out = []
    for s in series:
        out.append({**s, "x": pack(s["x"]), "y": pack(s["y"])})
    return {
        "type": "line",
        "title": title,
        "series": out,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "xlog": xlog,
        "ylog": ylog,
        "clock": clock,
        "note": note,
        "height": height,
        "equal": equal,
        "marks": marks or [],
        "xrange": xrange,
        "yrange": yrange,
    }


def heatmap(
    title,
    x,
    y,
    z,
    *,
    xlabel="",
    ylabel="",
    unit="",
    scale="sequential",
    low=None,
    high=None,
    lines=None,
    points=None,
    equal=True,
    note="",
    contours=False,
) -> dict:
    """Colour map of ``z[i, j]`` at ``(x[i], y[j])`` with optional curves and points on top."""
    z = np.asarray(z, dtype=float)
    finite = z[np.isfinite(z)]
    top = float(finite.max()) if finite.size else 1.0
    bottom = float(finite.min()) if finite.size else 0.0
    if scale == "diverging":
        m = max(abs(top if high is None else high), abs(bottom if low is None else low)) or 1.0
        low, high = -m, m
    return {
        "type": "heatmap",
        "title": title,
        "x": pack(x),
        "y": pack(y),
        "z": pack(z),
        "xlabel": xlabel,
        "ylabel": ylabel,
        "unit": unit,
        "scale": scale,
        "low": bottom if low is None else low,
        "high": top if high is None else high,
        "lines": [pack(p) for p in (lines or [])],
        "points": points or [],
        "equal": equal,
        "note": note,
        "contours": contours,
    }


def movie(title, x, y, frames, *, xlabel="", ylabel="", scale="diverging", limit=None, wall=None, note="") -> dict:
    """Animated colour map, one frame per clock tick."""
    frames = np.asarray(frames, dtype=np.float32)
    m = float(limit or np.percentile(np.abs(frames), 99.7) or 1.0)
    low, high = (-m, m) if scale == "diverging" else (0.0, m)
    return {
        "type": "movie",
        "title": title,
        "x": pack(x),
        "y": pack(y),
        "frames": pack_bytes(frames, low, high),
        "xlabel": xlabel,
        "ylabel": ylabel,
        "scale": scale,
        "wall": pack_bytes(wall, 0, 1) if wall is not None else None,
        "note": note,
    }


def moving_lines(title, x, series, *, xlabel="", ylabel="", static=None, yrange=None, note="") -> dict:
    """Curves that change with the clock. Each series has ``frames`` of shape ``(nt, nx)``."""
    out = [{**s, "frames": pack(s["frames"])} for s in series]
    if yrange is None:
        m = [np.nanmin([np.nanmin(s["frames"]) for s in series]), np.nanmax([np.nanmax(s["frames"]) for s in series])]
        pad = 0.06 * (m[1] - m[0] or 1)
        yrange = [float(m[0] - pad), float(m[1] + pad)]
    return {
        "type": "moving",
        "title": title,
        "x": pack(x),
        "series": out,
        "static": [{**s, "y": pack(s["y"])} for s in (static or [])],
        "xlabel": xlabel,
        "ylabel": ylabel,
        "yrange": yrange,
        "note": note,
    }


def table(title, columns, rows, *, note="") -> dict:
    return {
        "type": "table",
        "title": title,
        "columns": list(columns),
        "rows": [[_cell(c) for c in r] for r in rows],
        "note": note,
    }


def _cell(value):
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return number(value)
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return str(value)


def number(v, digits=5) -> str:
    """Compact number for display."""
    v = float(v)
    if np.isnan(v):
        return "-"
    if np.isinf(v):
        return "no limit" if v > 0 else "-inf"
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e6:
        return f"{v:.{digits}g}" if abs(v) < 1e5 else f"{v:,.0f}"
    m, e = f"{v:.{max(digits - 3, 1)}e}".split("e")
    return f"{m}e{int(e)}"


def metric(label, value, unit="", *, good=None, note="") -> dict:
    """One number in the summary strip. ``good`` marks a check as passed or failed."""
    text = value if isinstance(value, str) else _cell(value)
    return {"label": label, "value": text, "unit": unit, "good": good, "note": note}


def result(panels, *, metrics=(), clock=None, clock_unit="", notes=(), trust=None, status="completed") -> dict:
    """Payload of a run. ``clock`` holds the time of every animation frame."""
    return {
        "panels": list(panels),
        "metrics": list(metrics),
        "notes": list(notes),
        "status": status,
        "trust": trust,
        "clock": None if clock is None else pack(clock),
        "clock_unit": clock_unit,
    }


@dataclass
class Tool:
    """One entry of the explorer."""

    id: str
    lab: str
    title: str
    summary: str
    run: Callable
    params: tuple = ()
    equations: tuple = ()
    derivation: str = ""
    assumptions: tuple = ()
    limits: tuple = ()
    references: tuple = ()
    regime: str = ""
    presets: dict = field(default_factory=dict)
    auto: bool = True  # quick enough to run as soon as it is opened
    ode: dict | None = None

    def execute(self, request: dict, progress=None) -> dict:
        values = ParameterSet.build(self.params, request.get("params"))
        return self.run(values, request, progress or (lambda *a, **k: None))

    headline: int = 2  # how many of the equations stand at the top of the page

    def describe(self) -> dict:
        return {
            "id": self.id,
            "lab": self.lab,
            "title": self.title,
            "summary": self.summary,
            "params": [p.to_dict() for p in self.params],
            "equations": list(self.equations),
            "derivation": self.derivation,
            "assumptions": list(self.assumptions),
            "limits": list(self.limits),
            "references": list(self.references),
            "regime": self.regime,
            "presets": self.presets,
            "auto": self.auto,
            "ode": self.ode,
            "headline": self.headline,
        }
