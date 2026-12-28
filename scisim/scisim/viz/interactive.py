"""Standalone interactive figures with Plotly, for notebooks and shareable HTML files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .style import COLORS


def _layout(fig, title, **kwargs):
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0, "font": {"size": 16}},
        colorway=list(COLORS),
        margin={"l": 60, "r": 20, "t": 60, "b": 50},
        **kwargs,
    )
    return fig


def time_series(result, names=None):
    """Every state variable against time."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for name in names or result.names[:8]:
        i = result.names.index(name)
        fig.add_scatter(x=result.t, y=result.y[i], name=f"{name} [{result.units[i]}]", mode="lines")
    return _layout(fig, f"{result.system_id}: time series ({result.solver_id})", xaxis_title=f"t [{result.time_unit}]")


def phase_portrait(result, a, b):
    import plotly.graph_objects as go

    i, j = result.names.index(a), result.names.index(b)
    fig = go.Figure(go.Scattergl(x=result.y[i], y=result.y[j], mode="lines", line={"width": 1.2}))
    return _layout(
        fig,
        f"{result.system_id}: phase portrait",
        xaxis_title=f"{a} [{result.units[i]}]",
        yaxis_title=f"{b} [{result.units[j]}]",
    )


def trajectory_3d(result, names=("x", "y", "z")):
    """Three state variables in space, coloured by time."""
    import plotly.graph_objects as go

    x, y, z = (result[n] for n in names)
    fig = go.Figure(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line={"width": 2, "color": result.t, "colorscale": "Blues", "cmin": -0.3 * float(result.t[-1])},
        )
    )
    return _layout(
        fig,
        f"{result.system_id}: trajectory",
        scene={"xaxis_title": names[0], "yaxis_title": names[1], "zaxis_title": names[2]},
    )


def diagnostics(result):
    """Conservation drift and global error on a logarithmic axis."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for c in result.conservation:
        fig.add_scatter(x=result.t, y=np.maximum(np.abs(c.relative), 1e-17), name=f"{c.name} drift", mode="lines")
    if result.error is not None:
        fig.add_scatter(
            x=result.t,
            y=np.maximum(result.error.values, 1e-17),
            name=f"global error ({result.error.kind})",
            mode="lines",
            line={"dash": "dash"},
        )
    fig.update_yaxes(type="log", exponentformat="power")
    return _layout(
        fig,
        f"{result.system_id}: how far the numbers can be trusted",
        xaxis_title=f"t [{result.time_unit}]",
        yaxis_title="relative size",
    )


def overview(result) -> list:
    """The figures that suit a result: time series, phase portrait, a 3D path if there is one, and the checks."""
    from ..catalog import SYSTEMS

    system = SYSTEMS.get(result.system_id)
    figures = [time_series(result)]
    if system is not None and system.phase_pairs:
        figures.append(phase_portrait(result, *system.phase_pairs[0]))
    if {"x", "y", "z"} <= set(result.names):
        figures.append(trajectory_3d(result))
    if result.conservation or result.error is not None:
        figures.append(diagnostics(result))
    return figures


def write_html(figures, path) -> Path:
    """One self-contained page (Plotly included, no network needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figures = figures if isinstance(figures, (list, tuple)) else [figures]
    parts = [f.to_html(full_html=False, include_plotlyjs=(k == 0)) for k, f in enumerate(figures)]
    path.write_text(
        "<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>SciSim figures</title><body style='max-width:1000px;margin:auto'>"
        + "\n".join(parts)
        + "</body></html>",
        encoding="utf-8",
    )
    return path
