"""The explorer's tools, grouped by laboratory."""

from __future__ import annotations

from . import fields, learning, nonlinear, numerics, ode, quantum, relativity

LABS = (
    ("mechanics", "Classical mechanics"),
    ("nonlinear", "Nonlinear dynamics"),
    ("electromagnetism", "Electromagnetism and waves"),
    ("quantum", "Quantum mechanics"),
    ("relativity", "Relativity and astrophysics"),
    ("machine learning", "Machine learning"),
    ("numerics", "Numerical methods"),
    ("research", "Research studies"),
)

_TOOLS: dict = {}


def all_tools() -> dict:
    """Tools by id, in display order (built once)."""
    if not _TOOLS:
        found = [t for m in (ode, nonlinear, fields, quantum, relativity, learning, numerics) for t in m.tools()]
        order = [k for k, _ in LABS]
        for t in sorted(found, key=lambda t: order.index(t.lab)):
            if t.id in _TOOLS:
                raise RuntimeError(f"duplicate tool id {t.id}")
            _TOOLS[t.id] = t
    return _TOOLS
