"""Reproducible investigations that measure, rather than assume, an answer."""

from __future__ import annotations

import importlib

STUDIES = ("a", "b", "c")


def get_study(name: str):
    """Module of study ``a``, ``b`` or ``c`` (loaded on demand)."""
    name = name.lower()
    if name not in STUDIES:
        raise ValueError(f"unknown study {name!r}; choose from {', '.join(STUDIES)}")
    return importlib.import_module(f".study_{name}", __name__)
