"""Checks that apply to every ODE model: units and compiled kernels."""

import numpy as np

from ..catalog import SYSTEMS
from ..core.system import check_dimensions
from .registry import check


def _register(sid, cls):
    def dimensions():
        bad = [c for c in check_dimensions(cls()) if not c.ok]
        if bad:
            raise ValueError("; ".join(f"{c.item}: expected {c.expected}, found {c.found}" for c in bad))
        return 0.0, 0.0

    dimensions.__name__ = f"units_{sid.replace('-', '_')}"
    check(
        "engine",
        cls.title,
        "dimensions",
        "Every term of the equations and every invariant has consistent units",
        0.0,
        absolute=True,
    )(dimensions)


for _sid, _cls in SYSTEMS.items():
    _register(_sid, _cls)


@check("engine", "All models", "cross-check", "Compiled and NumPy right-hand sides agree for random states", 1e-13)
def kernels():
    rng, worst = np.random.default_rng(1), 0.0
    for cls in SYSTEMS.values():
        s = cls()
        for _ in range(5):
            y = s.space.default() * (1 + 0.1 * rng.normal(size=s.n)) + 0.05 * rng.normal(size=s.n)
            out = np.empty(s.n)
            s.kernel(0.7, y, s.kernel_params(), out)
            f = s.rhs(0.7, y)
            worst = max(worst, float(np.max(np.abs(out - f)) / np.max(np.abs(f))))
    return worst, 0.0


@check("engine", "All models", "cross-check", "Complex-step Jacobians agree with central differences", 2e-6)
def jacobians():
    worst = 0.0
    for cls in SYSTEMS.values():
        s = cls()
        y = s.space.default() + 0.01
        J = s.jacobian(0.3, y)
        num = np.empty_like(J)
        for k in range(s.n):
            h = 1e-5 * max(1.0, abs(y[k]))
            e = np.zeros(s.n)
            e[k] = h
            num[:, k] = (s.rhs(0.3, y + e) - s.rhs(0.3, y - e)) / (2 * h)
        worst = max(worst, float(np.max(np.abs(J - num)) / np.max(np.abs(J))))
    return worst, 0.0
