"""Potential energy functions and their exact spectra where these are known."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..core.expr import compile_expression


def box(x, left, right):
    """Indicator of ``left < x < right``, averaged over each cell of a uniform grid.

    Averaging makes a sharp edge second-order accurate wherever it falls between grid
    points. For anything that is not a one-dimensional grid the plain indicator is used.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2:
        return ((x > left) & (x < right)).astype(float)
    h = x[1] - x[0]
    return np.clip((np.minimum(x + h / 2, right) - np.maximum(x - h / 2, left)) / h, 0.0, 1.0)


def infinite_well(x, L=1.0):
    """Zero inside; the walls are the ends of the grid, where psi = 0."""
    return np.zeros_like(x)


def infinite_well_energies(n, L=1.0, hbar=1.0, m=1.0):
    k = np.arange(1, n + 1)
    return (k * np.pi * hbar / L) ** 2 / (2 * m)


def finite_well(x, V0=20.0, a=2.0):
    """Depth V0 and width a, centred at zero; V = 0 inside and V0 outside."""
    return V0 * (1.0 - box(x, -a / 2, a / 2))


def finite_well_energies(V0=20.0, a=2.0, hbar=1.0, m=1.0):
    """All bound-state energies, from the matching conditions z tan z = u and -z cot z = u."""
    z0 = a / 2 * np.sqrt(2 * m * V0) / hbar
    out, k = [], 0
    while k * np.pi / 2 < z0:
        lo, hi = k * np.pi / 2, min((k + 1) * np.pi / 2, z0)

        def f(z, k=k):  # multiplied out so that there is no pole inside the bracket
            u = np.sqrt(max(z0 * z0 - z * z, 0.0))
            return z * np.sin(z) - u * np.cos(z) if k % 2 == 0 else z * np.cos(z) + u * np.sin(z)

        eps = 1e-12 * max(1.0, z0)
        z = brentq(f, lo + eps, hi, xtol=1e-15, rtol=1e-15)
        out.append((hbar * 2 * z / a) ** 2 / (2 * m))
        k += 1
    return np.array(out)


def harmonic(x, omega=1.0, m=1.0):
    return 0.5 * m * omega**2 * x**2


def harmonic_energies(n, omega=1.0, hbar=1.0):
    return hbar * omega * (np.arange(n) + 0.5)


def double_well(x, V0=8.0, a=2.0):
    """Two minima at x = +-a separated by a barrier of height V0."""
    return V0 * ((x / a) ** 2 - 1) ** 2


def morse(x, D=12.0, alpha=0.6):
    return D * (1 - np.exp(-alpha * x)) ** 2


def morse_energies(D=12.0, alpha=0.6, hbar=1.0, m=1.0):
    w = alpha * np.sqrt(2 * D / m)
    n = np.arange(int(np.sqrt(2 * m * D) / (alpha * hbar) - 0.5) + 1)
    return hbar * w * (n + 0.5) - (hbar * w * (n + 0.5)) ** 2 / (4 * D)


def barrier(x, V0=10.0, a=1.0, centre=0.0):
    return V0 * box(x, centre - a / 2, centre + a / 2)


def step(x, V0=10.0, centre=0.0):
    return V0 * box(x, centre, np.inf)


def double_barrier(x, V0=10.0, a=0.4, gap=2.0):
    return barrier(x, V0, a, -(gap + a) / 2) + barrier(x, V0, a, (gap + a) / 2)


def custom(x, formula):
    """Potential from a typed formula in x."""
    V = np.broadcast_to(np.asarray(compile_expression(formula)(x=x), dtype=float), x.shape).copy()
    if not np.isfinite(V).all():
        raise ValueError("the potential must be finite everywhere on the grid")
    return V
