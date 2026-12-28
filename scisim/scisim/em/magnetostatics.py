"""Magnetic fields of steady currents by the Biot-Savart law (SI units)."""

from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

from ..constants import mu0

EQUATIONS = (
    r"\mathbf B(\mathbf r)=\frac{\mu_0 I}{4\pi}\oint\frac{d\boldsymbol\ell\times(\mathbf r-\mathbf r')}{|\mathbf r-\mathbf r'|^3}",
    r"\mathbf B_{\rm seg}=\frac{\mu_0 I}{4\pi}\,\frac{(R_1+R_2)\;\mathbf R_1\times\mathbf R_2}{R_1R_2\,(R_1R_2+\mathbf R_1\cdot\mathbf R_2)}",
)
ASSUMPTIONS = (
    "Steady currents in thin wires, vacuum",
    "Curved wires are polygons; each straight piece is integrated exactly",
    "No magnetic materials, no induction",
)


def polyline_field(path, current, points) -> np.ndarray:
    """Field in tesla of a current along a polyline ``(n, 3)`` at points ``(..., 3)``."""
    path, points = np.asarray(path, dtype=float), np.asarray(points, dtype=float)
    B = np.zeros(points.shape)
    for a, b in zip(path[:-1], path[1:]):
        R1, R2 = points - a, points - b
        r1, r2 = np.sqrt((R1**2).sum(-1)), np.sqrt((R2**2).sum(-1))
        denominator = r1 * r2 * (r1 * r2 + (R1 * R2).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(denominator > 1e-14 * (r1 * r2) ** 2, (r1 + r2) / denominator, 0.0)
        B += factor[..., None] * np.cross(R1, R2)
    return mu0 * current / (4 * np.pi) * B


def straight_wire(length, axis="z"):
    d = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]
    return np.array([[-length / 2 * c for c in d], [length / 2 * c for c in d]])


def loop(radius, z=0.0, n=120) -> np.ndarray:
    """Closed polygon in the plane ``z``, with the same enclosed area as the circle."""
    a = 2 * np.pi * np.arange(n + 1) / n
    r = radius * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n + 1, z)], axis=1)


def solenoid(radius, length, turns) -> list:
    """Stack of ``turns`` loops along z."""
    return [loop(radius, z) for z in (np.arange(turns) - (turns - 1) / 2) * length / turns]


def coils_field(coils, current, points) -> np.ndarray:
    return sum(polyline_field(c, current, points) for c in coils)


# -- analytic results used for validation --------------------------------------------------------


def wire_field(current, distance, length=np.inf):
    """Azimuthal field beside the middle of a straight wire."""
    factor = 1.0 if np.isinf(length) else (length / 2) / np.sqrt((length / 2) ** 2 + distance**2)
    return mu0 * current / (2 * np.pi * distance) * factor


def loop_axis_field(current, radius, z):
    return mu0 * current * radius**2 / (2 * (radius**2 + z**2) ** 1.5)


def loop_field_exact(current, radius, rho, z):
    """Radial and axial field of a circular loop anywhere, with complete elliptic integrals."""
    a2, b2 = radius**2 + rho**2 + z**2 - 2 * radius * rho, radius**2 + rho**2 + z**2 + 2 * radius * rho
    k2, beta = 1 - a2 / b2, np.sqrt(b2)
    C, E, K = mu0 * current / np.pi, ellipe(k2), ellipk(k2)
    Bz = C / (2 * a2 * beta) * ((radius**2 - rho**2 - z**2) * E + a2 * K)
    Br = C * z / (2 * a2 * beta * rho) * ((radius**2 + rho**2 + z**2) * E - a2 * K)
    return Br, Bz


def solenoid_axis_field(current, radius, length, turns, z):
    """On-axis field of a finite solenoid treated as a current sheet."""
    a, b = z + length / 2, z - length / 2
    return mu0 * turns / length * current / 2 * (a / np.hypot(a, radius) - b / np.hypot(b, radius))


def helmholtz_centre_field(current, radius, turns=1):
    return (4 / 5) ** 1.5 * mu0 * turns * current / radius


def circulation(coils, current, centre, radius, normal="y", n=400) -> float:
    """Line integral of B round a circle; Ampere's law says it is mu0 times the current through it."""
    a = 2 * np.pi * np.arange(n) / n
    e1, e2 = {"y": ([0, 0, 1], [1, 0, 0]), "z": ([1, 0, 0], [0, 1, 0]), "x": ([0, 1, 0], [0, 0, 1])}[normal]
    e1, e2 = np.array(e1, float), np.array(e2, float)
    pts = np.asarray(centre) + radius * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    tangent = -np.sin(a)[:, None] * e1 + np.cos(a)[:, None] * e2
    return float((coils_field(coils, current, pts) * tangent).sum() * radius * 2 * np.pi / n)


def configuration(name, current=10.0, radius=0.05, length=0.2, turns=12):
    """Named coil sets for the explorer: ``(coils, description)``."""
    if name == "wire":
        return [straight_wire(40 * radius, "y")], "Long straight wire along y, seen in cross-section"
    if name == "two-wires":
        w = straight_wire(40 * radius, "y")
        return [w + [radius, 0, 0], (w + [-radius, 0, 0])[::-1]], "Two long wires with opposite currents"
    if name == "loop":
        return [loop(radius)], "Circular loop, cut through its axis"
    if name == "helmholtz":
        return [loop(radius, -radius / 2), loop(radius, radius / 2)], "Helmholtz pair: two loops one radius apart"
    if name == "solenoid":
        return solenoid(radius, length, turns), f"Solenoid of {turns} turns"
    raise ValueError(f"unknown configuration {name!r}")
