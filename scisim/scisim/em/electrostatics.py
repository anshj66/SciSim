"""Electric fields and potentials of static charge distributions (SI units)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import eps0, k_e

EQUATIONS = (
    r"\mathbf E(\mathbf r)=\frac{1}{4\pi\varepsilon_0}\sum_i q_i\frac{\mathbf r-\mathbf r_i}{|\mathbf r-\mathbf r_i|^3}",
    r"\phi(\mathbf r)=\frac{1}{4\pi\varepsilon_0}\sum_i\frac{q_i}{|\mathbf r-\mathbf r_i|},\qquad \mathbf E=-\nabla\phi",
)
ASSUMPTIONS = (
    "Static charges in vacuum, no magnetic or radiative effects",
    "Continuous distributions are replaced by many point charges (quadrature)",
    "The map is a plane through three-dimensional space",
)


@dataclass
class Charges:
    """Point charges ``q`` (coulomb) at positions ``r`` (metre), shape ``(N, 3)``."""

    q: np.ndarray
    r: np.ndarray

    def __post_init__(self):
        self.q = np.atleast_1d(np.asarray(self.q, dtype=float))
        self.r = np.atleast_2d(np.asarray(self.r, dtype=float))
        if self.r.shape != (self.q.size, 3):
            raise ValueError("positions must have shape (N, 3), one row per charge")

    def __add__(self, other):
        return Charges(np.concatenate([self.q, other.q]), np.concatenate([self.r, other.r]))

    @property
    def total(self) -> float:
        return float(self.q.sum())

    @property
    def dipole(self) -> np.ndarray:
        return self.q @ self.r

    def potential(self, points) -> np.ndarray:
        """Potential in volts at points of shape ``(..., 3)``."""
        points = np.asarray(points, dtype=float)
        out = np.zeros(points.shape[:-1])
        for q, r in zip(self.q, self.r):
            out += q / np.sqrt(((points - r) ** 2).sum(axis=-1))
        return k_e * out

    def field(self, points) -> np.ndarray:
        """Electric field in V/m at points of shape ``(..., 3)``."""
        points = np.asarray(points, dtype=float)
        out = np.zeros(points.shape)
        for q, r in zip(self.q, self.r):
            d = points - r
            r2 = (d * d).sum(axis=-1, keepdims=True)
            out += q * d / (r2 * np.sqrt(r2))
        return k_e * out


def point(q, position) -> Charges:
    return Charges([q], [position])


def dipole(q, separation) -> Charges:
    return Charges([q, -q], [[separation / 2, 0, 0], [-separation / 2, 0, 0]])


def quadrupole(q, separation) -> Charges:
    a = separation / 2
    return Charges([q, -q, q, -q], [[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0]])


def line(Q, length, n=200) -> Charges:
    """Uniform line along x, by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(n)
    return Charges(Q * w / 2, np.stack([x * length / 2, 0 * x, 0 * x], axis=1))


def ring(Q, radius, n=200) -> Charges:
    """Uniform ring in the plane z = 0."""
    a = 2 * np.pi * np.arange(n) / n
    return Charges(np.full(n, Q / n), radius * np.stack([np.cos(a), np.sin(a), 0 * a], axis=1))


def disk(Q, radius, n_r=40, n_phi=80) -> Charges:
    """Uniform disk in the plane z = 0 (Gauss-Legendre in r, trapezoid in angle)."""
    x, w = np.polynomial.legendre.leggauss(n_r)
    r, wr = radius * (x + 1) / 2, w * radius / 2
    a = 2 * np.pi * np.arange(n_phi) / n_phi
    q = np.repeat(Q / (np.pi * radius**2) * r * wr * 2 * np.pi / n_phi, n_phi)
    R, A = np.repeat(r, n_phi), np.tile(a, n_r)
    return Charges(q, np.stack([R * np.cos(A), R * np.sin(A), 0 * A], axis=1))


# -- analytic results used for validation ---------------------------------------------------


def ring_axis_field(Q, radius, z):
    return k_e * Q * z / (z**2 + radius**2) ** 1.5


def disk_axis_field(Q, radius, z):
    sigma = Q / (np.pi * radius**2)
    return sigma / (2 * eps0) * (np.sign(z) - z / np.sqrt(z**2 + radius**2))


def line_bisector_field(Q, length, d):
    """Field at distance ``d`` from the centre of a line, perpendicular to it."""
    return k_e * Q / (d * np.sqrt(d**2 + (length / 2) ** 2))


def flux_through_sphere(charges: Charges, centre, radius, n=40) -> float:
    """Flux of E through a sphere; Gauss's law says it equals (enclosed charge)/eps0."""
    mu, w = np.polynomial.legendre.leggauss(n)
    phi = 2 * np.pi * np.arange(2 * n) / (2 * n)
    s = np.sqrt(1 - mu**2)
    normal = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(mu, np.ones_like(phi))], axis=-1)
    E = charges.field(np.asarray(centre) + radius * normal)
    return float(((E * normal).sum(axis=-1) * w[:, None]).sum() * radius**2 * np.pi / n)


def field_lines(charges: Charges, extent, per_charge=16, step=None, max_steps=1500):
    """Field lines in the plane z = 0, traced with RK4 along the unit field direction.

    Lines start on small circles around the charges of the majority sign, with a count
    proportional to each charge. Returns a list of ``(n, 2)`` arrays.
    """
    step = step or extent / 250
    sign = 1.0 if charges.q[charges.q > 0].sum() >= -charges.q[charges.q < 0].sum() else -1.0
    q_max = np.max(np.abs(charges.q))
    seeds = []
    for q, r in zip(charges.q, charges.r):
        if q * sign > 0:
            count = max(2, int(round(per_charge * abs(q) / q_max)))
            a = 2 * np.pi * (np.arange(count) + 0.5) / count
            seeds.append(r[:2] + 2.5 * step * np.stack([np.cos(a), np.sin(a)], axis=1))
    pos = np.concatenate(seeds)
    alive = np.ones(len(pos), dtype=bool)
    history = [pos.copy()]

    def direction(p):
        E = charges.field(np.concatenate([p, np.zeros((len(p), 1))], axis=1))[:, :2]
        return sign * E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-300)

    for _ in range(max_steps):
        p = pos[alive]
        k1 = direction(p)
        k2 = direction(p + step / 2 * k1)
        k3 = direction(p + step / 2 * k2)
        k4 = direction(p + step * k3)
        new = p + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        pos = pos.copy()
        pos[alive] = new
        near = np.min(np.linalg.norm(pos[:, None, :] - charges.r[None, :, :2], axis=2), axis=1) < 1.5 * step
        outside = np.max(np.abs(pos), axis=1) > 1.6 * extent
        frame = np.where(alive[:, None], pos, np.nan)
        history.append(frame)
        alive &= ~(near | outside)
        if not alive.any():
            break
    paths = np.stack(history, axis=1)
    return [p[np.isfinite(p[:, 0])] for p in paths]
