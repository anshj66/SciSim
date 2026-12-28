r"""Time-independent Schrödinger equation, :math:`-\frac{\hbar^2}{2m}\psi''+V\psi=E\psi`.

Four independent discretisations are provided so that they can check one another:
three-point and five-point finite differences, linear finite elements, and Numerov
shooting with node counting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig_banded, eigh_tridiagonal
from scipy.sparse.linalg import eigsh

from ..core.accel import jit
from ..solvers.fd import diff_matrix
from ..solvers.fem import FEM1D

EQUATIONS = (
    r"-\frac{\hbar^2}{2m}\frac{d^2\psi}{dx^2}+V(x)\,\psi=E\,\psi,\qquad \int|\psi|^2dx=1",
    r"-\frac{\hbar^2}{2m}\frac{\psi_{i+1}-2\psi_i+\psi_{i-1}}{h^2}+V_i\psi_i=E\psi_i",
)
ASSUMPTIONS = (
    "One particle in one dimension, non-relativistic, no spin",
    "The grid ends are impenetrable walls (psi = 0): bound states must decay before reaching them",
    "Natural units with hbar = m = 1 unless stated",
)
METHODS = {
    "fd2": "Finite differences, 3-point (order 2)",
    "fd4": "Finite differences, 5-point (order 4)",
    "fem": "Finite elements, linear (order 2, energies from above)",
    "numerov": "Numerov shooting (order 4)",
}


@dataclass
class Eigenstates:
    """Lowest eigenpairs. ``psi`` has shape ``(states, len(x))`` and is normalised."""

    x: np.ndarray
    V: np.ndarray
    E: np.ndarray
    psi: np.ndarray
    method: str
    hbar: float
    m: float

    @property
    def dx(self):
        return self.x[1] - self.x[0]

    @property
    def density(self):
        return self.psi**2

    def overlaps(self) -> np.ndarray:
        """Gram matrix of the states; the identity for an orthonormal set."""
        return self.psi @ self.psi.T * self.dx

    def checks(self) -> dict:
        S = self.overlaps()
        return {
            "normalisation error": float(np.max(np.abs(np.diag(S) - 1))),
            "largest overlap": float(np.max(np.abs(S - np.diag(np.diag(S))))) if len(S) > 1 else 0.0,
            "equation residual": float(np.max(self.residuals())),
            "largest value at the walls": float(np.max(np.abs(self.psi[:, [1, -2]])) / np.max(np.abs(self.psi))),
        }

    def residuals(self) -> np.ndarray:
        """Norm of H psi - E psi with the five-point stencil, relative to the energy scale."""
        out = []
        kin = self.hbar**2 / (2 * self.m)
        for E, p in zip(self.E, self.psi):
            d2 = (-p[4:] + 16 * p[3:-1] - 30 * p[2:-2] + 16 * p[1:-3] - p[:-4]) / (12 * self.dx**2)
            r = -kin * d2 + (self.V[2:-2] - E) * p[2:-2]
            out.append(np.sqrt((r**2).sum() * self.dx) / max(abs(E - self.V.min()), 1e-12))
        return np.array(out)

    def expectation(self, values) -> np.ndarray:
        return (self.density * values).sum(axis=1) * self.dx

    def uncertainty(self) -> np.ndarray:
        """Product of position and momentum spreads; at least hbar/2."""
        x1, x2 = self.expectation(self.x), self.expectation(self.x**2)
        lap = diff_matrix(self.x.size - 2, self.dx, 2, 4)
        inner = self.psi[:, 1:-1]
        p2 = -(self.hbar**2) * (inner * (lap @ inner.T).T).sum(axis=1) * self.dx
        return np.sqrt(np.maximum(x2 - x1**2, 0) * p2)


@jit
def _numerov_nodes(E, V, h, factor):
    """Sign changes of the solution started at the left wall = number of levels below E."""
    n = V.size
    a = h * h / 12 * factor
    f_prev, f = 1 + a * (E - V[0]), 1 + a * (E - V[1])
    y_prev, y, nodes = 0.0, 1e-10, 0
    for i in range(1, n - 1):
        f_next = 1 + a * (E - V[i + 1])
        y_next = ((12 - 10 * f) * y - f_prev * y_prev) / f_next
        if y_next * y < 0 or (y_next == 0 and y != 0):
            nodes += 1
        if abs(y_next) > 1e120:
            y_next, y = y_next * 1e-120, y * 1e-120
        y_prev, y, f_prev, f = y, y_next, f, f_next
    return nodes


@jit
def _numerov_state(E, V, h, factor, match):
    """Join the left and right Numerov solutions at index ``match``."""
    n = V.size
    a = h * h / 12 * factor
    psi = np.zeros(n)
    psi[1] = 1e-10
    for i in range(1, match):
        f0, f1, f2 = 1 + a * (E - V[i - 1]), 1 + a * (E - V[i]), 1 + a * (E - V[i + 1])
        psi[i + 1] = ((12 - 10 * f1) * psi[i] - f0 * psi[i - 1]) / f2
        if abs(psi[i + 1]) > 1e120:
            for j in range(i + 2):
                psi[j] *= 1e-120
    left = psi[match]
    right = np.zeros(n)
    right[n - 2] = 1e-10
    for i in range(n - 2, match, -1):
        f0, f1, f2 = 1 + a * (E - V[i + 1]), 1 + a * (E - V[i]), 1 + a * (E - V[i - 1])
        right[i - 1] = ((12 - 10 * f1) * right[i] - f0 * right[i + 1]) / f2
        if abs(right[i - 1]) > 1e120:
            for j in range(i - 1, n):
                right[j] *= 1e-120
    scale = left / right[match]
    for i in range(match + 1, n):
        psi[i] = right[i] * scale
    return psi


def _numerov(V, h, states, hbar, m):
    factor = 2 * m / hbar**2
    low = float(V.min())
    high = max(float(V.max()), low) + (states + 1) ** 2 * (np.pi * hbar) ** 2 / (2 * m * (h * (V.size - 1)) ** 2) + 1.0
    energies, waves = [], []
    for k in range(states):
        a, b = low, high
        while _numerov_nodes(b, V, h, factor) <= k:
            b += high - low
        for _ in range(200):
            mid = 0.5 * (a + b)
            if mid == a or mid == b:
                break
            if _numerov_nodes(mid, V, h, factor) > k:
                b = mid
            else:
                a = mid
        E = 0.5 * (a + b)
        # match where the particle is classically allowed, close to an extremum of psi
        allowed = np.nonzero(V[2:-2] < E)[0] + 2
        guess = _numerov_state(E, V, h, factor, int(allowed[len(allowed) // 2]))
        inner = allowed[np.argmax(np.abs(guess[allowed]))]
        energies.append(E)
        waves.append(_numerov_state(E, V, h, factor, int(np.clip(inner, 2, V.size - 3))))
    return np.array(energies), np.array(waves)


def solve_tise(V, x_min, x_max, n=1001, states=6, method="fd2", hbar=1.0, m=1.0) -> Eigenstates:
    """Lowest ``states`` eigenpairs between hard walls at ``x_min`` and ``x_max``.

    ``V`` is a function of position or an array of ``n`` values.
    """
    if n < 5 or states < 1 or states > n - 4:
        raise ValueError("need at least 5 grid points and fewer states than points")
    x = np.linspace(x_min, x_max, n)
    h = x[1] - x[0]
    pot = np.broadcast_to(np.asarray(V(x) if callable(V) else V, dtype=float), x.shape).copy()
    if not np.isfinite(pot).all():
        raise ValueError("the potential must be finite on the grid; use the walls for infinite barriers")
    kin = hbar**2 / (2 * m)
    inside = pot[1:-1]
    N = n - 2
    psi = np.zeros((states, n))
    if method == "fd2":
        E, vec = eigh_tridiagonal(
            2 * kin / h**2 + inside, np.full(N - 1, -kin / h**2), select="i", select_range=(0, states - 1)
        )
        psi[:, 1:-1] = vec.T
    elif method == "fd4":
        band = np.zeros((3, N))
        band[2] = 30 / 12 * kin / h**2 + inside
        band[2, [0, -1]] -= kin / (12 * h**2)  # odd mirror image at the walls
        band[1, 1:] = -16 / 12 * kin / h**2
        band[0, 2:] = 1 / 12 * kin / h**2
        E, vec = eig_banded(band, select="i", select_range=(0, states - 1))
        psi[:, 1:-1] = vec.T
    elif method == "fem":
        fem = FEM1D(x_min, x_max, n - 1)
        potential = (lambda s: np.asarray(V(s), dtype=float)) if callable(V) else (lambda s: np.interp(s, x, pot))
        A = (kin * fem.stiffness() + fem.mass(potential))[1:-1, 1:-1].tocsc()
        M = fem.mass()[1:-1, 1:-1].tocsc()
        shift = float(pot.min()) - 1e-3 * max(1.0, abs(float(pot.min())))
        E, vec = eigsh(A, k=states, M=M, sigma=shift, which="LM", v0=np.ones(N))
        order = np.argsort(E)
        E, psi[:, 1:-1] = E[order], vec[:, order].T
    elif method == "numerov":
        E, psi = _numerov(pot, h, states, hbar, m)
    else:
        raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")
    psi /= np.sqrt((psi**2).sum(axis=1, keepdims=True) * h)
    first = np.argmax(np.abs(psi) > 0.05 * np.abs(psi).max(axis=1, keepdims=True), axis=1)
    psi *= np.sign(psi[np.arange(states), first])[:, None]  # sign convention: starts positive
    return Eigenstates(x, pot, np.asarray(E), psi, method, hbar, m)
