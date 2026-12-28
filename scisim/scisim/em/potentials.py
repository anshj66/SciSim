"""Electrostatic potentials between conductors: finite differences and finite elements."""

from __future__ import annotations

import numpy as np

from ..constants import eps0
from ..solvers.fd import PoissonProblem2D, gradient
from ..solvers.fem import FEM2D, annulus_mesh

EQUATIONS = (
    r"-\nabla^2\phi=\rho/\varepsilon_0,\qquad \mathbf E=-\nabla\phi",
    r"\frac{4\phi_{ij}-\phi_{i+1,j}-\phi_{i-1,j}-\phi_{i,j+1}-\phi_{i,j-1}}{h^2}=\frac{\rho_{ij}}{\varepsilon_0}",
)
ASSUMPTIONS = (
    "Two-dimensional: everything extends uniformly along z",
    "Perfect conductors at fixed potential",
    "Linear, uniform dielectric (vacuum)",
)


def conductor_box(shape="plates", nx=121, ny=121, V=100.0, size=0.1, gap=0.3, outer="grounded", charge=0.0):
    """Electrodes inside a square box of side ``size`` metres.

    ``shape`` is ``plates``, ``wire`` (one round conductor), ``edge`` (a thin vertical
    plate ending in mid-air) or ``top`` (box with its top side at V). ``outer`` is
    ``grounded`` or ``insulated`` (zero normal field). Returns the solved problem.
    """
    x, y = np.linspace(0, size, nx), np.linspace(0, size, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    mask, value = np.zeros((nx, ny), dtype=bool), np.zeros((nx, ny))
    side = ("dirichlet", 0.0) if outer == "grounded" else ("neumann", 0.0)
    sides = {s: side for s in ("left", "right", "bottom", "top")}
    if shape == "plates":
        i0, i1 = int(0.2 * nx), int(0.8 * nx)
        half = max(1, int(round(gap * ny / 2)))
        for j, v in ((ny // 2 - half, -V / 2), (ny // 2 + half, V / 2)):
            mask[i0 : i1 + 1, j], value[i0 : i1 + 1, j] = True, v
    elif shape == "wire":
        inside = np.hypot(X - size / 2, Y - size / 2) <= gap * size / 2
        mask |= inside
        value[inside] = V
    elif shape == "edge":
        mask[nx // 2, : int((1 - gap) * ny)] = True
        value[nx // 2, : int((1 - gap) * ny)] = V
    elif shape == "top":
        sides["top"] = ("dirichlet", V)
        for s in ("left", "right", "bottom"):
            sides[s] = ("dirichlet", 0.0)
    else:
        raise ValueError(f"unknown electrode shape {shape!r}")
    if shape != "top" and outer != "grounded" and shape == "wire":
        sides["left"] = sides["right"] = ("dirichlet", 0.0)
    source = np.zeros((nx, ny))
    if charge:
        r2 = (X - 0.25 * size) ** 2 + (Y - 0.25 * size) ** 2
        w = 0.05 * size
        source = charge / eps0 * np.exp(-r2 / (2 * w * w)) / (2 * np.pi * w * w)
    problem = PoissonProblem2D(nx, ny, size, size, sides, source, mask, value)
    phi = problem.solve()
    dx, dy = gradient(phi, problem.hx, problem.hy)
    return problem, phi, -dx, -dy


def square_series(x, y, V=1.0, terms=60):
    """Fourier series for a unit square with three grounded sides and the top at V."""
    out = np.zeros(np.broadcast(x, y).shape)
    for k in range(terms):
        n = 2 * k + 1
        # sinh ratio written with decaying exponentials so that large n does not overflow
        ratio = (np.exp(n * np.pi * (y - 1)) - np.exp(-n * np.pi * (y + 1))) / (1 - np.exp(-2 * n * np.pi))
        out += 4 * V / (n * np.pi) * np.sin(n * np.pi * x) * ratio
    return out


def coaxial_capacitance(r_in, r_out, n_r=24, n_phi=96):
    """Capacitance per metre of a coaxial line from the finite-element field energy.

    Returns ``(numerical, exact)`` in F/m. The exact value is 2 pi eps0 / ln(r_out/r_in).
    The numerical energy can only exceed the exact one (Dirichlet's principle), up to the
    polygonal approximation of the circles.
    """
    fem = FEM2D(annulus_mesh(r_in, r_out, n_r, n_phi))
    u = fem.solve(0.0, {"inner": 1.0, "outer": 0.0})
    return 2 * eps0 * fem.energy(u), 2 * np.pi * eps0 / np.log(r_out / r_in)
