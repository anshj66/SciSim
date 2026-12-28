"""Finite-difference time stepping for model parabolic and hyperbolic equations."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def _tridiagonal(lower, diag, upper, n):
    ab = np.zeros((3, n))
    ab[0, 1:], ab[1], ab[2, :-1] = upper, diag, lower
    return ab


def heat(u0, dx, dt, steps, alpha=1.0, method="crank-nicolson", left=0.0, right=0.0, store=False):
    r"""Advance :math:`u_t=\alpha u_{xx}` with fixed end values.

    ``ftcs`` is explicit, first order in time and stable only for r = alpha dt/dx^2 <= 1/2.
    ``btcs`` is implicit, first order and unconditionally stable. ``crank-nicolson`` is
    implicit, second order and unconditionally stable.
    """
    u = np.array(u0, dtype=float)
    u[0], u[-1] = left, right
    r, n = alpha * dt / dx**2, u.size - 2
    theta = {"ftcs": 0.0, "btcs": 1.0, "crank-nicolson": 0.5}[method]
    out = [u.copy()] if store else None
    ab = _tridiagonal(-theta * r, 1 + 2 * theta * r, -theta * r, n)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            lap = u[2:] - 2 * u[1:-1] + u[:-2]
            b = u[1:-1] + (1 - theta) * r * lap
            if theta:
                b[0] += theta * r * left
                b[-1] += theta * r * right
                b = solve_banded((1, 1), ab, b)
            u[1:-1] = b
            if store:
                out.append(u.copy())
    return np.array(out) if store else u


def advection(u0, courant, steps, method="lax-wendroff"):
    r"""Advance :math:`u_t + c u_x = 0` on a periodic grid; ``courant`` is c dt/dx."""
    u, C = np.array(u0, dtype=float), courant
    for _ in range(steps):
        west, east = np.roll(u, 1), np.roll(u, -1)
        if method == "upwind":
            u = u - C * (u - west) if C >= 0 else u - C * (east - u)
        elif method == "lax-wendroff":
            u = u - C / 2 * (east - west) + C**2 / 2 * (east - 2 * u + west)
        elif method == "ftcs":  # unstable for every step size; kept as a warning
            u = u - C / 2 * (east - west)
        else:
            raise ValueError(f"unknown advection scheme {method!r}")
    return u


def burgers(u0, x, t_end, nu, safety=0.8):
    r"""Viscous Burgers equation :math:`u_t+(u^2/2)_x=\nu u_{xx}` with fixed end values.

    Conservative central differences and RK4 in time; the step obeys both the diffusive
    and the advective stability limits. Returns the final profile and the step count.
    """
    u, dx = np.array(u0, dtype=float), x[1] - x[0]
    limit = min(2.78 * dx**2 / (4 * nu), 2.8 * dx / max(np.max(np.abs(u)), 1e-12))
    steps = max(1, int(np.ceil(t_end / (safety * limit))))
    dt = t_end / steps

    def f(v):
        out = np.zeros_like(v)
        out[1:-1] = -(v[2:] ** 2 - v[:-2] ** 2) / (4 * dx) + nu * (v[2:] - 2 * v[1:-1] + v[:-2]) / dx**2
        return out

    for _ in range(steps):
        k1 = f(u)
        k2 = f(u + dt / 2 * k1)
        k3 = f(u + dt / 2 * k2)
        k4 = f(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u, steps


def burgers_exact(x, t, nu, nodes=120):
    r"""Cole-Hopf solution for :math:`u(x,0)=-\sin\pi x`, by Gauss-Hermite quadrature."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if t <= 0:
        return -np.sin(np.pi * x)
    z, w = np.polynomial.hermite.hermgauss(nodes)
    eta = np.sqrt(4 * nu * t) * z
    s = x[:, None] - eta[None, :]
    exponent = -np.cos(np.pi * s) / (2 * np.pi * nu)
    weight = w * np.exp(exponent - exponent.max(axis=1, keepdims=True))
    return -(weight * np.sin(np.pi * s)).sum(axis=1) / weight.sum(axis=1)
