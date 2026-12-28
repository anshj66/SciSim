"""Linear stability of equilibria and periodic orbits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..solvers import fast
from .lyapunov import _tangent_numpy


@dataclass
class EquilibriumReport:
    name: str
    state: np.ndarray
    residual: float
    eigenvalues: np.ndarray
    kind: str
    stable: bool | None  # None: neutral, decided by nonlinear terms


def classify(eigenvalues, tol=1e-7) -> tuple[str, bool | None]:
    """Name an equilibrium of a flow from its Jacobian eigenvalues."""
    w = np.asarray(eigenvalues)
    scale = max(1.0, float(np.max(np.abs(w))))
    re, im = w.real / scale, w.imag / scale
    grow, decay = np.sum(re > tol), np.sum(re < -tol)
    spiral = bool(np.any(np.abs(im[np.abs(re) > tol]) > tol))
    if grow == 0 and decay == 0:
        return ("centre", None) if np.any(np.abs(im) > tol) else ("degenerate", None)
    if grow and decay:
        return ("saddle-focus" if spiral else "saddle"), False
    if grow:
        return ("unstable focus" if spiral else "unstable node"), False
    if decay == w.size:
        return ("stable focus" if spiral else "stable node"), True
    return "neutral with decaying directions", None


def equilibrium_analysis(system) -> list[EquilibriumReport]:
    """Eigenvalue analysis at every known equilibrium (with any periodic drive switched off)."""
    if "forced" in system.traits:
        system = system.with_params(F0=0.0)
    core, out = system.n_core, []
    for name, y in system.equilibria():
        residual = float(np.max(np.abs(system.rhs(0.0, y)[:core])))
        w = np.linalg.eigvals(system.jacobian(0.0, y)[:core, :core])
        w = w[np.argsort(-w.real)]
        kind, stable = classify(w)
        out.append(EquilibriumReport(name, y, residual, w, kind, stable))
    return out


def floquet_multipliers(system, y0, period, steps=4000):
    """Eigenvalues of the monodromy matrix of a periodic orbit through ``y0``.

    For an autonomous Hamiltonian system they come in reciprocal pairs and two of them
    equal 1. The orbit is linearly stable if none lies outside the unit circle.
    """
    advance = fast.tangent if fast.HAVE_NUMBA and type(system).kernel is not None else _tangent_numpy
    h, n = period / steps, system.n
    # renormalising only after the last step (renorm > steps) keeps the raw tangent map
    y, M, _ = advance(system, np.asarray(y0, dtype=float), 0.0, h, steps, steps + 1, np.eye(n))
    return np.linalg.eigvals(M), float(np.linalg.norm(y - y0)), M
