"""Boundary conditions for the finite-difference and finite-element solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class BoundaryCondition:
    """Base class. ``kind`` is what a solver dispatches on; ``value`` is the prescribed number."""

    value: float = 0.0
    kind: ClassVar[str] = "none"
    equation: ClassVar[str] = ""


@dataclass(frozen=True)
class Dirichlet(BoundaryCondition):
    """Prescribed value, u = value (a fixed string end, a grounded conductor)."""

    kind: ClassVar[str] = "dirichlet"
    equation: ClassVar[str] = r"u|_{\partial\Omega} = g"


@dataclass(frozen=True)
class Neumann(BoundaryCondition):
    """Prescribed outward normal derivative, du/dn = value (a free string end)."""

    kind: ClassVar[str] = "neumann"
    equation: ClassVar[str] = r"\partial_n u|_{\partial\Omega} = g"


@dataclass(frozen=True)
class Periodic(BoundaryCondition):
    """Opposite ends identified, u(0) = u(L)."""

    kind: ClassVar[str] = "periodic"
    equation: ClassVar[str] = r"u(0,t) = u(L,t)"


@dataclass(frozen=True)
class Absorbing(BoundaryCondition):
    """First-order Mur condition: lets a wave travelling at speed c leave the grid."""

    kind: ClassVar[str] = "absorbing"
    equation: ClassVar[str] = r"(\partial_t \pm c\,\partial_x)\,u|_{\partial\Omega} = 0"


_KINDS = {
    "dirichlet": Dirichlet,
    "fixed": Dirichlet,
    "neumann": Neumann,
    "free": Neumann,
    "periodic": Periodic,
    "absorbing": Absorbing,
    "open": Absorbing,
}


def make_bc(spec) -> BoundaryCondition:
    """Accept a :class:`BoundaryCondition` or a name such as ``"fixed"``."""
    if isinstance(spec, BoundaryCondition):
        return spec
    try:
        return _KINDS[str(spec).lower()]()
    except KeyError:
        raise ValueError(f"unknown boundary condition {spec!r}; use one of {sorted(_KINDS)}") from None
