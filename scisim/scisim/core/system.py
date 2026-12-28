"""Base classes for models written as ordinary differential equations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .accel import HAVE_NUMBA
from .parameters import ParameterSet
from .state import StateSpace
from .units import Dimension, DimensionError, Quantity, parse_unit

#: Step for complex-step differentiation. There is no subtraction, hence no cancellation,
#: so the step can be this small and the derivative is accurate to round-off.
COMPLEX_STEP = 1e-30


@dataclass(frozen=True)
class Invariant:
    """A quantity the exact solution keeps constant.

    ``func(t, y)`` is evaluated on whole trajectories (``y`` has shape ``(n, nt)``).
    ``scale(y0)`` supplies a reference size when the conserved value itself is zero,
    as for the total momentum in the centre-of-mass frame.
    """

    name: str
    unit: str
    func: Callable
    symbol: str = ""
    scale: Callable | None = None
    note: str = ""


class DynamicalSystem:
    """A model ``dy/dt = f(t, y; parameters)`` with its documentation and checks.

    Subclasses implement :meth:`rhs` with plain NumPy arithmetic. That one function is
    used for integration (``y`` of shape ``(n,)``), for ensembles and sweeps
    (``(n, m)``), for exact Jacobians by complex step, and for dimensional analysis.
    """

    id = ""
    title = ""
    lab = ""
    summary = ""
    params: tuple = ()
    states: tuple = ()
    #: Any of: hamiltonian, separable, dissipative, forced, chaotic, stiff, close-encounters
    traits: frozenset = frozenset()
    equations: tuple = ()
    derivation: str = ""
    assumptions: tuple = ()
    limits: tuple = ()
    references: tuple = ()
    regime = "Newtonian"
    time_unit = "s"
    default_t_end = 20.0
    default_dt = 0.01
    default_solver = "rk4"
    #: Pairs of state names offered as phase portraits, the first being the default.
    phase_pairs: tuple = ()
    presets: dict = {}
    #: Leading state components that form the dynamics; the rest are bookkeeping
    #: variables such as accumulated work, excluded from Lyapunov analysis.
    core_dim: int | None = None
    #: Optional compiled right-hand side ``kernel(t, y, p, out)`` for long runs.
    kernel = None
    #: True when evaluating ``rhs`` in NumPy is slow enough that the kernel should be
    #: preferred even for short runs (many bodies).
    prefer_kernel = False

    def __init__(self, **params):
        self.p = ParameterSet.build(self.params, params)
        self.space = StateSpace(self.state_vars())

    # -- structure -----------------------------------------------------------------
    def state_vars(self):
        return self.states

    @property
    def n(self) -> int:
        return len(self.space)

    @property
    def n_core(self) -> int:
        return self.core_dim or self.n

    @property
    def period(self) -> float | None:
        """Forcing period, for stroboscopic sections; ``None`` for autonomous systems."""
        return None

    def with_params(self, **changes) -> "DynamicalSystem":
        return type(self)(**{**self.p.to_dict(), **changes})

    def prepare(self, y0) -> np.ndarray:
        """Complete the initial state, e.g. with a velocity fixed by a conservation law."""
        return y0

    def kernel_params(self) -> np.ndarray:
        return np.array([float(v) for v in vars(self.p).values() if not isinstance(v, str)])

    # -- dynamics ------------------------------------------------------------------
    def rhs(self, t, y):
        raise NotImplementedError

    def fast_rhs(self):
        """``rhs`` as a plain function, compiled when that pays off and Numba is there."""
        if not (HAVE_NUMBA and self.prefer_kernel and type(self).kernel is not None):
            return self.rhs
        kernel, p = self.kernel, self.kernel_params()

        def rhs(t, y):
            out = np.empty_like(y)
            kernel(t, y, p, out)
            return out

        return rhs

    def jvp(self, t, y, v):
        """Jacobian-vector product(s) by complex step; ``v`` is ``(n,)`` or ``(n, k)``."""
        y = np.asarray(y, dtype=float)
        base = y if v.ndim == 1 else y[:, None]
        return np.imag(self.rhs(t, base + 1j * COMPLEX_STEP * v)) / COMPLEX_STEP

    def jacobian(self, t, y) -> np.ndarray:
        return self.jvp(t, y, np.eye(self.n))

    # -- optional knowledge about the model ------------------------------------------
    def invariants(self) -> list[Invariant]:
        return []

    def exact(self, t, y0):
        """Analytic solution of shape ``(n, nt)``, or ``None`` when there is none."""
        return None

    def equilibria(self) -> list[tuple[str, np.ndarray]]:
        return []

    def observables(self, t, y) -> dict:
        """Extra curves worth plotting: ``{label: (values, unit)}``."""
        return {}

    def geometry(self, y):
        """Drawing instructions for the animated view, or ``None``."""
        return None

    def stop(self, t, y) -> str | None:
        """Reason to end the run early (collision, horizon), or ``None``."""
        return None

    def describe(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "lab": self.lab,
            "summary": self.summary,
            "equations": list(self.equations),
            "derivation": self.derivation,
            "assumptions": list(self.assumptions),
            "limits": list(self.limits),
            "references": list(self.references),
            "regime": self.regime,
            "traits": sorted(self.traits),
            "time_unit": self.time_unit,
        }


class SecondOrderSystem(DynamicalSystem):
    """``q'' = a(q)`` with a force that depends on position only.

    With a constant mass matrix this is a separable Hamiltonian system, which is what
    the explicit symplectic integrators need. The state is ``y = [q, v]``.
    """

    traits = frozenset({"hamiltonian", "separable"})

    def accel(self, q):
        raise NotImplementedError

    def rhs(self, t, y):
        n = y.shape[0] // 2
        return np.concatenate([y[n:], self.accel(y[:n])])


@dataclass(frozen=True)
class DimensionCheck:
    item: str
    expected: str
    found: str
    ok: bool


def check_dimensions(system: DynamicalSystem) -> list[DimensionCheck]:
    """Evaluate the model's own code on dimension-carrying numbers.

    Every component of ``rhs`` must have the dimension of its state variable per unit
    time, and every invariant must have its declared unit.
    """
    clone = type(system)(**system.p.to_dict())
    units = {s.name: s.unit for s in system.params}
    for name, value in vars(system.p).items():
        if isinstance(value, float) or (isinstance(value, int) and not isinstance(value, bool) and units[name] != "1"):
            setattr(clone.p, name, Quantity(value, units[name]))
    if hasattr(clone, "tag_units"):
        clone.tag_units()
    rng = np.random.default_rng(7)
    base = system.space.default()
    size = np.where(base == 0, 0.31, np.abs(base))
    values = base + 0.07 * size * rng.uniform(0.5, 1.0, size=base.shape)
    y = np.array([Quantity(v, var.unit) for v, var in zip(values, system.space)], dtype=object)
    time = parse_unit(system.time_unit)
    t = Quantity(0.37, time)

    checks = []

    def record(item, expected: Dimension, compute):
        try:
            found = compute()
            dim = found.dim if isinstance(found, Quantity) else Dimension()
            zero = (not isinstance(found, Quantity) and found == 0) or (
                isinstance(found, Quantity) and found.value == 0
            )
            checks.append(DimensionCheck(item, repr(expected), repr(dim), dim == expected or zero))
        except DimensionError as exc:
            checks.append(DimensionCheck(item, repr(expected), str(exc), False))

    try:
        dy = clone.rhs(t, y)
    except DimensionError as exc:
        return [DimensionCheck("rhs", "consistent", str(exc), False)]
    for i, var in enumerate(system.space):
        record(f"d({var.name})/dt", parse_unit(var.unit) / time, lambda i=i: dy[i])
    for inv in clone.invariants():

        def value(inv=inv):
            out = inv.func(t, y)
            return (
                out.item()
                if isinstance(out, np.ndarray) and out.ndim == 0
                else (out[0] if isinstance(out, np.ndarray) else out)
            )

        record(inv.name, parse_unit(inv.unit), value)
    return checks
