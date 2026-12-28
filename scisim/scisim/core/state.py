"""Named, unit-carrying state vectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class StateVar:
    """One component of a physical state, with its default initial value."""

    name: str
    default: float
    unit: str = "1"
    label: str = ""
    symbol: str = ""
    minimum: float | None = None
    maximum: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class StateSpace:
    """Ordered collection of :class:`StateVar`; converts between names and arrays."""

    def __init__(self, variables):
        self.vars = tuple(variables)
        self.names = [v.name for v in self.vars]
        self.units = [v.unit for v in self.vars]
        if len(set(self.names)) != len(self.names):
            raise ValueError("state variable names must be unique")

    def __len__(self):
        return len(self.vars)

    def __iter__(self):
        return iter(self.vars)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def default(self) -> np.ndarray:
        return np.array([v.default for v in self.vars], dtype=float)

    def pack(self, values=None) -> np.ndarray:
        """Build a state array from a mapping, a sequence or ``None`` (the defaults)."""
        if values is None:
            return self.default()
        if isinstance(values, dict):
            unknown = set(values) - set(self.names)
            if unknown:
                raise ValueError(f"unknown state variable(s): {', '.join(sorted(unknown))}")
            y = self.default()
            for name, value in values.items():
                y[self.index(name)] = float(value)
        else:
            y = np.asarray(values, dtype=float).copy()
            if y.shape != (len(self),):
                raise ValueError(f"expected {len(self)} state values, got shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("initial conditions must be finite numbers")
        return y

    def unpack(self, y) -> dict:
        return {name: y[i] for i, name in enumerate(self.names)}
