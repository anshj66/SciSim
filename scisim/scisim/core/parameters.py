"""Typed, bounded parameters with units. The interface builds its controls from these."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace


class ParameterError(ValueError):
    """A parameter is unknown, of the wrong type or outside its allowed range."""


@dataclass(frozen=True)
class Param:
    """One model parameter.

    ``minimum`` and ``maximum`` are hard limits: they keep the model inside the range
    in which its equations and discretisation make sense.
    """

    name: str
    default: float | int | bool | str
    unit: str = "1"
    label: str = ""
    symbol: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple = ()
    help: str = ""
    log: bool = False
    #: Show the control only when another parameter has one of the given values.
    when: dict | None = None

    @property
    def kind(self) -> str:
        if self.choices:
            return "choice"
        if isinstance(self.default, bool):
            return "bool"
        if isinstance(self.default, int):
            return "int"
        if isinstance(self.default, str):
            return "text"
        return "float"

    def validate(self, value):
        kind = self.kind
        title = self.label or self.name
        if kind == "choice":
            allowed = [c[0] if isinstance(c, (tuple, list)) else c for c in self.choices]
            if value not in allowed:
                raise ParameterError(f"{title}: {value!r} is not one of {allowed}")
            return value
        if kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if kind == "text":
            text = str(value)
            if len(text) > 400:
                raise ParameterError(f"{title}: text is longer than 400 characters")
            return text
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ParameterError(f"{title}: {value!r} is not a number") from None
        if not math.isfinite(number):
            raise ParameterError(f"{title}: must be finite")
        if kind == "int":
            if number != int(number):
                raise ParameterError(f"{title}: must be a whole number")
            number = int(number)
        if self.minimum is not None and number < self.minimum:
            raise ParameterError(f"{title}: {number:g} is below the minimum {self.minimum:g}")
        if self.maximum is not None and number > self.maximum:
            raise ParameterError(f"{title}: {number:g} is above the maximum {self.maximum:g}")
        return number

    def to_dict(self) -> dict:
        out = asdict(self)
        out["kind"] = self.kind
        out["choices"] = [list(c) if isinstance(c, (tuple, list)) else [c, str(c)] for c in self.choices]
        return out


class ParameterSet(SimpleNamespace):
    """Validated parameter values with attribute access (``p.mass``)."""

    @classmethod
    def build(cls, specs, values=None, *, validate=True):
        values = dict(values or {})
        known = {s.name for s in specs}
        unknown = set(values) - known
        if unknown:
            raise ParameterError(
                f"unknown parameter(s): {', '.join(sorted(unknown))}; known: {', '.join(sorted(known))}"
            )
        out = {}
        for spec in specs:
            value = values.get(spec.name, spec.default)
            out[spec.name] = spec.validate(value) if validate else value
        return cls(**out)

    def to_dict(self) -> dict:
        return dict(vars(self))
