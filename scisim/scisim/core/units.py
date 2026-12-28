"""Dimensional analysis applied to the code that actually runs.

A :class:`Quantity` is a number that carries a physical dimension. NumPy calls the
methods ``sin``, ``sqrt``, ``exp`` ... on the elements of object arrays, so a model's
ordinary ``rhs`` can be evaluated on ``Quantity`` values without any change. Adding a
length to a time, or taking the sine of a mass, then raises :class:`DimensionError`.

``scisim.core.system.check_dimensions`` uses this to verify every right-hand side.
"""

from __future__ import annotations

import ast
import functools
import math
from fractions import Fraction

import numpy as np

BASE = ("M", "L", "T", "I", "K")  # mass, length, time, electric current, temperature


class DimensionError(TypeError):
    """Raised when an expression combines incompatible physical dimensions."""


class Dimension:
    """Exponents of the base dimensions M, L, T, I, K."""

    __slots__ = ("exps",)

    def __init__(self, exps=(0, 0, 0, 0, 0)):
        self.exps = tuple(Fraction(e).limit_denominator(60) for e in exps)

    def __eq__(self, other):
        return isinstance(other, Dimension) and self.exps == other.exps

    def __hash__(self):
        return hash(self.exps)

    def __mul__(self, other):
        return Dimension(a + b for a, b in zip(self.exps, other.exps))

    def __truediv__(self, other):
        return Dimension(a - b for a, b in zip(self.exps, other.exps))

    def __pow__(self, power):
        p = Fraction(power).limit_denominator(60)
        return Dimension(a * p for a in self.exps)

    @property
    def dimensionless(self) -> bool:
        return not any(self.exps)

    def __repr__(self):
        if self.dimensionless:
            return "1"
        return " ".join(b if e == 1 else f"{b}^{e}" for b, e in zip(BASE, self.exps) if e)


def _d(m=0, l=0, t=0, i=0, k=0):  # noqa: E741
    return Dimension((m, l, t, i, k))


NONE = _d()

#: Unit symbols understood by :func:`parse_unit`. Scale factors are deliberately absent:
#: the engine never converts units, it only checks that they are consistent.
UNITS = {
    "1": NONE,
    "rad": NONE,
    "deg": NONE,
    "arcsec": NONE,
    "": NONE,
    "kg": _d(1),
    "g": _d(1),
    "Msun": _d(1),
    "me": _d(1),
    "m": _d(0, 1),
    "cm": _d(0, 1),
    "mm": _d(0, 1),
    "km": _d(0, 1),
    "nm": _d(0, 1),
    "um": _d(0, 1),
    "AU": _d(0, 1),
    "pc": _d(0, 1),
    "a0": _d(0, 1),
    "rg": _d(0, 1),
    "s": _d(0, 0, 1),
    "ms": _d(0, 0, 1),
    "yr": _d(0, 0, 1),
    "day": _d(0, 0, 1),
    "A": _d(0, 0, 0, 1),
    "K": _d(0, 0, 0, 0, 1),
    "Hz": _d(0, 0, -1),
    "N": _d(1, 1, -2),
    "J": _d(1, 2, -2),
    "eV": _d(1, 2, -2),
    "W": _d(1, 2, -3),
    "C": _d(0, 0, 1, 1),
    "V": _d(1, 2, -3, -1),
    "tesla": _d(1, 0, -2, -1),
    "F": _d(-1, -2, 4, 2),
    "H": _d(1, 2, -2, -2),
    "ohm": _d(1, 2, -3, -2),
}


def parse_unit(text: str) -> Dimension:
    """Turn ``"kg*m^2/s^2"`` into a :class:`Dimension`."""
    text = (text or "1").strip()
    if text in UNITS:
        return UNITS[text]
    tree = ast.parse(text.replace("^", "**"), mode="eval").body

    def number(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(node.value).limit_denominator(60)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -number(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return number(node.left) / number(node.right)
        raise ValueError(f"unsupported exponent in unit {text!r}")

    def walk(node):
        if isinstance(node, ast.Name):
            if node.id not in UNITS:
                raise ValueError(f"unknown unit {node.id!r} in {text!r}")
            return UNITS[node.id]
        if isinstance(node, ast.Constant) and node.value == 1:
            return NONE
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                return walk(node.left) * walk(node.right)
            if isinstance(node.op, ast.Div):
                return walk(node.left) / walk(node.right)
            if isinstance(node.op, ast.Pow):
                return walk(node.left) ** number(node.right)
        raise ValueError(f"cannot parse unit {text!r}")

    return walk(tree)


def _elementwise(method):
    """Hand arrays back to NumPy, which then applies the operation element by element."""

    @functools.wraps(method)
    def wrapper(self, other):
        return NotImplemented if isinstance(other, np.ndarray) else method(self, other)

    return wrapper


def _dimensionless_function(name, fn):
    def method(self):
        self._require_dimensionless(name)
        return Quantity(fn(self.value), NONE)

    method.__name__ = name
    return method


class Quantity:
    """A float with a physical dimension; enough arithmetic to evaluate a model."""

    __slots__ = ("value", "dim")

    def __init__(self, value, dim: Dimension | str = NONE):
        self.value = float(value)
        self.dim = parse_unit(dim) if isinstance(dim, str) else dim

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _coerce(other):
        return other if isinstance(other, Quantity) else Quantity(other, NONE)

    def _require_dimensionless(self, name):
        if not self.dim.dimensionless:
            raise DimensionError(f"{name}() needs a dimensionless argument, got [{self.dim}]")

    def _same(self, other, op):
        """Dimension of a sum. An exact zero is allowed to stand in for any dimension."""
        if self.dim == other.dim:
            return self.dim
        if other.value == 0.0 and other.dim.dimensionless:
            return self.dim
        if self.value == 0.0 and self.dim.dimensionless:
            return other.dim
        raise DimensionError(f"cannot {op} [{self.dim}] and [{other.dim}]")

    # -- arithmetic --------------------------------------------------------------
    @_elementwise
    def __add__(self, other):
        o = self._coerce(other)
        return Quantity(self.value + o.value, self._same(o, "add"))

    __radd__ = __add__

    @_elementwise
    def __sub__(self, other):
        o = self._coerce(other)
        return Quantity(self.value - o.value, self._same(o, "subtract"))

    @_elementwise
    def __rsub__(self, other):
        return self._coerce(other) - self

    @_elementwise
    def __mul__(self, other):
        o = self._coerce(other)
        return Quantity(self.value * o.value, self.dim * o.dim)

    __rmul__ = __mul__

    @_elementwise
    def __truediv__(self, other):
        o = self._coerce(other)
        return Quantity(self.value / o.value, self.dim / o.dim)

    @_elementwise
    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def __pow__(self, power):
        if isinstance(power, Quantity):
            power._require_dimensionless("exponent")
            power = power.value
        dim = NONE if self.dim.dimensionless else self.dim**power
        return Quantity(self.value ** float(power), dim)

    def __rpow__(self, base):
        self._require_dimensionless("exponent")
        return self._coerce(base) ** self.value

    def __neg__(self):
        return Quantity(-self.value, self.dim)

    def __pos__(self):
        return self

    def __abs__(self):
        return Quantity(abs(self.value), self.dim)

    # -- comparisons -------------------------------------------------------------
    def _cmp(self, other):
        o = self._coerce(other)
        self._same(o, "compare")
        return o.value

    @_elementwise
    def __lt__(self, other):
        return self.value < self._cmp(other)

    @_elementwise
    def __le__(self, other):
        return self.value <= self._cmp(other)

    @_elementwise
    def __gt__(self, other):
        return self.value > self._cmp(other)

    @_elementwise
    def __ge__(self, other):
        return self.value >= self._cmp(other)

    @_elementwise
    def __eq__(self, other):
        try:
            return self.value == self._cmp(other)
        except DimensionError:
            return False

    __hash__ = None

    def __float__(self):
        self._require_dimensionless("float")
        return self.value

    # -- functions NumPy looks up on object arrays ---------------------------------
    def sqrt(self):
        return Quantity(math.sqrt(self.value), self.dim ** Fraction(1, 2))

    def conjugate(self):
        return self

    def arctan2(self, other):
        o = self._coerce(other)
        self._same(o, "take arctan2 of")
        return Quantity(math.atan2(self.value, o.value), NONE)

    def hypot(self, other):
        o = self._coerce(other)
        return Quantity(math.hypot(self.value, o.value), self._same(o, "take hypot of"))

    sin = _dimensionless_function("sin", math.sin)
    cos = _dimensionless_function("cos", math.cos)
    tan = _dimensionless_function("tan", math.tan)
    sinh = _dimensionless_function("sinh", math.sinh)
    cosh = _dimensionless_function("cosh", math.cosh)
    tanh = _dimensionless_function("tanh", math.tanh)
    exp = _dimensionless_function("exp", math.exp)
    log = _dimensionless_function("log", math.log)
    log10 = _dimensionless_function("log10", math.log10)
    arctan = _dimensionless_function("arctan", math.atan)
    arcsin = _dimensionless_function("arcsin", math.asin)
    arccos = _dimensionless_function("arccos", math.acos)

    def __repr__(self):
        return f"{self.value:g} [{self.dim}]"
