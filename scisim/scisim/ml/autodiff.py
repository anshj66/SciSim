"""Minimal reverse-mode automatic differentiation for elementwise array expressions.

It covers what a PDE residual needs: arithmetic, powers and a few functions of arrays.
The derivatives of the network itself are handled in :mod:`scisim.ml.network`.
"""

from __future__ import annotations

import numpy as np


def _reduce(grad, shape):
    """Sum a gradient over the axes that broadcasting added or stretched."""
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    axes = tuple(i for i, s in enumerate(shape) if s == 1 and grad.shape[i] != 1)
    return grad.sum(axis=axes, keepdims=True) if axes else grad


class Tape:
    """Records operations in order; :meth:`backward` replays them in reverse."""

    def __init__(self):
        self.ops = []

    def variable(self, value) -> "Var":
        return Var(np.asarray(value, dtype=float), self)

    def backward(self, out: "Var"):
        out.grad = np.ones_like(out.value)
        for node, parents in reversed(self.ops):
            if node.grad is None:
                continue
            for parent, vjp in parents:
                g = _reduce(vjp(node.grad), parent.value.shape)
                parent.grad = g if parent.grad is None else parent.grad + g


class Var:
    """An array whose operations are recorded on a :class:`Tape`."""

    __slots__ = ("value", "tape", "grad")
    __array_ufunc__ = None  # let Var handle mixed expressions with NumPy arrays

    def __init__(self, value, tape):
        self.value, self.tape, self.grad = value, tape, None

    def _new(self, value, parents):
        out = Var(np.asarray(value, dtype=float), self.tape)
        self.tape.ops.append((out, parents))
        return out

    def __add__(self, o):
        if isinstance(o, Var):
            return self._new(self.value + o.value, [(self, lambda g: g), (o, lambda g: g)])
        return self._new(self.value + o, [(self, lambda g: np.broadcast_to(g, np.broadcast(g, o).shape))])

    __radd__ = __add__

    def __neg__(self):
        return self._new(-self.value, [(self, lambda g: -g)])

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Var):
            a, b = self.value, o.value
            return self._new(a * b, [(self, lambda g: g * b), (o, lambda g: g * a)])
        return self._new(self.value * o, [(self, lambda g: g * o)])

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * (o**-1.0) if isinstance(o, Var) else self * (1.0 / np.asarray(o))

    def __rtruediv__(self, o):
        return (self**-1.0) * o

    def __pow__(self, n):
        x = self.value
        return self._new(x**n, [(self, lambda g: g * n * x ** (n - 1))])

    def _apply(self, value, derivative):
        return self._new(value, [(self, lambda g: g * derivative)])

    def sin(self):
        return self._apply(np.sin(self.value), np.cos(self.value))

    def cos(self):
        return self._apply(np.cos(self.value), -np.sin(self.value))

    def exp(self):
        e = np.exp(self.value)
        return self._apply(e, e)

    def tanh(self):
        a = np.tanh(self.value)
        return self._apply(a, 1 - a * a)

    def mean(self):
        n, shape = self.value.size, self.value.shape
        return self._new(self.value.mean(), [(self, lambda g: np.full(shape, g / n))])

    def sum(self):
        shape = self.value.shape
        return self._new(self.value.sum(), [(self, lambda g: np.full(shape, g))])


class ops:
    """Function namespace handed to residuals; the PyTorch backend passes ``torch`` instead."""

    sin = staticmethod(lambda v: v.sin() if isinstance(v, Var) else np.sin(v))
    cos = staticmethod(lambda v: v.cos() if isinstance(v, Var) else np.cos(v))
    exp = staticmethod(lambda v: v.exp() if isinstance(v, Var) else np.exp(v))
    tanh = staticmethod(lambda v: v.tanh() if isinstance(v, Var) else np.tanh(v))
