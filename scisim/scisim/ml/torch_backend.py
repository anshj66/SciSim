"""Optional PyTorch backend: the same PINN loss, differentiated by PyTorch's autograd.

It exists for two reasons: as an independent check of SciSim's hand-written gradients, and
as a starting point for larger models. Install it with ``pip install torch``.
"""

from __future__ import annotations

import numpy as np

from .pinn import _fields


def available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


class TorchLoss:
    """Drop-in replacement for :class:`scisim.ml.pinn.Loss`."""

    def __init__(self, problem, net, X, constraint="hard", weight=10.0, data=None, data_weight=10.0, unknown=()):
        import torch

        self.torch = torch
        self.problem, self.net, self.X, self.constraint = problem, net, X, constraint
        self.weight, self.data_weight, self.unknown = weight, data_weight, tuple(unknown)
        self.conditions = problem.conditions() if constraint == "soft" else []
        self.data, self.evaluations = data, 0

    def _tensor(self, a):
        return self.torch.as_tensor(np.asarray(a), dtype=self.torch.float64)

    def _value(self, weights, x):
        z = (x - self._tensor(self.net.low)) * self._tensor(self.net.scale) - 1
        layers = len(self.net.sizes) - 1
        for k in range(layers):
            z = z @ weights[2 * k] + weights[2 * k + 1]
            if k < layers - 1:
                z = self.torch.tanh(z)
        return z[:, 0]

    def _jets(self, weights, X):
        torch = self.torch
        x = self._tensor(X).clone().requires_grad_(True)
        u = self._value(weights, x)
        jets = [u]
        firsts = {}
        if self.net.first:
            grad = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
            for axis in self.net.first:
                firsts[axis] = grad[:, axis]
                jets.append(grad[:, axis])
        for axis in self.net.second:
            jets.append(torch.autograd.grad(firsts[axis].sum(), x, create_graph=True)[0][:, axis])
        return jets

    def __call__(self, z):
        torch = self.torch
        self.evaluations += 1
        v = self._tensor(z).clone().requires_grad_(True)
        weights, i = [], 0
        for shape in self.net.shapes:
            n = int(np.prod(shape))
            weights.append(v[i : i + n].reshape(shape))
            i += n
        p = {**self.problem.p.to_dict(), **{name: torch.exp(v[i + j]) for j, name in enumerate(self.unknown)}}

        def fields(X):
            return _fields(self.problem, X, self._jets(weights, X), self.constraint, self._tensor)

        residuals = self.problem.residual(self._tensor(self.X), fields(self.X), p, torch)
        total = sum((r**2).mean() for r in residuals)
        for X, name, target in self.conditions:
            if name == "periodic":
                diff = self._value(weights, self._tensor(X)) - self._value(weights, self._tensor(target))
            else:
                diff = fields(X)[name] - self._tensor(target)
            total = total + self.weight * (diff**2).mean()
        if self.data is not None:
            total = total + self.data_weight * ((fields(self.data[0])["u"] - self._tensor(self.data[1])) ** 2).mean()
        total.backward()
        return float(total.detach()), v.grad.numpy().copy()
