r"""Multilayer perceptron with exact input derivatives and hand-written backpropagation.

For a tanh layer :math:`a=\tanh z` the derivatives with respect to an input coordinate s
propagate forward as

.. math:: a_s=(1-a^2)z_s,\qquad a_{ss}=(1-a^2)z_{ss}-2a(1-a^2)z_s^2 .

The value and all requested derivatives travel through the network together as one stacked
array (a "jet"). The gradient of any function of these jets with respect to the weights is
then obtained by the transposed operations in reverse order. No numerical differentiation
is involved; the test-suite compares the result with finite differences and with PyTorch.
"""

from __future__ import annotations

import numpy as np

from ..core.threads import one_blas_thread


class JetMLP:
    """Fully connected tanh network ``R^d -> R^m``.

    Parameters
    ----------
    sizes : layer widths, for example ``(2, 24, 24, 1)``
    low, high : box from which inputs are rescaled to [-1, 1]
    first, second : input indices whose first and second derivatives are needed;
        every index in ``second`` must also appear in ``first``
    """

    def __init__(self, sizes, low, high, first=(), second=()):
        self.sizes = tuple(int(s) for s in sizes)
        self.low, self.high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        self.scale = 2 / (self.high - self.low)
        self.first, self.second = tuple(first), tuple(second)
        if not set(self.second) <= set(self.first):
            raise ValueError("a second derivative also needs the first derivative in that direction")
        self.jets = 1 + len(self.first) + len(self.second)
        self._partner = [1 + self.first.index(s) for s in self.second]
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        self.n_params = int(sum(np.prod(s) for s in self.shapes))

    def init(self, seed=0) -> np.ndarray:
        """Glorot-normal weights, zero biases, as one flat vector."""
        rng = np.random.default_rng(seed)
        parts = []
        for shape in self.shapes:
            if len(shape) == 2:
                parts.append(rng.normal(0, np.sqrt(2 / sum(shape)), shape).ravel())
            else:
                parts.append(np.zeros(shape))
        return np.concatenate(parts)

    def unpack(self, theta):
        out, i = [], 0
        for shape in self.shapes:
            n = int(np.prod(shape))
            out.append(theta[i : i + n].reshape(shape))
            i += n
        return out

    def forward(self, theta, X):
        """Jets of the output, shape ``(jets, N, m)``, and the cache for :meth:`backward`.

        Slot 0 is the value, followed by the first and then the second derivatives in the
        order given at construction.
        """
        X = np.asarray(X, dtype=float)
        N, d = X.shape
        Z = np.zeros((self.jets, N, d))
        Z[0] = (X - self.low) * self.scale - 1
        for slot, axis in enumerate(self.first, start=1):
            Z[slot, :, axis] = self.scale[axis]
        params, cache, nf = self.unpack(theta), [], len(self.first)
        layers = len(self.sizes) - 1
        for k in range(layers):
            W, b = params[2 * k], params[2 * k + 1]
            A = Z
            Z = A @ W
            Z[0] += b
            if k == layers - 1:
                cache.append((A, None))
                break
            a = np.tanh(Z[0])
            s = 1 - a * a
            out = np.empty_like(Z)
            out[0] = a
            out[1:] = s * Z[1:]
            for q, partner in enumerate(self._partner):
                out[1 + nf + q] -= 2 * a * s * Z[partner] ** 2
            cache.append((A, (Z, a, s)))
            Z = out
        return Z, cache

    def backward(self, theta, cache, G) -> np.ndarray:
        """Gradient with respect to the weights of ``sum(G * jets)``."""
        params, grads, nf = self.unpack(theta), [], len(self.first)
        layers = len(self.sizes) - 1
        for k in range(layers - 1, -1, -1):
            A, act = cache[k]
            if act is not None:
                Z, a, s = act
                H = s * G
                H[0] += (-2 * a * s) * (G[1:] * Z[1:]).sum(axis=0)
                for q, partner in enumerate(self._partner):
                    g = G[1 + nf + q]
                    zs = Z[partner]
                    H[0] -= 2 * g * (s * s - 2 * a * a * s) * zs * zs
                    H[partner] -= 4 * a * s * g * zs
                G = H
            W = params[2 * k]
            grads.append(G[0].sum(axis=0))
            grads.append(np.tensordot(A, G, axes=([0, 1], [0, 1])))
            G = G @ W.T
        grads.reverse()
        return np.concatenate([g.ravel() for g in grads])

    def __call__(self, theta, X) -> np.ndarray:
        """Network values only, shape ``(N, m)``."""
        Z = (np.asarray(X, dtype=float) - self.low) * self.scale - 1
        params = self.unpack(theta)
        for k in range(len(self.sizes) - 1):
            Z = Z @ params[2 * k] + params[2 * k + 1]
            if k < len(self.sizes) - 2:
                Z = np.tanh(Z)
        return Z


class Regressor:
    """Plain least-squares regression with a tanh network, trained by L-BFGS."""

    def __init__(self, hidden=(24, 24), seed=0, l2=1e-8, max_iter=2000):
        self.hidden, self.seed, self.l2, self.max_iter = tuple(hidden), seed, l2, max_iter

    @one_blas_thread()
    def fit(self, X, Y):
        import time

        from scipy.optimize import minimize

        X, Y = np.atleast_2d(np.asarray(X, dtype=float)), np.asarray(Y, dtype=float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        started = time.perf_counter()
        span = np.ptp(X, axis=0)
        self.net = JetMLP(
            (X.shape[1], *self.hidden, Y.shape[1]), X.min(axis=0), X.min(axis=0) + np.where(span > 0, span, 1)
        )
        self.mean, self.std = Y.mean(axis=0), np.where(Y.std(axis=0) > 0, Y.std(axis=0), 1)
        target, n = (Y - self.mean) / self.std, Y.size

        def loss(theta):
            out, cache = self.net.forward(theta, X)
            r = out[0] - target
            return (r**2).sum() / n + self.l2 * theta @ theta, self.net.backward(
                theta, cache, 2 * r[None] / n
            ) + 2 * self.l2 * theta

        res = minimize(
            loss,
            self.net.init(self.seed),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "maxfun": 2 * self.max_iter, "maxcor": 30, "ftol": 1e-15, "gtol": 1e-9},
        )
        self.theta, self.loss, self.evaluations = res.x, float(res.fun), int(res.nfev)
        self.training_time = time.perf_counter() - started
        return self

    def predict(self, X):
        return self.net(self.theta, np.atleast_2d(np.asarray(X, dtype=float))) * self.std + self.mean
