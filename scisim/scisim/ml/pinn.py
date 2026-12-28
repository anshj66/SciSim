r"""Physics-informed neural networks for selected ODEs and PDEs.

A network :math:`u_\theta(\mathbf x)` is trained so that the residual of the differential
equation vanishes at collocation points. Initial and boundary conditions are either built
into the ansatz ("hard") or added to the loss with a weight ("soft").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from ..core.parameters import Param, ParameterSet
from ..core.threads import one_blas_thread
from ..solvers import pde
from ..solvers.fd import PoissonProblem2D
from .autodiff import Tape, ops
from .network import JetMLP

METHOD_EQUATIONS = (
    r"\mathcal L(\theta)=\frac1{N_r}\sum_{i=1}^{N_r}\left|\mathcal N[u_\theta](\mathbf x_i)\right|^2+\lambda\,\frac1{N_b}\sum_{j=1}^{N_b}\left|u_\theta(\mathbf x_j)-g_j\right|^2",
    r"u_\theta(\mathbf x)=A(\mathbf x)+B(\mathbf x)\,N_\theta(\mathbf x)\quad\text{(hard constraints)}",
)


class PinnProblem:
    """A differential equation, its data, its exact solution and a conventional solver."""

    id = ""
    title = ""
    equation = ""
    summary = ""
    inputs = ("t",)
    low, high = (0.0,), (1.0,)
    first, second = (0,), ()
    params: tuple = ()
    unknown: tuple = ()  # parameters that can be learned in the inverse problem
    baseline_name = ""
    #: Resolutions tried for the conventional solver, coarse to fine.
    resolutions: tuple = ()

    def __init__(self, **values):
        self.p = ParameterSet.build(self.params, values)
        self.low = np.array(self.low, dtype=float)
        self.high = np.array(self.high, dtype=float)
        self.setup()

    def setup(self):
        pass

    # names of the jets: "u", then "d0", "d1" (first) and "d00", "d11" (second derivatives)
    def jet_names(self):
        return ["u"] + [f"d{i}" for i in self.first] + [f"d{i}{i}" for i in self.second]

    def residual(self, X, u, p, ops):
        raise NotImplementedError

    def exact(self, X):
        raise NotImplementedError

    def ansatz(self, X):
        """Arrays (A jets, B jets) for hard constraints, each ``(jets, N)``."""
        raise NotImplementedError

    def conditions(self):
        """Soft constraints: list of ``(X, jet name, target)``."""
        raise NotImplementedError

    def baseline(self, resolution):
        """Conventional solution: ``(X, u, seconds, unknowns)`` at one resolution."""
        raise NotImplementedError

    def strong_baseline(self, resolution):
        """Same method on two grids combined by Richardson extrapolation (order 2 to order 4).

        Returns ``None`` when the method does not support it.
        """
        return None

    def extrapolation_box(self):
        """Box just outside the training domain (later times), or ``None``."""
        if "t" not in self.inputs:
            return None
        k = self.inputs.index("t")
        low, high = self.low.copy(), self.high.copy()
        low[k], high[k] = self.high[k], self.high[k] + 0.5 * (self.high[k] - self.low[k])
        return low, high


def _time_ansatz(X, y0, v0, order):
    """u = u0 + v0 t + t^order N(t) with its first and second time derivatives."""
    t, one, zero = X[:, 0], np.ones(len(X)), np.zeros(len(X))
    if order == 1:
        return np.stack([y0 * one, zero]), np.stack([t, one])
    return np.stack([y0 + v0 * t, v0 * one, zero]), np.stack([t**2, 2 * t, 2 * one])


def _fixed_step(f, y0, t_end, n, method="rk4"):
    """RK4 with ``n`` steps on a small system written with plain floats (no NumPy overhead)."""
    h, y, out = t_end / n, list(y0), [y0[0]]
    dim = range(len(y))
    for i in range(n):
        t = i * h
        k1 = f(t, y)
        k2 = f(t + h / 2, [y[j] + h / 2 * k1[j] for j in dim])
        k3 = f(t + h / 2, [y[j] + h / 2 * k2[j] for j in dim])
        k4 = f(t + h, [y[j] + h * k3[j] for j in dim])
        y = [y[j] + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in dim]
        out.append(y[0])
    return np.linspace(0, t_end, n + 1), np.array(out)


class _OdeProblem(PinnProblem):
    resolutions = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    baseline_name = "Runge-Kutta 4"

    def baseline(self, n):
        f, y0 = self.system()
        started = time.perf_counter()
        t, u = _fixed_step(f, y0, self.high[0], n)
        return t[:, None], u, time.perf_counter() - started, n


class Decay(_OdeProblem):
    id, title = "decay", "Exponential decay"
    equation = r"u' + k\,u = 0,\qquad u(0)=1"
    summary = "The simplest first-order ODE. A sanity check for the method."
    params = (
        Param("k", 1.0, "1/s", "Decay rate", "k", 0.05, 50, 0.1),
        Param("T", 5.0, "s", "Duration", "T", 0.5, 20, 0.5),
    )
    unknown = ("k",)

    def setup(self):
        self.high = np.array([self.p.T])

    def residual(self, X, u, p, ops):
        return [u["d0"] + p["k"] * u["u"]]

    def exact(self, X):
        return np.exp(-self.p.k * X[:, 0])

    def ansatz(self, X):
        return _time_ansatz(X, 1.0, 0.0, 1)

    def conditions(self):
        return [(np.zeros((1, 1)), "u", np.ones(1))]

    def system(self):
        k = self.p.k
        return (lambda t, y: [-k * y[0]]), [1.0]


class Oscillator(_OdeProblem):
    id, title = "oscillator", "Damped oscillator"
    equation = r"u''+2\gamma u'+\omega^2u=0,\qquad u(0)=1,\ u'(0)=0"
    summary = "Raise the frequency or the duration to see training slow down: networks learn slow variations first."
    second = (0,)
    params = (
        Param("omega", 4.0, "1/s", "Frequency", r"\omega", 0.5, 60, 0.5),
        Param("gamma", 0.2, "1/s", "Damping rate", r"\gamma", 0.0, 10, 0.05),
        Param("T", 4.0, "s", "Duration", "T", 0.5, 20, 0.5),
    )
    unknown = ("omega", "gamma")

    def setup(self):
        self.high = np.array([self.p.T])

    def residual(self, X, u, p, ops):
        w2 = p["omega"] * p["omega"]
        scale = 1.0 / max(self.p.omega**2, 1.0)  # keeps the residual of order one
        return [(u["d00"] + 2.0 * p["gamma"] * u["d0"] + w2 * u["u"]) * scale]

    def exact(self, X):
        from ..mechanics.oscillators import DampedOscillator

        s = DampedOscillator(m=1.0, k=min(self.p.omega**2, 500.0), c=2 * self.p.gamma)
        s.p.k = self.p.omega**2
        t = np.concatenate([[0.0], X[:, 0]])
        return s.exact(t, np.array([1.0, 0.0, 0.0]))[0, 1:]

    def ansatz(self, X):
        return _time_ansatz(X, 1.0, 0.0, 2)

    def conditions(self):
        z = np.zeros((1, 1))
        return [(z, "u", np.ones(1)), (z, "d0", np.zeros(1))]

    def system(self):
        w2, g = self.p.omega**2, 2 * self.p.gamma
        return (lambda t, y: [y[1], -g * y[1] - w2 * y[0]]), [1.0, 0.0]


class Pendulum(_OdeProblem):
    id, title = "pendulum", "Nonlinear pendulum"
    equation = r"u''+\Omega^2\sin u=0,\qquad u(0)=\theta_0,\ u'(0)=0"
    summary = "A nonlinear ODE with an exact solution in elliptic functions."
    second = (0,)
    params = (
        Param("Omega", 2.0, "1/s", "Small-angle frequency", r"\Omega", 0.5, 20, 0.1),
        Param("theta0", 2.0, "rad", "Initial angle", r"\theta_0", 0.1, 3.1, 0.1),
        Param("T", 5.0, "s", "Duration", "T", 0.5, 20, 0.5),
    )
    unknown = ("Omega",)

    def setup(self):
        self.high = np.array([self.p.T])

    def residual(self, X, u, p, ops):
        return [(u["d00"] + p["Omega"] * p["Omega"] * ops.sin(u["u"])) * (1.0 / max(self.p.Omega**2, 1.0))]

    def exact(self, X):
        from ..mechanics.pendulum import SimplePendulum

        s = SimplePendulum()
        s.p.g, s.p.L = self.p.Omega**2, 1.0
        return s.exact(np.concatenate([[0.0], X[:, 0]]), np.array([self.p.theta0, 0.0]))[0, 1:]

    def ansatz(self, X):
        return _time_ansatz(X, self.p.theta0, 0.0, 2)

    def conditions(self):
        z = np.zeros((1, 1))
        return [(z, "u", np.array([self.p.theta0])), (z, "d0", np.zeros(1))]

    def system(self):
        import math

        w2 = self.p.Omega**2
        return (lambda t, y: [y[1], -w2 * math.sin(y[0])]), [self.p.theta0, 0.0]


class Heat(PinnProblem):
    id, title = "heat", "Heat equation"
    equation = r"u_t=\alpha\,u_{xx},\qquad u(x,0)=\sin\pi x,\ u(0,t)=u(1,t)=0"
    summary = "Linear diffusion with a smooth solution: an easy PDE for a network."
    inputs, low, high = ("x", "t"), (0.0, 0.0), (1.0, 1.0)
    first, second = (0, 1), (0,)
    params = (Param("alpha", 0.2, "1", "Diffusivity", r"\alpha", 0.01, 2.0, 0.01),)
    unknown = ("alpha",)
    baseline_name = "Crank-Nicolson finite differences"
    resolutions = (6, 11, 21, 41, 81, 161, 321, 641)

    def residual(self, X, u, p, ops):
        return [u["d1"] - p["alpha"] * u["d00"]]

    def exact(self, X):
        return np.exp(-self.p.alpha * np.pi**2 * X[:, 1]) * np.sin(np.pi * X[:, 0])

    def ansatz(self, X):
        x, t, zero = X[:, 0], X[:, 1], np.zeros(len(X))
        s, c = np.sin(np.pi * x), np.cos(np.pi * x)
        q = x * (1 - x)
        return (np.stack([s, np.pi * c, zero, -(np.pi**2) * s]), np.stack([t * q, t * (1 - 2 * x), q, -2 * t]))

    def conditions(self):
        g = np.linspace(0, 1, 60)
        o = np.zeros_like(g)
        return [
            (np.stack([g, o], 1), "u", np.sin(np.pi * g)),
            (np.stack([o, g], 1), "u", o),
            (np.stack([o + 1, g], 1), "u", o),
        ]

    def baseline(self, n):
        x = np.linspace(0, 1, n)
        started = time.perf_counter()
        steps = max(2, n // 2)
        u = pde.heat(np.sin(np.pi * x), x[1], 1.0 / steps, steps, self.p.alpha, store=True)
        seconds = time.perf_counter() - started
        T, Xg = np.meshgrid(np.linspace(0, 1, steps + 1), x, indexing="ij")
        return np.stack([Xg.ravel(), T.ravel()], 1), u.ravel(), seconds, n * steps

    def strong_baseline(self, n):
        started = time.perf_counter()
        steps, out = max(2, n // 2), []
        for level in (1, 2):
            m, k = level * (n - 1) + 1, level * steps
            x = np.linspace(0, 1, m)
            u = pde.heat(np.sin(np.pi * x), x[1], 1.0 / k, k, self.p.alpha, store=True)
            out.append(u[::level, ::level])
        u = (4 * out[1] - out[0]) / 3
        seconds = time.perf_counter() - started
        T, Xg = np.meshgrid(np.linspace(0, 1, steps + 1), np.linspace(0, 1, n), indexing="ij")
        return np.stack([Xg.ravel(), T.ravel()], 1), u.ravel(), seconds, 5 * n * steps


class Burgers(PinnProblem):
    id, title = "burgers", "Viscous Burgers equation"
    equation = r"u_t+u\,u_x=\nu\,u_{xx},\qquad u(x,0)=-\sin\pi x,\ u(\pm1,t)=0"
    summary = (
        "Nonlinear steepening against viscosity. Small viscosity makes an internal layer that networks resolve poorly."
    )
    inputs, low, high = ("x", "t"), (-1.0, 0.0), (1.0, 1.0)
    first, second = (0, 1), (0,)
    params = (Param("nu", 0.05, "1", "Viscosity", r"\nu", 0.003, 1.0, 0.005, log=True),)
    unknown = ("nu",)
    baseline_name = "Central differences with RK4"
    resolutions = (17, 33, 65, 129, 257, 513, 1025)

    def residual(self, X, u, p, ops):
        return [u["d1"] + u["u"] * u["d0"] - p["nu"] * u["d00"]]

    def exact(self, X):
        out = np.empty(len(X))
        for t in np.unique(X[:, 1]):
            sel = X[:, 1] == t
            out[sel] = pde.burgers_exact(X[sel, 0], t, self.p.nu)
        return out

    def ansatz(self, X):
        x, t, zero = X[:, 0], X[:, 1], np.zeros(len(X))
        s, c = np.sin(np.pi * x), np.cos(np.pi * x)
        q = 1 - x * x
        return (np.stack([-s, -np.pi * c, zero, np.pi**2 * s]), np.stack([t * q, -2 * x * t, q, -2 * t]))

    def conditions(self):
        g, tt = np.linspace(-1, 1, 80), np.linspace(0, 1, 60)
        o = np.zeros_like(tt)
        return [
            (np.stack([g, 0 * g], 1), "u", -np.sin(np.pi * g)),
            (np.stack([o - 1, tt], 1), "u", o),
            (np.stack([o + 1, tt], 1), "u", o),
        ]

    def baseline(self, n):
        x = np.linspace(-1, 1, n)
        started = time.perf_counter()
        # saved at five times so that the comparison covers the whole run, not only the end
        u, rows, steps = -np.sin(np.pi * x), [], 0
        for _ in range(5):
            u, k = pde.burgers(u, x, 0.2, self.p.nu)
            rows.append(u)
            steps += k
        seconds = time.perf_counter() - started
        t = np.repeat(0.2 * np.arange(1, 6), n)
        return np.stack([np.tile(x, 5), t], 1), np.concatenate(rows), seconds, n * steps

    def strong_baseline(self, n):
        X, u, a, ka = self.baseline(n)
        _, v, b, kb = self.baseline(2 * n - 1)
        fine = v.reshape(5, 2 * n - 1)[:, ::2].ravel()
        return X, (4 * fine - u) / 3, a + b, ka + kb


class Advection(PinnProblem):
    id, title = "advection", "Advection equation"
    equation = r"u_t+\beta\,u_x=0,\qquad u(x,0)=\sin x,\ \text{period }2\pi"
    summary = "Pure transport. Trivial for finite differences, but a known failure case for plain PINNs at large speed."
    inputs, low, high = ("x", "t"), (0.0, 0.0), (2 * np.pi, 1.0)
    first, second = (0, 1), ()
    params = (Param("beta", 1.0, "1", "Speed", r"\beta", 0.1, 60, 0.5),)
    unknown = ("beta",)
    baseline_name = "Lax-Wendroff finite differences"
    resolutions = (16, 32, 64, 128, 256, 512, 1024)
    hard = False  # periodicity is imposed through the loss, as in the reference study

    def residual(self, X, u, p, ops):
        return [u["d1"] + p["beta"] * u["d0"]]

    def exact(self, X):
        return np.sin(X[:, 0] - self.p.beta * X[:, 1])

    def ansatz(self, X):
        x, t, zero = X[:, 0], X[:, 1], np.zeros(len(X))
        return np.stack([np.sin(x), np.cos(x), zero]), np.stack([t, zero, np.ones(len(X))])

    def conditions(self):
        g, tt = np.linspace(0, 2 * np.pi, 100), np.linspace(0, 1, 100)
        return [
            (np.stack([g, 0 * g], 1), "u", np.sin(g)),
            (np.stack([0 * tt, tt], 1), "periodic", np.stack([0 * tt + 2 * np.pi, tt], 1)),
        ]

    def baseline(self, n):
        x = 2 * np.pi * np.arange(n) / n
        started = time.perf_counter()
        steps = max(1, int(np.ceil(self.p.beta / (0.8 * x[1]) / 5))) * 5
        C, u, rows = self.p.beta / steps / x[1], np.sin(x), []
        for _ in range(5):
            u = pde.advection(u, C, steps // 5)
            rows.append(u)
        seconds = time.perf_counter() - started
        return (
            np.stack([np.tile(x, 5), np.repeat(0.2 * np.arange(1, 6), n)], 1),
            np.concatenate(rows),
            seconds,
            n * steps,
        )


class Poisson2D(PinnProblem):
    id, title = "poisson", "Poisson equation in 2D"
    equation = r"-(u_{xx}+u_{yy})=2\pi^2k^2\sin(k\pi x)\sin(k\pi y),\qquad u|_{\partial\Omega}=0"
    summary = "An elliptic boundary-value problem. Higher wavenumbers k are harder for the network."
    inputs, low, high = ("x", "y"), (0.0, 0.0), (1.0, 1.0)
    first, second = (0, 1), (0, 1)
    params = (Param("k", 1, "1", "Wavenumber", "k", 1, 6, 1),)
    baseline_name = "Five-point finite differences (sparse direct)"
    resolutions = (5, 9, 17, 33, 65, 129, 257)

    def residual(self, X, u, p, ops):
        k = self.p.k * np.pi
        f = 2 * k**2 * ops.sin(k * X[:, 0]) * ops.sin(k * X[:, 1])
        return [(u["d00"] + u["d11"] + f) * (1 / k**2)]

    def exact(self, X):
        k = self.p.k * np.pi
        return np.sin(k * X[:, 0]) * np.sin(k * X[:, 1])

    def ansatz(self, X):
        x, y = X[:, 0], X[:, 1]
        p, q = x * (1 - x), y * (1 - y)
        return np.zeros((5, len(X))), 16 * np.stack([p * q, (1 - 2 * x) * q, p * (1 - 2 * y), -2 * q, -2 * p])

    def conditions(self):
        g = np.linspace(0, 1, 40)
        o = np.zeros_like(g)
        return [
            (np.concatenate([np.stack(e, 1) for e in ((g, o), (g, o + 1), (o, g), (o + 1, g))]), "u", np.zeros(160))
        ]

    def baseline(self, n):
        k = self.p.k * np.pi
        started = time.perf_counter()
        g = np.linspace(0, 1, n)
        X, Y = np.meshgrid(g, g, indexing="ij")
        problem = PoissonProblem2D(n, n, source=2 * k**2 * np.sin(k * X) * np.sin(k * Y))
        u = problem.solve()
        seconds = time.perf_counter() - started
        return np.stack([X.ravel(), Y.ravel()], 1), u.ravel(), seconds, (n - 2) ** 2

    def strong_baseline(self, n):
        X, u, a, ka = self.baseline(n)
        _, v, b, kb = self.baseline(2 * n - 1)
        fine = v.reshape(2 * n - 1, 2 * n - 1)[::2, ::2].ravel()
        return X, (4 * fine - u) / 3, a + b, ka + kb


class PoissonND(PinnProblem):
    id, title = "poisson-nd", "Poisson equation in d dimensions"
    equation = r"-\sum_{i=1}^d\partial_i^2u=d\,\pi^2\prod_i\sin\pi x_i,\qquad u|_{\partial\Omega}=0"
    summary = "Grids need N^d points; a network's cost grows only linearly with d. This is where neural solvers are expected to have a chance."
    params = (Param("d", 3, "1", "Dimensions", "d", 1, 10, 1),)
    baseline_name = "Finite differences with fast diagonalisation"
    resolutions = (3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, 2049)
    hard = False  # an exact ansatz would hand the network most of this particular solution
    memory_limit = 1.5e9  # bytes for one array; larger grids are not attempted

    def setup(self):
        d = self.p.d
        self.inputs = tuple(f"x{i + 1}" for i in range(d))
        self.low, self.high = np.zeros(d), np.ones(d)
        self.first = self.second = tuple(range(d))

    def residual(self, X, u, p, ops):
        d, f = self.p.d, self.p.d * np.pi**2
        lap = u["d00"]
        for i in range(d):
            f = f * ops.sin(np.pi * X[:, i])
            if i:
                lap = lap + u[f"d{i}{i}"]
        return [(lap + f) * (1 / (d * np.pi**2))]

    def exact(self, X):
        return np.prod(np.sin(np.pi * X), axis=1)

    def conditions(self):
        d = self.p.d
        if d == 1:
            return [(np.array([[0.0], [1.0]]), "u", np.zeros(2))]
        n = 256
        pts = qmc.Sobol(d, scramble=True, seed=17).random_base2(8)[:n]
        face = np.arange(n) % (2 * d)
        pts[np.arange(n), face // 2] = face % 2
        return [(pts, "u", np.zeros(n))]

    def _solve(self, n):
        """Tensor-grid solution by diagonalising the one-dimensional operator in each direction."""
        d, m = self.p.d, n - 2
        if 8 * m**d > self.memory_limit:
            raise MemoryError(f"a grid with {n}^{d} points needs {8 * m**d / 1e9:.3g} GB per array")
        started = time.perf_counter()
        x = np.linspace(0, 1, n)[1:-1]
        h, k = 1 / (n - 1), np.arange(1, m + 1)
        Q = np.sqrt(2 * h) * np.sin(np.pi * np.outer(x, k))
        lam = 4 / h**2 * np.sin(np.pi * k * h / 2) ** 2
        s = np.sin(np.pi * x)
        u = np.full((1,) * d, d * np.pi**2)
        shape = lambda i: tuple(m if j == i else 1 for j in range(d))  # noqa: E731
        for i in range(d):
            u = u * s.reshape(shape(i))
        for i in range(d):
            u = np.moveaxis(np.tensordot(Q, u, axes=(0, i)), 0, i)
        total = np.zeros((1,) * d)
        for i in range(d):
            total = total + lam.reshape(shape(i))
        u /= total
        for i in range(d):
            u = np.moveaxis(np.tensordot(Q, u, axes=(1, i)), 0, i)
        return u, time.perf_counter() - started

    def _nodes(self, m):
        """All interior grid indices, or 20000 of them picked reproducibly."""
        d = self.p.d
        if m**d > 20000:
            return np.random.default_rng(0).integers(0, m, size=(20000, d))
        return np.stack(np.unravel_index(np.arange(m**d), (m,) * d), 1)

    def baseline(self, n):
        u, seconds = self._solve(n)
        idx = self._nodes(n - 2)
        return (idx + 1) / (n - 1), u[tuple(idx.T)], seconds, (n - 2) ** self.p.d

    def strong_baseline(self, n):
        fine, b = self._solve(2 * n - 1)
        coarse, a = self._solve(n)
        idx = self._nodes(n - 2)
        u = (4 * fine[tuple((2 * idx + 1).T)] - coarse[tuple(idx.T)]) / 3
        return (idx + 1) / (n - 1), u, a + b, (n - 2) ** self.p.d + (2 * n - 3) ** self.p.d


PROBLEMS = {cls.id: cls for cls in (Decay, Oscillator, Pendulum, Heat, Burgers, Advection, Poisson2D, PoissonND)}


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------


@dataclass
class PinnResult:
    """A trained network with everything needed to judge it."""

    problem: PinnProblem
    net: JetMLP
    theta: np.ndarray
    constraint: str
    learned: dict
    history: np.ndarray  # rows: evaluation, seconds, total loss
    training_time: float
    evaluations: int
    collocation: np.ndarray
    metrics: dict = field(default_factory=dict)
    backend: str = "numpy"

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = self.net(self.theta, X)[:, 0]
        if self.constraint == "hard":
            A, B = self.problem.ansatz(X)
            out = A[0] + B[0] * out
        return out

    def residual(self, X) -> np.ndarray:
        """Residual of the differential equation at ``X``."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        tape = Tape()
        jets, _ = self.net.forward(self.theta, X)
        u = _fields(self.problem, X, [tape.variable(j[:, 0]) for j in jets], self.constraint)
        p = {**self.problem.p.to_dict(), **self.learned}
        return np.concatenate([r.value for r in self.problem.residual(X, u, p, ops)])


def _fields(problem, X, jets, constraint, convert=lambda a: a):
    """Dictionary of u and its derivatives, after applying the hard-constraint ansatz."""
    names = problem.jet_names()
    if constraint == "soft":
        return dict(zip(names, jets))
    A, B = (convert(a) for a in problem.ansatz(X))
    N, nf = jets, len(problem.first)
    u = {"u": A[0] + B[0] * N[0]}
    for s in range(1, 1 + nf):
        u[names[s]] = A[s] + B[s] * N[0] + B[0] * N[s]
    for q, axis in enumerate(problem.second):
        s, partner = 1 + nf + q, 1 + problem.first.index(axis)
        u[names[s]] = A[s] + B[s] * N[0] + 2 * B[partner] * N[partner] + B[0] * N[s]
    return u


def collocation_points(problem, n, seed=0) -> np.ndarray:
    """Quasi-random (Sobol) points in the training domain."""
    d = len(problem.inputs)
    m = int(np.ceil(np.log2(max(n, 2))))
    pts = qmc.Sobol(d, scramble=True, seed=seed).random_base2(m)[:n]
    return problem.low + pts * (problem.high - problem.low)


class Loss:
    """Total loss and its gradient with respect to the weights and unknown coefficients."""

    def __init__(self, problem, net, X, constraint="hard", weight=10.0, data=None, data_weight=10.0, unknown=()):
        self.problem, self.net, self.X, self.constraint = problem, net, X, constraint
        self.weight, self.data_weight, self.unknown = weight, data_weight, tuple(unknown)
        self.conditions = problem.conditions() if constraint == "soft" else []
        self.data = data
        self.evaluations, self.parts = 0, {}

    def _penalty(self, theta, X, name, target, weight, grad):
        """Mean-square mismatch of one jet at points X; adds its gradient to ``grad``."""
        net, problem = self.net, self.problem
        if name == "periodic":
            pts = np.concatenate([X, target])
            jets, cache = net.forward(theta, pts)
            n = len(X)
            diff = jets[0, :n, 0] - jets[0, n:, 0]
            G = np.zeros_like(jets)
            G[0, :n, 0], G[0, n:, 0] = 2 * weight * diff / n, -2 * weight * diff / n
            grad += net.backward(theta, cache, G)
            return weight * float(np.mean(diff**2))
        jets, cache = net.forward(theta, X)
        tape = Tape()
        v = [tape.variable(j[:, 0]) for j in jets]
        out = _fields(problem, X, v, self.constraint)[name]
        loss = ((out - target) ** 2).mean() * weight
        tape.backward(loss)
        G = np.stack([np.zeros(len(X)) if a.grad is None else np.broadcast_to(a.grad, (len(X),)) for a in v])[
            :, :, None
        ]
        grad += net.backward(theta, cache, G)
        return float(loss.value)

    def __call__(self, z):
        self.evaluations += 1
        n = self.net.n_params
        theta, logs = z[:n], z[n:]
        grad = np.zeros_like(theta)
        jets, cache = self.net.forward(theta, self.X)
        tape = Tape()
        v = [tape.variable(j[:, 0]) for j in jets]
        q = [tape.variable(s) for s in logs]
        # unknown coefficients are positive and learned through their logarithm
        p = {**self.problem.p.to_dict(), **{name: s.exp() for name, s in zip(self.unknown, q)}}
        total = 0.0
        for r in self.problem.residual(self.X, _fields(self.problem, self.X, v, self.constraint), p, ops):
            total = total + (r**2).mean()
        tape.backward(total)
        G = np.stack([np.zeros(len(self.X)) if a.grad is None else np.broadcast_to(a.grad, (len(self.X),)) for a in v])[
            :, :, None
        ]
        grad += self.net.backward(theta, cache, G)
        self.parts = {"residual": float(total.value)}
        value = float(total.value)
        for X, name, target in self.conditions:
            value += self._penalty(theta, X, name, target, self.weight, grad)
        if self.data is not None:
            value += self._penalty(theta, self.data[0], "u", self.data[1], self.data_weight, grad)
        return value, np.concatenate([grad, [0.0 if s.grad is None else float(s.grad) for s in q]])


@one_blas_thread()
def train(
    problem,
    *,
    width=20,
    depth=2,
    collocation=None,
    adam=300,
    lbfgs=1500,
    learning_rate=5e-3,
    constraint=None,
    weight=10.0,
    seed=0,
    unknown=(),
    guess=None,
    data=None,
    data_weight=10.0,
    progress=None,
    time_limit=None,
    backend="numpy",
) -> PinnResult:
    """Train a PINN with Adam followed by L-BFGS, in double precision on the CPU.

    For an inverse problem pass ``unknown`` parameter names, initial ``guess`` values and
    measured ``data = (X, u)``. ``backend="torch"`` computes the loss and its gradient with
    PyTorch instead of SciSim's own NumPy code; the optimisers are the same.
    """
    problem = PROBLEMS[problem]() if isinstance(problem, str) else problem
    d = len(problem.inputs)
    constraint = constraint or ("hard" if getattr(problem, "hard", True) else "soft")
    X = collocation_points(problem, collocation or (64 if d == 1 else 1024), seed)
    net = JetMLP((d, *([width] * depth), 1), problem.low, problem.high, problem.first, problem.second)
    logs = np.log([float((guess or {}).get(k, 1.0)) for k in unknown]) if unknown else np.zeros(0)
    z = np.concatenate([net.init(seed), logs])
    if backend == "numpy":
        loss = Loss(problem, net, X, constraint, weight, data, data_weight, unknown)
    elif backend == "torch":
        from .torch_backend import TorchLoss

        loss = TorchLoss(problem, net, X, constraint, weight, data, data_weight, unknown)
    else:
        raise ValueError(f"unknown backend {backend!r}; use numpy or torch")
    history, started = [], time.perf_counter()
    budget = adam + lbfgs

    class OutOfTime(Exception):
        pass

    best = {"f": np.inf, "z": z}

    def evaluate(v):
        f, g = loss(v)
        now = time.perf_counter() - started
        if np.isfinite(f) and f < best["f"]:
            best["f"], best["z"] = f, v.copy()
        history.append((loss.evaluations, now, f))
        if progress is not None and loss.evaluations % 20 == 0:
            progress(min(0.99, loss.evaluations / budget), message=f"loss {f:.2e}")
        if time_limit is not None and now > time_limit:
            raise OutOfTime
        return f, g

    try:
        m, v2 = np.zeros_like(z), np.zeros_like(z)
        for i in range(1, adam + 1):
            _, g = evaluate(z)
            m, v2 = 0.9 * m + 0.1 * g, 0.999 * v2 + 0.001 * g * g
            z = z - learning_rate * (m / (1 - 0.9**i)) / (np.sqrt(v2 / (1 - 0.999**i)) + 1e-8)
        if lbfgs:
            minimize(
                evaluate,
                z,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": lbfgs, "maxfun": int(1.25 * lbfgs), "maxcor": 50, "ftol": 0.0, "gtol": 1e-10},
            )
    except OutOfTime:
        pass
    z = best["z"]
    learned = {name: float(np.exp(s)) for name, s in zip(unknown, z[net.n_params :])}
    result = PinnResult(
        problem,
        net,
        z[: net.n_params].copy(),
        constraint,
        learned,
        np.array(history),
        time.perf_counter() - started,
        loss.evaluations,
        X,
        backend=backend,
    )
    result.metrics = evaluate_solution(result)
    return result


# --------------------------------------------------------------------------------------------
# Evaluation and comparison with conventional solvers
# --------------------------------------------------------------------------------------------


def test_grid(problem, n=None, box=None) -> np.ndarray:
    """Regular test points, different from the collocation points."""
    low, high = (problem.low, problem.high) if box is None else box
    d = len(problem.inputs)
    if d > 2:
        return low + qmc.Sobol(d, scramble=True, seed=99).random_base2(12) * (np.asarray(high) - low)
    n = n or (1001 if d == 1 else 61)
    axes = [np.linspace(a, b, n) for a, b in zip(low, high)]
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


def relative_l2(u, exact) -> float:
    return float(np.sqrt(np.sum((u - exact) ** 2) / np.sum(exact**2)))


def evaluate_solution(result: PinnResult) -> dict:
    """Prediction error, extrapolation error, residual and cost of a trained PINN."""
    problem = result.problem
    X = test_grid(problem)
    exact = problem.exact(X)
    started = time.perf_counter()
    u = result.predict(X)
    inference = time.perf_counter() - started
    out = {
        "relative_l2": relative_l2(u, exact),
        "max_error": float(np.max(np.abs(u - exact))),
        "residual_rms": float(np.sqrt(np.mean(result.residual(X) ** 2))),
        "training_time_s": result.training_time,
        "inference_time_s": inference,
        "test_points": len(X),
        "loss_evaluations": result.evaluations,
        "parameters": result.net.n_params,
        "residual_point_evaluations": result.evaluations * len(result.collocation),
    }
    box = problem.extrapolation_box()
    if box is not None:
        Xo = test_grid(problem, box=box)
        ref = problem.exact(Xo)
        size = np.sqrt(np.mean(exact**2))
        # scaled by the size of the solution in the training domain, since it may decay to zero outside
        out["extrapolation_error"] = float(np.sqrt(np.mean((result.predict(Xo) - ref) ** 2)) / size)
    return out


def baseline_curve(problem, repeats=3, max_seconds=2.0, strong=False) -> list[dict]:
    """Error and best-of-``repeats`` run time of the conventional solver at each resolution."""
    rows, solve = [], problem.strong_baseline if strong else problem.baseline
    for n in problem.resolutions:
        best = np.inf
        try:
            solution = solve(n)
        except MemoryError:
            break
        if solution is None:
            return []
        for _ in range(repeats):
            solution = solve(n)
            X, u, seconds, unknowns = solution
            best = min(best, seconds)
        exact = problem.exact(X)
        rows.append({"resolution": n, "relative_l2": relative_l2(u, exact), "seconds": best, "unknowns": unknowns})
        expected = best * best / rows[-2]["seconds"] if len(rows) > 1 else best
        if best > max_seconds or expected > 4 * max_seconds:
            break
    return rows


@one_blas_thread()
def compare(result: PinnResult, repeats=3, max_seconds=2.0) -> dict:
    """Time the conventional solver needs to match the PINN's accuracy, and the ratio.

    Two baselines are timed on this machine: the standard method and, where available, the
    same method with Richardson extrapolation. The faster one to reach the target counts,
    so that the network is not compared with a needlessly weak opponent.
    """
    name = result.problem.baseline_name
    curves = {name: baseline_curve(result.problem, repeats, max_seconds)}
    strong = baseline_curve(result.problem, repeats, max_seconds, strong=True)
    if strong:
        curves[f"{name}, Richardson-extrapolated"] = strong
    target, train_s = result.metrics["relative_l2"], result.training_time
    matches = [(r["seconds"], label, r) for label, rows in curves.items() for r in rows if r["relative_l2"] <= target]
    out = {"curves": curves, "pinn_error": target, "pinn_training_s": train_s, "match": None, "time_ratio": None}
    if matches:
        seconds, label, row = min(matches, key=lambda m: m[0])
        out["match"], out["time_ratio"] = {**row, "method": label}, train_s / seconds
        ratio = out["time_ratio"]
        out["verdict"] = (
            f"{label} reaches the network's accuracy (relative error {target:.1e}) in {seconds * 1e3:.3g} ms. "
            + (
                f"Training took {train_s:.3g} s, {ratio:,.0f} times longer."
                if ratio >= 2
                else f"Training took {train_s:.3g} s, {ratio:.2g} times as long."
            )
        )
    else:
        label, row = min(((lab, r) for lab, rows in curves.items() for r in rows), key=lambda m: m[1]["relative_l2"])
        out["verdict"] = (
            f"No tested resolution of {label} reached the network's relative error of {target:.1e}. "
            f"Its best was {row['relative_l2']:.1e} in {row['seconds'] * 1e3:.3g} ms."
        )
    return out
