"""Coupled, damped and driven oscillators."""

from __future__ import annotations

import numpy as np

from ..core.accel import jit
from ..core.parameters import Param
from ..core.state import StateVar
from ..core.system import DynamicalSystem, Invariant, SecondOrderSystem


@jit
def _chain_kernel(t, y, p, out):
    n = int(p[0])
    m, k, kc = p[1], p[2], p[3]
    for i in range(n):
        a = -k * y[i]
        if i > 0:
            a -= kc * (y[i] - y[i - 1])
        if i < n - 1:
            a -= kc * (y[i] - y[i + 1])
        out[i] = y[n + i]
        out[n + i] = a / m


class CoupledOscillators(SecondOrderSystem):
    id = "coupled-oscillators"
    title = "Coupled oscillators"
    lab = "mechanics"
    summary = "Equal masses, each tied to its own rest position and to its neighbours by springs. Energy travels between them."
    params = (
        Param("n", 2, "1", "Number of masses", "N", 2, 8, 1),
        Param("m", 1.0, "kg", "Mass", "m", 0.05, 20, 0.05),
        Param("k", 10.0, "N/m", "Anchor spring", "k", 0.0, 500, 0.5),
        Param("kc", 1.0, "N/m", "Coupling spring", "k_c", 0.0, 500, 0.1),
    )
    equations = (
        r"m\ddot x_i = -k x_i - k_c\,(x_i-x_{i-1}) - k_c\,(x_i-x_{i+1})",
        r"\omega_j^2 = \frac{k + 2k_c\,(1-\cos(j\pi/N))}{m},\quad j=0,\dots,N-1",
    )
    derivation = (
        r"The potential is $V=\tfrac k2\sum x_i^2+\tfrac{k_c}2\sum(x_{i+1}-x_i)^2$, so $m\ddot{\mathbf x}=-\mathbf K\mathbf x$ "
        r"with $\mathbf K=k\mathbf I+k_c\mathbf L$ and $\mathbf L$ the Laplacian of a path of $N$ nodes. Its eigenvectors are the normal modes."
    )
    assumptions = ("Ideal linear springs", "Identical masses, motion along one line", "No friction")
    limits = (
        r"$k_c=0$: independent oscillators at $\sqrt{k/m}$",
        r"Weak coupling, $N=2$: beats at $\omega_1-\omega_0\approx k_c/\sqrt{km}$",
        r"$k=0$: the lowest mode is free translation",
    )
    references = ("H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002)",)
    default_t_end, default_dt, default_solver = 30.0, 0.01, "verlet"
    phase_pairs = (("x1", "v1"), ("x2", "v2"), ("x1", "x2"))
    presets = {
        "Beats": {"params": {"n": 2, "kc": 1.0}, "state": {"x1": 0.1, "x2": 0.0}},
        "In-phase mode": {"params": {"n": 2, "kc": 1.0}, "state": {"x1": 0.1, "x2": 0.1}},
        "Out-of-phase mode": {"params": {"n": 2, "kc": 1.0}, "state": {"x1": 0.1, "x2": -0.1}},
        "Pulse on a chain": {"params": {"n": 8, "k": 0.5, "kc": 40.0}, "state": {"x1": 0.1}},
    }
    kernel = staticmethod(_chain_kernel)

    def state_vars(self):
        n = self.p.n
        return [
            StateVar(f"x{i + 1}", 0.1 if i == 0 else 0.0, "m", f"Position {i + 1}", f"x_{i + 1}", -1, 1)
            for i in range(n)
        ] + [StateVar(f"v{i + 1}", 0.0, "m/s", f"Velocity {i + 1}", f"v_{i + 1}", -5, 5) for i in range(n)]

    def accel(self, q):
        p = self.p
        out = -(p.k / p.m) * q
        pull = (p.kc / p.m) * (q[1:] - q[:-1])
        out[:-1] = out[:-1] + pull
        out[1:] = out[1:] - pull
        return out

    def stiffness(self) -> np.ndarray:
        n = self.p.n
        lap = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        lap[0, 0] = lap[-1, -1] = 1
        return self.p.k * np.eye(n) + self.p.kc * lap

    def normal_modes(self):
        """Angular frequencies (ascending) and orthonormal mode shapes (columns)."""
        w2, modes = np.linalg.eigh(self.stiffness() / self.p.m)
        return np.sqrt(np.maximum(w2, 0)), modes

    def exact(self, t, y0):
        n = self.p.n
        w, U = self.normal_modes()
        a, b = U.T @ y0[:n], U.T @ y0[n:]
        tau = t - t[0]
        wt = np.outer(w, tau)
        sinc = np.where(w[:, None] > 1e-12, np.sin(wt) / np.where(w > 1e-12, w, 1)[:, None], tau)
        x = U @ (a[:, None] * np.cos(wt) + b[:, None] * sinc)
        v = U @ (-(a * w)[:, None] * np.sin(wt) + b[:, None] * np.cos(wt))
        return np.vstack([x, v])

    def energy(self, t, y):
        p, n = self.p, self.p.n
        x, v = y[:n], y[n:]
        return (
            0.5 * p.m * (v**2).sum(axis=0)
            + 0.5 * p.k * (x**2).sum(axis=0)
            + 0.5 * p.kc * ((x[1:] - x[:-1]) ** 2).sum(axis=0)
        )

    def invariants(self):
        return [Invariant("Energy", "J", self.energy, "E")]

    def equilibria(self):
        return [("All at rest", np.zeros(2 * self.p.n))]

    def geometry(self, y):
        n = self.p.n
        spacing = 1.0
        scale = 0.35 / max(1e-12, float(np.max(np.abs(y[:n]))))
        pts = [np.stack([i * spacing + scale * y[i], np.zeros_like(y[i])]) for i in range(n)]
        anchors = [np.stack([np.full_like(y[0], i * spacing), np.full_like(y[0], 0.55)]) for i in range(n)]
        links = [[i, i + 1, "spring"] for i in range(n - 1)] + [[i, n + i, "spring"] for i in range(n)]
        return {
            "points": np.stack(pts + anchors),
            "links": links,
            "fixed": list(range(n, 2 * n)),
            "trail": [],
            "size": [10] * n + [4] * n,
            "note": f"displacements drawn {scale:.3g} times larger",
        }


@jit
def _damped_kernel(t, y, p, out):
    out[0] = y[1]
    out[1] = -(p[1] * y[0] + p[2] * y[1]) / p[0]
    out[2] = p[2] * y[1] * y[1]


class DampedOscillator(DynamicalSystem):
    id = "damped-oscillator"
    title = "Damped harmonic oscillator"
    lab = "mechanics"
    summary = "Linear friction drains the energy. The dissipated heat is integrated too, so the energy balance can be checked."
    params = (
        Param("m", 1.0, "kg", "Mass", "m", 0.05, 20, 0.05),
        Param("k", 25.0, "N/m", "Spring constant", "k", 0.0, 500, 0.5),
        Param("c", 0.6, "kg/s", "Damping", "c", 0.0, 100, 0.05),
    )
    states = (
        StateVar("x", 1.0, "m", "Position", "x", -5, 5),
        StateVar("v", 0.0, "m/s", "Velocity", "v", -20, 20),
        StateVar("Q", 0.0, "J", "Dissipated energy", "Q", 0, 0),
    )
    core_dim = 2
    traits = frozenset({"dissipative"})
    equations = (r"m\ddot x + c\dot x + kx = 0", r"\dot Q = c\,\dot x^2,\qquad E + Q = \text{const}")
    derivation = (
        r"With $\gamma=c/2m$ and $\omega_0^2=k/m$, trying $x=e^{st}$ gives $s=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}$: "
        r"oscillation with a decaying envelope for $\gamma<\omega_0$, two real decay rates for $\gamma>\omega_0$. "
        r"Since $\dot E=-c\dot x^2$, the sum of $E$ and the heat $Q$ is conserved."
    )
    assumptions = ("Friction proportional to velocity", "Ideal linear spring")
    limits = (
        r"$c=0$: harmonic motion at $\omega_0=\sqrt{k/m}$",
        r"$c=2\sqrt{km}$: critical damping",
        r"$c\gg2\sqrt{km}$: slow decay at rate $k/c$ (stiff for explicit solvers)",
    )
    references = ("L. D. Landau, E. M. Lifshitz, Mechanics, 3rd ed. (Butterworth-Heinemann, 1976)",)
    default_t_end, default_dt, default_solver = 15.0, 0.01, "rk4"
    phase_pairs = (("x", "v"),)
    presets = {
        "Underdamped": {"params": {"c": 0.6}},
        "Critically damped": {"params": {"c": 10.0}, "t_end": 4.0},
        "Overdamped": {"params": {"c": 40.0}, "t_end": 8.0},
        "Undamped": {"params": {"c": 0.0}},
    }
    kernel = staticmethod(_damped_kernel)

    def rhs(self, t, y):
        p = self.p
        return np.stack([y[1], -(p.k * y[0] + p.c * y[1]) / p.m, p.c * y[1] * y[1]])

    def energy(self, t, y):
        return 0.5 * self.p.m * y[1] ** 2 + 0.5 * self.p.k * y[0] ** 2

    def invariants(self):
        return [Invariant("Energy + heat", "J", lambda t, y: self.energy(t, y) + y[2], "E+Q")]

    def observables(self, t, y):
        return {"Mechanical energy": (self.energy(t, y), "J")}

    def damping_ratio(self) -> float:
        return self.p.c / (2 * np.sqrt(self.p.k * self.p.m))

    def exact(self, t, y0):
        p = self.p
        tau = t - t[0]
        g, D = p.c / (2 * p.m), (p.c / (2 * p.m)) ** 2 - p.k / p.m
        s = np.sqrt(abs(D))
        if s * max(tau[-1], 1e-300) < 1e-6:
            C, S = np.ones_like(tau), tau
        elif D < 0:
            C, S = np.cos(s * tau), np.sin(s * tau) / s
        else:  # written with decaying exponentials only, so nothing overflows
            up, down = np.exp((s - g) * tau), np.exp(-(s + g) * tau)
            x = y0[0] * (up + down) / 2 + (y0[1] + g * y0[0]) * (up - down) / (2 * s)
            v = y0[1] * (up + down) / 2 - (g * y0[1] + p.k / p.m * y0[0]) * (up - down) / (2 * s)
            return np.vstack([x, v, self._heat(y0, x, v)])
        decay = np.exp(-g * tau)
        x = decay * (y0[0] * C + (y0[1] + g * y0[0]) * S)
        v = decay * (y0[1] * C - (g * y0[1] + p.k / p.m * y0[0]) * S)
        return np.vstack([x, v, self._heat(y0, x, v)])

    def _heat(self, y0, x, v):
        p = self.p
        if p.c == 0:
            return np.full_like(x, y0[2])
        return y0[2] + 0.5 * (p.m * y0[1] ** 2 + p.k * y0[0] ** 2) - 0.5 * (p.m * v**2 + p.k * x**2)

    def equilibria(self):
        return [("At rest", np.zeros(3))]

    def geometry(self, y):
        x = y[0]
        reach = max(1e-9, float(np.max(np.abs(x))))
        wall = np.stack([np.full_like(x, -2.2 * reach), np.zeros_like(x)])
        return {
            "points": np.stack([wall, np.stack([x, np.zeros_like(x)])]),
            "links": [[0, 1, "spring"]],
            "fixed": [0],
            "trail": [],
            "size": [5, 13],
            "extent": 2.4 * reach,
        }


@jit
def _driven_kernel(t, y, p, out):
    m, k, c, beta, F0, w = p[0], p[1], p[2], p[3], p[4], p[5]
    force = F0 * np.cos(w * t)
    out[0] = y[1]
    out[1] = (force - c * y[1] - k * y[0] - beta * y[0] * y[0] * y[0]) / m
    out[2] = force * y[1] - c * y[1] * y[1]


class DrivenOscillator(DynamicalSystem):
    id = "driven-oscillator"
    title = "Driven oscillator"
    lab = "mechanics"
    summary = "A damped oscillator pushed by a periodic force. An optional cubic spring term turns it into the Duffing oscillator."
    params = (
        Param("m", 1.0, "kg", "Mass", "m", 0.05, 20, 0.05),
        Param(
            "k",
            4.0,
            "N/m",
            "Spring constant",
            "k",
            -10,
            100,
            0.1,
            help="Negative values give a double-well potential when the cubic term is positive.",
        ),
        Param("c", 0.3, "kg/s", "Damping", "c", 0.0, 10, 0.01),
        Param("beta", 0.0, "N/m^3", "Cubic stiffness", r"\beta", 0.0, 50, 0.1),
        Param("F0", 1.0, "N", "Drive amplitude", "F_0", 0.0, 20, 0.05),
        Param("w", 1.9, "1/s", "Drive frequency", r"\omega_d", 0.05, 20, 0.05),
    )
    states = (
        StateVar("x", 0.0, "m", "Position", "x", -5, 5),
        StateVar("v", 0.0, "m/s", "Velocity", "v", -10, 10),
        StateVar("W", 0.0, "J", "Net work done", "W", 0, 0),
    )
    core_dim = 2
    traits = frozenset({"dissipative", "forced"})
    equations = (
        r"m\ddot x + c\dot x + kx + \beta x^3 = F_0\cos(\omega_d t)",
        r"\dot W = F_0\cos(\omega_dt)\,\dot x - c\dot x^2,\qquad E - W = \text{const}",
        r"A = \frac{F_0}{\sqrt{(k-m\omega_d^2)^2+(c\,\omega_d)^2}}\quad(\beta=0)",
    )
    derivation = (
        r"For $\beta=0$, inserting $x=\mathrm{Re}\,\tilde Ae^{i\omega_dt}$ gives $\tilde A=F_0/(k-m\omega_d^2+ic\omega_d)$. "
        r"The complete solution adds the free damped motion that matches the initial conditions. "
        r"With $E=\tfrac12m\dot x^2+\tfrac12kx^2+\tfrac14\beta x^4$, the work theorem reads $\dot E=\dot W$."
    )
    assumptions = (
        "Friction proportional to velocity",
        "The drive is unaffected by the oscillator",
        "Cubic spring law when beta is not zero",
    )
    limits = (
        r"$\beta=0$: amplitude and phase from the linear response formula",
        r"$\omega_d\to0$: static displacement $F_0/k$",
        r"$F_0=0$: the damped oscillator",
        r"$k<0,\ \beta>0$: double well with chaotic bands (Duffing)",
    )
    references = (
        "S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015)",
        "Y. Ueda, J. Stat. Phys. 20, 181 (1979)",
        "J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003)",
    )
    default_t_end, default_dt, default_solver = 60.0, 0.01, "rk4"
    phase_pairs = (("x", "v"),)
    presets = {
        "Near resonance": {"params": {"k": 4.0, "c": 0.3, "beta": 0.0, "F0": 1.0, "w": 1.9}},
        "Far below resonance": {"params": {"k": 4.0, "c": 0.3, "beta": 0.0, "F0": 1.0, "w": 0.4}},
        "Duffing, periodic": {
            "params": {"k": -1.0, "beta": 1.0, "c": 0.3, "F0": 0.2, "w": 1.2},
            "state": {"x": 1.0},
            "t_end": 120.0,
        },
        "Duffing, chaotic": {
            "params": {"k": -1.0, "beta": 1.0, "c": 0.3, "F0": 0.5, "w": 1.2},
            "state": {"x": 1.0},
            "t_end": 200.0,
        },
        "Ueda, chaotic": {
            "params": {"k": 0.0, "beta": 1.0, "c": 0.05, "F0": 7.5, "w": 1.0},
            "state": {"x": 3.0, "v": 4.0},
            "t_end": 120.0,
        },
    }
    kernel = staticmethod(_driven_kernel)

    @property
    def period(self):
        return 2 * np.pi / self.p.w

    def rhs(self, t, y):
        p = self.p
        force = p.F0 * np.cos(p.w * t)
        return np.stack(
            [
                y[1],
                (force - p.c * y[1] - p.k * y[0] - p.beta * y[0] * y[0] * y[0]) / p.m,
                force * y[1] - p.c * y[1] * y[1],
            ]
        )

    def energy(self, t, y):
        p = self.p
        return 0.5 * p.m * y[1] ** 2 + 0.5 * p.k * y[0] ** 2 + 0.25 * p.beta * y[0] ** 4

    def _scale(self, y0):
        p = self.p
        size = max(abs(y0[0]), p.F0 / max(abs(p.k), p.c * p.w, 1e-9) if p.k > 0 else 1.0)
        return max(abs(self.energy(0.0, y0)), 0.5 * abs(p.k) * size**2, 0.25 * p.beta * size**4, 1e-12)

    def invariants(self):
        return [Invariant("Energy - work", "J", lambda t, y: self.energy(t, y) - y[2], "E-W", self._scale)]

    def observables(self, t, y):
        return {"Mechanical energy": (self.energy(t, y), "J")}

    def steady_state(self):
        """Amplitude and phase lag of the linear (beta = 0) response."""
        p = self.p
        z = p.F0 / complex(p.k - p.m * p.w**2, p.c * p.w)
        return abs(z), -np.angle(z)

    def exact(self, t, y0):
        p = self.p
        if p.beta != 0 or p.k < 0 or (p.c == 0 and np.isclose(p.k, p.m * p.w**2)):
            return None
        A, lag = self.steady_state()
        xp, vp = A * np.cos(p.w * t - lag), -A * p.w * np.sin(p.w * t - lag)
        free = DampedOscillator(m=p.m, k=p.k, c=p.c).exact(t, np.array([y0[0] - xp[0], y0[1] - vp[0], 0.0]))
        x, v = free[0] + xp, free[1] + vp
        E = 0.5 * p.m * v**2 + 0.5 * p.k * x**2
        return np.vstack([x, v, y0[2] + E - self.energy(t[0], y0)])

    def equilibria(self):
        p = self.p
        out = [("Origin", np.zeros(3))]
        if p.beta > 0 and p.k < 0:
            x = np.sqrt(-p.k / p.beta)
            out += [("Right well", np.array([x, 0, 0])), ("Left well", np.array([-x, 0, 0]))]
        return out

    geometry = DampedOscillator.geometry
