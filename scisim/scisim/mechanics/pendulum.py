"""Simple and double pendulum."""

from __future__ import annotations

import numpy as np
from scipy.special import ellipj, ellipk, ellipkinc

from ..core.accel import jit
from ..core.parameters import Param
from ..core.state import StateVar
from ..core.system import DynamicalSystem, Invariant, SecondOrderSystem


@jit
def _pendulum_kernel(t, y, p, out):
    out[0] = y[1]
    out[1] = -(p[2] / p[1]) * np.sin(y[0])


class SimplePendulum(SecondOrderSystem):
    id = "simple-pendulum"
    title = "Simple pendulum"
    lab = "mechanics"
    summary = "A point mass on a rigid massless rod. The full restoring force, proportional to sin θ, is kept, so the period depends on the amplitude."
    params = (
        Param("m", 1.0, "kg", "Bob mass", "m", 0.01, 100, 0.1),
        Param("L", 1.0, "m", "Rod length", "L", 0.05, 50, 0.05),
        Param("g", 9.81, "m/s^2", "Gravity", "g", 0.1, 50, 0.01),
    )
    states = (
        StateVar("theta", 1.0, "rad", "Angle", r"\theta", -3.14, 3.14),
        StateVar("omega", 0.0, "1/s", "Angular velocity", r"\omega", -12, 12),
    )
    equations = (r"\ddot\theta = -\frac{g}{L}\sin\theta", r"E = \tfrac12 m L^2\dot\theta^2 + m g L (1-\cos\theta)")
    derivation = (
        r"With one coordinate $\theta$ the Lagrangian is $\mathcal L=\tfrac12 mL^2\dot\theta^2-mgL(1-\cos\theta)$. "
        r"The Euler-Lagrange equation $\frac{d}{dt}(mL^2\dot\theta)=-mgL\sin\theta$ gives the equation of motion. "
        r"Its solution is $\theta=2\arcsin[k\,\mathrm{sn}(\sqrt{g/L}\,t+u_0,k)]$ with $k=\sin(\theta_{\max}/2)$."
    )
    assumptions = ("Rigid, massless rod; point mass", "No friction or air drag", "Uniform gravity, planar motion")
    limits = (
        r"Small angles: harmonic motion with $T_0=2\pi\sqrt{L/g}$",
        r"Any amplitude: $T = 4\sqrt{L/g}\,K(k)$, which diverges as $\theta_{\max}\to\pi$",
        r"$E > 2mgL$: the pendulum rotates instead of swinging",
    )
    references = ("H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002)",)
    default_t_end, default_dt, default_solver = 20.0, 0.01, "verlet"
    phase_pairs = (("theta", "omega"),)
    presets = {
        "Small swing": {"state": {"theta": 0.1, "omega": 0.0}},
        "Large swing": {"state": {"theta": 2.8, "omega": 0.0}},
        "Over the top": {"state": {"theta": 0.0, "omega": 6.6}},
        "Euler gains energy": {"state": {"theta": 1.0, "omega": 0.0}, "solver": "euler", "dt": 0.02},
    }
    kernel = staticmethod(_pendulum_kernel)

    def accel(self, q):
        return -(self.p.g / self.p.L) * np.sin(q)

    def energy(self, t, y):
        p = self.p
        return 0.5 * p.m * p.L**2 * y[1] ** 2 + p.m * p.g * p.L * (1 - np.cos(y[0]))

    def invariants(self):
        return [Invariant("Energy", "J", self.energy, "E")]

    def small_angle_period(self) -> float:
        return 2 * np.pi * np.sqrt(self.p.L / self.p.g)

    def period_exact(self, theta_max: float) -> float:
        """Exact libration period for amplitude ``theta_max``."""
        return 4 * np.sqrt(self.p.L / self.p.g) * ellipk(np.sin(theta_max / 2) ** 2)

    def exact(self, t, y0):
        Omega = np.sqrt(self.p.g / self.p.L)
        turns = np.round(y0[0] / (2 * np.pi))
        half = (y0[0] - 2 * np.pi * turns) / 2
        k = np.hypot(np.sin(half), y0[1] / (2 * Omega))
        if k == 0:
            return np.vstack([np.full_like(t, y0[0]), np.zeros_like(t)])
        if abs(k - 1) < 1e-9:
            return None  # separatrix
        if k < 1:
            phi0 = np.arctan2(np.sin(half) / k, y0[1] / (2 * k * Omega))
            sn, cn, _, _ = ellipj(Omega * (t - t[0]) + ellipkinc(phi0, k**2), k**2)
            theta, omega = 2 * np.arcsin(np.clip(k * sn, -1, 1)), 2 * k * Omega * cn
        else:
            sign, m = np.sign(y0[1]), 1 / k**2
            _, _, dn, am = ellipj(k * Omega * (t - t[0]) + ellipkinc(sign * half, m), m)
            theta, omega = 2 * sign * am, 2 * sign * k * Omega * dn
        return np.vstack([theta + 2 * np.pi * turns, omega])

    def equilibria(self):
        return [("Hanging", np.array([0.0, 0.0])), ("Upright", np.array([np.pi, 0.0]))]

    def geometry(self, y):
        L = self.p.L
        bob = np.stack([L * np.sin(y[0]), -L * np.cos(y[0])])
        return {
            "points": np.stack([np.zeros_like(bob), bob]),
            "links": [[0, 1, "rod"]],
            "fixed": [0],
            "trail": [1],
            "size": [4, 11],
            "extent": 1.15 * L,
        }


@jit
def _double_kernel(t, y, p, out):
    m1, m2, L1, L2, g = p[0], p[1], p[2], p[3], p[4]
    s, c = np.sin(y[0] - y[1]), np.cos(y[0] - y[1])
    D = m1 + m2 * s * s
    w1 = (L2 * y[2] - L1 * y[3] * c) / (L1 * L1 * L2 * D)
    w2 = ((m1 + m2) * L1 * y[3] - m2 * L2 * y[2] * c) / (m2 * L1 * L2 * L2 * D)
    coupling = m2 * L1 * L2 * w1 * w2 * s
    out[0] = w1
    out[1] = w2
    out[2] = -coupling - (m1 + m2) * g * L1 * np.sin(y[0])
    out[3] = coupling - m2 * g * L2 * np.sin(y[1])


class DoublePendulum(DynamicalSystem):
    id = "double-pendulum"
    title = "Double pendulum"
    lab = "mechanics"
    summary = "Two linked pendula: regular at low energy, chaotic at high energy. Written in canonical variables."
    params = (
        Param("m1", 1.0, "kg", "Upper mass", "m_1", 0.05, 20, 0.05),
        Param("m2", 1.0, "kg", "Lower mass", "m_2", 0.05, 20, 0.05),
        Param("L1", 1.0, "m", "Upper rod", "L_1", 0.1, 10, 0.05),
        Param("L2", 1.0, "m", "Lower rod", "L_2", 0.1, 10, 0.05),
        Param("g", 9.81, "m/s^2", "Gravity", "g", 0.0, 50, 0.01),
    )
    states = (
        StateVar("theta1", 2.0, "rad", "Upper angle", r"\theta_1", -3.14, 3.14),
        StateVar("theta2", 2.5, "rad", "Lower angle", r"\theta_2", -3.14, 3.14),
        StateVar("p1", 0.0, "kg*m^2/s", "Upper momentum", "p_1", -30, 30),
        StateVar("p2", 0.0, "kg*m^2/s", "Lower momentum", "p_2", -30, 30),
    )
    traits = frozenset({"hamiltonian", "chaotic"})
    equations = (
        r"\dot\theta_1 = \frac{L_2 p_1 - L_1 p_2\cos\Delta}{L_1^2L_2\,(m_1+m_2\sin^2\Delta)},\qquad \Delta=\theta_1-\theta_2",
        r"\dot\theta_2 = \frac{(m_1+m_2)L_1p_2 - m_2L_2p_1\cos\Delta}{m_2L_1L_2^2\,(m_1+m_2\sin^2\Delta)}",
        r"\dot p_1 = -m_2L_1L_2\dot\theta_1\dot\theta_2\sin\Delta-(m_1+m_2)gL_1\sin\theta_1",
        r"\dot p_2 = \phantom{-}m_2L_1L_2\dot\theta_1\dot\theta_2\sin\Delta-m_2gL_2\sin\theta_2",
    )
    derivation = (
        r"From $\mathcal L=\tfrac12(m_1+m_2)L_1^2\dot\theta_1^2+\tfrac12m_2L_2^2\dot\theta_2^2+m_2L_1L_2\dot\theta_1\dot\theta_2\cos\Delta"
        r"+(m_1+m_2)gL_1\cos\theta_1+m_2gL_2\cos\theta_2$, the momenta are $p_i=\partial\mathcal L/\partial\dot\theta_i$ and "
        r"$\dot p_i=\partial\mathcal L/\partial\theta_i$. The kinetic energy depends on $\Delta$, so the Hamiltonian is not separable. "
        r"The test-suite re-derives these equations with SymPy."
    )
    assumptions = ("Rigid massless rods; point masses", "No friction", "Planar motion")
    limits = (
        r"Small angles, equal masses and rods: normal modes $\omega^2=(2\mp\sqrt2)\,g/L$",
        r"$g=0$: total angular momentum $p_1+p_2$ is conserved and the motion is regular",
        r"$m_2\to0$: the upper pendulum is a simple pendulum",
    )
    references = (
        "T. Stachowiak, T. Okada, Chaos, Solitons & Fractals 29, 417 (2006)",
        "T. Shinbrot, C. Grebogi, J. Wisdom, J. A. Yorke, Am. J. Phys. 60, 491 (1992)",
    )
    default_t_end, default_dt, default_solver = 20.0, 0.005, "implicit-midpoint"
    phase_pairs = (("theta1", "p1"), ("theta2", "p2"), ("theta1", "theta2"))
    presets = {
        "Chaotic": {"state": {"theta1": 2.0, "theta2": 2.5}},
        "Regular, small angles": {"state": {"theta1": 0.2, "theta2": 0.28}},
        "Slow normal mode": {"state": {"theta1": 0.1, "theta2": 0.1 * 2**0.5}},
        "Fast normal mode": {"state": {"theta1": 0.1, "theta2": -0.1 * 2**0.5}},
        "No gravity": {"params": {"g": 0.0}, "state": {"theta1": 0.5, "theta2": 1.5, "p1": 4.0, "p2": 1.0}},
    }
    kernel = staticmethod(_double_kernel)

    def velocities(self, y):
        p = self.p
        s, c = np.sin(y[0] - y[1]), np.cos(y[0] - y[1])
        D = p.m1 + p.m2 * s * s
        w1 = (p.L2 * y[2] - p.L1 * y[3] * c) / (p.L1 * p.L1 * p.L2 * D)
        w2 = ((p.m1 + p.m2) * p.L1 * y[3] - p.m2 * p.L2 * y[2] * c) / (p.m2 * p.L1 * p.L2 * p.L2 * D)
        return w1, w2, s

    def momenta(self, theta1, theta2, omega1, omega2):
        """Canonical momenta for given angular velocities."""
        p = self.p
        c = np.cos(theta1 - theta2)
        return (
            (p.m1 + p.m2) * p.L1**2 * omega1 + p.m2 * p.L1 * p.L2 * omega2 * c,
            p.m2 * p.L2**2 * omega2 + p.m2 * p.L1 * p.L2 * omega1 * c,
        )

    def rhs(self, t, y):
        p = self.p
        w1, w2, s = self.velocities(y)
        coupling = p.m2 * p.L1 * p.L2 * w1 * w2 * s
        return np.stack(
            [w1, w2, -coupling - (p.m1 + p.m2) * p.g * p.L1 * np.sin(y[0]), coupling - p.m2 * p.g * p.L2 * np.sin(y[1])]
        )

    def energy(self, t, y):
        p = self.p
        w1, w2, _ = self.velocities(y)
        kinetic = 0.5 * (y[2] * w1 + y[3] * w2)
        return kinetic - (p.m1 + p.m2) * p.g * p.L1 * np.cos(y[0]) - p.m2 * p.g * p.L2 * np.cos(y[1])

    def _energy_scale(self, y0):
        p = self.p
        w1, w2, _ = self.velocities(y0)
        return abs(0.5 * (y0[2] * w1 + y0[3] * w2)) + (p.m1 + p.m2) * p.g * p.L1 + p.m2 * p.g * p.L2

    def invariants(self):
        out = [
            Invariant(
                "Energy",
                "J",
                self.energy,
                "E",
                self._energy_scale,
                "relative to the sum of kinetic and potential energy scales",
            )
        ]
        if isinstance(self.p.g, float) and self.p.g == 0:
            out.append(Invariant("Angular momentum", "kg*m^2/s", lambda t, y: y[2] + y[3], "p_1+p_2"))
        return out

    def equilibria(self):
        return [
            (name, np.array([a, b, 0.0, 0.0]))
            for name, a, b in (
                ("Both hanging", 0, 0),
                ("Upper hanging, lower upright", 0, np.pi),
                ("Upper upright, lower hanging", np.pi, 0),
                ("Both upright", np.pi, np.pi),
            )
        ]

    def geometry(self, y):
        p = self.p
        a = np.stack([p.L1 * np.sin(y[0]), -p.L1 * np.cos(y[0])])
        b = a + np.stack([p.L2 * np.sin(y[1]), -p.L2 * np.cos(y[1])])
        return {
            "points": np.stack([np.zeros_like(a), a, b]),
            "links": [[0, 1, "rod"], [1, 2, "rod"]],
            "fixed": [0],
            "trail": [2],
            "size": [4, 10, 10],
            "extent": 1.1 * (p.L1 + p.L2),
        }
