"""Lorenz, Rössler and Hénon-Heiles systems."""

from __future__ import annotations

import numpy as np

from ..core.accel import jit
from ..core.parameters import Param
from ..core.state import StateVar
from ..core.system import DynamicalSystem, Invariant, SecondOrderSystem


@jit
def _lorenz_kernel(t, y, p, out):
    out[0] = p[0] * (y[1] - y[0])
    out[1] = y[0] * (p[1] - y[2]) - y[1]
    out[2] = y[0] * y[1] - p[2] * y[2]


class Lorenz(DynamicalSystem):
    id = "lorenz"
    title = "Lorenz system"
    lab = "nonlinear"
    summary = "A three-mode model of thermal convection. At the classic parameters every trajectory settles on a strange attractor."
    params = (
        Param("sigma", 10.0, "1", "Prandtl number", r"\sigma", 0.1, 50, 0.1),
        Param("rho", 28.0, "1", "Rayleigh number (scaled)", r"\rho", 0.0, 350, 0.1),
        Param("beta", 8 / 3, "1", "Geometric factor", r"\beta", 0.1, 10, 0.05),
    )
    states = (
        StateVar("x", 1.0, "1", "Convection rate", "x", -30, 30),
        StateVar("y", 1.0, "1", "Horizontal temperature variation", "y", -30, 30),
        StateVar("z", 1.0, "1", "Vertical temperature variation", "z", 0, 60),
    )
    time_unit = "1"
    traits = frozenset({"dissipative", "chaotic"})
    regime = "Reduced model"
    equations = (r"\dot x = \sigma(y-x)", r"\dot y = x(\rho-z)-y", r"\dot z = xy-\beta z")
    derivation = (
        r"Lorenz kept one velocity mode and two temperature modes of Rayleigh-Bénard convection between plates. "
        r"The divergence of the flow is the constant $-(\sigma+1+\beta)$, so phase volumes shrink exponentially and the "
        r"Lyapunov exponents must sum to exactly that number."
    )
    assumptions = (
        "Three-mode truncation: not a quantitative model of real convection away from onset",
        "Dimensionless variables and time",
    )
    limits = (
        r"$\rho<1$: every trajectory tends to the origin (no convection)",
        r"$1<\rho<\rho_H$: two steady rolls $C_\pm$ are stable",
        r"$\rho_H=\sigma(\sigma+\beta+3)/(\sigma-\beta-1)=24.74$: $C_\pm$ lose stability",
    )
    references = (
        "E. N. Lorenz, J. Atmos. Sci. 20, 130 (1963)",
        "J. L. Kaplan, J. A. Yorke, Commun. Math. Phys. 67, 93 (1979)",
        "J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003)",
    )
    default_t_end, default_dt, default_solver = 40.0, 0.005, "rk4"
    phase_pairs = (("x", "z"), ("x", "y"), ("y", "z"))
    presets = {
        "Strange attractor": {"params": {"rho": 28.0}},
        "Steady convection": {"params": {"rho": 12.0}},
        "Transient chaos": {"params": {"rho": 22.0}, "state": {"x": 5.0, "y": 20.0, "z": 10.0}, "t_end": 100.0},
        "No convection": {"params": {"rho": 0.6}, "t_end": 15.0},
        "Periodic window": {"params": {"rho": 160.0}, "t_end": 20.0, "dt": 0.002},
    }
    kernel = staticmethod(_lorenz_kernel)

    def rhs(self, t, y):
        p = self.p
        return np.stack([p.sigma * (y[1] - y[0]), y[0] * (p.rho - y[2]) - y[1], y[0] * y[1] - p.beta * y[2]])

    def divergence(self, y=None):
        return -(self.p.sigma + 1 + self.p.beta)

    def hopf_rho(self) -> float:
        s, b = self.p.sigma, self.p.beta
        return s * (s + b + 3) / (s - b - 1) if s > b + 1 else np.inf

    def equilibria(self):
        p, out = self.p, [("Origin", np.zeros(3))]
        if p.rho > 1:
            c = np.sqrt(p.beta * (p.rho - 1))
            out += [("C+", np.array([c, c, p.rho - 1])), ("C-", np.array([-c, -c, p.rho - 1]))]
        return out


@jit
def _rossler_kernel(t, y, p, out):
    out[0] = -y[1] - y[2]
    out[1] = y[0] + p[0] * y[1]
    out[2] = p[1] + y[2] * (y[0] - p[2])


class Rossler(DynamicalSystem):
    id = "rossler"
    title = "Rössler system"
    lab = "nonlinear"
    summary = "The simplest folded-band attractor: a single nonlinear term and a clean period-doubling route to chaos."
    params = (
        Param("a", 0.2, "1", "a", "a", 0.0, 0.6, 0.01),
        Param("b", 0.2, "1", "b", "b", 0.0, 2.0, 0.01),
        Param("c", 5.7, "1", "c", "c", 0.5, 45.0, 0.1),
    )
    states = (
        StateVar("x", 1.0, "1", "x", "x", -20, 20),
        StateVar("y", 1.0, "1", "y", "y", -20, 20),
        StateVar("z", 0.0, "1", "z", "z", 0, 40),
    )
    time_unit = "1"
    traits = frozenset({"dissipative", "chaotic"})
    regime = "Reduced model"
    equations = (r"\dot x = -y-z", r"\dot y = x+ay", r"\dot z = b+z(x-c)")
    derivation = (
        r"For small $z$ the $(x,y)$ plane is an unstable spiral with growth rate about $a/2$. When $x$ exceeds $c$, $z$ grows "
        r"quickly and folds the trajectory back towards the centre: stretching plus folding."
    )
    assumptions = (
        "A mathematical model, not derived from a specific physical system",
        "Dimensionless variables and time",
    )
    limits = (
        r"$c\approx2.8324$ ($a=b=0.2$): first period doubling",
        r"$c\approx3.8374$: second period doubling",
        r"$c=5.7$: chaotic band",
    )
    references = (
        "O. E. Rössler, Phys. Lett. A 57, 397 (1976)",
        "D. Wilczak, P. Zgliczyński, Found. Comput. Math. 9, 611 (2009)",
        "J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003)",
    )
    default_t_end, default_dt, default_solver = 200.0, 0.01, "rk4"
    phase_pairs = (("x", "y"), ("x", "z"), ("y", "z"))
    presets = {
        "Chaotic band": {"params": {"c": 5.7}},
        "Period 1": {"params": {"c": 2.5}},
        "Period 2": {"params": {"c": 3.5}},
        "Period 4": {"params": {"c": 4.0}},
        "Period 3 window": {"params": {"c": 5.3}, "t_end": 300.0},
    }
    kernel = staticmethod(_rossler_kernel)

    def rhs(self, t, y):
        p = self.p
        return np.stack([-y[1] - y[2], y[0] + p.a * y[1], p.b + y[2] * (y[0] - p.c)])

    def divergence(self, y):
        return self.p.a + y[0] - self.p.c

    def equilibria(self):
        p = self.p
        disc = p.c**2 - 4 * p.a * p.b
        if disc < 0:
            return []
        if p.a == 0:
            return [("Fixed point", np.array([0.0, -p.b / p.c, p.b / p.c]))]
        out = []
        for name, s in (("Inner spiral point", -1), ("Outer point", 1)):
            x = (p.c + s * np.sqrt(disc)) / 2
            out.append((name, np.array([x, -x / p.a, x / p.a])))
        return out


@jit
def _henon_kernel(t, y, p, out):
    out[0], out[1] = y[2], y[3]
    out[2] = -y[0] - 2 * p[0] * y[0] * y[1]
    out[3] = -y[1] - p[0] * (y[0] * y[0] - y[1] * y[1])


class HenonHeiles(SecondOrderSystem):
    id = "henon-heiles"
    title = "Hénon-Heiles system"
    lab = "nonlinear"
    summary = (
        "A star in a galaxy's mean potential. Regular islands and a chaotic sea coexist, and the sea grows with energy."
    )
    params = (Param("lam", 1.0, "1", "Coupling", r"\lambda", 0.0, 1.0, 0.05),)
    states = (
        StateVar("x", 0.0, "1", "x", "x", -1, 1),
        StateVar("y", 0.1, "1", "y", "y", -0.6, 1),
        StateVar("px", 0.49057, "1", "Momentum x", "p_x", -0.6, 0.6),
        StateVar("py", 0.0, "1", "Momentum y", "p_y", -0.6, 0.6),
    )
    time_unit = "1"
    traits = frozenset({"hamiltonian", "separable", "chaotic"})
    regime = "Reduced model"
    equations = (
        r"H=\tfrac12(p_x^2+p_y^2+x^2+y^2)+\lambda\left(x^2y-\tfrac13y^3\right)",
        r"\ddot x=-x-2\lambda xy,\qquad \ddot y=-y-\lambda(x^2-y^2)",
    )
    derivation = (
        r"The cubic term is the lowest-order departure from a harmonic potential with threefold symmetry. Whether a second integral "
        r"besides $H$ exists decides if a Poincaré section shows curves or scattered points."
    )
    assumptions = ("Dimensionless model potential", r"Bounded motion only for $H<1/6$ (with $\lambda=1$)")
    limits = (
        r"$\lambda=0$: two independent oscillators",
        r"$H=1/12$: almost all section curves are smooth",
        r"$H=1/8$: about half of the section is chaotic",
        r"$H\to1/6$: chaos nearly everywhere",
    )
    references = ("M. Hénon, C. Heiles, Astronomical Journal 69, 73 (1964)",)
    default_t_end, default_dt, default_solver = 200.0, 0.02, "yoshida4"
    phase_pairs = (("y", "py"), ("x", "px"), ("x", "y"))
    presets = {
        "Energy 1/8, regular": {"state": {"x": 0.0, "y": 0.1, "px": 0.4906, "py": 0.0}},
        "Energy 1/8, chaotic": {"state": {"x": 0.0, "y": -0.25, "px": 0.42056, "py": 0.0}},
        "Energy 1/6, chaotic": {"state": {"x": 0.0, "y": 0.1, "px": 0.5686, "py": 0.0}},
    }
    kernel = staticmethod(_henon_kernel)

    def accel(self, q):
        lam = self.p.lam
        return np.stack([-q[0] - 2 * lam * q[0] * q[1], -q[1] - lam * (q[0] * q[0] - q[1] * q[1])])

    def energy(self, t, y):
        return 0.5 * (y[2] ** 2 + y[3] ** 2 + y[0] ** 2 + y[1] ** 2) + self.p.lam * (y[0] ** 2 * y[1] - y[1] ** 3 / 3)

    def invariants(self):
        return [Invariant("Energy", "1", self.energy, "H")]

    def on_section(self, energy, y, py):
        """State on the plane x = 0 with px > 0 and the given energy, or ``None``."""
        px2 = 2 * energy - py**2 - y**2 + 2 / 3 * self.p.lam * y**3
        return np.array([0.0, y, np.sqrt(px2), py]) if px2 >= 0 else None

    def equilibria(self):
        out = [("Origin", np.zeros(4))]
        if self.p.lam > 0:
            for k in range(3):
                a = np.pi / 2 + 2 * np.pi * k / 3
                out.append((f"Saddle {k + 1}", np.array([np.cos(a), np.sin(a), 0, 0]) / self.p.lam))
        return out

    def geometry(self, y):
        return {"points": y[None, :2], "links": [], "fixed": [], "trail": [0], "size": [8], "extent": 1.05}
