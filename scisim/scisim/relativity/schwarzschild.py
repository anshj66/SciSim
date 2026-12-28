r"""Geodesics of the Schwarzschild metric in geometric units, G = c = M = 1.

Radii are in units of :math:`r_g=GM/c^2` (the horizon is at r = 2) and times in units of
:math:`GM/c^3`. All motion is in the equatorial plane, which is no restriction because
the metric is spherically symmetric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk

from ..core.accel import jit
from ..core.parameters import Param
from ..core.state import StateVar
from ..core.system import DynamicalSystem, Invariant
from ..solvers.ode import SOLVERS

HORIZON, PHOTON_SPHERE, MARGINALLY_BOUND, ISCO = 2.0, 3.0, 4.0, 6.0
B_CRITICAL = 3 * np.sqrt(3.0)


@jit
def _geodesic_kernel(t, y, p, out):
    kappa, L, E = p[0], p[1], p[2]
    r = y[0]
    out[0] = y[3]
    out[1] = L / (r * r)
    out[2] = E / (1 - 2 / r)
    out[3] = -kappa / (r * r) + L * L / (r * r * r) - 3 * L * L / (r * r * r * r)


class SchwarzschildOrbit(DynamicalSystem):
    id = "schwarzschild-orbit"
    title = "Orbit around a black hole"
    lab = "relativity"
    summary = "A freely falling test mass in the exact Schwarzschild metric: precessing orbits, whirls and plunges."
    params = (
        Param("kappa", 1.0, "1", "Particle type", r"\kappa", choices=((1.0, "Massive particle"), (0.0, "Light ray"))),
        Param("L", 3.9, "1", "Angular momentum L/(m c r_g)", "L", 0.0, 60, 0.01),
        Param("E", 0.9667, "1", "Energy E/(m c^2)", "E", 0.05, 20, 0.0005),
        Param("inward", True, "1", "Start moving inwards", ""),
    )
    states = (
        StateVar("r", 20.0, "1", "Radius (GM/c^2)", "r", 2.01, 200),
        StateVar("phi", 0.0, "1", "Azimuth", r"\varphi", 0, 6.283),
        StateVar("t", 0.0, "1", "Coordinate time (GM/c^3)", "t", 0, 0),
        StateVar("u", 0.0, "1", "Radial velocity dr/dτ", "u^r", 0, 0),
    )
    time_unit = "1"
    traits = frozenset({"hamiltonian"})
    regime = "Exact Schwarzschild geodesic (test particle)"
    equations = (
        r"\ddot r=-\frac{\kappa M}{r^2}+\frac{L^2}{r^3}-\frac{3ML^2}{r^4},\qquad \dot\varphi=\frac{L}{r^2},\qquad \dot t=\frac{E}{1-2M/r}",
        r"\dot r^2+\left(1-\frac{2M}{r}\right)\left(\kappa+\frac{L^2}{r^2}\right)=E^2",
    )
    derivation = (
        r"The metric does not depend on $t$ or $\varphi$, so $E=(1-2M/r)\,\dot t$ and $L=r^2\dot\varphi$ are constant along a geodesic. "
        r"Inserting them in $g_{\mu\nu}\dot x^\mu\dot x^\nu=-\kappa$ gives the first-order radial equation ($\kappa=1$ for matter, 0 for light); "
        r"differentiating it gives the second-order form integrated here, which passes smoothly through turning points. The first two terms "
        r"are Newton's; the last, $-3ML^2/r^4$, is the relativistic one."
    )
    assumptions = (
        "Test particle: its own gravity is ignored",
        "Non-rotating, uncharged black hole; vacuum outside",
        "Geodesic motion: no radiation, no other forces",
        "Coordinate time diverges at the horizon, so runs stop just outside it",
    )
    limits = (
        r"$r\gg M$: Newtonian orbit",
        r"$L^2<12M^2$: no turning point, every bound particle plunges",
        r"Circular orbits: stable for $r>6M$, unstable for $3M<r<6M$, none below $3M$",
    )
    references = (
        "C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973), ch. 25",
        "S. Chandrasekhar, The Mathematical Theory of Black Holes (Oxford University Press, 1983), ch. 3",
    )
    default_t_end, default_dt, default_solver = 6000.0, 0.5, "rk45"
    phase_pairs = (("r", "u"), ("phi", "r"))
    presets = {
        "Precessing orbit": {"params": {"L": 3.9, "E": 0.9667}, "state": {"r": 20.0}, "t_end": 6000.0},
        "Zoom-whirl orbit": {"params": {"L": 3.6746, "E": 0.96228}, "state": {"r": 17.0}, "t_end": 2500.0},
        "Plunge": {"params": {"L": 3.4, "E": 0.96}, "state": {"r": 15.0}, "t_end": 500.0},
        "Far orbit, nearly Newtonian": {"params": {"L": 12.0, "E": 0.99682}, "state": {"r": 200.0}, "t_end": 60000.0},
        "Light ray deflected": {"params": {"kappa": 0.0, "L": 6.0, "E": 1.0}, "state": {"r": 60.0}, "t_end": 140.0},
        "Light ray captured": {"params": {"kappa": 0.0, "L": 5.0, "E": 1.0}, "state": {"r": 60.0}, "t_end": 140.0},
    }
    kernel = staticmethod(_geodesic_kernel)
    #: The radial velocity is fixed by E, L and r, so it is not a free initial condition.
    derived_states = ("u",)

    def prepare(self, y0):
        """Fill in dr/dtau from the first integral."""
        p, y0 = self.p, np.array(y0, dtype=float)
        u2 = p.E**2 - (1 - 2 / y0[0]) * (p.kappa + p.L**2 / y0[0] ** 2)
        if u2 < -1e-12:
            raise ValueError(
                f"no motion is possible at r = {y0[0]:g} with E = {p.E:g} and L = {p.L:g}: the effective potential "
                f"there is {np.sqrt((1 - 2 / y0[0]) * (p.kappa + p.L**2 / y0[0] ** 2)):.5g}"
            )
        y0[3] = (-1 if p.inward else 1) * np.sqrt(max(u2, 0.0))
        return y0

    def rhs(self, t, y):
        p, r = self.p, y[0]
        L2 = p.L * p.L
        return np.stack(
            [y[3], p.L / (r * r), p.E / (1 - 2 / r), -p.kappa / (r * r) + L2 / (r * r * r) - 3 * L2 / (r * r * r * r)]
        )

    def energy(self, t, y):
        p = self.p
        return np.sqrt(np.maximum(y[3] ** 2 + (1 - 2 / y[0]) * (p.kappa + p.L**2 / y[0] ** 2), 0))

    def invariants(self):
        return [
            Invariant("Energy from the metric condition", "1", self.energy, "E", note="recomputed from r and dr/dτ")
        ]

    def stop(self, t, y):
        if y[0] < 2.0 + 1e-3:
            return "reached the horizon"
        if y[0] > 1e6:
            return "escaped"
        return None

    def equilibria(self):
        return []

    def geometry(self, y):
        pos = np.stack([y[0] * np.cos(y[1]), y[0] * np.sin(y[1])])
        return {
            "points": np.stack([np.zeros_like(pos), pos]),
            "links": [],
            "fixed": [0],
            "trail": [1],
            "size": [0, 6],
            "circles": [
                {"r": 2.0, "label": "horizon", "fill": True},
                {"r": 3.0, "label": "photon sphere"},
                {"r": 6.0, "label": "ISCO"},
            ],
        }


def effective_potential(r, L, kappa=1.0):
    """E^2 threshold at radius r: motion needs E^2 >= V^2(r). Exact Schwarzschild."""
    return (1 - 2 / r) * (kappa + L**2 / r**2)


def newtonian_effective_potential(r, L):
    """Newtonian counterpart, written as 1 + 2*(E_N) so that both can share an axis."""
    return 1 - 2 / r + L**2 / r**2


def circular_orbit(r):
    """Energy, angular momentum, angular velocity and stability of a circular orbit (exact)."""
    r = np.asarray(r, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.sqrt(1 - 3 / r)
        E, L = (1 - 2 / r) / root, np.sqrt(r) / root
        radial = np.sqrt(np.maximum(1 - 6 / r, 0)) * r**-1.5
    return {
        "E": E,
        "L": L,
        "omega": r**-1.5,
        "radial_frequency": radial,
        "stable": r > ISCO,
        "exists": r > PHOTON_SPHERE,
    }


def bound_orbit_constants(p, e):
    """Energy and angular momentum of the bound orbit with semi-latus rectum p and eccentricity e."""
    if p <= 6 + 2 * e:
        raise ValueError("no bound orbit: the semi-latus rectum must exceed 6 + 2e")
    d = p - 3 - e * e
    return float(np.sqrt(((p - 2) ** 2 - 4 * e * e) / (p * d))), float(p / np.sqrt(d))


def circular_radii(L):
    """Unstable and stable circular radii for angular momentum L, or ``None`` if L^2 < 12."""
    disc = L**4 - 12 * L**2
    if disc < 0:
        return None
    return (L**2 - np.sqrt(disc)) / 2, (L**2 + np.sqrt(disc)) / 2


# --------------------------------------------------------------------------------------------
# Periapsis precession
# --------------------------------------------------------------------------------------------


def precession_exact(p, e):
    """Periapsis advance per orbit (rad) from the elliptic integral. Exact Schwarzschild.

    ``p`` is the semi-latus rectum in units of GM/c^2; bound orbits need p > 6 + 2e.
    """
    if p <= 6 + 2 * e:
        raise ValueError("no bound orbit: the semi-latus rectum must exceed 6 + 2e")
    m = 4 * e / (p - 6 + 2 * e)
    # K(m) - pi/2 is evaluated without cancellation so that tiny advances stay accurate
    half = np.pi / 2
    excess_K = (
        ellipk(m) - half
        if m > 1e-3
        else half * (m / 4 + 9 * m * m / 64 + 25 * m**3 / 256 + 1225 * m**4 / 16384 + 3969 * m**5 / 65536)
    )
    root = 1 / np.sqrt(1 - (6 - 2 * e) / p)
    root_excess = np.expm1(-0.5 * np.log1p(-(6 - 2 * e) / p))
    return 4 * (excess_K * root + half * root_excess)


def precession_weak_field(p):
    """Lowest order, 6 pi GM/(c^2 p)."""
    return 6 * np.pi / p


def precession_numerical(p, e, rtol=1e-13):
    r"""Periapsis advance by integrating the orbit equation. Exact Schwarzschild.

    With :math:`w = p\,u` and :math:`\varepsilon=3M/p` the geodesic reads
    :math:`w''+w=h+\varepsilon w^2`. The advance is found from the angle at which
    :math:`w'` returns to zero. The integration variable is the difference from the
    Newtonian ellipse, so that an advance of 1e-7 rad is still resolved.
    """
    # p, e fix the turning points u = (1 +- e)/p exactly; L^2 = p/(1 - (3 + e^2)/p)
    eps = 3 / p
    h = 1 - (3 + e * e) / p
    d0 = 0.0

    def rhs(phi, y):  # y = [d, d'] with w = 1 + e cos(phi) + d
        w = 1 + e * np.cos(phi) + y[0]
        return np.array([y[1], (h - 1) + eps * w * w - y[0]])

    solver = SOLVERS["rk45"]
    if e == 0:
        raise ValueError("a circular orbit has no periapsis")
    advance = precession_weak_field(p)
    for _ in range(12):  # Newton iteration on w'(phi) = -e sin(phi) + d'(phi) = 0 near 2 pi
        phi = 2 * np.pi + advance
        y, n, status, _, _ = solver.integrate(
            rhs, np.array([d0, 0.0]), 0.0, phi, np.array([phi]), rtol, 1e-15 * max(eps, 1e-12) * 1e3
        )
        slope = rhs(phi, y[:, 0])[1] - e * np.cos(advance)
        change = -(-e * np.sin(advance) + y[1, 0]) / slope
        advance += change
        if abs(change) < 1e-14 * max(1.0, abs(advance)) or abs(change) < 1e-11 * abs(advance):
            break
    return advance


# --------------------------------------------------------------------------------------------
# Light
# --------------------------------------------------------------------------------------------


@dataclass
class Ray:
    """A traced light ray. Lengths are in units of GM/c^2."""

    b: float
    x: np.ndarray
    y: np.ndarray
    captured: bool
    deflection: float | None
    closest: float


def trace_ray(b, r_start=60.0, samples=400, rtol=1e-11) -> Ray:
    r"""Follow a light ray with impact parameter ``b`` (exact null geodesic).

    The orbit equation :math:`u''+u=3Mu^2` is integrated in the azimuth, starting at
    infinity where u = 0. The deflection is therefore exact and not affected by a finite
    starting distance.
    """
    b = float(b)
    if b == 0:
        x = np.linspace(-r_start, -HORIZON, samples)
        return Ray(0.0, x, np.zeros_like(x), True, None, HORIZON)
    s = np.sign(b)
    a = abs(b)
    # scaled variable v = b u keeps the numbers near one
    eps = 3 / a

    def rhs(phi, y):
        return np.array([y[1], eps * y[0] ** 2 - y[0]])

    captured = a < B_CRITICAL
    done = lambda phi, y: "horizon" if y[0] >= a / HORIZON else "escaped" if phi > 0.5 and y[0] < 0 else None  # noqa: E731
    solver = SOLVERS["rk45"]
    grid = np.linspace(0, 12 * np.pi, 40 * samples)
    y, n, _, _, log = solver.integrate(
        rhs, np.array([0.0, 1.0]), 0.0, grid[-1], grid, rtol, 1e-13, stop=done, max_step=0.05
    )
    phi, v = grid[:n], y[0]
    deflection = None
    if not captured:  # root of v(phi) = 0 beyond the turning point, by Newton steps from the last sample
        last = int(np.nonzero(v > 0)[0][-1])
        base, state, target = phi[last], y[:, last], phi[last] - v[last] / y[1, last]
        for _ in range(8):
            z, _, _, _, _ = (
                solver.integrate(rhs, state, base, target, np.array([target]), rtol, 1e-15)
                if target != base
                else (state[:, None], 0, 0, 0, 0)
            )
            change = -z[0, 0] / z[1, 0]
            target += change
            if abs(change) < 1e-14:
                break
        deflection = float(target - np.pi)
    keep = (v > a / r_start) & (v <= a / HORIZON)
    r, ang = a / v[keep], phi[keep]
    # incoming ray travels towards +x at height b
    x, yy = -r * np.cos(ang), s * r * np.sin(ang)
    return Ray(b, x, yy, bool(captured), deflection, float(a / v.max()) if not captured else HORIZON)


def deflection_integral(b):
    """Exact deflection angle by quadrature; independent of the ray tracer."""
    if b <= B_CRITICAL:
        raise ValueError("the ray is captured for b <= 3 sqrt(3) GM/c^2")
    r0 = 2 * b / np.sqrt(3) * np.cos(np.arccos(-B_CRITICAL / b) / 3)  # closest approach

    # substitution u = (1 - s^2)/r0 removes the square-root singularity at the turning point
    def integrand(s):
        # 1/b^2 - u^2 + 2u^3 divided by its root factor (1 - r0 u) = s^2
        x = 1 - s * s
        g = (1 + x) - 2 / r0 * (1 + x + x * x)
        return 2 / np.sqrt(g)

    value, _ = quad(integrand, 0, 1, epsabs=1e-14, epsrel=1e-13, limit=200)
    return 2 * value - np.pi


def deflection_weak(b, order=1):
    """Weak-field series: 4M/b, plus 15 pi M^2/(4 b^2) at second order."""
    b = np.asarray(b, dtype=float)
    return 4 / b + (15 * np.pi / 4 / b**2 if order >= 2 else 0)


def deflection_strong(b):
    """Strong-deflection limit, logarithmically divergent at the critical impact parameter."""
    return -np.log(np.asarray(b) / B_CRITICAL - 1) + np.log(216 * (7 - 4 * np.sqrt(3))) - np.pi
