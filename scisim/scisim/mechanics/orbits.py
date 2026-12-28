"""Central forces, Kepler orbits, N-body gravity and the three-body problem."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..core.accel import jit
from ..core.parameters import Param
from ..core.state import StateVar
from ..core.system import DynamicalSystem, Invariant, SecondOrderSystem
from ..core.units import Quantity

GM_SUN_AU_YR = 4 * np.pi**2  # Gauss: a = 1 AU gives a period of 1 year for a massless planet


def planar_states(x, y, vx, vy, length="m", velocity="m/s", span=5.0, vspan=10.0):
    return (
        StateVar("x", x, length, "Position x", "x", -span, span),
        StateVar("y", y, length, "Position y", "y", -span, span),
        StateVar("vx", vx, velocity, "Velocity x", "v_x", -vspan, vspan),
        StateVar("vy", vy, velocity, "Velocity y", "v_y", -vspan, vspan),
    )


@jit
def _central_kernel(t, y, p, out):
    m, k, n, r0 = p[0], p[1], p[2], p[3]
    r = np.sqrt(y[0] * y[0] + y[1] * y[1])
    a = -(k / m) * (r / r0) ** n / r
    out[0], out[1] = y[2], y[3]
    out[2], out[3] = a * y[0], a * y[1]


class CentralForce(SecondOrderSystem):
    id = "central-force"
    title = "Central-force motion"
    lab = "mechanics"
    summary = "Attraction towards a fixed centre with any power law. Only the inverse-square and linear laws close every bound orbit."
    params = (
        Param("m", 1.0, "kg", "Mass", "m", 0.05, 20, 0.05),
        Param("k", 1.0, "N", "Force at the reference radius", "k", 0.01, 50, 0.05),
        Param("n", -1.5, "1", "Force exponent", "n", -4.0, 4.0, 0.1),
        Param("r0", 1.0, "m", "Reference radius", "r_0", 0.1, 10, 0.1),
    )
    states = planar_states(1.0, 0.0, 0.0, 0.8, vspan=5.0)
    equations = (
        r"m\ddot{\mathbf r} = -k\left(\frac{r}{r_0}\right)^{n}\hat{\mathbf r}",
        r"E=\tfrac12 mv^2+\frac{k r_0}{n+1}\left(\frac r{r_0}\right)^{n+1},\qquad L = m(xv_y-yv_x)",
    )
    derivation = (
        r"The torque $\mathbf r\times\mathbf F$ vanishes, so $L$ is constant and the motion is planar. The radius then moves in "
        r"$V_{\rm eff}(r)=V(r)+L^2/2mr^2$. Expanding about a circular orbit gives a radial frequency "
        r"$\kappa=\sqrt{n+3}\,\Omega$, hence an apsidal angle $\pi/\sqrt{n+3}$."
    )
    assumptions = ("The force centre is fixed", "Point particle, no friction")
    limits = (
        r"$n=-2$: Kepler ellipses",
        r"$n=1$: ellipses centred on the force centre",
        r"$n\le-3$: circular orbits are unstable",
    )
    references = ("H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002), sec. 3.6",)
    default_t_end, default_dt, default_solver = 60.0, 0.01, "verlet"
    phase_pairs = (("x", "vx"), ("y", "vy"), ("x", "y"))
    presets = {
        "Rosette, n = -1.5": {"params": {"n": -1.5}, "state": {"vy": 0.8}},
        "Kepler, n = -2": {"params": {"n": -2.0}, "state": {"vy": 0.8}},
        "Hooke, n = 1": {"params": {"n": 1.0}, "state": {"vy": 0.6}},
        "Constant force, n = 0": {"params": {"n": 0.0}, "state": {"vy": 0.5}},
        "Unstable, n = -3.5": {"params": {"n": -3.5}, "state": {"vy": 1.001}, "t_end": 15.0},
    }
    kernel = staticmethod(_central_kernel)

    def accel(self, q):
        p = self.p
        r = np.sqrt(q[0] * q[0] + q[1] * q[1])
        a = -(p.k / p.m) * (r / p.r0) ** p.n / r
        return np.stack([a * q[0], a * q[1]])

    def potential(self, r):
        p = self.p
        if p.n == -1:
            return p.k * p.r0 * np.log(r / p.r0)
        return p.k * p.r0 / (p.n + 1) * (r / p.r0) ** (p.n + 1)

    def energy(self, t, y):
        r = np.sqrt(y[0] * y[0] + y[1] * y[1])
        return 0.5 * self.p.m * (y[2] * y[2] + y[3] * y[3]) + self.potential(r)

    def invariants(self):
        def scale(y0):
            return 0.5 * self.p.m * (y0[2] ** 2 + y0[3] ** 2) + abs(self.potential(np.hypot(y0[0], y0[1])))

        return [
            Invariant("Energy", "J", self.energy, "E", scale),
            Invariant("Angular momentum", "kg*m^2/s", lambda t, y: self.p.m * (y[0] * y[3] - y[1] * y[2]), "L"),
        ]

    def circular_speed(self, r: float) -> float:
        p = self.p
        return float(np.sqrt(p.k / p.m * (r / p.r0) ** p.n * r))

    def stop(self, t, y):
        r = float(np.hypot(y[0], y[1]))
        if r < 1e-3 * self.p.r0:
            return "the particle reached the force centre"
        return None

    def geometry(self, y):
        pos = y[:2]
        return {"points": np.stack([np.zeros_like(pos), pos]), "links": [], "fixed": [0], "trail": [1], "size": [6, 8]}


@jit
def _kepler_kernel(t, y, p, out):
    r2 = y[0] * y[0] + y[1] * y[1]
    a = -p[0] / (r2 * np.sqrt(r2))
    out[0], out[1] = y[2], y[3]
    out[2], out[3] = a * y[0], a * y[1]


class KeplerOrbit(SecondOrderSystem):
    id = "kepler"
    title = "Kepler orbit"
    lab = "mechanics"
    summary = "The two-body problem reduced to one body around a fixed centre, in astronomical units and years."
    params = (Param("mu", GM_SUN_AU_YR, "AU^3/yr^2", "Gravitational parameter GM", r"\mu", 0.1, 1000, 0.1),)
    states = planar_states(0.5, 0.0, 0.0, 2 * np.pi * np.sqrt(3.0), "AU", "AU/yr", span=10, vspan=30)
    time_unit = "yr"
    equations = (
        r"\ddot{\mathbf r} = -\frac{\mu}{r^3}\,\mathbf r",
        r"T = 2\pi\sqrt{a^3/\mu},\qquad \mathbf e = \frac{\mathbf v\times\mathbf h}{\mu}-\hat{\mathbf r}",
    )
    derivation = (
        r"Separating the centre of mass leaves the relative vector $\mathbf r$ with $\mu=G(m_1+m_2)$. Energy, angular momentum "
        r"$h=xv_y-yv_x$ and the eccentricity vector are conserved; the last one points at perihelion. The position "
        r"follows from Kepler's equation $M=E-e\sin E$, used here as the analytic solution."
    )
    assumptions = ("Two point masses", "Newtonian gravity: no perihelion precession", "No other bodies")
    limits = (r"$e=0$: uniform circular motion", r"$E\ge0$: open parabolic or hyperbolic path")
    references = ("C. D. Murray, S. F. Dermott, Solar System Dynamics (Cambridge University Press, 1999)",)
    default_t_end, default_dt, default_solver = 10.0, 0.002, "verlet"
    phase_pairs = (("x", "vx"), ("y", "vy"))
    presets = {
        "Eccentricity 0.5": {"state": {"x": 0.5, "y": 0.0, "vx": 0.0, "vy": 2 * np.pi * 3**0.5}},
        "Circular": {"state": {"x": 1.0, "y": 0.0, "vx": 0.0, "vy": 2 * np.pi}},
        "Comet, e = 0.9": {
            "state": {"x": 0.1, "y": 0.0, "vx": 0.0, "vy": 2 * np.pi * 19**0.5},
            "dt": 0.0005,
            "t_end": 5.0,
        },
        "Hyperbolic flyby": {"state": {"x": 1.0, "y": 0.0, "vx": 0.0, "vy": 10.0}, "t_end": 2.0},
        "RK4 loses energy": {
            "state": {"x": 0.5, "y": 0.0, "vx": 0.0, "vy": 2 * np.pi * 3**0.5},
            "solver": "rk4",
            "dt": 0.02,
            "t_end": 60.0,
        },
    }
    kernel = staticmethod(_kepler_kernel)

    def accel(self, q):
        r2 = q[0] * q[0] + q[1] * q[1]
        a = -self.p.mu / (r2 * np.sqrt(r2))
        return np.stack([a * q[0], a * q[1]])

    def energy(self, t, y):
        return 0.5 * (y[2] * y[2] + y[3] * y[3]) - self.p.mu / np.sqrt(y[0] * y[0] + y[1] * y[1])

    def angular_momentum(self, t, y):
        return y[0] * y[3] - y[1] * y[2]

    def eccentricity(self, t, y):
        h, r = self.angular_momentum(t, y), np.sqrt(y[0] * y[0] + y[1] * y[1])
        ex, ey = y[3] * h / self.p.mu - y[0] / r, -y[2] * h / self.p.mu - y[1] / r
        return np.sqrt(ex * ex + ey * ey)

    def invariants(self):
        return [
            Invariant(
                "Specific energy", "AU^2/yr^2", self.energy, "E", lambda y0: abs(self.p.mu / np.hypot(y0[0], y0[1]))
            ),
            Invariant("Specific angular momentum", "AU^2/yr", self.angular_momentum, "h"),
            Invariant("Eccentricity", "1", self.eccentricity, "e", lambda y0: 1.0),
        ]

    def elements(self, y0) -> dict:
        E = float(self.energy(0, y0))
        a = -self.p.mu / (2 * E) if E != 0 else np.inf
        out = {"energy": E, "a": a, "e": float(self.eccentricity(0, y0))}
        out["period"] = 2 * np.pi * np.sqrt(a**3 / self.p.mu) if E < 0 else np.inf
        return out

    @staticmethod
    def initial_state(a=1.0, e=0.0, mu=GM_SUN_AU_YR) -> np.ndarray:
        """State at perihelion for semi-major axis ``a`` and eccentricity ``e``."""
        return np.array([a * (1 - e), 0.0, 0.0, np.sqrt(mu / a * (1 + e) / (1 - e))])

    def exact(self, t, y0):
        el = self.elements(y0)
        if not el["energy"] < 0 or abs(self.angular_momentum(0, y0)) < 1e-12:
            return None
        a, mu = el["a"], self.p.mu
        n = np.sqrt(mu / a**3)
        r0 = np.hypot(y0[0], y0[1])
        ec, es = 1 - r0 / a, (y0[0] * y0[2] + y0[1] * y0[3]) / np.sqrt(mu * a)
        dM = n * (t - t[0])
        whole = 2 * np.pi * np.floor(dM / (2 * np.pi))
        M = dM - whole
        x = M + (es * 0 + 0.85 * el["e"] * np.sign(np.sin(M))) if el["e"] > 0.8 else M.copy()
        for _ in range(60):  # Newton iteration on Kepler's equation for the anomaly difference
            f = x - ec * np.sin(x) + es * (1 - np.cos(x)) - M
            dx = -f / (1 - ec * np.cos(x) + es * np.sin(x))
            x += np.clip(dx, -1, 1)
            if np.max(np.abs(dx)) < 1e-15:
                break
        c, s = np.cos(x), np.sin(x)
        r = a * (1 - ec * c + es * s)
        F, G = 1 - a / r0 * (1 - c), ((M - x) + s) / n
        Fd, Gd = -np.sqrt(mu * a) / (r * r0) * s, 1 - a / r * (1 - c)
        return np.vstack(
            [F * y0[0] + G * y0[2], F * y0[1] + G * y0[3], Fd * y0[0] + Gd * y0[2], Fd * y0[1] + Gd * y0[3]]
        )

    geometry = CentralForce.geometry


# --------------------------------------------------------------------------------------
# N bodies
# --------------------------------------------------------------------------------------


@jit
def _nbody_kernel(t, y, p, out):
    """p = [N, dim, G, softening^2, m_1 ... m_N]"""
    N, dim, G, eps2 = int(p[0]), int(p[1]), p[2], p[3]
    off = N * dim
    for i in range(off):
        out[i] = y[off + i]
        out[off + i] = 0.0 * y[0]
    for i in range(N):
        for j in range(i + 1, N):
            r2 = eps2 + 0.0 * y[0]
            for d in range(dim):
                dx = y[j * dim + d] - y[i * dim + d]
                r2 = r2 + dx * dx
            g = G / (r2 * np.sqrt(r2))
            for d in range(dim):
                dx = y[j * dim + d] - y[i * dim + d]
                out[off + i * dim + d] += g * p[4 + j] * dx
                out[off + j * dim + d] -= g * p[4 + i] * dx


class _Gravity(SecondOrderSystem):
    """Direct-summation gravity shared by the N-body and three-body models."""

    dim = 3
    traits = frozenset({"hamiltonian", "separable", "chaotic", "close-encounters"})
    kernel = staticmethod(_nbody_kernel)
    prefer_kernel = True

    def masses(self):
        raise NotImplementedError

    def body_names(self):
        raise NotImplementedError

    @property
    def G(self):
        return self.p.G

    @property
    def eps2(self):
        return getattr(self.p, "softening", 0.0) ** 2

    def kernel_params(self):
        return np.array([len(self.masses()), self.dim, self.G, self.eps2, *self.masses()], dtype=float)

    def _pairs(self, q):
        m = self.masses()
        N, D = len(m), self.dim
        x = q.reshape((N, D) + q.shape[1:])
        i, j = np.triu_indices(N, 1)
        d = x[j] - x[i]
        r2 = (d * d).sum(axis=1) + self.eps2
        return m, i, j, d, r2

    def accel(self, q):
        m = self.masses()
        N, D = len(m), self.dim
        x = q.reshape((N, D) + q.shape[1:])
        d = x[None] - x[:, None]  # d[i, j] = r_j - r_i
        r2 = (d * d).sum(axis=2) + self.eps2
        diag = np.arange(N)
        r2[diag, diag] = r2[0, 1]  # any non-zero value: d[i, i] is zero
        w = m.reshape((1, N) + (1,) * (q.ndim - 1)) / (r2 * np.sqrt(r2))
        return (self.G * (w[:, :, None] * d).sum(axis=1)).reshape(q.shape)

    def _split(self, y):
        N, D = len(self.masses()), self.dim
        h = N * D
        return y[:h].reshape((N, D) + y.shape[1:]), y[h:].reshape((N, D) + y.shape[1:])

    def _weights(self, y):
        return self.masses().reshape((-1,) + (1,) * (y.ndim - 1))

    def kinetic(self, t, y):
        _, v = self._split(y)
        return 0.5 * (self._weights(y) * (v * v).sum(axis=1)).sum(axis=0)

    def potential_energy(self, t, y):
        m, i, j, _, r2 = self._pairs(y[: y.shape[0] // 2])
        w = (m[i] * m[j]).reshape((-1,) + (1,) * (y.ndim - 1))
        return -self.G * (w / np.sqrt(r2)).sum(axis=0)

    def energy(self, t, y):
        return self.kinetic(t, y) + self.potential_energy(t, y)

    def momentum(self, t, y):
        _, v = self._split(y)
        w = self._weights(y)
        P = [(w * v[:, d]).sum(axis=0) for d in range(self.dim)]
        return np.sqrt(sum(c * c for c in P))

    def angular_momentum_z(self, t, y):
        x, v = self._split(y)
        return (self._weights(y) * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])).sum(axis=0)

    def _momentum_scale(self, y0):
        _, v = self._split(y0)
        return float((self.masses() * np.sqrt((v * v).sum(axis=1))).sum()) or 1.0

    def _angular_scale(self, y0):
        x, v = self._split(y0)
        size = float((self.masses() * np.sqrt((x * x).sum(axis=1) * (v * v).sum(axis=1))).sum())
        if size > 0:
            return size
        # released from rest: use the size the angular momentum of the bodies can reach
        r = np.sqrt((x * x).sum(axis=1)).max()
        return float(self.masses().sum() * r * np.sqrt(2 * abs(self.potential_energy(0, y0)) / self.masses().sum()))

    def invariants(self):
        u = self.units_used
        return [
            Invariant("Energy", u["energy"], self.energy, "E"),
            Invariant(
                "Total momentum",
                u["momentum"],
                self.momentum,
                "|P|",
                self._momentum_scale,
                "relative to the sum of m|v|",
            ),
            Invariant(
                "Angular momentum",
                u["angular"],
                self.angular_momentum_z,
                "L_z",
                self._angular_scale,
                "relative to the sum of m|r||v|",
            ),
        ]

    def state_vars(self):
        y0 = self.initial()
        N, D = len(self.masses()), self.dim
        names = self.body_names()
        u = self.units_used
        out = []
        for kind, unit, block in (("", u["length"], y0[: N * D]), ("v", u["velocity"], y0[N * D :])):
            for b in range(N):
                for d in range(D):
                    axis = "xyz"[d]
                    label = f"{names[b]} {'velocity ' if kind else ''}{axis}"
                    out.append(
                        StateVar(
                            f"{kind}{axis}{b + 1}", float(block[b * D + d]), unit, label, f"{kind}{axis}_{{{b + 1}}}"
                        )
                    )
        return out

    def initial(self):
        raise NotImplementedError

    def separations(self, y):
        _, i, j, _, r2 = self._pairs(y[: y.shape[0] // 2])
        return i, j, np.sqrt(r2 - self.eps2)

    def observables(self, t, y):
        i, j, r = self.separations(y)
        return {"Closest pair distance": (r.min(axis=0), self.units_used["length"])}

    def geometry(self, y):
        x, _ = self._split(y)
        m = self.masses()
        size = 4 + 7 * (m / m.max()) ** 0.25
        return {
            "points": x[:, :2],
            "links": [],
            "fixed": [],
            "trail": list(range(len(m))),
            "size": size.tolist(),
            "labels": self.body_names() if len(m) <= 12 else None,
        }


# JPL approximate elements for J2000: a (AU), e, inclination, mean longitude,
# longitude of perihelion, longitude of the ascending node (degrees), solar mass / planet mass
PLANETS = {
    "Mercury": (0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593, 6023600.0),
    "Venus": (0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255, 408523.71),
    "Earth": (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0, 328900.56),
    "Mars": (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891, 3098708.0),
    "Jupiter": (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909, 1047.3486),
    "Saturn": (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448, 3497.898),
    "Uranus": (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503, 22902.98),
    "Neptune": (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574, 19412.24),
}


def _planet_state(name):
    a, e, inc, L, peri, node, ratio = PLANETS[name]
    inc, L, peri, node = np.radians([inc, L, peri, node])
    M, w = L - peri, peri - node
    E = M
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    mu = GM_SUN_AU_YR * (1 + 1 / ratio)
    n = np.sqrt(mu / a**3)
    pos = np.array([a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E), 0.0])
    vel = np.array([-np.sin(E), np.sqrt(1 - e * e) * np.cos(E), 0.0]) * a * n / (1 - e * np.cos(E))

    def rot(angle, axis):
        c, s = np.cos(angle), np.sin(angle)
        return (
            np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            if axis == "z"
            else np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        )

    R = rot(node, "z") @ rot(inc, "x") @ rot(w, "z")
    return R @ pos, R @ vel, 1 / ratio


class NBody(_Gravity):
    id = "n-body"
    title = "N-body gravity"
    lab = "mechanics"
    summary = "Direct summation of every pairwise attraction: the solar system, or a random star cluster."
    params = (
        Param(
            "scene",
            "inner",
            "1",
            "Scene",
            choices=(
                ("inner", "Sun and inner planets"),
                ("solar", "Sun and all planets"),
                ("outer", "Sun and giant planets"),
                ("cluster", "Random star cluster"),
            ),
        ),
        Param("n", 12, "1", "Stars in the cluster", "N", 3, 60, 1),
        Param("seed", 1, "1", "Random seed", "", 0, 9999, 1),
        Param(
            "softening",
            0.0,
            "AU",
            "Softening length",
            r"\epsilon",
            0.0,
            1.0,
            0.01,
            help="Replaces r^2 by r^2 + eps^2, which limits the force in close encounters.",
        ),
        Param("G", GM_SUN_AU_YR, "AU^3/(Msun*yr^2)", "Gravitational constant", "G", 0.1, 100, 0.1),
    )
    time_unit = "yr"
    units_used = {
        "length": "AU",
        "velocity": "AU/yr",
        "energy": "Msun*AU^2/yr^2",
        "momentum": "Msun*AU/yr",
        "angular": "Msun*AU^2/yr",
    }
    hide_state = True
    equations = (
        r"\ddot{\mathbf r}_i = G\sum_{j\ne i} m_j\,\frac{\mathbf r_j-\mathbf r_i}{(r_{ij}^2+\epsilon^2)^{3/2}}",
    )
    derivation = (
        r"Pairwise potentials $-Gm_im_j/\sqrt{r_{ij}^2+\epsilon^2}$ depend only on separations. Translation, rotation and "
        r"time-shift symmetry then conserve total momentum, angular momentum and energy. The cost is $N(N-1)/2$ force pairs per step."
    )
    assumptions = (
        "Point masses; Newtonian gravity",
        "Planet positions from mean J2000 elements, not an ephemeris",
        "The Moon is merged with Earth",
        "Direct summation, so practical up to a few hundred bodies",
    )
    limits = (r"$N=2$: Kepler orbit with $\mu=G(m_1+m_2)$",)
    references = (
        "E. M. Standish, J. G. Williams, Approximate Positions of the Planets, JPL Solar System Dynamics",
        "S. J. Aarseth, Gravitational N-Body Simulations (Cambridge University Press, 2003)",
    )
    default_t_end, default_dt, default_solver = 4.0, 0.002, "verlet"
    presets = {
        "Inner planets": {"params": {"scene": "inner"}, "t_end": 4.0, "dt": 0.002},
        "Whole solar system": {"params": {"scene": "solar"}, "t_end": 165.0, "dt": 0.01},
        "Giant planets": {"params": {"scene": "outer"}, "t_end": 165.0, "dt": 0.05},
        "Star cluster": {"params": {"scene": "cluster", "n": 14, "softening": 0.05}, "t_end": 3.0, "dt": 0.001},
    }

    def __init__(self, **params):
        self._cache = None
        super().__init__(**params)

    def _scene(self):
        if self._cache is None:
            p = self.p
            if p.scene == "cluster":
                self._cache = self._plummer(p.n, p.seed)
            else:
                names = {
                    "inner": ["Mercury", "Venus", "Earth", "Mars"],
                    "outer": ["Jupiter", "Saturn", "Uranus", "Neptune"],
                    "solar": list(PLANETS),
                }[p.scene]
                bodies = [_planet_state(n) for n in names]
                m = np.array([1.0] + [b[2] for b in bodies])
                x = np.vstack([np.zeros(3)] + [b[0] for b in bodies])
                v = np.vstack([np.zeros(3)] + [b[1] for b in bodies])
                self._cache = (["Sun"] + names, m, *self._barycentric(m, x, v))
        return self._cache

    @staticmethod
    def _barycentric(m, x, v):
        return x - (m @ x) / m.sum(), v - (m @ v) / m.sum()

    def _plummer(self, n, seed):
        """Plummer sphere in virial equilibrium, total mass 1 Msun, scale radius 1 AU."""
        rng = np.random.default_rng(seed)

        def isotropic(size):
            z, phi = rng.uniform(-1, 1, size), rng.uniform(0, 2 * np.pi, size)
            s = np.sqrt(1 - z * z)
            return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)

        r = 1 / np.sqrt(rng.uniform(0.02, 0.9, n) ** (-2 / 3) - 1)
        q = np.empty(n)
        for i in range(n):  # rejection sampling of the velocity distribution
            while True:
                a, b = rng.uniform(), rng.uniform(0, 0.1)
                if b < a * a * (1 - a * a) ** 3.5:
                    q[i] = a
                    break
        speed = q * np.sqrt(2 * float(self.p.G)) * (1 + r * r) ** -0.25
        m = np.full(n, 1.0 / n)
        x, v = self._barycentric(m, r[:, None] * isotropic(n), speed[:, None] * isotropic(n))
        return [f"Star {i + 1}" for i in range(n)], m, x, v

    def tag_units(self):
        """Give the scene's masses their unit, for the dimensional check."""
        names, m, x, v = self._scene()
        self._cache = (names, np.array([Quantity(v_, "Msun") for v_ in m], dtype=object), x, v)

    def masses(self):
        return self._scene()[1]

    def body_names(self):
        return self._scene()[0]

    def initial(self):
        return np.concatenate([self._scene()[2].ravel(), self._scene()[3].ravel()])


_FIG8 = (0.97000436, -0.24308753, 0.466203685, 0.43236573)  # Chenciner & Montgomery (2000), digits by C. Simo


class ThreeBody(_Gravity):
    id = "three-body"
    title = "Three-body problem"
    lab = "mechanics"
    summary = "Three gravitating bodies in a plane, from the periodic figure-eight to the chaotic Pythagorean problem."
    dim = 2
    params = (
        Param(
            "scene",
            "figure-eight",
            "1",
            "Starting arrangement",
            choices=(
                ("figure-eight", "Figure-eight choreography"),
                ("lagrange", "Lagrange triangle"),
                ("pythagorean", "Pythagorean (3-4-5) problem"),
                ("hierarchical", "Binary with a distant companion"),
            ),
        ),
        Param("m1", 1.0, "kg", "Mass 1", "m_1", 0.001, 100, 0.1),
        Param("m2", 1.0, "kg", "Mass 2", "m_2", 0.001, 100, 0.1),
        Param("m3", 1.0, "kg", "Mass 3", "m_3", 0.001, 100, 0.1),
        Param("G", 1.0, "m^3/(kg*s^2)", "Gravitational constant", "G", 0.01, 100, 0.1),
        Param(
            "nudge",
            0.0,
            "m",
            "Nudge body 1 in x",
            r"\delta x",
            -0.5,
            0.5,
            0.001,
            help="Shifts the first body to test how sensitive the motion is.",
        ),
    )
    units_used = {"length": "m", "velocity": "m/s", "energy": "J", "momentum": "kg*m/s", "angular": "kg*m^2/s"}
    hide_state = True
    equations = (r"\ddot{\mathbf r}_i = G\sum_{j\ne i} m_j\,\frac{\mathbf r_j-\mathbf r_i}{r_{ij}^3},\quad i=1,2,3",)
    derivation = (
        r"The same Hamiltonian as the N-body problem with $N=3$. Ten classical integrals are known (energy, momentum, centre of mass, "
        r"angular momentum), which is too few to solve the general case, so individual solutions are computed numerically."
    )
    assumptions = (
        "Point masses moving in one plane",
        "Scaled units with G = 1 by default",
        "No softening: close encounters need adaptive steps",
    )
    limits = (
        r"$m_3\to0$: restricted three-body problem",
        r"Equilateral triangle: rigid rotation at $\omega^2=G(m_1+m_2+m_3)/d^3$",
        r"The triangle is stable only if $(\sum m)^2 > 27\,(m_1m_2+m_2m_3+m_3m_1)$",
    )
    references = (
        "A. Chenciner, R. Montgomery, Annals of Mathematics 152, 881 (2000)",
        "V. Szebehely, C. F. Peters, Astronomical Journal 72, 876 (1967)",
    )
    default_t_end, default_dt, default_solver = 12.65, 0.002, "yoshida4"
    presets = {
        "Figure-eight": {"params": {"scene": "figure-eight"}, "t_end": 12.65, "dt": 0.002, "solver": "yoshida4"},
        "Pythagorean": {
            "params": {"scene": "pythagorean", "m1": 3.0, "m2": 4.0, "m3": 5.0},
            "t_end": 70.0,
            "solver": "rk45",
            "rtol": 1e-12,
            "atol": 1e-12,
        },
        "Lagrange triangle, equal masses": {
            "params": {"scene": "lagrange"},
            "t_end": 25.0,
            "dt": 0.005,
            "solver": "yoshida4",
        },
        "Lagrange triangle, stable masses": {
            "params": {"scene": "lagrange", "m1": 50.0, "m2": 1.0, "m3": 0.1, "nudge": 0.01},
            "t_end": 20.0,
            "dt": 0.002,
            "solver": "yoshida4",
        },
        "Hierarchical triple": {"params": {"scene": "hierarchical"}, "t_end": 60.0, "dt": 0.002, "solver": "yoshida4"},
    }

    def masses(self):
        p = self.p
        return np.array([p.m1, p.m2, p.m3])

    def body_names(self):
        return ["Body 1", "Body 2", "Body 3"]

    def initial(self):
        p = self.p
        m = np.array([float(getattr(v, "value", v)) for v in (p.m1, p.m2, p.m3)])
        G = float(getattr(p.G, "value", p.G))
        if p.scene == "figure-eight":
            x, y, vx, vy = _FIG8
            pos = np.array([[x, y], [-x, -y], [0, 0]])
            vel = np.sqrt(G) * np.array([[vx, vy], [vx, vy], [-2 * vx, -2 * vy]])
        elif p.scene == "pythagorean":
            pos, vel = np.array([[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]]), np.zeros((3, 2))
        elif p.scene == "lagrange":
            angle = np.pi / 2 + 2 * np.pi * np.arange(3) / 3
            pos = np.stack([np.cos(angle), np.sin(angle)], axis=1) / np.sqrt(3)  # side length 1
            pos = pos - (m @ pos) / m.sum()
            omega = np.sqrt(G * m.sum())
            vel = omega * np.stack([-pos[:, 1], pos[:, 0]], axis=1)
        else:  # tight binary of bodies 1 and 2, body 3 on a wide circular orbit
            d, D = 0.5, 3.0
            v12, v3 = np.sqrt(G * (m[0] + m[1]) / d), np.sqrt(G * m.sum() / D)
            pos = np.array([[d * m[1] / (m[0] + m[1]), 0], [-d * m[0] / (m[0] + m[1]), 0], [D, 0]])
            vel = np.array([[0, v12 * m[1] / (m[0] + m[1])], [0, -v12 * m[0] / (m[0] + m[1])], [0, v3]])
        pos = pos.astype(float).copy()
        pos[0, 0] += float(getattr(p.nudge, "value", p.nudge))
        vel = vel - (m @ vel) / m.sum()
        pos = pos - (m @ pos) / m.sum()
        return np.concatenate([pos.ravel(), vel.ravel()])

    def exact(self, t, y0):
        p = self.p
        if p.scene != "lagrange" or p.nudge != 0 or not np.allclose(y0, self.initial(), rtol=0, atol=1e-14):
            return None
        phi = np.sqrt(p.G * (p.m1 + p.m2 + p.m3)) * (t - t[0])
        c, s = np.cos(phi), np.sin(phi)
        out = [np.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]]) for v in y0.reshape(6, 2)]
        return np.concatenate(out)


# --------------------------------------------------------------------------------------
# Circular restricted three-body problem
# --------------------------------------------------------------------------------------


@jit
def _cr3bp_kernel(t, y, p, out):
    mu = p[0]
    dx1, dx2 = y[0] + mu, y[0] - 1 + mu
    r1 = dx1 * dx1 + y[1] * y[1]
    r2 = dx2 * dx2 + y[1] * y[1]
    g1, g2 = (1 - mu) / (r1 * np.sqrt(r1)), mu / (r2 * np.sqrt(r2))
    out[0], out[1] = y[2], y[3]
    out[2] = 2 * y[3] + y[0] - g1 * dx1 - g2 * dx2
    out[3] = -2 * y[2] + y[1] - (g1 + g2) * y[1]


class RestrictedThreeBody(DynamicalSystem):
    id = "restricted-three-body"
    title = "Restricted three-body problem"
    lab = "mechanics"
    summary = "A massless probe near two bodies on circular orbits, seen in the co-rotating frame with its five Lagrange points."
    params = (Param("mu", 0.012150584269940354, "1", "Mass ratio m2/(m1+m2)", r"\mu", 1e-7, 0.5, 0.001),)
    states = planar_states(0.8369151, 0.0, 0.0, 0.01, "1", "1", span=2, vspan=3)
    time_unit = "1"
    traits = frozenset({"hamiltonian", "chaotic", "close-encounters"})
    equations = (
        r"\ddot x - 2\dot y = \partial_x\Omega,\qquad \ddot y + 2\dot x = \partial_y\Omega",
        r"\Omega = \tfrac12(x^2+y^2)+\frac{1-\mu}{r_1}+\frac{\mu}{r_2},\qquad C_J = 2\Omega - \dot x^2-\dot y^2",
    )
    derivation = (
        r"Lengths are in units of the primaries' separation and times in units of (period)$/2\pi$. Going to the rotating frame adds "
        r"the centrifugal potential and the Coriolis terms. The energy in this frame gives the Jacobi constant $C_J$, the only known integral."
    )
    assumptions = ("The probe does not affect the two primaries", "The primaries move on circles", "Planar motion")
    limits = (
        r"$\mu\to0$: Kepler motion in a rotating frame",
        r"$L_4,L_5$ are linearly stable for $\mu<\tfrac12(1-\sqrt{23/27})=0.03852$",
    )
    references = (
        "C. D. Murray, S. F. Dermott, Solar System Dynamics (Cambridge University Press, 1999), ch. 3",
        "B. Sicardy, Celest. Mech. Dyn. Astron. 107, 145 (2010)",
    )
    default_t_end, default_dt, default_solver = 20.0, 0.002, "rk45"
    phase_pairs = (("x", "y"), ("x", "vx"), ("y", "vy"))
    presets = {
        "Near L1, Earth-Moon": {"state": {"x": 0.8369151, "y": 0.0, "vx": 0.0, "vy": 0.01}, "t_end": 8.0},
        "Tadpole around L4": {
            "params": {"mu": 0.001},
            "state": {"x": 0.509, "y": 0.8660254, "vx": 0.0, "vy": 0.0},
            "t_end": 200.0,
        },
        "Horseshoe orbit": {
            "params": {"mu": 0.000953875},
            "state": {"x": -1.02745, "y": 0.0, "vx": 0.0, "vy": 0.04032},
            "t_end": 400.0,
        },
        "Chaotic Earth-Moon orbit": {"state": {"x": 0.994, "y": 0.0, "vx": 0.0, "vy": -2.03}, "t_end": 12.0},
    }
    kernel = staticmethod(_cr3bp_kernel)

    def _radii(self, y):
        dx1, dx2 = y[0] + self.p.mu, y[0] - 1 + self.p.mu
        return dx1, dx2, dx1 * dx1 + y[1] * y[1], dx2 * dx2 + y[1] * y[1]

    def rhs(self, t, y):
        mu = self.p.mu
        dx1, dx2, r1, r2 = self._radii(y)
        g1, g2 = (1 - mu) / (r1 * np.sqrt(r1)), mu / (r2 * np.sqrt(r2))
        return np.stack([y[2], y[3], 2 * y[3] + y[0] - g1 * dx1 - g2 * dx2, -2 * y[2] + y[1] - (g1 + g2) * y[1]])

    def jacobi(self, t, y):
        mu = self.p.mu
        _, _, r1, r2 = self._radii(y)
        return y[0] * y[0] + y[1] * y[1] + 2 * (1 - mu) / np.sqrt(r1) + 2 * mu / np.sqrt(r2) - y[2] * y[2] - y[3] * y[3]

    def invariants(self):
        return [Invariant("Jacobi constant", "1", self.jacobi, "C_J")]

    def lagrange_points(self) -> dict:
        mu = self.p.mu

        def force(x):
            return x - (1 - mu) * (x + mu) / abs(x + mu) ** 3 - mu * (x - 1 + mu) / abs(x - 1 + mu) ** 3

        hill, tiny = (mu / 3) ** (1 / 3), 1e-9
        x1 = brentq(force, 1 - mu - 1.0 + 1e-3, 1 - mu - tiny * hill - 1e-7, xtol=1e-15, rtol=1e-15)
        x2 = brentq(force, 1 - mu + 1e-7, 2.5, xtol=1e-15, rtol=1e-15)
        x3 = brentq(force, -2.5, -mu - 1e-3, xtol=1e-15, rtol=1e-15)
        h = np.sqrt(3) / 2
        return {"L1": (x1, 0.0), "L2": (x2, 0.0), "L3": (x3, 0.0), "L4": (0.5 - mu, h), "L5": (0.5 - mu, -h)}

    def equilibria(self):
        return [(name, np.array([x, y, 0.0, 0.0])) for name, (x, y) in self.lagrange_points().items()]

    def stop(self, t, y):
        _, _, r1, r2 = self._radii(y)
        if min(r1, r2) < 1e-8:
            return "the probe hit a primary"
        return None

    def geometry(self, y):
        mu = self.p.mu
        still = [
            np.stack([np.full_like(y[0], a), np.full_like(y[0], b)])
            for a, b in [(-mu, 0.0), (1 - mu, 0.0), *self.lagrange_points().values()]
        ]
        return {
            "points": np.stack(still + [y[:2]]),
            "links": [],
            "fixed": list(range(7)),
            "trail": [7],
            "size": [10, 6, 3, 3, 3, 3, 3, 5],
            "labels": ["m1", "m2", "L1", "L2", "L3", "L4", "L5", None],
        }
