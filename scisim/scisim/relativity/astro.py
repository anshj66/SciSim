"""Astrophysical applications in SI units: precession, time dilation, orbits and lensing."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from ..constants import AU, GM_earth, GM_sun, R_earth, R_sun, arcsec, c, yr
from . import newtonian, schwarzschild as sch

#: Semi-major axis (AU), eccentricity and period (days) of bodies used as examples.
PLANETS = {
    "Mercury": (0.38709927, 0.20563593, 87.9691),
    "Venus": (0.72333566, 0.00677672, 224.7008),
    "Earth": (1.00000261, 0.01671123, 365.25636),
    "Mars": (1.52371034, 0.09339410, 686.9799),
}


def gravitational_radius(GM):
    """GM/c^2 in metres; the Schwarzschild radius is twice this."""
    return GM / c**2


def perihelion_advance(a, e, GM=GM_sun, level="exact"):
    """Perihelion advance per orbit in radians. ``level`` is newtonian, weak, exact or numerical."""
    if level == "newtonian":
        return 0.0
    p = a * (1 - e * e) / gravitational_radius(GM)
    return {
        "weak": lambda: sch.precession_weak_field(p),
        "exact": lambda: sch.precession_exact(p, e),
        "numerical": lambda: sch.precession_numerical(p, e),
    }[level]()


def advance_per_century(planet, level="exact"):
    """Relativistic perihelion advance in arcseconds per Julian century."""
    a, e, days = PLANETS[planet]
    return perihelion_advance(a * AU, e, level=level) / arcsec * (36525 / days)


# -- time dilation -------------------------------------------------------------------------


def static_rate(GM, r):
    """dtau/dt of a clock at rest at radius r, relative to infinity (exact Schwarzschild)."""
    x = 2 * GM / (r * c**2)
    if np.any(np.asarray(x) >= 1):
        raise ValueError("no clock can stay at rest at or inside the horizon")
    return np.sqrt(1 - x)


def static_rate_weak(GM, r):
    return 1 - GM / (r * c**2)


def orbiting_rate(GM, r):
    """dtau/dt of a clock on a circular geodesic (exact Schwarzschild, r > 3GM/c^2)."""
    x = 3 * GM / (r * c**2)
    if np.any(np.asarray(x) >= 1):
        raise ValueError("no circular orbit exists at or inside 3GM/c^2")
    return np.sqrt(1 - x)


def redshift(GM, r_emit, r_receive):
    """Fractional frequency shift between static clocks; positive when light climbs outwards."""
    return static_rate(GM, r_receive) / static_rate(GM, r_emit) - 1


def gps_offset(r_orbit=2.65617e7, r_ground=6.3710e6, v_ground=465.1):
    """Daily drift of a GPS clock against a ground clock, in microseconds.

    Weak-field estimate with a spherical Earth. The full treatment (Ashby 2003) uses the
    geoid potential with Earth's oblateness and gives 38.6 microseconds per day net.
    """
    day = 86400.0
    gravity = GM_earth / c**2 * (1 / r_ground - 1 / r_orbit) * day * 1e6
    v2 = GM_earth / r_orbit
    velocity = -(v2 - v_ground**2) / (2 * c**2) * day * 1e6
    return {"gravitational": gravity, "velocity": velocity, "net": gravity + velocity}


# -- orbits --------------------------------------------------------------------------------


def orbit_report(GM, r):
    """Newtonian and Schwarzschild properties of a circular orbit, side by side (SI)."""
    rg = gravitational_radius(GM)
    x = r / rg
    orbit = sch.circular_orbit(x)
    v_newton = newtonian.circular_velocity(GM, r)
    v_local = np.sqrt(1 / (x - 2)) * c if x > 2 else np.nan  # speed measured by a static observer
    return {
        "radius / rg": x,
        "escape speed, Newtonian": newtonian.escape_velocity(GM, r),
        # Radial escape from rest at infinity: a static observer measures the same expression,
        # which reaches c at the horizon.
        "escape speed, static observer": np.sqrt(2 / x) * c if x >= 2 else np.nan,
        "orbital speed, Newtonian": v_newton,
        "orbital speed, static observer": v_local if x > 3 else np.nan,
        "energy per rest energy, Newtonian": 1 - 1 / (2 * x),
        "energy per rest energy, Schwarzschild": float(orbit["E"]) if x > 3 else np.nan,
        "period, coordinate time": 2 * np.pi * np.sqrt(r**3 / GM),
        "stable, Newtonian": True,
        "exists, Schwarzschild": bool(x > 3),
        "stable, Schwarzschild": bool(x > 6),
        "radial to orbital frequency": float(np.sqrt(1 - 6 / x)) if x > 6 else 0.0,
    }


# -- lensing (weak field, thin lens) ---------------------------------------------------------

LENS_EQUATIONS = (
    r"\alpha=\frac{4GM}{c^2b},\qquad \beta=\theta-\frac{\theta_E^2}{\theta},\qquad \theta_E=\sqrt{\frac{4GM}{c^2}\frac{D_{LS}}{D_LD_S}}",
    r"\theta_\pm=\tfrac12\left(\beta\pm\sqrt{\beta^2+4\theta_E^2}\right),\qquad A=\frac{u^2+2}{u\sqrt{u^2+4}},\quad u=\beta/\theta_E",
)


def solar_deflection(b=R_sun, GM=GM_sun, order=1):
    """Deflection in arcseconds of a ray passing the Sun at impact parameter b (weak field)."""
    return sch.deflection_weak(b / gravitational_radius(GM), order) / arcsec


def einstein_angle(GM, D_L, D_S, D_LS=None):
    """Angular Einstein radius in radians (Euclidean distances unless D_LS is given)."""
    D_LS = D_S - D_L if D_LS is None else D_LS
    return np.sqrt(4 * GM / c**2 * D_LS / (D_L * D_S))


def image_positions(beta, theta_E):
    """Positions of the two images of a point source, and their signed magnifications."""
    root = np.sqrt(beta**2 + 4 * theta_E**2)
    plus, minus = (beta + root) / 2, (beta - root) / 2
    with np.errstate(divide="ignore"):
        mu = [1 / (1 - (theta_E / th) ** 4) for th in (plus, minus)]
    return (plus, minus), mu


def point_magnification(u):
    """Total magnification of a point source at separation u (in Einstein radii)."""
    u = np.maximum(np.asarray(u, dtype=float), 1e-300)
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


def microlensing_curve(t, t0, u0, tE):
    """Paczynski light curve for a lens moving in a straight line."""
    return point_magnification(np.sqrt(u0**2 + ((t - t0) / tE) ** 2))


def lensed_image(source, n=400, extent=2.5, theta_E=1.0, samples=1):
    """Image of an extended source behind a point mass, by inverse ray shooting.

    Every pixel is traced back through the lens equation to the source plane. ``source``
    is a brightness function of source-plane coordinates in units of the Einstein radius.
    """
    edge = np.linspace(-extent, extent, n * samples + 1)
    g = 0.5 * (edge[1:] + edge[:-1])
    X, Y = np.meshgrid(g, g, indexing="ij")
    r2 = np.maximum(X**2 + Y**2, 1e-12)
    f = 1 - theta_E**2 / r2
    img = source(X * f, Y * f)
    if samples > 1:
        img = img.reshape(n, samples, n, samples).mean(axis=(1, 3))
    return 0.5 * (edge[:-samples:samples] + edge[samples::samples]), img


def disc_source(x0, y0, radius, soft=0.0):
    def brightness(x, y):
        r = np.hypot(x - x0, y - y0)
        if soft == 0:
            return (r <= radius).astype(float)
        return expit((radius - r) / soft)

    return brightness


EXAMPLES = {"Sun": (GM_sun, R_sun), "Earth": (GM_earth, R_earth)}
YEAR = yr
