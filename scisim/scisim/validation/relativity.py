"""Relativity and astrophysics checks."""

import numpy as np

from ..constants import GM_earth, GM_sun, R_sun, c
from ..core.simulation import simulate
from ..relativity import astro, newtonian, schwarzschild as sch
from .registry import check

LAB = "relativity"


@check(
    LAB,
    "Orbital precession",
    "published",
    "Perihelion advance of Mercury (arcseconds per century)",
    1e-3,
    source="Will 2014: 42.98",
)
def mercury():
    return astro.advance_per_century("Mercury", "numerical"), 42.98


@check(
    LAB,
    "Orbital precession",
    "cross-check",
    "Integrated geodesic against the elliptic integral, weak and strong field",
    1e-9,
)
def precession_two_ways():
    pe = [(10, 0.2), (20, 0.5), (100, 0.3), (1e4, 0.2), (3.7e7, 0.2056)]
    return np.array([sch.precession_numerical(*q) / sch.precession_exact(*q) for q in pe]), np.ones(5)


@check(LAB, "Orbital precession", "limit", "Far from the centre the advance tends to 6 pi GM/(c^2 p)", 1e-5)
def precession_weak():
    return sch.precession_exact(1e6, 0.4), sch.precession_weak_field(1e6)


@check(
    LAB,
    "Orbit around a black hole",
    "conservation",
    "Energy recomputed from the metric condition along a precessing orbit",
    1e-10,
)
def geodesic_energy():
    s = sch.SchwarzschildOrbit()
    return simulate(s, {"r": 20.0}, t_end=6000, solver="rk45", rtol=1e-12, atol=1e-13, error="none").conservation[
        0
    ].max_drift, 0.0


@check(LAB, "Orbit around a black hole", "analytic", "Radial fall: radius against proper time on the cycloid", 1e-8)
def radial_fall():
    R, eta0 = 20.0, 0.5  # released at rest from R; picked up a little later, where the speed is not zero
    s = sch.SchwarzschildOrbit(L=0.0, E=float(np.sqrt(1 - 2 / R)))
    r = simulate(s, {"r": R / 2 * (1 + np.cos(eta0))}, t_end=40, solver="rk45", rtol=1e-12, atol=1e-13, error="none")
    scale = np.sqrt(R**3 / 8)
    tau, eta = r.t + scale * (eta0 + np.sin(eta0)), np.full(r.t.shape, 1.0)
    for _ in range(60):  # solve tau = scale (eta + sin eta) for the cycloid parameter
        eta -= (eta + np.sin(eta) - tau / scale) / (1 + np.cos(eta))
    return r["r"], R / 2 * (1 + np.cos(eta))


@check(
    LAB,
    "Orbit around a black hole",
    "analytic",
    "Circular orbits: a small push grows inside 6M and stays bounded outside",
    0.0,
    absolute=True,
)
def isco():
    def spread(r0):
        o = sch.circular_orbit(r0)
        s = sch.SchwarzschildOrbit(L=float(o["L"]), E=float(o["E"]) + 1e-9)
        y0 = s.prepare(np.array([r0, 0, 0, 0]))
        run = simulate(s, y0, t_end=1500, solver="rk45", rtol=1e-11, atol=1e-12, error="none")
        return float(np.max(np.abs(run["r"] - r0)))

    return float(spread(5.9) > 0.5) + float(spread(6.5) < 0.05), 2.0


@check(LAB, "Orbit around a black hole", "limit", "Radial frequency ratio tends to sqrt(1 - 6M/r)", 1e-4)
def epicycle():
    r0 = 30.0
    o = sch.circular_orbit(r0)
    s = sch.SchwarzschildOrbit(L=float(o["L"]), E=float(o["E"]) * (1 + 1e-9))
    run = simulate(
        s,
        s.prepare(np.array([r0, 0, 0, 0])),
        t_end=8000,
        solver="rk45",
        rtol=1e-12,
        atol=1e-13,
        samples=16000,
        error="none",
    )
    d = run["r"] - run["r"].mean()
    up = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    f = d[up] / (d[up] - d[up + 1])
    phi = run["phi"][up] + f * (run["phi"][up + 1] - run["phi"][up])
    return 2 * np.pi * (len(phi) - 1) / (phi[-1] - phi[0]), np.sqrt(1 - 6 / r0)


@check(
    LAB, "Photon trajectories", "cross-check", "Traced deflection against the exact integral for b = 5.2 ... 1000", 1e-8
)
def deflection_two_ways():
    b = (5.2, 5.5, 7, 10, 100, 1000)
    return np.array([sch.trace_ray(v).deflection / sch.deflection_integral(v) for v in b]), np.ones(6)


@check(LAB, "Photon trajectories", "analytic", "Capture sets in at b = 3 sqrt 3 GM/c^2", 1e-6)
def critical_impact():
    lo, hi = 5.0, 5.4
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sch.trace_ray(mid, samples=50).captured and _really_captured(mid) else (lo, mid)
    return lo, 3 * np.sqrt(3)


def _really_captured(b):
    """Decide by integration, not by the formula the tracer uses for bookkeeping."""
    solver = sch.SOLVERS["rk45"]
    end = {}

    def stop(phi, y):
        if y[0] > b / 2:
            end["fate"] = "captured"
        elif phi > 0.5 and y[0] < 0:
            end["fate"] = "escaped"
        return end.get("fate")

    solver.integrate(
        lambda p, y: np.array([y[1], 3 / b * y[0] ** 2 - y[0]]),
        np.array([0.0, 1.0]),
        0.0,
        60.0,
        np.array([60.0]),
        1e-12,
        1e-14,
        stop=stop,
    )
    return end.get("fate") == "captured"


@check(LAB, "Photon trajectories", "limit", "Weak-field series to second order at b = 10^4", 1e-6)
def deflection_series():
    return sch.deflection_integral(1e4), float(sch.deflection_weak(1e4, 2))


@check(
    LAB,
    "Photon trajectories",
    "published",
    "Strong-deflection limit just outside the critical impact parameter",
    1e-3,
    source="Bozza 2002",
)
def deflection_bozza():
    b = sch.B_CRITICAL * (1 + 1e-4)
    return sch.deflection_integral(b), float(sch.deflection_strong(b))


@check(
    LAB,
    "Gravitational lensing",
    "published",
    "Light deflection at the solar limb (arcseconds)",
    1e-3,
    source="Will 2014: 1.7505",
)
def solar_limb():
    return astro.solar_deflection(R_sun), 1.7505


@check(
    LAB,
    "Gravitational lensing",
    "analytic",
    "Newtonian deflection of a particle at speed c is half the relativistic value",
    1e-5,
)
def half_deflection():
    return 2 * newtonian.deflection(GM_sun, R_sun, c), sch.deflection_weak(R_sun / astro.gravitational_radius(GM_sun))


@check(
    LAB,
    "Gravitational lensing",
    "cross-check",
    "Area of the ray-traced image of a disc against the averaged point-lens magnification",
    2e-3,
)
def magnification():
    rho = 0.15
    x, img = astro.lensed_image(astro.disc_source(0.5, 0, rho), 900, 2.0, 1.0, 3)
    g, w = np.polynomial.legendre.leggauss(40)
    r, a = rho * (g + 1) / 2, 2 * np.pi * np.arange(80) / 80
    u = np.hypot(0.5 + np.outer(r, np.cos(a)), np.outer(r, np.sin(a)))
    mean = (astro.point_magnification(u).mean(axis=1) * w * r).sum() / (w * r).sum()
    return img.sum() * (x[1] - x[0]) ** 2 / (np.pi * rho**2), float(mean)


@check(
    LAB, "Gravitational lensing", "analytic", "Image positions solve the lens equation, magnifications add up", 1e-12
)
def lens_equation():
    (a, b), mu = astro.image_positions(0.37, 1.0)
    return [a - 1 / a, b - 1 / b, abs(mu[0]) + abs(mu[1])], [0.37, 0.37, float(astro.point_magnification(0.37))]


@check(
    LAB,
    "Time dilation",
    "published",
    "Net drift of a GPS clock (microseconds per day)",
    2e-3,
    source="Ashby 2003: 38.575",
)
def gps():
    return astro.gps_offset()["net"], 38.575


@check(LAB, "Time dilation", "limit", "Weak-field rate at the Earth's surface", 1e-9)
def weak_clock():
    r = 6.371e6
    return 1 - astro.static_rate(GM_earth, r), 1 - astro.static_rate_weak(GM_earth, r)


@check(
    LAB, "Escape and stability", "analytic", "Escape speed measured by a static observer equals c at the horizon", 1e-9
)
def escape_at_horizon():
    return newtonian.escape_velocity(GM_sun, 2 * astro.gravitational_radius(GM_sun)), c


@check(
    LAB, "Escape and stability", "analytic", "Extrema of the effective potential against the exact circular radii", 1e-6
)
def effective_potential():
    from scipy.optimize import minimize_scalar

    L, opts = 4.2, {"xatol": 1e-10}
    top = minimize_scalar(lambda r: -sch.effective_potential(r, L), bounds=(3, 7), method="bounded", options=opts).x
    bottom = minimize_scalar(lambda r: sch.effective_potential(r, L), bounds=(8, 30), method="bounded", options=opts).x
    return [top, bottom], sch.circular_radii(L)


@check(LAB, "Gravitational lensing", "limit", "Far from the lens: one image at the source, magnification 1", 2e-4)
def lens_far():
    (plus, _), mu = astro.image_positions(100.0, 1.0)
    return [plus / 100.0, mu[0], float(astro.point_magnification(100.0))], np.ones(3)


@check(LAB, "Escape and stability", "limit", "Far away the circular orbit is Newton's: L = sqrt(G M r)", 1e-5)
def orbit_far():
    o = sch.circular_orbit(1e6)
    # energy at infinity without the rest mass against the Newtonian -GM/(2r)
    return [float(o["L"]) / 1e3, (float(o["E"]) - 1) * -2e6], [1.0, 1.0]
