"""Relativity and astrophysics tools."""

from __future__ import annotations

import numpy as np

from ...constants import AU, GM_earth, GM_sun, R_sun, arcsec, c, yr
from ...core.parameters import Param
from ...relativity import astro, newtonian, schwarzschild as sch
from . import core

LEVELS = "Newtonian, weak-field and exact Schwarzschild results are listed side by side"


def _precession(p, request, progress):
    GM = GM_sun * p.M
    rg = astro.gravitational_radius(GM)
    a = p.a * AU
    semi = a * (1 - p.e**2) / rg
    if semi <= 6 + 2 * p.e:
        raise ValueError(f"no bound orbit: the semi-latus rectum is {semi:.3g} GM/c^2 and must exceed 6 + 2e")
    T = newtonian.period(GM, a)
    per = 100 * yr / T / arcsec
    ex, wk, nu = (astro.perihelion_advance(a, p.e, GM, lv) for lv in ("exact", "weak", "numerical"))
    planets = [
        (n, *[float(astro.advance_per_century(n, lv)) for lv in ("weak", "exact", "numerical")]) for n in astro.PLANETS
    ]
    pp = np.geomspace(6.01 + 2 * p.e, 1e4, 300)
    exact = np.array([sch.precession_exact(q, p.e) for q in pp])
    # orbit in the frame of the first perihelion, with the advance per orbit drawn as it is
    phi = np.linspace(0, 2 * np.pi * p.turns, 2400)
    k = 2 * np.pi / (2 * np.pi + ex * p.boost)
    r = p.a * (1 - p.e**2) / (1 + p.e * np.cos(k * phi))
    rn = p.a * (1 - p.e**2) / (1 + p.e * np.cos(phi[:600] / phi[599] * 2 * np.pi))
    pn = phi[:600] / phi[599] * 2 * np.pi
    return core.result(
        [
            core.line(
                "Orbit" + (f", advance drawn {p.boost:,.0f} times larger" if p.boost != 1 else ""),
                [
                    {
                        "name": "Schwarzschild (precessing ellipse)",
                        "x": r * np.cos(phi),
                        "y": r * np.sin(phi),
                        "width": 1,
                    },
                    {"name": "Newtonian ellipse", "x": rn * np.cos(pn), "y": rn * np.sin(pn), "dash": "dash"},
                ],
                xlabel="x (AU)",
                ylabel="y (AU)",
                equal=True,
            ),
            core.line(
                "Advance per orbit against orbit size",
                [
                    {"name": "exact", "x": pp, "y": np.degrees(exact)},
                    {"name": "weak field", "x": pp, "y": np.degrees(sch.precession_weak_field(pp)), "dash": "dash"},
                ],
                xlabel="Semi-latus rectum (GM/c^2)",
                ylabel="Advance (degrees)",
                xlog=True,
                ylog=True,
                marks=[{"x": semi}] if semi < 1e4 else [],
            ),
            core.table(
                "This orbit",
                ["Level of theory", "Advance per orbit (rad)", "Per century (arcseconds)"],
                [
                    ("Newtonian", 0.0, 0.0),
                    ("Weak field, 6π GM/(c² p)", float(wk), float(wk * per)),
                    ("Exact Schwarzschild, elliptic integral", float(ex), float(ex * per)),
                    ("Exact Schwarzschild, integrated orbit", float(nu), float(nu * per)),
                ],
            ),
            core.table(
                "Inner planets, arcseconds per century",
                ["Planet", "Weak field", "Exact", "Integrated"],
                planets,
                note="Relativistic part only. The planets also disturb one another, which is not included. Measured for Mercury: 43.0.",
            ),
        ],
        metrics=[
            core.metric("Semi-latus rectum", semi, "GM/c^2"),
            core.metric("Orbital period (Newtonian)", T / 86400, "days"),
            core.metric("Integration against elliptic integral", float(abs(nu / ex - 1)), good=abs(nu / ex - 1) < 1e-8),
        ],
    )


def _light(p, request, progress):
    if p.b_max <= p.b_min:
        raise ValueError("the largest impact parameter must exceed the smallest")
    bs = np.linspace(p.b_min, p.b_max, p.rays)
    series, rows = [], []
    for b in bs:
        r = sch.trace_ray(b, r_start=p.view * 1.6, samples=250)
        keep = np.unique(np.linspace(0, len(r.x) - 1, 500).astype(int))
        series.append(
            {
                "name": f"b = {b:.3g}" + (" (captured)" if r.captured else ""),
                "x": r.x[keep],
                "y": r.y[keep],
                "width": 1.1,
                "group": "captured" if r.captured else "deflected",
            }
        )
        rows.append(
            (
                float(b),
                "captured" if r.captured else "escapes",
                float(np.degrees(r.deflection)) if r.deflection is not None else None,
                float(np.degrees(sch.deflection_integral(b))) if not r.captured else None,
                float(np.degrees(sch.deflection_weak(b))),
                float(r.closest),
            )
        )
    b = np.geomspace(sch.B_CRITICAL * (1 + 1e-4), 200, 300)
    ex = np.array([sch.deflection_integral(v) for v in b])
    st = sch.deflection_strong(b)
    near = b < 8
    return core.result(
        [
            {
                **core.line(
                    "Light rays near a black hole",
                    series,
                    xlabel="x (GM/c^2)",
                    ylabel="y (GM/c^2)",
                    equal=True,
                    xrange=[-p.view, p.view],
                    yrange=[-p.view * 0.75, p.view * 0.75],
                    height=460,
                ),
                "circles": [{"r": 2.0, "label": "horizon", "fill": True}, {"r": 3.0, "label": "photon sphere"}],
            },
            core.line(
                "Deflection angle",
                [
                    {"name": "exact", "x": b, "y": np.degrees(ex)},
                    {
                        "name": "weak field, 4GM/(c^2 b)",
                        "x": b,
                        "y": np.degrees(sch.deflection_weak(b)),
                        "dash": "dash",
                    },
                    {"name": "strong-deflection limit", "x": b[near], "y": np.degrees(st[near]), "dash": "dot"},
                ],
                xlabel="Impact parameter (GM/c^2)",
                ylabel="Deflection (degrees)",
                xlog=True,
                ylog=True,
                marks=[{"x": sch.B_CRITICAL}],
            ),
            core.table(
                "Rays",
                ["Impact parameter", "Fate", "Traced (degrees)", "Exact integral", "Weak field", "Closest approach"],
                rows,
            ),
        ],
        metrics=[
            core.metric("Critical impact parameter", sch.B_CRITICAL, "GM/c^2"),
            core.metric("Photon sphere", 3.0, "GM/c^2"),
            core.metric("At the Sun's edge, weak field", astro.solar_deflection(R_sun), "arcseconds"),
            core.metric(
                "Newtonian particle at speed c",
                float(newtonian.deflection(GM_sun, R_sun, c) / arcsec),
                "arcseconds",
                note="half the relativistic value",
            ),
        ],
    )


def _lens(p, request, progress):
    src = astro.disc_source(p.x, 0.0, p.radius, soft=0.12 * p.radius)
    g, img = astro.lensed_image(src, 360, 2.4, 1.0, 2)
    flat = src(*np.meshgrid(g, g, indexing="ij"))
    (a, b), mu = astro.image_positions(max(p.x, 1e-9), 1.0)
    area = float(img.sum() / flat.sum())
    t = np.linspace(-2.5, 2.5, 400)
    u0 = max(p.x, 0.02)
    unit = (
        astro.einstein_angle(GM_sun * p.M, p.D_L * 3.0856775814913673e19, p.D_S * 3.0856775814913673e19)
        if p.D_S > p.D_L
        else None
    )
    if unit is None:
        raise ValueError("the source must be farther away than the lens")
    a_ = 2 * np.pi * np.linspace(0, 1, 200)
    return core.result(
        [
            core.heatmap(
                "What the observer sees",
                g,
                g,
                img,
                xlabel="Angle (Einstein radii)",
                ylabel="Angle (Einstein radii)",
                unit="brightness",
                scale="sky",
                lines=[np.stack([np.cos(a_), np.sin(a_)], 1)],
                points=[{"x": 0, "y": 0, "sign": 0}],
                note="Ring: Einstein radius. Dot: the lens.",
            ),
            core.heatmap(
                "The same source without the lens",
                g,
                g,
                flat,
                xlabel="Angle (Einstein radii)",
                ylabel="Angle (Einstein radii)",
                unit="brightness",
                scale="sky",
            ),
            core.line(
                "Brightness while the source drifts past the lens",
                [{"name": "point source", "x": t, "y": astro.microlensing_curve(t, 0, u0, 1.0)}],
                xlabel="Time (Einstein crossing times)",
                ylabel="Magnification",
            ),
        ],
        metrics=[
            core.metric("Einstein radius", float(unit / arcsec * 1e3), "milliarcseconds"),
            core.metric("Magnification from the image", area),
            core.metric("Point-source formula", float(astro.point_magnification(max(p.x, 1e-3)))),
            core.metric("Image positions", f"{a:.3f} and {b:.3f}", "Einstein radii"),
        ],
        notes=[
            "Thin-lens, weak-field optics: all deflection happens in one plane and is small. Rays close to a black hole need the light-ray tool."
        ],
    )


def _clocks(p, request, progress):
    x = np.geomspace(2.0001, 1000, 500)
    stat, orb = np.sqrt(1 - 2 / x), np.where(x > 3, np.sqrt(np.maximum(1 - 3 / x, 0)), np.nan)
    g = astro.gps_offset()
    GM = GM_sun * p.M
    r = p.r * astro.gravitational_radius(GM)
    s, o = astro.static_rate(GM, r), astro.orbiting_rate(GM, r) if p.r > 3 else np.nan
    alt = np.linspace(0, 45000e3, 300)
    rE = 6.371e6
    grav = GM_earth / c**2 * (1 / rE - 1 / (rE + alt)) * 86400e6
    vel = -(GM_earth / (rE + alt)) / (2 * c**2) * 86400e6
    return core.result(
        [
            core.line(
                "Clock rate relative to a distant clock",
                [
                    {"name": "at rest (exact)", "x": x, "y": stat},
                    {"name": "circular orbit (exact)", "x": x, "y": orb},
                    {"name": "at rest, weak field", "x": x, "y": 1 - 1 / x, "dash": "dash"},
                ],
                xlabel="Radius (GM/c^2)",
                ylabel="Proper time / distant time",
                xlog=True,
                yrange=[0, 1.02],
                marks=[{"x": p.r}],
            ),
            core.line(
                "Satellite clocks above the Earth",
                [
                    {"name": "gravity", "x": alt / 1e3, "y": grav},
                    {"name": "orbital speed", "x": alt / 1e3, "y": vel},
                    {"name": "sum", "x": alt / 1e3, "y": grav + vel, "dash": "dash"},
                ],
                xlabel="Altitude (km)",
                ylabel="Gain per day (microseconds)",
                marks=[{"x": 20184}, {"y": 0}],
                note="Vertical line: GPS orbit. Rates are relative to a clock at rest on a spherical, non-rotating Earth.",
            ),
            core.table(
                "GPS satellite clock against a ground clock",
                ["Effect", "Microseconds per day"],
                [
                    ("Weaker gravity in orbit", g["gravitational"]),
                    ("Orbital speed (minus the ground's rotation)", g["velocity"]),
                    ("Net", g["net"]),
                ],
                note="Published net value: 38.6 (Ashby 2003).",
            ),
        ],
        metrics=[
            core.metric("Clock at rest at this radius", float(s)),
            core.metric("Clock in circular orbit", float(o) if np.isfinite(o) else "no circular orbit"),
            core.metric("An hour far away lasts here", float(s * 60), "minutes"),
            core.metric("Schwarzschild radius", 2 * astro.gravitational_radius(GM) / 1e3, "km"),
        ],
    )


def _stability(p, request, progress):
    r = np.geomspace(2.02, 200, 900)
    V, N = sch.effective_potential(r, p.L), sch.newtonian_effective_potential(r, p.L)
    radii = sch.circular_radii(p.L)
    marks = [{"x": float(v)} for v in radii] if radii else []
    rr = np.geomspace(3.05, 100, 400)
    o = sch.circular_orbit(rr)
    GM = GM_sun * p.M
    rows = []
    for x in (3.0, 4.0, 6.0, 10.0, 100.0, 1e4):
        q = astro.orbit_report(GM, x * astro.gravitational_radius(GM))
        rows.append(
            (
                x,
                q["escape speed, Newtonian"] / c,
                q["escape speed, static observer"] / c,
                q["orbital speed, Newtonian"] / c,
                q["orbital speed, static observer"] / c if np.isfinite(q["orbital speed, static observer"]) else None,
                "yes" if q["exists, Schwarzschild"] else "no",
                "yes" if q["stable, Schwarzschild"] else "no",
            )
        )
    text = f"unstable at {radii[0]:.4g}, stable at {radii[1]:.4g}" if radii else "none: every bound particle falls in"
    return core.result(
        [
            core.line(
                f"Effective potential for L = {p.L:g}",
                [{"name": "Schwarzschild", "x": r, "y": V}, {"name": "Newtonian", "x": r, "y": N, "dash": "dash"}],
                xlabel="Radius (GM/c^2)",
                ylabel="Squared energy threshold",
                xlog=True,
                yrange=[0.8, float(max(1.12, min(1.6, V.max() * 1.05)))],
                marks=marks,
                note="Motion is possible where the squared energy lies above the curve. Newton's version rises without limit at small radii; the exact one turns over, so a particle can fall in.",
            ),
            core.line(
                "Circular orbits",
                [
                    {"name": "energy / rest energy", "x": rr, "y": o["E"]},
                    {"name": "radial / orbital frequency", "x": rr, "y": o["radial_frequency"] / o["omega"]},
                ],
                xlabel="Radius (GM/c^2)",
                ylabel="Ratio",
                xlog=True,
                yrange=[0, 1.6],
                marks=[{"x": 6.0}],
                note="At 6 GM/c^2 the radial frequency vanishes: orbits further in are unstable. In Newton's theory it always equals the orbital frequency.",
            ),
            core.table(
                "Escape and orbital speeds in units of c",
                [
                    "Radius (GM/c^2)",
                    "Escape, Newtonian",
                    "Escape, static observer",
                    "Orbit, Newtonian",
                    "Orbit, static observer",
                    "Circular orbit exists",
                    "Stable",
                ],
                rows,
            ),
        ],
        metrics=[
            core.metric("Circular orbits for this L", text),
            core.metric("Innermost stable orbit", 6 * astro.gravitational_radius(GM) / 1e3, "km"),
            core.metric("Energy released falling to it", float(1 - np.sqrt(8 / 9)) * 100, "% of the rest energy"),
        ],
    )


def tools() -> list[core.Tool]:
    T, lab = core.Tool, "relativity"
    mtw = ("C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973)",)
    will = ("C. M. Will, Living Reviews in Relativity 17, 4 (2014)",)
    base = (
        "Test particles and light rays in a fixed Schwarzschild metric; Einstein's field equations are not solved",
        "Non-rotating, spherical mass in vacuum",
        LEVELS,
    )
    M = Param("M", 1.0, "1", "Mass (solar masses)", "M", 0.1, 1e10, 1)
    return [
        T(
            "precession",
            lab,
            "Perihelion precession",
            "How far an orbit's closest point moves per revolution, in three levels of theory.",
            _precession,
            (
                Param("a", 0.38709927, "AU", "Semi-major axis", "a", 1e-9, 1000, 0.01),
                Param("e", 0.2056, "1", "Eccentricity", "e", 0.001, 0.95, 0.01),
                M,
                Param("boost", 200000.0, "1", "Exaggerate the drawing by", "", 1, 1e7, 1000),
                Param("turns", 5, "1", "Revolutions to draw", "", 1, 20, 1),
            ),
            (
                r"\Delta\varphi_{\rm weak}=\frac{6\pi GM}{c^2a(1-e^2)}",
                r"\Delta\varphi=\frac{4K(k^2)}{\sqrt{1-(6-2e)/p}}-2\pi,\quad k^2=\frac{4e}{p-6+2e}",
            ),
            r"With $u=1/r$ the geodesic equation becomes $u''+u=GM/L^2+3GMu^2/c^2$. The last term is absent in Newton's theory, where the ellipse closes. It shifts the perihelion a little on every revolution.",
            base,
            (r"$p\to\infty$: weak-field formula", r"$p\to6+2e$: the orbit whirls round the centre many times"),
            will + mtw,
            "Exact Schwarzschild geodesic, weak field and Newtonian",
            {
                "Mercury": {"params": {}},
                "Star near the galactic centre (S2)": {"params": {"a": 1000.0, "e": 0.8847, "M": 4.3e6, "boost": 50.0}},
                "Tight orbit": {"params": {"a": 1e-6, "e": 0.4, "boost": 1.0, "turns": 8}},
            },
        ),
        T(
            "light",
            lab,
            "Light near a black hole",
            "Trace rays in the exact metric, find the shadow and compare deflection formulas.",
            _light,
            (
                Param("b_min", 3.0, "1", "Smallest impact parameter", "b_{min}", 0.1, 50, 0.1),
                Param("b_max", 12.0, "1", "Largest impact parameter", "b_{max}", 0.2, 200, 0.5),
                Param("rays", 14, "1", "Rays", "", 2, 40, 1),
                Param("view", 16.0, "1", "Half width of the view", "", 6, 200, 1),
            ),
            (
                r"\frac{d^2u}{d\varphi^2}+u=\frac{3GM}{c^2}u^2",
                r"\alpha\approx\frac{4GM}{c^2b},\qquad b_c=3\sqrt3\,\frac{GM}{c^2}",
            ),
            "Light follows null geodesics. The integration starts at infinity (u = 0) and stops when u returns to zero or the ray crosses the horizon, so the deflection needs no correction for a finite distance.",
            base,
            (r"$b\gg GM/c^2$: weak-field deflection", r"$b\to b_c$: logarithmic divergence"),
            mtw + ("V. Bozza, Phys. Rev. D 66, 103001 (2002)",),
            "Exact Schwarzschild geodesic",
        ),
        T(
            "lensing",
            lab,
            "Gravitational lensing",
            "A mass between us and a distant source bends its image into arcs or a ring.",
            _lens,
            (
                Param("x", 0.35, "1", "Source offset (Einstein radii)", r"\beta/\theta_E", 0.0, 2.0, 0.05),
                Param("radius", 0.2, "1", "Source radius (Einstein radii)", "", 0.02, 0.8, 0.02),
                Param("M", 1.0, "1", "Lens mass (solar masses)", "M", 1e-6, 1e15, 1),
                Param("D_L", 4.0, "1", "Distance of the lens (kpc)", "D_L", 0.001, 1e6, 0.5),
                Param("D_S", 8.0, "1", "Distance of the source (kpc)", "D_S", 0.002, 5e6, 0.5),
            ),
            astro.LENS_EQUATIONS,
            "Each pixel is traced backwards through the lens equation to the source plane. Surface brightness is unchanged, so the magnification is the ratio of image area to source area.",
            (
                "Weak-field deflection in a single plane",
                "Point mass, no cosmological expansion",
                "Not valid close to a black hole",
            ),
            (r"$\beta=0$: Einstein ring", r"$\beta\gg\theta_E$: one undisturbed image"),
            will,
            "Weak field, thin lens",
            {
                "Arc": {"params": {}},
                "Einstein ring": {"params": {"x": 0.0}},
                "Two separate images": {"params": {"x": 1.0, "radius": 0.1}},
            },
        ),
        T(
            "time-dilation",
            lab,
            "Gravitational time dilation",
            "Clocks near a mass run slow, and moving clocks slower still.",
            _clocks,
            (M, Param("r", 6.0, "1", "Radius (GM/c^2)", "r", 2.001, 1000, 0.1)),
            (
                r"\left.\frac{d\tau}{dt}\right|_{\rm rest}=\sqrt{1-\frac{2GM}{rc^2}},\qquad \left.\frac{d\tau}{dt}\right|_{\rm orbit}=\sqrt{1-\frac{3GM}{rc^2}}",
            ),
            "The Schwarzschild metric gives the proper time of a clock directly. For a circular orbit the orbital speed adds its own slowing.",
            base,
            ("Far away: 1 - GM/(rc^2)",),
            ("N. Ashby, Living Reviews in Relativity 6, 1 (2003)",),
            "Exact Schwarzschild and weak field",
        ),
        T(
            "stability",
            lab,
            "Escape speed and orbital stability",
            "Where can a particle orbit, and where must it fall in? Newton and Einstein disagree close to the mass.",
            _stability,
            (Param("L", 4.0, "1", "Angular momentum L/(m c r_g)", "L", 0.0, 20, 0.05), M),
            (
                r"V^2(r)=\left(1-\frac{2GM}{rc^2}\right)\left(1+\frac{L^2}{r^2}\right)",
                r"r_{\rm ISCO}=\frac{6GM}{c^2},\qquad v_{\rm esc}=\sqrt{2GM/r}",
            ),
            "The radial equation of a geodesic looks like motion in a one-dimensional potential. Its minimum is a stable circular orbit, its maximum an unstable one; they merge at the innermost stable orbit.",
            base,
            (r"$L^2<12$: no circular orbit", "Far away: Newtonian potential"),
            mtw,
            "Exact Schwarzschild and Newtonian",
        ),
    ]
