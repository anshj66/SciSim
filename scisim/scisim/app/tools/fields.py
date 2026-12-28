"""Electric and magnetic fields, waves and optics."""

from __future__ import annotations

import numpy as np

from ...constants import eps0, mu0
from ...core.parameters import Param
from ...em import electrostatics as es
from ...em import magnetostatics as ms
from ...em import optics, potentials, waves
from . import core

BC = (("fixed", "Fixed"), ("free", "Free"), ("absorbing", "Open (absorbing)"), ("periodic", "Periodic"))


def _charges(p, request, progress):
    q, d = p.q * 1e-9, p.d
    setups = {
        "dipole": lambda: es.dipole(q, d),
        "equal": lambda: es.Charges([q, q], [[d / 2, 0, 0], [-d / 2, 0, 0]]),
        "quadrupole": lambda: es.quadrupole(q, d),
        "line": lambda: es.line(q, d, 60),
        "plates": lambda: es.Charges(
            np.concatenate([np.full(24, q / 24), np.full(24, -q / 24)]),
            np.concatenate(
                [np.stack([np.linspace(-d, d, 24), np.full(24, s * d / 2), np.zeros(24)], 1) for s in (1, -1)]
            ),
        ),
        "unequal": lambda: es.Charges([3 * q, -q], [[-d / 2, 0, 0], [d / 2, 0, 0]]),
    }
    c = setups[p.setup]()
    L = 2.2 * d
    g = np.linspace(-L, L, 181)
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.stack([X, Y, 0 * X], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = c.potential(P)
        E = np.linalg.norm(c.field(P), axis=-1)
    lim = float(np.nanpercentile(np.abs(V[np.isfinite(V)]), 97))
    lines = [ln for ln in es.field_lines(c, L, per_charge=16 if len(c.q) < 8 else 2) if len(ln) > 3]
    flux = es.flux_through_sphere(c, [0, 0, 0], 1.6 * d, 60) * eps0
    big = np.abs(c.q) > 0.01 * np.abs(c.q).max()
    pts = (
        [{"x": float(r[0]), "y": float(r[1]), "sign": 1 if v > 0 else -1} for v, r in zip(c.q[big], c.r[big])]
        if len(c.q) < 60
        else [{"x": float(r[0]), "y": float(r[1]), "sign": 1 if v > 0 else -1} for v, r in list(zip(c.q, c.r))[::3]]
    )
    axis = np.linspace(1.5 * d, 12 * d, 200)
    far = np.linalg.norm(c.field(np.stack([axis, 0.3 * axis, 0 * axis], 1)), axis=1)
    slope = np.polyfit(np.log(axis[100:]), np.log(far[100:]), 1)[0]
    return core.result(
        [
            core.heatmap(
                "Potential and field lines",
                g,
                g,
                np.clip(V, -lim, lim),
                xlabel="x (m)",
                ylabel="y (m)",
                unit="V",
                scale="diverging",
                lines=[ln for ln in lines],
                points=pts,
            ),
            core.heatmap(
                "Field strength",
                g,
                g,
                np.log10(np.maximum(E, 1e-3)),
                xlabel="x (m)",
                ylabel="y (m)",
                unit="log10 of V/m",
                points=pts,
            ),
            core.line(
                "Field far from the charges",
                [{"name": "|E|", "x": np.hypot(axis, 0.3 * axis), "y": far}],
                xlabel="Distance (m)",
                ylabel="Field (V/m)",
                xlog=True,
                ylog=True,
                note=f"Measured decay: distance to the power {slope:.2f}. A net charge gives -2, a dipole -3, a quadrupole -4.",
            ),
        ],
        metrics=[
            core.metric("Total charge", c.total * 1e9, "nC"),
            core.metric(
                "Flux times ε₀ (Gauss)",
                flux * 1e9,
                "nC",
                good=abs(flux - c.total) <= 1e-9 * np.abs(c.q).sum(),
                note="must equal the enclosed charge",
            ),
            core.metric("Dipole moment", float(np.linalg.norm(c.dipole)) * 1e9, "nC m"),
            core.metric("Decay exponent far away", float(slope)),
        ],
    )


def _conductors(p, request, progress):
    pr, phi, ex, ey = potentials.conductor_box(p.shape, p.n, p.n, p.V, p.size, p.gap, p.outer, p.rho * 1e-9)
    E = np.hypot(ex, ey)
    energy = 0.5 * eps0 * float((E**2).sum() * pr.hx * pr.hy)
    panels = [
        core.heatmap(
            "Potential",
            pr.x,
            pr.y,
            phi,
            xlabel="x (m)",
            ylabel="y (m)",
            unit="V",
            scale="diverging" if phi.min() < 0 else "sequential",
            contours=True,
        ),
        core.heatmap(
            "Field strength",
            pr.x,
            pr.y,
            E,
            xlabel="x (m)",
            ylabel="y (m)",
            unit="V/m",
            high=float(np.percentile(E, 99.5)),
        ),
    ]
    metrics = [
        core.metric("Grid", f"{p.n} x {p.n}"),
        core.metric("Residual of the linear system", pr.residual(phi)),
        core.metric("Field energy per metre", energy, "J/m"),
        core.metric("Strongest field", float(E.max()), "V/m"),
    ]
    if p.shape == "top":
        s = potentials.square_series(pr.X / p.size, pr.Y / p.size, p.V)
        k = slice(p.n // 8, -p.n // 8)
        metrics.append(
            core.metric(
                "Largest difference from the Fourier series",
                float(np.max(np.abs(phi - s)[k, k])),
                "V",
                note="away from the edges, where the series converges",
            )
        )
    if p.shape in ("plates", "wire"):
        metrics.append(core.metric("Capacitance per metre, 2W/V^2", 2 * energy / p.V**2 * 1e12, "pF/m"))
    num, exact = potentials.coaxial_capacitance(1e-3, 4e-3)
    rows = [("Coaxial line, radii 1 and 4 mm, 24 x 96 elements", num * 1e12, float(exact) * 1e12, abs(num / exact - 1))]
    panels.append(
        core.table(
            "Same equation with finite elements on a curved mesh",
            ["Problem", "Capacitance (pF/m)", "Exact", "Relative error"],
            rows,
        )
    )
    return core.result(panels, metrics=metrics)


def _magnets(p, request, progress):
    coils, text = ms.configuration(p.setup, p.I, p.R, p.length, p.turns)
    L = max(2.2 * p.R, 0.8 * p.length if p.setup == "solenoid" else 0)
    g = np.linspace(-L, L, 141)
    X, Z = np.meshgrid(g, g, indexing="ij")
    P = np.stack([X, 0 * X + 1e-9, Z], axis=-1)
    B = ms.coils_field(coils, p.I, P)
    mag = np.linalg.norm(B, axis=-1)
    # field lines: contours of the flux function, traced by following B in the plane
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator(
        (g, g),
        np.stack([B[..., 0], B[..., 2]], -1) / np.maximum(mag, 1e-300)[..., None],
        bounds_error=False,
        fill_value=0.0,
    )
    lines, ds = [], L / 120
    for x0 in np.linspace(-0.95 * L, 0.95 * L, 23):
        for sgn in (1, -1):
            path = [np.array([x0, 0.0])]
            for _ in range(420):
                a = f(path[-1][None])[0]
                b = f((path[-1] + sgn * ds / 2 * a)[None])[0]
                new = path[-1] + sgn * ds * b
                if np.max(np.abs(new)) > L or not np.any(b):
                    break
                path.append(new)
            if len(path) > 4:
                lines.append(np.array(path))
    panels = [
        core.heatmap(
            text,
            g,
            g,
            np.log10(np.maximum(mag, 1e-12)),
            xlabel="x (m)",
            ylabel="z (m)",
            unit="log10 of tesla",
            lines=lines,
            high=float(np.log10(np.percentile(mag, 99.5))),
            low=float(np.log10(np.percentile(mag, 1))),
        )
    ]
    metrics = [
        core.metric(
            "Field at the centre",
            float(np.linalg.norm(ms.coils_field(coils, p.I, [0, 0, 0]))) if p.setup not in ("wire",) else "on the wire",
            "T" if p.setup != "wire" else "",
        )
    ]
    if p.setup in ("loop", "helmholtz", "solenoid"):
        z = np.linspace(-L, L, 201)
        num = ms.coils_field(coils, p.I, np.stack([0 * z, 0 * z, z], 1))[:, 2]
        if p.setup == "loop":
            ex = ms.loop_axis_field(p.I, p.R, z)
        elif p.setup == "helmholtz":
            ex = ms.loop_axis_field(p.I, p.R, z - p.R / 2) + ms.loop_axis_field(p.I, p.R, z + p.R / 2)
        else:
            ex = ms.solenoid_axis_field(p.I, p.R, p.length, p.turns, z)
        panels.append(
            core.line(
                "Field on the axis",
                [
                    {"name": "Biot-Savart sum", "x": z, "y": num},
                    {
                        "name": "current sheet formula" if p.setup == "solenoid" else "analytic",
                        "x": z,
                        "y": ex,
                        "dash": "dash",
                    },
                ],
                xlabel="z (m)",
                ylabel="Axial field (T)",
            )
        )
        metrics.append(
            core.metric(
                "Largest relative difference on the axis",
                float(np.max(np.abs(num - ex)) / np.max(np.abs(ex))),
                note="a real solenoid has separate turns, so a small ripple is physical"
                if p.setup == "solenoid"
                else "",
            )
        )
    else:
        d = np.linspace(0.3 * p.R, 2 * p.R, 100)
        off = p.R if p.setup == "two-wires" else 0
        num = np.linalg.norm(ms.coils_field(coils, p.I, np.stack([off + d, 0 * d, 0 * d], 1)), axis=1)
        ex = np.abs(ms.wire_field(p.I, d) - (ms.wire_field(p.I, d + 2 * p.R) if off else 0))
        panels.append(
            core.line(
                "Field beside the wire",
                [
                    {"name": "Biot-Savart sum", "x": d, "y": num},
                    {"name": "infinite wires", "x": d, "y": ex, "dash": "dash"},
                ],
                xlabel="Distance (m)",
                ylabel="Field (T)",
            )
        )
        metrics.append(
            core.metric(
                "Largest relative difference",
                float(np.max(np.abs(num / ex - 1))),
                note="the wires have a finite length of 40 radii",
            )
        )
    centre = [p.R, 0, coils[0][0][2]] if p.setup != "wire" else [0, 0, 0]
    amp = ms.circulation(coils[:1], p.I, centre, 0.3 * p.R) / (mu0 * p.I)
    metrics.append(
        core.metric(
            "Ampère's law, circulation / (μ₀ I)",
            abs(amp),
            good=abs(abs(amp) - 1) < 1e-3,
            note="along a circle round one conductor; must be 1",
        )
    )
    return core.result(panels, metrics=metrics)


def _string(p, request, progress):
    left, right = p.left, p.right
    if "periodic" in (left, right):
        left = right = "periodic"
    w = waves.wave1d(
        L=1.0,
        c=1.0,
        nx=p.nx,
        t_end=p.t_end,
        courant=p.courant,
        left=left,
        right=right,
        shape=p.shape,
        centre=p.centre,
        width=p.width,
        mode=p.mode,
        direction=p.direction,
        c_right=p.ratio if p.ratio != 1.0 else None,
        gamma=p.gamma,
    )
    series = [{"name": "simulation", "frames": w.u}]
    metrics = [core.metric("Courant number", w.courant), core.metric("Steps", w.steps)]
    exact = None
    if left in ("fixed", "free") and right in ("fixed", "free") and p.ratio == 1 and p.gamma == 0 and p.direction == 0:
        exact = np.array(
            [
                waves.dalembert(
                    w.x, t, 1.0, 1.0, lambda s: waves.profile(p.shape, s, 1.0, p.centre, p.width, p.mode), left, right
                )
                for t in w.t
            ]
        )
        series.append({"name": "exact", "frames": exact, "dash": "dash"})
        metrics.append(core.metric("Largest difference from the exact solution", float(np.max(np.abs(w.u - exact)))))
    lossless = p.gamma == 0 and "absorbing" not in (left, right)
    metrics.append(
        core.metric(
            "Energy drift" if lossless else "Energy left",
            float(np.ptp(w.energy) / w.energy[0]) if lossless else float(w.energy[-1] / w.energy[0]),
            good=(np.ptp(w.energy) / w.energy[0] < 1e-9) if lossless else None,
        )
    )
    if p.ratio != 1:
        r, t = waves.interface_coefficients(1.0, p.ratio)
        metrics += [
            core.metric("Reflected amplitude, theory", float(r)),
            core.metric("Transmitted amplitude, theory", float(t)),
        ]
    if p.shape == "mode" and left == right == "fixed" and p.ratio == 1:
        metrics += [
            core.metric("Mode frequency, exact", p.mode / 2, "Hz"),
            core.metric(
                "Mode frequency of the scheme",
                float(waves.numerical_mode_frequency(1.0, 1.0, p.mode, p.nx, w.dt)),
                "Hz",
            ),
        ]
    trust = (
        None
        if exact is None
        else [
            {
                "name": "Difference from exact",
                "values": core.pack(np.maximum(np.max(np.abs(w.u - exact), axis=1), 1e-17)),
                "main": True,
            }
        ]
    )
    if lossless and trust is not None:
        trust.append(
            {"name": "Energy drift", "values": core.pack(np.maximum(np.abs(w.energy / w.energy[0] - 1), 1e-17))}
        )
    k = np.linspace(0, len(w.t) - 1, 160).astype(int)
    return core.result(
        [
            core.moving_lines(
                "String",
                w.x,
                series,
                xlabel="Position (m)",
                ylabel="Displacement",
                static=[{"name": "speed changes here", "vline": 0.5, "y": np.zeros(0)}] if p.ratio != 1 else None,
            ),
            core.heatmap(
                "Space-time diagram",
                w.t[k],
                w.x[::2],
                w.u[k][:, ::2],
                xlabel="Time (s)",
                ylabel="Position (m)",
                unit="displacement",
                scale="diverging",
                equal=False,
            ),
            core.line(
                "Energy",
                [{"name": "energy", "x": w.t, "y": w.energy / w.energy[0]}],
                xlabel="Time (s)",
                ylabel="Energy / initial energy",
                clock=True,
                yrange=[0, 1.1],
            ),
        ],
        metrics=metrics,
        clock=w.t,
        clock_unit="s",
        trust=trust,
    )


def _resonance(p, request, progress):
    n, L, c = p.mode, 1.0, 1.0
    run = waves.wave1d(nx=201, t_end=4.0, shape="mode", mode=n, frames=200)
    freq = np.linspace(0.05, 3.2, 90)
    amp = []
    for i, f in enumerate(freq):
        w = waves.wave1d(nx=101, t_end=30.0, shape="zero", drive=(1.0, f), gamma=p.gamma, frames=600)
        amp.append(float(np.max(np.abs(w.u[len(w.t) // 2 :]))))
        if i % 10 == 0:
            progress(i / len(freq))
    a = np.array(amp)
    peaks = np.nonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > 2))[0] + 1
    rows = [(k + 1, float(freq[i]), (k + 1) / 2, float(a[i])) for k, i in enumerate(peaks)]
    node = [{"name": f"mode {k}", "x": run.x, "y": np.sin(k * np.pi * run.x) - 2.4 * (k - 1)} for k in range(1, 5)]
    return core.result(
        [
            core.moving_lines(
                f"Standing wave, mode {n}",
                run.x,
                [{"name": "displacement", "frames": run.u}],
                xlabel="Position (m)",
                ylabel="Displacement",
                yrange=[-1.1, 1.1],
            ),
            core.line(
                "Response of a string shaken at one end",
                [{"name": "largest displacement", "x": freq, "y": a}],
                xlabel="Drive frequency (Hz)",
                ylabel="Amplitude / drive amplitude",
                marks=[{"x": k / 2} for k in range(1, 7)],
                note="Vertical lines: the exact frequencies n c / 2L.",
            ),
            core.line("First four modes", node, xlabel="Position (m)", ylabel="Displacement (shifted)"),
            core.table(
                "Measured resonances",
                ["Mode", "Peak frequency (Hz)", "n c / 2L (Hz)", "Amplification"],
                rows,
                note=f"The frequency grid has a spacing of {freq[1] - freq[0]:.3f} Hz.",
            ),
        ],
        metrics=[
            core.metric("Exact frequency of this mode", n * c / (2 * L), "Hz"),
            core.metric("Damping rate", p.gamma, "1/s"),
        ],
        clock=run.t,
        clock_unit="s",
    )


def _ripples(p, request, progress):
    lam = p.wavelength / 100
    r = waves.wave2d(
        scene=p.scene,
        wavelength=lam,
        separation=p.separation / 100,
        slit=p.slit / 100,
        Lx=0.16,
        Ly=0.16,
        per_wavelength=p.resolution,
        progress=progress,
    )
    s = max(1, len(r["x"]) // 160)
    x, y, u = r["x"][::s], r["y"][::s], r["u"][:, ::s, ::s]
    # the colour scale fits the region behind the obstacle, where the pattern is
    behind = (
        r["intensity"][r["barrier_index"] + int(0.02 / r["h"]) :]
        if p.scene in ("single-slit", "double-slit")
        else r["intensity"]
    )
    bright = np.percentile(behind, 99.5)
    panels = [
        core.movie("Displacement", x, y, u, xlabel="x (m)", ylabel="y (m)", wall=r["wall"][::s, ::s]),
        core.heatmap(
            "Time-averaged intensity",
            x,
            y,
            np.minimum(r["intensity"][::s, ::s], bright),
            xlabel="x (m)",
            ylabel="y (m)",
            unit="arbitrary",
        ),
    ]
    metrics = [
        core.metric("Points per wavelength", lam / r["h"]),
        core.metric("Courant number", r["courant"], note="stable below 0.707"),
        core.metric("Steps", r["steps"]),
    ]
    if p.scene in ("single-slit", "double-slit"):
        xs = r["x"][r["barrier_index"]]
        col = int(np.argmin(np.abs(r["x"] - (xs + 0.07))))
        dist = r["x"][col] - xs
        inner = np.abs(r["y"]) < 0.06
        yy, I = r["y"][inner], r["intensity"][col][inner]
        ref = optics.huygens(yy, dist, lam, p.slit / 100, p.separation / 100, 2 if p.scene == "double-slit" else 1)
        panels.append(
            core.line(
                f"Intensity {100 * dist:.1f} cm behind the screen",
                [
                    {"name": "simulation", "x": yy, "y": I / I.max()},
                    {"name": "Huygens' construction", "x": yy, "y": ref / ref.max(), "dash": "dash"},
                ],
                xlabel="y (m)",
                ylabel="Relative intensity",
            )
        )
        metrics.append(
            core.metric("RMS difference from Huygens", float(np.sqrt(np.mean((I / I.max() - ref / ref.max()) ** 2))))
        )
    return core.result(panels, metrics=metrics, clock=r["t"], clock_unit="s")


def _diffraction(p, request, progress):
    lam, a, d, z = p.wavelength * 1e-9, p.width * 1e-6, p.separation * 1e-6, p.distance
    reach = min(0.9, 4.2 * lam / a)
    y = np.linspace(-1, 1, 1601) * z * np.tan(np.arcsin(reach))
    I = optics.huygens(y, z, lam, a, d, p.slits)
    F = optics.fraunhofer(np.arctan2(y, z), lam, a, d, p.slits)
    total = (p.slits - 1) * d + a
    N = optics.fresnel_number(total, z, lam)
    strip = np.tile((I / I.max())[:, None], (1, 24)) ** 0.6
    edge = np.linspace(-3, 8, 600) * np.sqrt(lam * z / 2)
    return core.result(
        [
            core.line(
                "Intensity on the screen",
                [
                    {"name": "Huygens sum (no approximation)", "x": y * 1e3, "y": I / I.max()},
                    {"name": "Fraunhofer formula", "x": y * 1e3, "y": F, "dash": "dash"},
                ],
                xlabel="Position on the screen (mm)",
                ylabel="Relative intensity",
            ),
            core.heatmap(
                "What the screen looks like",
                y * 1e3,
                np.linspace(0, 1, 24),
                strip,
                xlabel="Position on the screen (mm)",
                ylabel="",
                unit="brightness",
                equal=False,
            ),
            core.line(
                "Shadow of a straight edge at the same distance",
                [{"name": "Fresnel integrals", "x": edge * 1e3, "y": optics.straight_edge(edge, z, lam)}],
                xlabel="Distance from the edge (mm)",
                ylabel="Intensity / open intensity",
                marks=[{"x": 0}, {"y": 0.25}],
            ),
        ],
        metrics=[
            core.metric("Fresnel number", N, note="the Fraunhofer formula needs this to be much smaller than 1"),
            core.metric("Largest difference from Fraunhofer", float(np.max(np.abs(I / I.max() - F)))),
            core.metric("First zero of the envelope", np.degrees(np.arcsin(min(1, lam / a))), "degrees"),
        ]
        + ([core.metric("Fringe spacing, λ z / d", lam * z / d * 1e3, "mm")] if p.slits > 1 else []),
    )


def _coupled(p, request, progress):
    w = waves.coupled_strings(kappa=p.kappa, t_end=p.t_end, mode=p.mode, shape=p.shape, nx=p.nx)
    k = p.mode * np.pi
    series = [{"name": "string 1", "frames": w.u[:, 0]}, {"name": "string 2", "frames": w.u[:, 1]}]
    metrics = [
        core.metric("Energy drift", float(np.ptp(w.energy) / w.energy[0]), good=np.ptp(w.energy) / w.energy[0] < 1e-9)
    ]
    trust = [{"name": "Energy drift", "values": core.pack(np.maximum(np.abs(w.energy / w.energy[0] - 1), 1e-17))}]
    if p.shape == "mode":
        ex = np.array([waves.coupled_mode_exact(w.x, t, 1.0, 1.0, p.kappa, p.mode) for t in w.t])
        err = np.max(np.abs(w.u - ex), axis=(1, 2))
        metrics += [
            core.metric("Largest difference from the exact solution", float(err.max())),
            core.metric("Full energy transfer after", float(np.pi / (np.sqrt(k**2 + 2 * p.kappa) - k)), "s"),
        ]
        trust.insert(0, {"name": "Difference from exact", "values": core.pack(np.maximum(err, 1e-17)), "main": True})
    e = w.info["split"] / w.energy[0]
    kk = np.linspace(0.1, 30, 200)
    return core.result(
        [
            core.moving_lines("Two coupled strings", w.x, series, xlabel="Position (m)", ylabel="Displacement"),
            core.line(
                "Energy in each string",
                [{"name": "string 1", "x": w.t, "y": e[0]}, {"name": "string 2", "x": w.t, "y": e[1]}],
                xlabel="Time (s)",
                ylabel="Share of the total energy",
                clock=True,
            ),
            core.line(
                "Dispersion relation",
                [
                    {"name": "in phase", "x": kk, "y": kk},
                    {"name": "out of phase", "x": kk, "y": np.sqrt(kk**2 + 2 * p.kappa)},
                ],
                xlabel="Wavenumber (1/m)",
                ylabel="Angular frequency (1/s)",
            ),
        ],
        metrics=metrics,
        clock=w.t,
        clock_unit="s",
        trust=trust,
    )


def _maxwell(p, request, progress):
    lam, d = p.wavelength * 1e-9, p.thickness * 1e-9
    L = 6e-6
    run = waves.fdtd1d(L=L, nx=p.nx, n_slab=p.index, slab=(3e-6, 3e-6 + d), wavelength=lam)
    x, R, T = waves.slab_spectrum(run)
    Re, Te = waves.slab_exact(x, p.index, d)
    return core.result(
        [
            core.moving_lines(
                "Pulse meeting a dielectric slab",
                run.x * 1e6,
                [
                    {"name": "electric field", "frames": run.u[:, 0]},
                    {"name": "magnetic field", "frames": run.u[:, 1], "dash": "dash"},
                ],
                xlabel="Position (micrometres)",
                ylabel="Field (scaled)",
                static=[{"name": "slab", "band": [3.0, 3.0 + d * 1e6], "y": np.zeros(0)}],
            ),
            core.line(
                "Reflectance and transmittance",
                [
                    {"name": "reflected, simulation", "x": x * 1e9, "y": R},
                    {"name": "reflected, exact", "x": x * 1e9, "y": Re, "dash": "dash"},
                    {"name": "transmitted, simulation", "x": x * 1e9, "y": T},
                    {"name": "transmitted, exact", "x": x * 1e9, "y": Te, "dash": "dash"},
                ],
                xlabel="Wavelength (nm)",
                ylabel="Share of the energy",
            ),
        ],
        metrics=[
            core.metric("Largest error of R", float(np.max(np.abs(R - Re)))),
            core.metric(
                "Largest deviation of R + T from 1",
                float(np.max(np.abs(R + T - 1))),
                good=float(np.max(np.abs(R + T - 1))) < 5e-3,
            ),
            core.metric("Points per wavelength in the slab", lam / p.index / (run.x[1] - run.x[0])),
        ],
        clock=run.t * 1e15,
        clock_unit="fs",
    )


def tools() -> list[core.Tool]:
    T, lab = core.Tool, "electromagnetism"
    griffiths = ("D. J. Griffiths, Introduction to Electrodynamics, 4th ed. (Cambridge University Press, 2017)",)
    french = (
        "A. P. French, Vibrations and Waves (W. W. Norton, 1971)",
        "R. Courant, K. Friedrichs, H. Lewy, Mathematische Annalen 100, 32 (1928)",
    )
    goodman = ("J. W. Goodman, Introduction to Fourier Optics, 4th ed. (W. H. Freeman, 2017)",)
    return [
        T(
            "charges",
            lab,
            "Electric field of charges",
            "Potential, field lines and far-field decay of simple charge arrangements.",
            _charges,
            (
                Param(
                    "setup",
                    "dipole",
                    "1",
                    "Arrangement",
                    choices=(
                        ("dipole", "Dipole"),
                        ("equal", "Two equal charges"),
                        ("unequal", "Charges 3 and -1"),
                        ("quadrupole", "Quadrupole"),
                        ("line", "Charged line"),
                        ("plates", "Two charged strips"),
                    ),
                ),
                Param("q", 1.0, "C", "Charge (nC)", "q", 0.01, 1000, 0.1),
                Param("d", 0.1, "m", "Separation or length", "d", 0.01, 10, 0.01),
            ),
            es.EQUATIONS,
            "The field of a point charge follows from Gauss's law and symmetry. Superposition adds the contributions, because the equations are linear.",
            es.ASSUMPTIONS,
            ("Far away the lowest non-vanishing multipole dominates",),
            griffiths,
            "Classical electrostatics",
        ),
        T(
            "conductors",
            lab,
            "Potential between conductors",
            "Poisson's equation on a grid with electrodes, grounded or insulating walls and an optional charge cloud.",
            _conductors,
            (
                Param(
                    "shape",
                    "plates",
                    "1",
                    "Electrodes",
                    choices=(
                        ("plates", "Parallel plates"),
                        ("wire", "Round wire"),
                        ("edge", "Plate with a free edge"),
                        ("top", "Box with one side at V"),
                    ),
                ),
                Param("V", 100.0, "V", "Voltage", "V", -10000, 10000, 10),
                Param("size", 0.1, "m", "Box size", "", 0.001, 10, 0.01),
                Param("gap", 0.3, "1", "Gap or size (share of the box)", "", 0.05, 0.8, 0.05),
                Param(
                    "outer",
                    "grounded",
                    "1",
                    "Walls",
                    choices=(("grounded", "Grounded (potential 0)"), ("insulated", "Insulating (no normal field)")),
                ),
                Param("rho", 0.0, "C/m", "Charge cloud (nC per metre)", "", -1000, 1000, 1),
                Param("n", 121, "1", "Grid points per side", "n", 21, 301, 20),
            ),
            potentials.EQUATIONS,
            "Central differences turn the Laplacian into a sparse linear system. Prescribed potentials are eliminated; an insulating wall uses a mirror point outside the grid.",
            potentials.ASSUMPTIONS,
            ("One side at V: Fourier series", "Coaxial line: logarithmic potential"),
            griffiths,
            "Classical electrostatics",
        ),
        T(
            "magnets",
            lab,
            "Magnetic field of coils",
            "Wires, loops and solenoids by the Biot-Savart law, checked against closed formulas.",
            _magnets,
            (
                Param(
                    "setup",
                    "helmholtz",
                    "1",
                    "Conductor",
                    choices=(
                        ("wire", "Long wire"),
                        ("two-wires", "Two opposite wires"),
                        ("loop", "Circular loop"),
                        ("helmholtz", "Helmholtz pair"),
                        ("solenoid", "Solenoid"),
                    ),
                ),
                Param("I", 10.0, "A", "Current", "I", 0.01, 10000, 1),
                Param("R", 0.05, "m", "Radius or half distance", "R", 0.005, 2, 0.005),
                Param("length", 0.2, "m", "Solenoid length", "", 0.02, 5, 0.01, when={"setup": ("solenoid",)}),
                Param("turns", 16, "1", "Turns", "N", 2, 60, 1, when={"setup": ("solenoid",)}),
            ),
            ms.EQUATIONS,
            "The Biot-Savart integral over a straight piece of wire has a closed form. Curved wires are polygons with many sides.",
            ms.ASSUMPTIONS,
            (
                r"On the axis of a loop: $B=\mu_0IR^2/2(R^2+z^2)^{3/2}$",
                r"Helmholtz pair: $B=(4/5)^{3/2}\mu_0I/R$ at the centre",
            ),
            griffiths,
            "Classical magnetostatics",
        ),
        T(
            "string",
            lab,
            "Wave on a string",
            "Pulses, reflections, damping and a change of medium, next to d'Alembert's exact solution.",
            _string,
            (
                Param(
                    "shape",
                    "gaussian",
                    "1",
                    "Initial shape",
                    choices=(("gaussian", "Smooth pulse"), ("pluck", "Plucked string"), ("mode", "Standing mode")),
                ),
                Param("centre", 0.25, "1", "Position", "", 0.05, 0.95, 0.05),
                Param("width", 0.05, "1", "Pulse width", "", 0.02, 0.3, 0.01, when={"shape": ("gaussian",)}),
                Param("mode", 2, "1", "Mode number", "n", 1, 12, 1, when={"shape": ("mode",)}),
                Param(
                    "direction",
                    0,
                    "1",
                    "Initial motion",
                    choices=((0, "Released from rest"), (1, "Travelling right"), (-1, "Travelling left")),
                ),
                Param("left", "fixed", "1", "Left end", choices=BC),
                Param("right", "fixed", "1", "Right end", choices=BC),
                Param("ratio", 1.0, "1", "Speed in the right half", "c_2/c_1", 0.2, 3.0, 0.1),
                Param("gamma", 0.0, "1/s", "Damping", r"\gamma", 0, 10, 0.1),
                Param("t_end", 2.0, "s", "Duration", "", 0.1, 20, 0.5),
                Param("nx", 401, "1", "Grid points", "", 41, 2001, 40),
                Param("courant", 0.9, "1", "Courant number", "C", 0.1, 1.0, 0.05),
            ),
            waves.EQUATIONS_1D,
            "Newton's second law for a small piece of string under tension gives the wave equation. Replacing both second derivatives by central differences gives the leapfrog scheme, which conserves a discrete energy exactly.",
            waves.ASSUMPTIONS_1D,
            (r"Fixed end: the pulse returns inverted; free end: upright", r"Interface: $r=(c_2-c_1)/(c_2+c_1)$"),
            french,
            "Classical waves",
            {
                "Reflection at fixed ends": {"params": {}},
                "Free right end": {"params": {"right": "free"}},
                "Pulse leaves the string": {"params": {"direction": 1, "left": "absorbing", "right": "absorbing"}},
                "Into a slower medium": {
                    "params": {
                        "direction": 1,
                        "ratio": 0.5,
                        "width": 0.03,
                        "nx": 1001,
                        "left": "absorbing",
                        "right": "absorbing",
                        "t_end": 1.2,
                    }
                },
                "Plucked string": {"params": {"shape": "pluck", "centre": 0.3}},
                "Coarse grid": {"params": {"nx": 61, "courant": 0.5, "t_end": 4.0}},
            },
        ),
        T(
            "resonance",
            lab,
            "Standing waves and resonance",
            "Modes of a string, and its response when one end is shaken at different frequencies.",
            _resonance,
            (
                Param("mode", 2, "1", "Mode to show", "n", 1, 10, 1),
                Param("gamma", 0.15, "1/s", "Damping", r"\gamma", 0.05, 2, 0.05),
            ),
            (r"u_n(x,t)=\sin\frac{n\pi x}{L}\cos(2\pi f_nt),\qquad f_n=\frac{nc}{2L}",),
            "Fixed ends admit only whole numbers of half waves. A drive at one of these frequencies feeds energy in step with the motion, and the amplitude grows until damping balances it.",
            waves.ASSUMPTIONS_1D,
            (
                "Weak damping: narrow peaks at the mode frequencies",
                "Slow drive: the string follows the moving end as a straight line",
            ),
            french,
            "Classical waves",
            {},
            False,
        ),
        T(
            "ripples",
            lab,
            "Waves in two dimensions",
            "Interference, slits and edges computed from the wave equation itself, with a comparison to Huygens' construction.",
            _ripples,
            (
                Param(
                    "scene",
                    "double-slit",
                    "1",
                    "Scene",
                    choices=(
                        ("double-slit", "Double slit"),
                        ("single-slit", "Single slit"),
                        ("two-sources", "Two point sources"),
                        ("point", "One point source"),
                        ("edge", "Half-open screen"),
                    ),
                ),
                Param("wavelength", 1.0, "m", "Wavelength (cm)", r"\lambda", 0.5, 4, 0.1),
                Param(
                    "separation",
                    3.6,
                    "m",
                    "Separation (cm)",
                    "d",
                    0.5,
                    10,
                    0.2,
                    when={"scene": ("double-slit", "two-sources")},
                ),
                Param(
                    "slit",
                    0.6,
                    "m",
                    "Slit width (cm)",
                    "a",
                    0.2,
                    6,
                    0.1,
                    when={"scene": ("double-slit", "single-slit")},
                ),
                Param("resolution", 10, "1", "Points per wavelength", "", 6, 20, 1),
            ),
            waves.EQUATIONS_2D,
            "The two-dimensional leapfrog scheme advances the whole field. Damped layers at the edges absorb outgoing waves.",
            waves.ASSUMPTIONS_2D,
            (r"Maxima of the double slit at $\sin\theta=n\lambda/d$",),
            goodman,
            "Classical waves",
            {},
            False,
        ),
        T(
            "diffraction",
            lab,
            "Diffraction by slits",
            "Light through one or more slits, with exact path lengths and in the far-field approximation.",
            _diffraction,
            (
                Param("slits", 2, "1", "Number of slits", "N", 1, 12, 1),
                Param("wavelength", 550.0, "m", "Wavelength (nm)", r"\lambda", 200, 2000, 10),
                Param("width", 40.0, "m", "Slit width (micrometres)", "a", 2, 2000, 1),
                Param("separation", 160.0, "m", "Slit spacing (micrometres)", "d", 4, 4000, 1),
                Param("distance", 1.0, "m", "Screen distance (m)", "z", 0.005, 100, 0.1),
            ),
            optics.EQUATIONS,
            "Every point of a slit sends out a wavelet; the screen adds them with their phases. If the screen is far away, the phase is linear in the position and the integral becomes a Fourier transform.",
            optics.ASSUMPTIONS,
            ("Far away: Fraunhofer pattern", "Close by: geometric shadow with fringes"),
            goodman,
            "Scalar wave optics",
            {
                "Double slit": {"params": {"slits": 2}},
                "Single slit": {"params": {"slits": 1}},
                "Grating": {"params": {"slits": 8}},
                "Near field": {"params": {"slits": 1, "width": 1000.0, "distance": 0.1}},
            },
        ),
        T(
            "coupled-strings",
            lab,
            "Coupled wave equations",
            "Two strings joined by an elastic layer trade their energy back and forth.",
            _coupled,
            (
                Param("kappa", 20.0, "1/s^2", "Coupling", r"\kappa", 0, 2000, 5),
                Param(
                    "shape", "mode", "1", "Initial shape", choices=(("mode", "Standing mode"), ("gaussian", "Pulse"))
                ),
                Param("mode", 1, "1", "Mode number", "n", 1, 8, 1, when={"shape": ("mode",)}),
                Param("t_end", 6.0, "s", "Duration", "", 0.5, 40, 0.5),
                Param("nx", 301, "1", "Grid points", "", 41, 1001, 20),
            ),
            waves.EQUATIONS_COUPLED,
            "Sum and difference of the two displacements obey separate equations. The sum moves as a free string, the difference is stiffer. Beating between them moves the energy.",
            waves.ASSUMPTIONS_COUPLED,
            (
                r"$\kappa=0$: independent strings",
                r"Weak coupling: the energy moves over completely after $\pi/(\omega_--\omega_+)$",
            ),
            french,
            "Classical waves",
        ),
        T(
            "maxwell",
            lab,
            "Maxwell's equations in one dimension",
            "Coupled electric and magnetic waves crossing a glass slab, by the finite-difference time-domain method.",
            _maxwell,
            (
                Param("index", 1.5, "1", "Refractive index", "n", 1.0, 4.0, 0.1),
                Param("thickness", 1000.0, "m", "Slab thickness (nm)", "d", 50, 2500, 50),
                Param("wavelength", 600.0, "m", "Centre wavelength (nm)", r"\lambda", 400, 1500, 10),
                Param("nx", 1201, "1", "Grid points", "", 401, 3001, 100),
            ),
            waves.EQUATIONS_FDTD,
            "Faraday's and Ampère's laws are staggered in space and time, so each field is advanced with centred differences of the other.",
            waves.ASSUMPTIONS_FDTD,
            ("Slab a whole number of half waves thick: no reflection",),
            griffiths,
            "Classical electrodynamics",
        ),
    ]
