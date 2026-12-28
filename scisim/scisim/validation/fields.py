"""Electromagnetism, wave and optics checks."""

import numpy as np
from scipy.special import hankel1

from ..constants import eps0, mu0
from ..em import electrostatics as es
from ..em import magnetostatics as ms
from ..em import optics, potentials, waves
from ..solvers.fd import PoissonProblem2D
from ..solvers.fem import FEM2D, rectangle_mesh
from .registry import check

LAB = "electromagnetism"


@check(LAB, "Charge distributions", "analytic", "On-axis field of a ring, a disk and a line", 1e-10)
def charged_shapes():
    z = 0.03
    got = [
        es.ring(1e-9, 0.05).field([0, 0, z])[2],
        es.disk(1e-9, 0.05).field([0, 0, z])[2],
        es.line(1e-9, 0.1).field([0, z, 0])[1],
    ]
    return np.array(got) / [
        es.ring_axis_field(1e-9, 0.05, z),
        es.disk_axis_field(1e-9, 0.05, z),
        es.line_bisector_field(1e-9, 0.1, z),
    ], np.ones(3)


@check(LAB, "Charge distributions", "conservation", "Gauss's law: flux equals enclosed charge over eps0", 1e-10)
def gauss_law():
    q = es.quadrupole(1e-9, 0.1) + es.point(3e-9, [0.01, 0.02, 0.0])
    return es.flux_through_sphere(q, [0, 0, 0], 0.2, 60) * eps0, 3e-9


@check(LAB, "Charge distributions", "limit", "Far from a dipole the potential is k p cos(theta)/r^2", 1e-4)
def dipole_far():
    d = es.dipole(1e-9, 0.01)
    r, a = 1.0, 0.6
    return float(d.potential([r * np.cos(a), r * np.sin(a), 0])), es.k_e * 1e-11 * np.cos(a) / r**2


@check(LAB, "Charge distributions", "cross-check", "E equals minus the numerical gradient of the potential", 1e-7)
def field_from_potential():
    q, p, h = es.quadrupole(1e-9, 0.1), np.array([0.11, 0.04, 0.02]), 1e-5
    grad = [(q.potential(p + h * e) - q.potential(p - h * e)) / (2 * h) for e in np.eye(3)]
    return -np.array(grad), q.field(p)


@check(LAB, "Potentials", "analytic", "Box with one side at V against its Fourier series", 1e-3)
def box_series():
    p, phi, _, _ = potentials.conductor_box("top", nx=81, ny=81, V=1.0, size=1.0)
    return phi[10:-10, 10:-10], potentials.square_series(p.X, p.Y)[10:-10, 10:-10]


@check(LAB, "Potentials", "analytic", "Capacitance of a coaxial line by finite elements", 1e-3)
def coax():
    return potentials.coaxial_capacitance(1e-3, 4e-3, 32, 128)


@check(LAB, "Potentials", "cross-check", "Finite differences and finite elements agree on a charged box", 2e-3)
def fd_vs_fem():
    f = lambda x, y: 100 * np.exp(-40 * ((x - 0.4) ** 2 + (y - 0.55) ** 2))  # noqa: E731
    n = 48
    g = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    a = PoissonProblem2D(n + 1, n + 1, source=f(X, Y)).solve()
    b = FEM2D(rectangle_mesh(n, n)).solve(f, {k: 0.0 for k in ("left", "right", "top", "bottom")}).reshape(n + 1, n + 1)
    return a, b


@check(LAB, "Magnetic fields", "analytic", "Finite wire, loop on its axis, Helmholtz pair and solenoid", 1e-6)
def coils():
    lp = ms.loop(0.05, n=400)
    got = [
        np.linalg.norm(ms.polyline_field(ms.straight_wire(2.0, "y"), 10, [0.05, 0, 0])),
        ms.polyline_field(lp, 10, [0, 0, 0.03])[2],
        ms.coils_field([ms.loop(0.05, -0.025), ms.loop(0.05, 0.025)], 10, [0, 0, 0])[2],
        ms.coils_field(ms.solenoid(0.02, 0.4, 400), 1.0, [0, 0, 0.05])[2],
    ]
    ref = [
        ms.wire_field(10, 0.05, 2.0),
        ms.loop_axis_field(10, 0.05, 0.03),
        ms.helmholtz_centre_field(10, 0.05),
        ms.solenoid_axis_field(1.0, 0.02, 0.4, 400, 0.05),
    ]
    return np.array(got) / ref, np.ones(4)


@check(LAB, "Magnetic fields", "analytic", "Loop off its axis against complete elliptic integrals", 1e-6)
def loop_off_axis():
    B = ms.polyline_field(ms.loop(0.05, n=400), 10, [0.03, 0, 0.02])
    return B[[0, 2]], ms.loop_field_exact(10, 0.05, 0.03, 0.02)


@check(LAB, "Magnetic fields", "conservation", "Ampere's law round a wire and round empty space", 1e-9, absolute=True)
def ampere():
    lp = ms.loop(0.05, n=400)
    return [
        ms.circulation([lp], 10, [0.05, 0, 0], 0.02) / (mu0 * 10),
        ms.circulation([lp], 10, [0, 0, 0], 0.02) / (mu0 * 10),
    ], [1.0, 0.0]


@check(
    LAB,
    "Waves in one dimension",
    "analytic",
    "Pulse with fixed, mixed and free ends against d'Alembert's solution",
    1e-3,
    absolute=True,
)
def string_dalembert():
    f = lambda s: np.exp(-(((s - 0.25) / 0.05) ** 2) / 2)  # noqa: E731
    worst = 0.0
    for bc in (("fixed", "fixed"), ("fixed", "free"), ("free", "free")):
        w = waves.wave1d(nx=801, t_end=3.3, left=bc[0], right=bc[1])
        worst = max(worst, float(np.max(np.abs(w.u[-1] - waves.dalembert(w.x, w.t[-1], 1.0, 1.0, f, *bc)))))
    return worst, 0.0


@check(LAB, "Waves in one dimension", "conservation", "Discrete energy with fixed, free and periodic ends", 1e-12)
def string_energy():
    runs = [
        waves.wave1d(nx=301, t_end=5, left=a, right=b)
        for a, b in (("fixed", "fixed"), ("free", "fixed"), ("periodic", "periodic"))
    ]
    return max(float(np.ptp(r.energy) / r.energy[0]) for r in runs), 0.0


@check(
    LAB, "Waves in one dimension", "analytic", "Standing-wave frequency obeys the scheme's dispersion relation", 1e-6
)
def standing_wave():
    n, nx = 3, 101
    w = waves.wave1d(nx=nx, t_end=20, shape="mode", mode=n, frames=10**6)
    a = w.u[:, np.argmax(np.abs(w.u[0]))]
    up = np.nonzero((a[:-1] < 0) & (a[1:] >= 0))[0]
    cross = w.t[up] - a[up] * w.dt / (a[up + 1] - a[up])
    f = (len(cross) - 1) / (cross[-1] - cross[0])
    return f, waves.numerical_mode_frequency(1.0, 1.0, n, nx, w.dt)


@check(
    LAB,
    "Waves in one dimension",
    "limit",
    "An absorbing end reflects less than 0.1 % of the amplitude",
    1e-3,
    absolute=True,
)
def absorbing_end():
    return float(np.max(np.abs(waves.wave1d(left="absorbing", right="absorbing", nx=401, t_end=2.0).u[-1]))), 0.0


@check(
    LAB, "Waves in one dimension", "analytic", "Reflection and transmission where the speed halves", 2e-3, absolute=True
)
def interface():
    w = waves.wave1d(nx=2001, t_end=0.7, direction=1, width=0.03, c_right=0.5, left="absorbing", right="absorbing")
    u = w.u[-1]
    return [u[w.x < 0.5].min(), u[w.x > 0.5].max()], waves.interface_coefficients(1.0, 0.5)


@check(
    LAB,
    "Coupled waves",
    "analytic",
    "Energy exchange between two strings against the normal-mode solution",
    1e-3,
    absolute=True,
)
def coupled_waves():
    w = waves.coupled_strings(nx=401, t_end=6)
    return np.max(np.abs(w.u[-1] - waves.coupled_mode_exact(w.x, w.t[-1], 1, 1, 20.0))), 0.0


@check(LAB, "Coupled waves", "conservation", "Total energy of the coupled strings", 1e-12)
def coupled_energy():
    e = waves.coupled_strings().energy
    return np.ptp(e) / e[0], 0.0


@check(
    LAB, "Maxwell equations, 1D", "analytic", "Slab reflectance against the Fabry-Perot formula", 3e-3, absolute=True
)
def fdtd_slab():
    lam, R, _ = waves.slab_spectrum(waves.fdtd1d())
    return R, waves.slab_exact(lam, 1.5, 1e-6)[0]


@check(
    LAB, "Maxwell equations, 1D", "conservation", "Reflected plus transmitted energy equals the incident energy", 2e-3
)
def fdtd_energy():
    _, R, T = waves.slab_spectrum(waves.fdtd1d())
    return R + T, np.ones_like(R)


@check(LAB, "Waves in two dimensions", "analytic", "Amplitude round a point source follows the Hankel function", 0.05)
def point_source():
    lam = 0.012
    r = waves.wave2d(scene="point", wavelength=lam, per_wavelength=16, Lx=0.16, Ly=0.16)
    i0, j0 = int(0.5 * len(r["x"])), len(r["y"]) // 2
    k = np.arange(16, int(0.5 * len(r["x"])) - r["sponge"] - 2, 3)  # up to the damping layer
    dist = k * r["h"]
    amp = np.sqrt(r["intensity"][i0 + k, j0] / 1.0)
    # source of unit strength: |u| = |H0(kr)|/4
    return amp, np.abs(hankel1(0, 2 * np.pi * dist / lam)) / 4


@check(
    LAB,
    "Waves in two dimensions",
    "cross-check",
    "Double-slit maxima sit where Huygens' construction puts them (degrees)",
    0.8,
    absolute=True,
)
def double_slit():
    lam, d, a = 0.008, 0.032, 0.004
    r = waves.wave2d(
        scene="double-slit", wavelength=lam, separation=d, slit=a, Lx=0.2, Ly=0.28, per_wavelength=14, barrier=0.2
    )
    xs = r["x"][r["barrier_index"]]
    col = int(np.argmin(np.abs(r["x"] - (xs + 0.12))))
    dist = r["x"][col] - xs
    y, I = r["y"], r["intensity"][col]
    ref = optics.huygens(y, dist, lam, a, d, 2)
    ang = np.degrees(np.arctan2(y, dist))
    inside = np.abs(ang) < 32

    def peaks(v):
        i = (
            np.nonzero((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]) & inside[1:-1] & (v[1:-1] > 0.15 * v[inside].max()))[0]
            + 1
        )
        s = 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1])
        return ang[i] + s * (ang[1] - ang[0])

    p, q = peaks(I), peaks(ref)
    if len(p) != len(q):
        raise ValueError(f"{len(p)} maxima in the simulation, {len(q)} in Huygens' sum")
    return p, q


@check(LAB, "Diffraction", "limit", "Huygens sum tends to the Fraunhofer formula far away", 1e-3, absolute=True)
def far_field():
    th = np.linspace(-0.05, 0.05, 1201)
    y = optics.huygens(100 * np.tan(th), 100.0, 5e-7, 2e-5, 1e-4, 2)
    return y / y.max(), optics.fraunhofer(th, 5e-7, 2e-5, 1e-4, 2)


@check(LAB, "Diffraction", "analytic", "Near-field slit pattern against Fresnel integrals", 1e-4, absolute=True)
def near_field():
    y = np.linspace(-3e-3, 3e-3, 601)
    return optics.huygens(y, 1.0, 5e-7, 2e-3), optics.single_slit_fresnel(y, 1.0, 5e-7, 2e-3)


@check(LAB, "Diffraction", "analytic", "Intensity at a straight shadow edge is one quarter", 1e-12)
def shadow_edge():
    return float(optics.straight_edge(0.0, 1.0, 5e-7)), 0.25


@check(
    LAB,
    "Diffraction",
    "cross-check",
    "Angular-spectrum field behind a rectangular opening against Fresnel integrals",
    0.03,
    absolute=True,
)
def angular_spectrum():
    n, h, lam, z, a, b = 512, 4e-6, 5e-7, 0.05, 4e-4, 8e-4
    x = (np.arange(n) - n // 2) * h

    def window(width):  # edge cells count half
        return np.where(np.isclose(np.abs(x), width / 2), 0.5, np.abs(x) < width / 2)

    U = optics.angular_spectrum(np.outer(window(a), window(b)).astype(complex), h, lam, z)
    mid = slice(n // 2 - 90, n // 2 + 90)
    expected = optics.single_slit_fresnel(x[mid], z, lam, a) * optics.single_slit_fresnel(0.0, z, lam, b)
    return np.abs(U[mid, n // 2]) ** 2, expected


@check(LAB, "Diffraction", "analytic", "First dark ring of a circular aperture at 1.2197 lambda/D", 1e-4)
def airy_ring():
    th = np.linspace(1.0, 1.4, 400001) * 1e-3
    return th[np.argmin(optics.airy(th, 1e-3, 1.0))], 1.2196699e-3


@check(LAB, "Potentials", "limit", "Between wide, close plates the field tends to V/d", 1e-3)
def plate_field():
    p, _, _, Ey = potentials.conductor_box("plates", nx=121, ny=121, V=100.0, size=0.1, gap=0.1)
    distance = 2 * round(0.1 * 121 / 2) * p.hy
    return abs(Ey[60, 60]), 100.0 / distance


@check(LAB, "Magnetic fields", "limit", "Far from a loop the field is that of a dipole, mu0 I a^2 / (2 z^3)", 2e-4)
def loop_far():
    a, z = 0.05, 5.0
    return ms.polyline_field(ms.loop(a, n=400), 10, [0, 0, z])[2], mu0 * 10 * a**2 / (2 * z**3)


@check(LAB, "Coupled waves", "limit", "Without coupling the second string stays at rest", 1e-3, absolute=True)
def uncoupled_strings():
    w = waves.coupled_strings(kappa=0.0, nx=401, t_end=3.3)
    first = np.cos(np.pi * w.t[-1]) * np.sin(np.pi * w.x)
    return np.stack([w.u[-1, 0], w.u[-1, 1]]), np.stack([first, np.zeros_like(first)])


@check(LAB, "Maxwell equations, 1D", "limit", "A slab of index 1 lets everything pass", 1e-3, absolute=True)
def empty_slab():
    _, R, T = waves.slab_spectrum(waves.fdtd1d(n_slab=1.0))
    return np.stack([R, T]), np.stack([np.zeros_like(R), np.ones_like(T)])
