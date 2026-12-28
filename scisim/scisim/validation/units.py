"""The same calculation in other units must describe the same physics.

The dynamical systems are checked for consistent units in ``engine.py``, by calling their equations
with numbers that carry units. The models here are functions of several quantities instead. Each is
computed twice, the second time with length, time, mass, charge and voltage rescaled by unrelated
factors. The results must differ by exactly the factor that their own units demand.
"""

import numpy as np

from ..em import electrostatics, magnetostatics, optics, potentials, waves
from ..ml import surrogate, sysid
from ..quantum import dynamics, stationary, tunnelling
from ..quantum import potentials as wells
from ..relativity import astro, newtonian
from .registry import check

LENGTH, TIME, MASS, CHARGE, VOLT = 7.3, 0.41, 2.9, 5.7, 3.1
SPEED, ENERGY, ACTION = LENGTH / TIME, MASS * LENGTH**2 / TIME**2, MASS * LENGTH**2 / TIME

EM, QM, GR, ML = "electromagnetism", "quantum", "relativity", "machine learning"


@check(EM, "Charge distributions", "dimensions", "Field changes as Q/L^2 and potential as Q/L", 1e-12)
def charge_units():
    p = np.array([0.11, 0.04, 0.02])
    a, b = electrostatics.quadrupole(1e-9, 0.1), electrostatics.quadrupole(CHARGE * 1e-9, LENGTH * 0.1)
    return (
        [*(b.field(LENGTH * p) / a.field(p)), float(b.potential(LENGTH * p) / a.potential(p))],
        [CHARGE / LENGTH**2] * 3 + [CHARGE / LENGTH],
    )


@check(EM, "Potentials", "dimensions", "Potential changes as V and field as V/L, with charge in the box", 1e-9)
def conductor_units():
    box = dict(shape="edge", nx=61, ny=61)
    _, phi, Ex, _ = potentials.conductor_box(V=100.0, size=0.1, charge=1e-9, **box)
    _, phi2, Ex2, _ = potentials.conductor_box(V=VOLT * 100.0, size=LENGTH * 0.1, charge=VOLT * 1e-9, **box)
    return np.stack([phi2 / VOLT, Ex2 * LENGTH / VOLT * 0.01]), np.stack([phi, Ex * 0.01])


@check(EM, "Magnetic fields", "dimensions", "Field changes as I/L", 1e-12)
def coil_units():
    p, current = np.array([0.03, 0, 0.02]), CHARGE / TIME
    a = magnetostatics.polyline_field(magnetostatics.loop(0.05), 10, p)
    b = magnetostatics.polyline_field(magnetostatics.loop(LENGTH * 0.05), current * 10, LENGTH * p)
    return b[[0, 2]] / a[[0, 2]], [current / LENGTH] * 2


@check(EM, "Waves in one dimension", "dimensions", "Same motion of a damped string in other units", 1e-10)
def string_units():
    a = waves.wave1d(right="free", c_right=0.7, gamma=0.3, t_end=2.0)
    b = waves.wave1d(L=LENGTH, c=SPEED, right="free", c_right=0.7 * SPEED, gamma=0.3 / TIME, t_end=2.0 * TIME)
    return b.u[-1], a.u[-1]


@check(EM, "Coupled waves", "dimensions", "Same exchange of energy in other units", 1e-10)
def coupled_units():
    a = waves.coupled_strings(kappa=20.0, t_end=3.0)
    b = waves.coupled_strings(L=LENGTH, c=SPEED, kappa=20.0 / TIME**2, t_end=3.0 * TIME)
    return b.u[-1], a.u[-1]


@check(EM, "Maxwell equations, 1D", "dimensions", "A larger slab reflects the same at a longer wavelength", 1e-6)
def slab_units():
    lam, R, _ = waves.slab_spectrum(waves.fdtd1d())
    big = waves.fdtd1d(L=LENGTH * 6e-6, slab=(LENGTH * 3e-6, LENGTH * 4e-6), wavelength=LENGTH * 6e-7)
    lam2, R2, _ = waves.slab_spectrum(big)
    return np.stack([lam2 / LENGTH * 1e6, R2]), np.stack([lam * 1e6, R])


@check(EM, "Waves in two dimensions", "dimensions", "Same double-slit pattern in other units", 1e-9)
def ripple_units():
    def pattern(length, speed):
        sizes = dict(wavelength=0.012, separation=0.036, slit=0.006, Lx=0.1, Ly=0.1)
        r = waves.wave2d(scene="double-slit", c=speed, **{k: length * v for k, v in sizes.items()})
        return r["intensity"] / r["intensity"].max()

    return pattern(LENGTH, SPEED), pattern(1.0, 1.0)


@check(EM, "Diffraction", "dimensions", "Patterns depend only on ratios of lengths", 1e-9)
def optics_units():
    y = np.linspace(-6e-3, 6e-3, 41)

    def patterns(s):
        double = optics.huygens(s * y, s * 1.0, s * 5e-7, s * 1e-4, s * 4e-4, 2)
        slit = optics.single_slit_fresnel(s * y, s * 1.0, s * 5e-7, s * 2e-3)
        return np.stack([double / double.max(), slit, optics.straight_edge(s * y, s * 1.0, s * 5e-7)])

    return patterns(LENGTH), patterns(1.0)


@check(QM, "Eigenstates", "dimensions", "All methods: energies change as M L^2/T^2, wave functions as L^(-1/2)", 1e-6)
def level_units():
    V = lambda x: 0.5 * x**2 + 0.1 * x**4  # noqa: E731
    got, want = [], []
    for method in ("fd2", "fd4", "numerov", "fem"):
        a = stationary.solve_tise(V, -6, 6, n=401, states=4, method=method)
        b = stationary.solve_tise(
            lambda x: ENERGY * V(x / LENGTH),
            -6 * LENGTH,
            6 * LENGTH,
            n=401,
            states=4,
            method=method,
            hbar=ACTION,
            m=MASS,
        )
        got.append([*(b.E / ENERGY), *(np.abs(b.psi).max(axis=1) * np.sqrt(LENGTH))])
        want.append([*a.E, *np.abs(a.psi).max(axis=1)])
    return got, want


@check(QM, "Infinite square well", "dimensions", "Formula: energies change as hbar^2/(m L^2)", 1e-12)
def box_units():
    return wells.infinite_well_energies(3, LENGTH, ACTION, MASS) / ENERGY, wells.infinite_well_energies(3)


@check(QM, "Finite well", "dimensions", "Bound-state condition gives the same levels in other units", 1e-9)
def well_units():
    b = wells.finite_well_energies(20.0 * ENERGY, 2.0 * LENGTH, ACTION, MASS)
    return np.asarray(b) / ENERGY, wells.finite_well_energies(20.0, 2.0)


@check(QM, "Harmonic oscillator", "dimensions", "Potential and levels change as m omega^2 x^2 and hbar omega", 1e-12)
def oscillator_units():
    x, omega = np.linspace(-2, 2, 9), 1.3
    b = [
        *wells.harmonic(LENGTH * x, omega / TIME, MASS),
        *np.atleast_1d(wells.harmonic_energies(3, omega / TIME, ACTION)),
    ]
    return np.array(b) / ENERGY, [*wells.harmonic(x, omega), *np.atleast_1d(wells.harmonic_energies(3, omega))]


@check(QM, "Morse potential", "dimensions", "Same number of levels and same energies in other units", 1e-12)
def morse_units():
    b = wells.morse_energies(12.0 * ENERGY, 0.6 / LENGTH, ACTION, MASS)
    return np.asarray(b) / ENERGY, wells.morse_energies(12.0, 0.6)


@check(QM, "Wave packet", "dimensions", "Both methods: same motion over a barrier in other units", 1e-9)
def packet_units():
    x = np.linspace(-20, 20, 512, endpoint=False)
    psi, V = dynamics.gaussian_packet(x, -6, 2.0, 1.0), wells.barrier(x, 3.0, 1.0)
    got, want = [], []
    for method in ("split-step", "crank-nicolson"):
        a = dynamics.evolve(psi, V, x, 0.002, 2.0, method=method)
        b = dynamics.evolve(
            psi / np.sqrt(LENGTH),
            ENERGY * V,
            LENGTH * x,
            0.002 * TIME,
            2.0 * TIME,
            method=method,
            hbar=ACTION,
            m=MASS,
        )
        got.append(b.density[-1] * LENGTH)
        want.append(a.density[-1])
    return got, want


@check(QM, "Tunnelling", "dimensions", "Transmission is a pure number: closed form, transfer matrix and WKB", 1e-9)
def tunnel_units():
    E, x = 2.0, np.linspace(-0.6, 0.6, 241)

    def three(energy, length, hbar, m):
        T1 = tunnelling.rectangular(E * energy, 5.0 * energy, 1.2 * length, hbar, m)
        T2 = tunnelling.transfer_matrix(
            E * energy, np.array([5.0, 3.0]) * energy, np.array([0.5, 0.7]) * length, hbar=hbar, m=m
        )
        T3 = tunnelling.wkb(E * energy, np.full(x.size, 5.0 * energy), x * length, hbar, m)
        return np.array([float(np.ravel(T)[0]) for T in (T1, T2, T3)])

    return three(ENERGY, LENGTH, ACTION, MASS), three(1.0, 1.0, 1.0, 1.0)


@check(GR, "Orbital precession", "dimensions", "Advance per orbit depends only on GM/(c^2 a) and e", 1e-9)
def precession_units():
    a, e, GM = 5.79e10, 0.2056, astro.GM_sun
    return astro.perihelion_advance(LENGTH * a, e, LENGTH * GM), astro.perihelion_advance(a, e, GM)


@check(GR, "Photon trajectories", "dimensions", "Deflection depends only on GM/(c^2 b)", 1e-12)
def deflection_units():
    b, GM = astro.R_sun, astro.GM_sun
    return astro.solar_deflection(LENGTH * b, LENGTH * GM, order=2), astro.solar_deflection(b, GM, order=2)


@check(
    GR,
    "Gravitational lensing",
    "dimensions",
    "Einstein angle depends on ratios; image angles change with it, magnifications do not",
    1e-12,
)
def lens_units():
    GM, near, far = 1e12 * astro.GM_sun, 3e25, 6e25
    theta = astro.einstein_angle(GM, near, far)
    scaled = astro.einstein_angle(LENGTH * GM, LENGTH * near, LENGTH * far)
    images, larger = (np.ravel(astro.image_positions(s * 0.4 * theta, s * theta)) for s in (1.0, LENGTH))
    return [scaled / theta, *(larger / images)], [1.0, LENGTH, LENGTH, 1.0, 1.0]


@check(GR, "Time dilation", "dimensions", "Clock rates depend only on GM/(c^2 r)", 1e-14)
def clock_units():
    GM, r = 100 * astro.GM_sun, 2e6

    def rates(s):
        return [
            astro.static_rate(s * GM, s * r),
            astro.orbiting_rate(s * GM, s * r),
            astro.redshift(s * GM, s * r, s * 9 * r),
        ]

    return rates(LENGTH), rates(1.0)


@check(GR, "Escape and stability", "dimensions", "Newtonian speeds change as L/T, the orbital period as T", 1e-12)
def orbit_units():
    GM, r, GM2 = astro.GM_sun, 1.5e11, LENGTH**3 / TIME**2 * astro.GM_sun
    a, b = (
        np.array([newtonian.escape_velocity(g, s), newtonian.circular_velocity(g, s), newtonian.period(g, s)])
        for g, s in ((GM, r), (GM2, LENGTH * r))
    )
    return b / a, [SPEED, SPEED, TIME]


@check(ML, "System identification", "dimensions", "Discovered coefficients change as 1/T with the unit of time", 1e-9)
def sindy_units():
    t = np.linspace(0, 6, 1201)
    X = np.stack([np.exp(-0.1 * t) * np.cos(2 * t), -np.exp(-0.1 * t) * np.sin(2 * t)], axis=1)
    a = sysid.sindy(X, t[1], degree=1, threshold=0.05)
    b = sysid.sindy(X, TIME * t[1], degree=1, threshold=0.05 / TIME)
    return b.coefficients * TIME, a.coefficients


@check(ML, "Surrogate models", "dimensions", "Four times the length doubles the simulated period", 1e-8)
def period_units():
    P = np.array([[0.4, 0.5], [1.7, 1.2]])
    return surrogate.simulated_period(P * [1.0, 4.0]), 2 * np.asarray(surrogate.simulated_period(P))
