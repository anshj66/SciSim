"""Quantum mechanics checks."""

import numpy as np

from ..quantum import dynamics, potentials, stationary, tunnelling
from .registry import check

LAB = "quantum"
METHODS = ("fd2", "fd4", "fem", "numerov")


@check(LAB, "Infinite square well", "analytic", "First five energies with all four methods", 2e-4)
def infinite_well():
    ref = potentials.infinite_well_energies(5)
    return np.array(
        [stationary.solve_tise(potentials.infinite_well, 0, 1, 401, 5, m).E / ref for m in METHODS]
    ), np.ones((4, 5))


@check(LAB, "Finite well", "analytic", "Bound-state energies against the matching conditions", 3e-4)
def finite_well():
    ref = potentials.finite_well_energies(20.0, 2.0)[:4]
    return np.array(
        [stationary.solve_tise(potentials.finite_well, -6, 6, 1201, 4, m).E / ref for m in METHODS]
    ), np.ones((4, 4))


@check(LAB, "Finite well", "limit", "A very deep well approaches the infinite well", 0.02)
def deep_well():
    return potentials.finite_well_energies(1e5, 1.0)[:3], potentials.infinite_well_energies(3)


@check(LAB, "Harmonic oscillator", "analytic", "First six energies (n + 1/2) hbar omega, fourth-order methods", 1e-6)
def oscillator():
    ref = potentials.harmonic_energies(6)
    return np.array(
        [stationary.solve_tise(potentials.harmonic, -10, 10, 801, 6, m).E / ref for m in ("fd4", "numerov")]
    ), np.ones((2, 6))


@check(LAB, "Harmonic oscillator", "analytic", "Uncertainty product (n + 1/2) hbar", 1e-5)
def oscillator_uncertainty():
    return stationary.solve_tise(potentials.harmonic, -10, 10, 801, 5, "fd4").uncertainty(), np.arange(5) + 0.5


@check(LAB, "Morse potential", "analytic", "Anharmonic energies against the closed form", 1e-6)
def morse():
    return stationary.solve_tise(potentials.morse, -3, 25, 1401, 5, "fd4").E, potentials.morse_energies()[:5]


@check(LAB, "Eigenstates", "conservation", "Normalised and mutually orthogonal in a double well", 1e-9, absolute=True)
def orthonormal():
    s = stationary.solve_tise(potentials.double_well, -6, 6, 801, 6, "fd4")
    return s.overlaps(), np.eye(6)


@check(
    LAB,
    "Eigenstates",
    "cross-check",
    "Finite-element energies lie above the exact ones (variational principle)",
    0.0,
    absolute=True,
)
def variational():
    s = stationary.solve_tise(potentials.harmonic, -9, 9, 201, 6, "fem")
    return float(np.sum(s.E < potentials.harmonic_energies(6))), 0.0


@check(LAB, "Wave packet", "analytic", "Free spreading packet with the split-step method", 1e-10, absolute=True)
def free_packet():
    x = np.linspace(-40, 40, 1024, endpoint=False)
    e = dynamics.evolve(dynamics.gaussian_packet(x, -10, 2.0, 1.5), 0 * x, x, 0.01, 8.0)
    return np.abs(e.psi[-1] - dynamics.free_packet_exact(x, 8.0, -10, 2.0, 1.5)).max(), 0.0


@check(LAB, "Wave packet", "analytic", "Displaced ground state keeps its shape in a harmonic well", 1e-5, absolute=True)
def coherent():
    x = np.linspace(-12, 12, 512, endpoint=False)
    e = dynamics.evolve(dynamics.gaussian_packet(x, 3, 0, np.sqrt(0.5)), potentials.harmonic(x), x, 0.005, 4.0)
    return e.density[-1], dynamics.coherent_state_density(x, 4.0, 3, 1.0)


@check(LAB, "Wave packet", "conservation", "Norm and energy with both propagators over 2000 steps", 1e-4)
def unitary():
    x = np.linspace(-20, 20, 512, endpoint=False)
    psi = dynamics.gaussian_packet(x, -6, 2.0, 1.0)
    out = []
    for m in dynamics.METHODS:
        e = dynamics.evolve(psi, potentials.barrier(x, 3.0, 1.0), x, 0.0025, 5.0, method=m)
        out += [np.max(np.abs(e.norm - 1)), np.ptp(e.energy) / e.energy[0]]
    return np.max(out), 0.0


def _barrier_drift(share):
    x = np.linspace(-40, 40, 1024, endpoint=False)
    e = dynamics.evolve(
        dynamics.gaussian_packet(x, -12, 2.8, 1.8),
        potentials.barrier(x, 5.0, 0.8),
        x,
        share * dynamics.resonance_step(x[1] - x[0]),
        9.0,
    )
    return np.abs(e.energy / e.energy[0] - 1).max()


@check(
    LAB,
    "Wave packet",
    "conservation",
    "Split-step keeps the energy at a sharp barrier while the step is below the resonance limit",
    1e-4,
    absolute=True,
)
def below_resonance():
    return _barrier_drift(0.9), 0.0


@check(
    LAB,
    "Wave packet",
    "limit",
    "Above the limit the same run gains energy, as the theory predicts (drift above 1 %)",
    0.5,
    absolute=True,
)
def above_resonance():
    return float(_barrier_drift(1.1) > 0.01), 1.0


@check(
    LAB,
    "Wave packet",
    "cross-check",
    "Split-step and Crank-Nicolson agree on scattering from a barrier",
    0.01,
    absolute=True,
)
def propagators_agree():
    x = np.linspace(-30, 30, 3000, endpoint=False)
    psi, V = dynamics.gaussian_packet(x, -10, 2.0, 1.5), 3.0 * np.exp(-(x**2))
    a, b = (dynamics.evolve(psi, V, x, 0.002, 6.0, method=m, frames=1).density[-1] for m in dynamics.METHODS)
    return np.max(np.abs(a - b)), 0.0


@check(LAB, "Wave packet", "conservation", "Ehrenfest: d<x>/dt equals <p>/m", 2e-3, absolute=True)
def ehrenfest():
    x = np.linspace(-15, 15, 512, endpoint=False)
    e = dynamics.evolve(dynamics.gaussian_packet(x, 2, 1.0, 0.8), 0.1 * x**4, x, 0.001, 2.0, frames=400)
    return np.gradient(e.position, e.t, edge_order=2)[2:-2], e.momentum[2:-2]


@check(LAB, "Tunnelling", "analytic", "Transfer matrix against the rectangular-barrier formula", 1e-10)
def barrier_formula():
    E = np.linspace(0.05, 20, 200)
    return tunnelling.transfer_matrix(E, [6.0], [1.3])[0], tunnelling.rectangular(E, 6.0, 1.3)


@check(LAB, "Tunnelling", "conservation", "Transmission plus reflection equals one for a double barrier", 1e-9)
def flux():
    T, R = tunnelling.transfer_matrix(np.linspace(0.1, 15, 200), [8.0, 0.0, 8.0], [0.5, 2.0, 0.5])
    return T + R, np.ones_like(T)


@check(
    LAB, "Tunnelling", "analytic", "Perfect transmission above a barrier when a whole number of half waves fits", 1e-12
)
def resonance():
    n = np.array([1, 2, 3])
    return tunnelling.rectangular(6.0 + (n * np.pi) ** 2 / 2, 6.0, 1.0), np.ones(3)


@check(LAB, "Tunnelling", "limit", "WKB exponent for a thick barrier: ln T(WKB)/ln T(exact) tends to 1", 0.02)
def wkb_limit():
    x = np.linspace(-8, 8, 4001)
    V = 10 * np.exp(-((x / 3) ** 2))
    exact = tunnelling.transfer_matrix(
        [2.0], *tunnelling.layers(lambda s: 10 * np.exp(-((s / 3) ** 2)), -10, 10, 4000)
    )[0][0]
    return np.log(tunnelling.wkb([2.0], V, x)[0]) / np.log(exact), 1.0


@check(LAB, "Tunnelling", "cross-check", "Packet simulation against the spectrum-averaged plane-wave result", 0.01)
def packet_transmission():
    _, t, _ = tunnelling.simulate_packet(k0=3.0, sigma=2.0, V0=6.0, a=1.0, frames=2)
    return t, tunnelling.packet_average(lambda E: tunnelling.rectangular(E, 6.0, 1.0), 3.0, 2.0)


@check(LAB, "Infinite square well", "limit", "High states fill the well evenly: <x^2> tends to L^2/3", 2e-4)
def well_high_state():
    s = stationary.solve_tise(potentials.infinite_well, 0, 1, 2001, 40, "fd2")
    return float((s.x**2 * s.density[-1]).sum() * s.dx), 1 / 3


@check(LAB, "Harmonic oscillator", "limit", "A weak term lambda x^4 lifts the ground level by 3 lambda/4", 1e-3)
def oscillator_perturbed():
    weak = 1e-4
    E = [
        stationary.solve_tise(lambda x, w=w: x**2 / 2 + w * x**4, -10, 10, 801, 1, "numerov").E[0] for w in (0.0, weak)
    ]
    return (E[1] - E[0]) / weak, 0.75


@check(LAB, "Morse potential", "limit", "In a wide, deep well the lowest levels become those of an oscillator", 2e-3)
def morse_harmonic():
    D, alpha = 5000.0, 0.1
    s = stationary.solve_tise(lambda x: potentials.morse(x, D, alpha), -1.5, 1.5, 1201, 2, "numerov")
    return s.E, alpha * np.sqrt(2 * D) * np.array([0.5, 1.5])


@check(
    LAB,
    "Eigenstates",
    "limit",
    "A higher wall between two wells closes the splitting of the lowest pair",
    1e-3,
    absolute=True,
)
def splitting():
    gap = [np.diff(stationary.solve_tise(lambda x, V=V: potentials.double_well(x, V, 2.0), -6, 6, 1201, 2, "fd4").E)[0] for V in (4.0, 40.0)]  # fmt: skip
    return gap[1] / gap[0], 0.0
