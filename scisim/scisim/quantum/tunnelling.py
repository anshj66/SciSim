"""Transmission through potential barriers: exact, transfer matrix, WKB and wave packets."""

from __future__ import annotations

import numpy as np

from . import dynamics, potentials

EQUATIONS = (
    r"T(E)=\left[1+\frac{V_0^2\sinh^2\kappa a}{4E(V_0-E)}\right]^{-1},\qquad \kappa=\frac{\sqrt{2m(V_0-E)}}{\hbar}",
    r"T_{\rm WKB}=\exp\!\left(-2\int\kappa(x)\,dx\right)",
    r"T_{\rm packet}=\int|\tilde\psi_0(k)|^2\,T(E_k)\,dk",
)
ASSUMPTIONS = (
    "Plane-wave formula: the same potential (zero) on both sides of the barrier",
    "WKB: thick, smooth barriers with transmission much smaller than 1",
    "Packet simulation: periodic grid with absorbing edges",
)


def rectangular(E, V0, a, hbar=1.0, m=1.0):
    """Exact transmission probability of a rectangular barrier (or well, for V0 < 0)."""
    E = np.asarray(E, dtype=float)
    q2 = 2 * m * (V0 - E) / hbar**2 * a * a
    # sinh^2(q)/q^2 continued through zero to sin^2 for E > V0
    root = np.sqrt(np.abs(q2))
    with np.errstate(over="ignore"):
        shape = np.where(
            q2 > 1e-12,
            (np.sinh(np.minimum(root, 350)) / np.maximum(root, 1e-300)) ** 2,
            np.where(q2 < -1e-12, (np.sin(root) / np.maximum(root, 1e-300)) ** 2, 1.0),
        )
        return 1 / (1 + V0**2 * (2 * m * a * a / hbar**2) * shape / (4 * E))


def transfer_matrix(E, values, widths, left=0.0, right=0.0, hbar=1.0, m=1.0):
    """Transmission and reflection of a stack of constant-potential layers.

    ``values[i]`` is the potential of layer i and ``widths[i]`` its thickness; ``left`` and
    ``right`` are the potentials outside. Each layer carries the wave and its derivative
    across exactly, so a rectangular barrier needs a single layer. Returns ``(T, R)``.
    """
    E = np.atleast_1d(np.asarray(E, dtype=float))
    M = np.zeros((len(E), 2, 2), dtype=complex)
    M[:, 0, 0] = M[:, 1, 1] = 1
    log_scale = np.zeros(len(E))
    for v, w in zip(np.atleast_1d(values), np.atleast_1d(widths)):
        k = np.sqrt((2 * m * (E - v) + 0j) / hbar**2)
        k = np.where(np.abs(k) < 1e-9, 1e-9, k)
        c, s = np.cos(k * w), np.sin(k * w)
        P = np.empty_like(M)
        P[:, 0, 0], P[:, 0, 1], P[:, 1, 0], P[:, 1, 1] = c, s / k, -k * s, c
        M = P @ M
        size = np.maximum(np.max(np.abs(M), axis=(1, 2)), 1e-300)
        M /= size[:, None, None]
        log_scale += np.log(size)
    kl, kr = np.sqrt(2 * m * (E - left) + 0j) / hbar, np.sqrt(2 * m * (E - right) + 0j) / hbar
    a, b, c, d = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    denominator = kl * d + kr * a + 1j * (c - kl * kr * b)
    amplitude = 2 * kl / denominator
    r = (kl * d - kr * a - 1j * (c + kl * kr * b)) / denominator
    flux = np.real(kr) / np.maximum(np.real(kl), 1e-300)
    T = np.where(E > right, flux * np.abs(amplitude) ** 2 * np.exp(-2 * log_scale), 0.0)
    return T, np.abs(r) ** 2


def layers(potential, x_min, x_max, n=400):
    """Slice a smooth potential into ``n`` layers for :func:`transfer_matrix`."""
    edges = np.linspace(x_min, x_max, n + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    return np.asarray(potential(mid), dtype=float), np.diff(edges)


def wkb(E, V, x, hbar=1.0, m=1.0):
    """Semiclassical transmission; equals 1 above the barrier."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    kappa = np.sqrt(np.maximum(2 * m * (V[None, :] - E[:, None]), 0)) / hbar
    dx = np.diff(x)
    return np.exp(-2 * (0.5 * (kappa[:, 1:] + kappa[:, :-1]) * dx).sum(axis=1))


def packet_average(transmission, k0, sigma, hbar=1.0, m=1.0, n=4001):
    """Transmission of a Gaussian packet from the plane-wave result: average over its spectrum."""
    dk = 1 / (2 * sigma)
    k = np.linspace(max(k0 - 8 * dk, 1e-6), k0 + 8 * dk, n)
    weight = np.exp(-((k - k0) ** 2) / (2 * dk**2))
    return float((weight * transmission(hbar**2 * k**2 / (2 * m))).sum() / weight.sum())


def simulate_packet(
    k0=3.0,
    sigma=2.0,
    V0=6.0,
    a=1.0,
    *,
    potential=None,
    half_width=80.0,
    n=4096,
    dt=None,
    method="split-step",
    x0=None,
    frames=200,
    hbar=1.0,
    m=1.0,
    progress=None,
):
    """Send a packet at a barrier centred at x = 0 and measure what gets through.

    Without ``dt`` the step stays below the resonance limit of the split-step method.
    Returns ``(evolution, transmitted, reflected)`` where the probabilities are taken when
    both parts have separated from the barrier.
    """
    x = np.linspace(-half_width, half_width, n, endpoint=False)
    x0 = -(6 * sigma + a) if x0 is None else x0
    dt = min(0.01, 0.9 * dynamics.resonance_step(x[1] - x[0], m, hbar)) if dt is None else dt
    V = potentials.barrier(x, V0, a) if potential is None else potential(x)
    v = hbar * k0 / m
    t_end = (abs(x0) + 0.45 * half_width) / v
    evo = dynamics.evolve(
        dynamics.gaussian_packet(x, x0, k0, sigma),
        V,
        x,
        dt,
        t_end,
        method=method,
        frames=frames,
        hbar=hbar,
        m=m,
        progress=progress,
    )
    # split the barrier region down the middle: what is left inside is negligible at the end
    return evo, float(evo.probability(0.0)[-1]), float(evo.probability(high=0.0)[-1])
