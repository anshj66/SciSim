r"""Time-dependent Schrödinger equation, :math:`i\hbar\,\partial_t\psi=H\psi`."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import lapack

EQUATIONS = (
    r"i\hbar\,\partial_t\psi=-\frac{\hbar^2}{2m}\partial_x^2\psi+V\psi",
    r"\psi^{n+1}=e^{-iV\Delta t/2\hbar}\,\mathcal F^{-1}e^{-i\hbar k^2\Delta t/2m}\,\mathcal F\,e^{-iV\Delta t/2\hbar}\,\psi^n",
    r"\left(1+\tfrac{i\Delta t}{2\hbar}H\right)\psi^{n+1}=\left(1-\tfrac{i\Delta t}{2\hbar}H\right)\psi^n",
    r"\Delta t<\frac{4mh^2}{\pi\hbar}\quad\text{(split-step, potentials with sharp edges)}",
)
ASSUMPTIONS = (
    "One non-relativistic particle in one dimension, time-independent potential",
    "Split-step: the domain is periodic, so the packet must stay away from the edges or be absorbed there",
    "Split-step: above the resonance step the kinetic phases of short waves pass a full turn, and a sharp edge in the potential feeds those waves",
    "Crank-Nicolson: hard walls at the edges",
    "Natural units with hbar = m = 1 unless stated",
)
METHODS = {
    "split-step": "Split-step Fourier (periodic, spectral in space)",
    "crank-nicolson": "Crank-Nicolson (hard walls, order 2 in space)",
}


def resonance_step(h, m=1.0, hbar=1.0) -> float:
    """Largest safe split-step size on a grid of spacing ``h`` when the potential has sharp edges.

    The method sees kinetic energies only modulo ``2 pi hbar / dt``. Once that is smaller than
    the largest kinetic energy on the grid, ``(hbar pi/h)^2 / 2m``, slow and very short waves
    become resonant. The short ones carry little probability but a lot of energy.
    """
    return 4 * m * h * h / (np.pi * hbar)


@dataclass
class Evolution:
    """Snapshots of a wavefunction and the observables along the run."""

    x: np.ndarray
    t: np.ndarray
    psi: np.ndarray  # (frames, nx), complex
    V: np.ndarray
    norm: np.ndarray
    energy: np.ndarray
    position: np.ndarray
    momentum: np.ndarray
    width: np.ndarray
    p_width: np.ndarray
    method: str
    dt: float
    steps: int
    absorbed: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def density(self):
        return np.abs(self.psi) ** 2

    def probability(self, low=-np.inf, high=np.inf) -> np.ndarray:
        """Probability of finding the particle in an interval, at every saved time."""
        inside = (self.x >= low) & (self.x < high)
        return self.density[:, inside].sum(axis=1) * (self.x[1] - self.x[0])


def gaussian_packet(x, x0=0.0, k0=0.0, sigma=1.0):
    """Normalised packet with position spread ``sigma`` and mean wavenumber ``k0``."""
    psi = (2 * np.pi * sigma**2) ** -0.25 * np.exp(-((x - x0) ** 2) / (4 * sigma**2) + 1j * k0 * (x - x0))
    return psi / np.sqrt((np.abs(psi) ** 2).sum() * (x[1] - x[0]))


def free_packet_exact(x, t, x0, k0, sigma, hbar=1.0, m=1.0):
    """Freely spreading Gaussian packet."""
    s = 1 + 1j * hbar * t / (2 * m * sigma**2)
    v = hbar * k0 / m
    return (
        (2 * np.pi * sigma**2) ** -0.25
        / np.sqrt(s)
        * np.exp(-((x - x0 - v * t) ** 2) / (4 * sigma**2 * s) + 1j * k0 * (x - x0) - 1j * hbar * k0**2 * t / (2 * m))
    )


def coherent_state_density(x, t, x0, omega, hbar=1.0, m=1.0):
    """Probability density of a displaced ground state in a harmonic well."""
    var = hbar / (2 * m * omega)
    return np.exp(-((x - x0 * np.cos(omega * t)) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)


def absorbing_mask(x, fraction=0.1, strength=6.0):
    """Damping rate that rises smoothly towards both edges of the grid."""
    L = x[-1] - x[0]
    depth = np.maximum(0, 1 - np.minimum(x - x[0], x[-1] - x) / (fraction * L))
    return strength * depth**2


def evolve(
    psi0, V, x, dt, t_end, *, method="split-step", hbar=1.0, m=1.0, frames=200, absorb=None, progress=None
) -> Evolution:
    """Propagate ``psi0`` to ``t_end``.

    Both methods are unitary: without an absorber the norm is constant to round-off for
    any step. For the split-step method with sharp-edged potentials keep ``dt`` below
    :func:`resonance_step`. ``absorb`` is an optional damping rate (see :func:`absorbing_mask`); the
    norm then decreases by the probability that left the grid.
    """
    x = np.asarray(x, dtype=float)
    h, n = x[1] - x[0], x.size
    V = np.broadcast_to(np.asarray(V(x) if callable(V) else V, dtype=float), x.shape)
    steps = max(1, int(np.ceil(t_end / dt - 1e-9)))
    dt = t_end / steps
    every = max(1, steps // frames)
    psi = np.array(psi0, dtype=complex)
    k = 2 * np.pi * np.fft.fftfreq(n, h)
    kinetic = hbar**2 * k**2 / (2 * m)
    damping = np.ones(n) if absorb is None else np.exp(-np.asarray(absorb) * dt)
    if method == "split-step":
        half = np.exp(-0.5j * V * dt / hbar)
        full = np.exp(-1j * kinetic * dt / hbar)

        def step(p):
            return half * np.fft.ifft(full * np.fft.fft(half * p))
    elif method == "crank-nicolson":
        psi[0] = psi[-1] = 0
        a = hbar**2 / (2 * m * h * h)
        z = 0.5j * dt / hbar
        diag, off = 1 + z * (2 * a + V[1:-1]), np.full(n - 3, -z * a, dtype=complex)
        dl, d, du, du2, piv, info = lapack.zgttrf(off, diag, off)
        if info != 0:
            raise np.linalg.LinAlgError("the Crank-Nicolson matrix is singular")

        def step(p):
            inner = p[1:-1]
            rhs = inner - z * ((2 * a + V[1:-1]) * inner - a * (p[2:] + p[:-2]))
            out = np.zeros(n, dtype=complex)
            out[1:-1], _ = lapack.zgttrs(dl, d, du, du2, piv, rhs)
            return out
    else:
        raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")

    record = {key: [] for key in ("t", "psi", "norm", "energy", "position", "momentum", "width", "p_width")}

    def save(t, p):
        rho = np.abs(p) ** 2
        norm = rho.sum() * h
        if method == "split-step":
            spec = np.abs(np.fft.fft(p)) ** 2
            total = spec.sum()
            ke, mom, mom2 = (
                (kinetic * spec).sum() / total,
                hbar * (k * spec).sum() / total,
                hbar**2 * (k * k * spec).sum() / total,
            )
        else:
            lap = np.zeros(n, dtype=complex)
            lap[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / h**2
            grad = np.zeros(n, dtype=complex)
            grad[1:-1] = (p[2:] - p[:-2]) / (2 * h)
            ke = float(np.real(-(hbar**2) / (2 * m) * (np.conj(p) * lap).sum() * h)) / norm
            mom = float(np.real(-1j * hbar * (np.conj(p) * grad).sum() * h)) / norm
            mom2 = 2 * m * ke
        mean = (x * rho).sum() * h / norm
        var = ((x - mean) ** 2 * rho).sum() * h / norm
        for key, value in (
            ("t", t),
            ("psi", p.copy()),
            ("norm", norm),
            ("energy", ke + (V * rho).sum() * h / norm),
            ("position", mean),
            ("momentum", mom),
            ("width", np.sqrt(var)),
            ("p_width", np.sqrt(max(mom2 - mom**2, 0))),
        ):
            record[key].append(value)

    save(0.0, psi)
    for i in range(1, steps + 1):
        psi = step(psi)
        if absorb is not None:
            psi = psi * damping
        if i % every == 0 or i == steps:
            save(i * dt, psi)
            if progress is not None:
                progress(i / steps)
    arrays = {key: np.array(value) for key, value in record.items()}
    return Evolution(x=x, V=np.array(V), method=method, dt=dt, steps=steps, absorbed=1 - arrays["norm"], **arrays)
