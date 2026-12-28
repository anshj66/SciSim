"""Interference and diffraction."""

from __future__ import annotations

import numpy as np
from scipy.special import fresnel, j1

EQUATIONS = (
    r"I(\theta)=I_0\left(\frac{\sin\beta}{\beta}\right)^2\left(\frac{\sin N\gamma}{N\sin\gamma}\right)^2,\quad "
    r"\beta=\frac{\pi a\sin\theta}{\lambda},\ \gamma=\frac{\pi d\sin\theta}{\lambda}",
    r"U(P)=\frac{1}{\sqrt{i\lambda}}\int_{\rm slits}\frac{e^{ikr}}{\sqrt r}\,ds",
)
ASSUMPTIONS = (
    "Monochromatic, coherent light arriving as a plane wave",
    "Scalar theory with the Kirchhoff condition: undisturbed field in the slits, zero behind the screen",
    "Slits much longer than wide, so the problem is two-dimensional",
    r"The Fraunhofer formula needs a Fresnel number $W^2/(\lambda z)\ll1$",
)


def fraunhofer(theta, wavelength, width, separation=0.0, slits=1):
    """Far-field intensity of ``slits`` equal slits, normalised to 1 in the centre."""
    s = np.sin(theta)
    envelope = np.sinc(width * s / wavelength) ** 2
    if slits == 1:
        return envelope
    g = np.pi * separation * s / wavelength
    small = np.abs(np.sin(g)) < 1e-9
    grating = np.where(small, 1.0, np.sin(slits * g) / np.where(small, 1.0, slits * np.sin(g)))
    return envelope * grating**2


def huygens(y, distance, wavelength, width, separation=0.0, slits=1, samples=None):
    """Intensity on a screen by summing Huygens wavelets with exact path lengths.

    The slits are sampled by Gauss-Legendre quadrature, densely enough to resolve the
    phase across each slit. No far-field approximation is made.
    """
    if samples is None:
        # largest phase change across one slit, seen from the outermost screen point
        reach = np.max(np.abs(y)) + (slits - 1) * separation / 2 + width / 2
        cycles = width * reach / np.hypot(distance, reach) / wavelength + width**2 / (wavelength * distance)
        samples = int(min(4000, 24 + 6 * cycles))
    g, w = np.polynomial.legendre.leggauss(samples)
    centres = (np.arange(slits) - (slits - 1) / 2) * separation
    s = (centres[:, None] + width / 2 * g[None, :]).ravel()
    ws = np.tile(w * width / 2, slits)
    k = 2 * np.pi / wavelength
    U = np.empty(len(y), dtype=complex)
    for block in np.array_split(np.arange(len(y)), max(1, len(y) * len(s) // 2_000_000)):
        r = np.sqrt(distance**2 + (np.asarray(y)[block, None] - s) ** 2)
        U[block] = (np.exp(1j * k * (r - distance)) / np.sqrt(r) * (distance / r)) @ ws
    return np.abs(U) ** 2 / wavelength


def fresnel_number(aperture, distance, wavelength):
    return aperture**2 / (wavelength * distance)


def airy(theta, wavelength, diameter):
    """Fraunhofer pattern of a circular aperture, normalised to 1 in the centre."""
    x = np.pi * diameter * np.sin(theta) / wavelength
    safe = np.where(np.abs(x) < 1e-9, 1.0, x)
    return np.where(np.abs(x) < 1e-9, 1.0, (2 * j1(safe) / safe) ** 2)


def straight_edge(y, distance, wavelength):
    """Fresnel diffraction at a straight edge, relative to the unobstructed intensity."""
    v = np.asarray(y) * np.sqrt(2 / (wavelength * distance))
    S, C = fresnel(v)
    return 0.5 * ((C + 0.5) ** 2 + (S + 0.5) ** 2)


def single_slit_fresnel(y, distance, wavelength, width):
    """Fresnel (near-field) pattern of one slit, relative to the unobstructed intensity."""
    s = np.sqrt(2 / (wavelength * distance))
    S1, C1 = fresnel(s * (np.asarray(y) + width / 2))
    S2, C2 = fresnel(s * (np.asarray(y) - width / 2))
    return 0.5 * ((C1 - C2) ** 2 + (S1 - S2) ** 2)


def angular_spectrum(aperture, spacing, wavelength, distance, pad=2):
    """Propagate a complex field by decomposing it into plane waves (exact scalar diffraction).

    ``aperture`` is a square array of field values; the field is zero-padded ``pad`` times
    to keep the periodic images of the FFT away.
    """
    n = aperture.shape[0]
    N = pad * n
    big = np.zeros((N, N), dtype=complex)
    o = (N - n) // 2
    big[o : o + n, o : o + n] = aperture
    f = np.fft.fftfreq(N, spacing)
    fz2 = 1 / wavelength**2 - f[:, None] ** 2 - f[None, :] ** 2
    kz = 2 * np.pi * np.sqrt(fz2.astype(complex))
    out = np.fft.ifft2(np.fft.fft2(big) * np.exp(1j * kz * distance))
    return out[o : o + n, o : o + n]
