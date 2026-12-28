"""Scalar waves in one and two dimensions, coupled waves and one-dimensional Maxwell equations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import c as c0
from ..core.boundary import make_bc

EQUATIONS_1D = (
    r"\rho(x)\,\partial_t^2u = T\,\partial_x^2u-2\gamma\rho\,\partial_tu,\qquad c=\sqrt{T/\rho}",
    r"u_i^{n+1}=2u_i^n-u_i^{n-1}+C_i^2\,(u_{i+1}^n-2u_i^n+u_{i-1}^n),\qquad C=\frac{c\,\Delta t}{\Delta x}\le1",
)
ASSUMPTIONS_1D = (
    "Small transverse displacements: the wave equation is linear",
    "Constant tension; the wave speed may jump at an interface",
    "Second-order leapfrog scheme, stable for a Courant number up to 1",
)


@dataclass
class WaveRun:
    """Snapshots of a wave simulation."""

    x: np.ndarray
    t: np.ndarray
    u: np.ndarray  # (n_frames, nx) or (n_frames, n_fields, nx)
    energy: np.ndarray
    courant: float
    dt: float
    steps: int
    info: dict = field(default_factory=dict)


def profile(kind, x, L, centre=0.25, width=0.05, mode=1):
    """Initial shapes: ``gaussian``, ``mode``, ``pluck`` or ``zero`` (positions as fractions of L)."""
    if kind == "gaussian":
        return np.exp(-((((x / L) - centre) / width) ** 2) / 2)
    if kind == "mode":
        return np.sin(mode * np.pi * x / L)
    if kind == "pluck":
        return np.minimum(x / L / centre, (1 - x / L) / (1 - centre))
    if kind == "zero":
        return np.zeros_like(x)
    raise ValueError(f"unknown initial shape {kind!r}")


def wave1d(
    *,
    L=1.0,
    c=1.0,
    nx=401,
    t_end=2.0,
    courant=0.9,
    left="fixed",
    right="fixed",
    shape="gaussian",
    centre=0.25,
    width=0.05,
    mode=1,
    direction=0,
    c_right=None,
    gamma=0.0,
    drive=None,
    frames=240,
    u0=None,
    v0=None,
) -> WaveRun:
    """Leapfrog solution of the wave equation on a string.

    ``direction`` = +1 or -1 starts a travelling pulse, 0 starts from rest. ``c_right``
    gives the right half a different wave speed. ``drive = (amplitude, frequency)``
    shakes the left end. ``left``/``right`` are fixed, free, periodic or absorbing.
    """
    left, right = make_bc(left), make_bc(right)
    if (left.kind == "periodic") != (right.kind == "periodic"):
        raise ValueError("periodic boundaries must be used at both ends")
    if not 0 < courant <= 1:
        raise ValueError("the scheme is unstable for a Courant number above 1")
    x = np.linspace(0, L, nx)
    dx = x[1] - x[0]
    speed = np.full(nx, float(c))
    if c_right is not None:
        speed[x > L / 2] = c_right
        speed[np.isclose(x, L / 2)] = np.sqrt(2 / (1 / c**2 + 1 / c_right**2))
    steps = max(1, int(np.ceil(t_end * speed.max() / (courant * dx) - 1e-9)))
    dt = t_end / steps
    C2, damp = (speed * dt / dx) ** 2, gamma * dt
    rho = 1 / speed**2  # unit tension
    weight = np.full(nx, dx)
    weight[[0, -1]] = dx / 2
    if left.kind == "periodic":  # the two end nodes are the same point
        weight[0], weight[-1] = dx, 0.0

    u = profile(shape, x, L, centre, width, mode) if u0 is None else np.array(u0, dtype=float)
    if left.kind == "dirichlet":
        u[0] = 0
    if right.kind == "dirichlet":
        u[-1] = 0
    if v0 is None:
        dudx = np.gradient(u, dx, edge_order=2)
        v = -direction * speed * dudx
    else:
        v = np.array(v0, dtype=float)
    if left.kind == "periodic":
        u[-1], v[-1] = u[0], v[0]

    def laplacian(w):
        out = np.empty_like(w)
        out[1:-1] = w[2:] - 2 * w[1:-1] + w[:-2]
        if left.kind == "periodic":
            out[0] = out[-1] = w[1] - 2 * w[0] + w[-2]
        else:
            out[0], out[-1] = 2 * (w[1] - w[0]), 2 * (w[-2] - w[-1])  # mirror nodes: free ends
        return out

    def boundary(new, old, t):
        for bc, end, inner in ((left, 0, 1), (right, -1, -2)):
            if bc.kind == "dirichlet":
                new[end] = 0.0
            elif bc.kind == "absorbing":
                a = speed[end] * dt / dx
                new[end] = old[inner] + (a - 1) / (a + 1) * (new[inner] - old[end])
        if drive is not None:
            new[0] = drive[0] * np.sin(2 * np.pi * drive[1] * t)
        return new

    def discrete_energy(new, old):
        kinetic = 0.5 * (rho * weight * ((new - old) / dt) ** 2).sum()
        return kinetic + 0.5 * (np.diff(new) * np.diff(old)).sum() / dx

    every = max(1, steps // frames)
    # second-order start: Taylor expansion of the first step
    new = u + dt * v * (1 - damp) + 0.5 * C2 * laplacian(u)
    old, u = u, boundary(new, u, dt)
    saved, times, energy = [old.copy()], [0.0], [discrete_energy(u, old)]
    for n in range(1, steps + 1):
        if n % every == 0 or n == steps:
            saved.append(u.copy())
            times.append(n * dt)
            energy.append(discrete_energy(u, old))
        if n == steps:
            break
        new = (2 * u - (1 - damp) * old + C2 * laplacian(u)) / (1 + damp)
        old, u = u, boundary(new, u, (n + 1) * dt)
    return WaveRun(
        x, np.array(times), np.array(saved), np.array(energy), float(speed.max() * dt / dx), dt, steps, {"speed": speed}
    )


def dalembert(x, t, c, L, f, left="fixed", right="fixed"):
    """Exact solution for a string released from rest with shape ``f`` on [0, L].

    The shape is continued as an odd function about fixed ends and an even one about free
    ends; the solution is the mean of the two travelling copies.
    """
    signs = {"fixed": -1.0, "dirichlet": -1.0, "free": 1.0, "neumann": 1.0}
    sl, sr = signs[left], signs[right]

    def extended(s):
        k = np.floor(s / (2 * L))
        s = s - 2 * L * k
        value = np.where(s <= L, f(np.minimum(s, L)), sr * f(np.minimum(2 * L - s, L)))
        # each full period of length 2L contributes one reflection at each end
        return value * (sl * sr) ** np.abs(k)

    def reflected(s):
        return np.where(s < 0, sl * extended(-s), extended(np.abs(s)))

    return 0.5 * (reflected(x - c * t) + reflected(x + c * t))


def mode_frequencies(L, c, n, left="fixed", right="fixed"):
    """Exact standing-wave frequencies (Hz) of modes 1 ... n."""
    k = np.arange(1, n + 1)
    same = make_bc(left).kind == make_bc(right).kind
    return k * c / (2 * L) if same else (2 * k - 1) * c / (4 * L)


def numerical_mode_frequency(L, c, n, nx, dt):
    r"""Frequency of mode n in the leapfrog scheme: sin(w dt/2) = C sin(k dx/2)."""
    dx, k = L / (nx - 1), n * np.pi / L
    return 2 / dt * np.arcsin(c * dt / dx * np.sin(k * dx / 2)) / (2 * np.pi)


def interface_coefficients(c1, c2):
    """Amplitude reflection and transmission where the wave speed jumps from c1 to c2."""
    return (c2 - c1) / (c2 + c1), 2 * c2 / (c1 + c2)


# --------------------------------------------------------------------------------------------
# Two dimensions
# --------------------------------------------------------------------------------------------

EQUATIONS_2D = (
    r"\partial_t^2u=c^2\nabla^2u-\sigma(x,y)\,\partial_tu+s(x,y,t)",
    r"C=\frac{c\,\Delta t}{h}\le\frac{1}{\sqrt2}",
)
ASSUMPTIONS_2D = (
    "Scalar waves in two dimensions (ripples, sound, or one polarisation of light)",
    "Barriers are perfectly reflecting (u = 0)",
    "Damped layers at the edges imitate an open domain; about 1 % of the amplitude is reflected",
)


#: Strength of the damping layers. A wave that crosses one, is reflected at the outer edge and
#: comes back is reduced by exp(-SPONGE/3), here to 0.1 %. Much stronger layers reflect again
#: at their own inner edge; measured reflections are smallest between about 18 and 30.
SPONGE = 20.0


def wave2d(
    *,
    Lx=0.12,
    Ly=0.12,
    c=1.0,
    h=None,
    wavelength=0.012,
    t_end=None,
    scene="double-slit",
    separation=0.036,
    slit=0.006,
    barrier=0.35,
    frames=90,
    sponge=0.12,
    courant=0.6,
    per_wavelength=10,
    average=True,
    progress=None,
):
    """Monochromatic waves in a plane with point sources or slits.

    Scenes: ``point`` (one source), ``two-sources``, ``single-slit``, ``double-slit`` and
    ``edge``. Lengths are in metres. Returns a dict with frames ``(nt, nx, ny)`` and the
    time-averaged intensity.
    """
    h = h or wavelength / per_wavelength
    nx, ny = int(round(Lx / h)) + 1, int(round(Ly / h)) + 1
    x, y = np.arange(nx) * h, (np.arange(ny) - (ny - 1) / 2) * h
    freq = c / wavelength
    t_end = t_end or 2.6 * Lx / c
    steps = int(np.ceil(t_end * c / (courant * h)))
    dt = t_end / steps
    C2, w = (c * dt / h) ** 2, 2 * np.pi * freq

    depth = max(4, int(sponge * min(nx, ny)))
    ramp = lambda n: np.clip(1 - np.minimum(np.arange(n), np.arange(n)[::-1]) / depth, 0, 1) ** 2  # noqa: E731
    sigma = SPONGE * c / (depth * h) * np.maximum(ramp(nx)[:, None], ramp(ny)[None, :])
    a, b = 1 - sigma * dt / 2, 1 / (1 + sigma * dt / 2)

    wall = np.zeros((nx, ny), dtype=bool)
    ib = int(round(barrier * (nx - 1)))
    sources = np.zeros((nx, ny))
    if scene == "point":
        sources[int(0.5 * nx), ny // 2] = 1
    elif scene == "two-sources":
        k = int(round(separation / 2 / h))
        sources[int(0.3 * nx), ny // 2 - k] = sources[int(0.3 * nx), ny // 2 + k] = 1
        ib = int(0.3 * nx)
    elif scene in ("single-slit", "double-slit", "edge"):
        wall[ib : ib + 2] = True
        if scene == "single-slit":
            wall[ib : ib + 2, np.abs(y) <= slit / 2] = False
        elif scene == "double-slit":
            wall[ib : ib + 2, np.abs(np.abs(y) - separation / 2) <= slit / 2] = False
        else:
            wall[ib : ib + 2, y > 0] = False
        sources[depth + 2, :] = h  # a line of sources radiates plane waves
    else:
        raise ValueError(f"unknown scene {scene!r}")

    u, old = np.zeros((nx, ny)), np.zeros((nx, ny))
    every = max(1, steps // frames)
    saved, times, intensity, count = [], [], np.zeros((nx, ny)), 0
    settle = int(steps - round(4 / (freq * dt)))  # average over the last four periods
    peak = 0.0
    for n in range(steps):
        t = n * dt
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]
        envelope = min(1.0, t * freq / 3)
        new = b * (2 * u - a * old + C2 * lap + dt * dt * sources * envelope * np.sin(w * t) / h**2)
        new[wall] = 0
        old, u = u, new
        if n % every == 0:
            saved.append(u.astype(np.float32))
            times.append(t + dt)
            if progress is not None:
                progress(n / steps)
        if average and n >= settle:
            intensity += u * u
            count += 1
        peak = max(peak, float(np.max(np.abs(u)))) if n % 20 == 0 else peak
    return {
        "x": x,
        "y": y,
        "t": np.array(times),
        "u": np.array(saved),
        "intensity": 2 * intensity / max(count, 1),
        "wall": wall,
        "h": h,
        "dt": dt,
        "steps": steps,
        "courant": c * dt / h,
        "barrier_index": ib,
        "sponge": depth,
        "peak": peak,
    }


# --------------------------------------------------------------------------------------------
# Coupled waves
# --------------------------------------------------------------------------------------------

EQUATIONS_COUPLED = (
    r"\partial_t^2u=c^2\partial_x^2u-\kappa(u-v),\qquad \partial_t^2v=c^2\partial_x^2v-\kappa(v-u)",
    r"\omega_+^2=c^2k^2,\qquad \omega_-^2=c^2k^2+2\kappa",
)
ASSUMPTIONS_COUPLED = (
    "Two identical strings joined by a uniform elastic layer",
    "Small displacements, no friction",
    "Fixed ends",
)


def coupled_strings(
    *,
    L=1.0,
    c=1.0,
    kappa=20.0,
    nx=301,
    t_end=6.0,
    courant=0.9,
    mode=1,
    shape="mode",
    centre=0.3,
    width=0.06,
    frames=240,
) -> WaveRun:
    """Two strings coupled along their length; string one starts displaced, string two at rest."""
    x = np.linspace(0, L, nx)
    dx = x[1] - x[0]
    limit = 2 / np.sqrt(4 * c**2 / dx**2 + 2 * kappa)  # leapfrog limit for the fastest mode
    steps = int(np.ceil(t_end / (courant * limit)))
    dt = t_end / steps
    y = np.zeros((2, nx))
    y[0] = profile(shape, x, L, centre, width, mode)
    y[:, [0, -1]] = 0

    def accel(w):
        out = np.zeros_like(w)
        out[:, 1:-1] = c**2 * (w[:, 2:] - 2 * w[:, 1:-1] + w[:, :-2]) / dx**2 - kappa * (w - w[::-1])[:, 1:-1]
        return out

    def energies(new, old):
        k = 0.5 * dx * (((new - old) / dt) ** 2).sum(axis=1)
        s = 0.5 * c**2 / dx * (np.diff(new, axis=1) * np.diff(old, axis=1)).sum(axis=1)
        coupling = 0.5 * kappa * dx * ((new[0] - new[1]) * (old[0] - old[1])).sum()
        return k + s, k.sum() + s.sum() + coupling

    old, u = y, y + 0.5 * dt**2 * accel(y)
    every = max(1, steps // frames)
    e, total = energies(u, old)
    saved, times, energy, split = [old.copy()], [0.0], [total], [e]
    for n in range(1, steps + 1):
        if n % every == 0 or n == steps:
            e, total = energies(u, old)
            saved.append(u.copy())
            times.append(n * dt)
            energy.append(total)
            split.append(e)
        old, u = u, 2 * u - old + dt**2 * accel(u)
    return WaveRun(
        x, np.array(times), np.array(saved), np.array(energy), c * dt / dx, dt, steps, {"split": np.array(split).T}
    )


def coupled_mode_exact(x, t, L, c, kappa, mode=1):
    """Exact strings for an initial sine mode on string one."""
    k = mode * np.pi / L
    plus, minus = np.cos(c * k * t), np.cos(np.sqrt(c**2 * k**2 + 2 * kappa) * t)
    s = np.sin(k * x)
    return np.stack([0.5 * s * (plus + minus), 0.5 * s * (plus - minus)])


# --------------------------------------------------------------------------------------------
# Maxwell's equations in one dimension (Yee scheme)
# --------------------------------------------------------------------------------------------

EQUATIONS_FDTD = (
    r"\varepsilon_r\,\partial_tE=c\,\partial_xH,\qquad \partial_tH=c\,\partial_xE\quad(\text{scaled units},\ E\ \text{in units of}\ \sqrt{\mu_0/\varepsilon_0}\,H)",
    r"r=\frac{n_1-n_2}{n_1+n_2},\qquad R_{\rm slab}=\left|\frac{r\,(1-e^{2i\delta})}{1-r^2e^{2i\delta}}\right|^2,\quad \delta=\frac{2\pi nd}{\lambda}",
)
ASSUMPTIONS_FDTD = (
    "Plane waves at normal incidence, one polarisation",
    "Lossless, dispersion-free dielectric",
    "Yee grid: E and H are staggered by half a cell and half a step",
)


def fdtd1d(
    *,
    L=6e-6,
    nx=1201,
    n_slab=1.5,
    slab=(3e-6, 4e-6),
    wavelength=6e-7,
    cycles=3.0,
    courant=0.5,
    t_end=None,
    frames=240,
    record=True,
):
    """Pulse hitting a dielectric slab. Returns frames of E and H and probe records.

    The pulse is injected with a one-way (total-field/scattered-field) source, and the
    outer edges use first-order Mur boundaries. Lengths are in metres.
    """
    dx = L / (nx - 1)
    x = np.arange(nx) * dx
    S = courant
    dt = S * dx / c0
    eps = np.ones(nx)
    inside = (x > slab[0] - 1e-3 * dx) & (x < slab[1] + 1e-3 * dx)
    eps[inside] = n_slab**2
    edges = np.isclose(x, slab[0], atol=0.01 * dx) | np.isclose(x, slab[1], atol=0.01 * dx)
    eps[edges] = (1 + n_slab**2) / 2  # averaged permittivity on the interface keeps second order
    t_end = t_end or 2.2 * L * n_slab / c0
    steps = int(np.ceil(t_end / dt))
    src = int(0.12 * nx)
    w = 2 * np.pi * c0 / wavelength
    spread = cycles / (2 * w / (2 * np.pi)) / 1.2
    delay = 4.5 * spread

    def pulse(t):
        return np.exp(-(((t - delay) / spread) ** 2) / 2) * np.sin(w * (t - delay))

    # exact phase speed of the scheme makes the one-way source reflectionless on the grid
    k_num = 2 / dx * np.arcsin(np.sin(w * dt / 2) / S)
    lag = dx * k_num / w
    E, H = np.zeros(nx), np.zeros(nx - 1)
    every = max(1, steps // frames)
    probe_r, probe_t = int(0.06 * nx), int(0.94 * nx)
    rec = np.zeros((3, steps))
    saved, times, energy = [], [], []
    m = (S - 1) / (S + 1)
    for n in range(steps):
        t = n * dt
        H += S * np.diff(E)
        H[src - 1] -= S * pulse(t)
        e0, e1, el, em = E[0], E[1], E[-1], E[-2]
        E[1:-1] += S / eps[1:-1] * np.diff(H)
        E[src] += S / eps[src] * pulse(t + dt / 2 + lag / 2)
        E[0] = e1 + m * (E[1] - e0)
        E[-1] = em + m * (E[-2] - el)
        rec[:, n] = pulse(t + dt - 0 * lag), E[probe_r], E[probe_t]
        if n % every == 0:
            saved.append(np.stack([E, np.concatenate([[H[0]], (H[1:] + H[:-1]) / 2, [H[-1]]])]))
            times.append(t + dt)
            energy.append(0.5 * dx * ((eps * E**2).sum() + (H**2).sum()))
    run = WaveRun(
        x,
        np.array(times),
        np.array(saved),
        np.array(energy),
        S,
        dt,
        steps,
        {"eps": eps, "slab": slab, "records": rec if record else None, "wavelength": wavelength, "n": n_slab},
    )
    return run


def slab_spectrum(run: WaveRun, points=60):
    """Reflectance and transmittance against wavelength from the FDTD probe records."""
    incident, reflected, transmitted = run.info["records"]
    pad = 8 * incident.size
    f = np.fft.rfftfreq(pad, run.dt)
    I, R, T = (np.abs(np.fft.rfft(s, pad)) for s in (incident, reflected, transmitted))
    good = I > 0.08 * I.max()
    lam = c0 / f[good]
    pick = np.unique(np.linspace(0, good.sum() - 1, points).astype(int))
    return lam[pick], (R[good] / I[good])[pick] ** 2, (T[good] / I[good])[pick] ** 2


def slab_exact(wavelength, n, d):
    """Fabry-Perot reflectance and transmittance of a lossless slab at normal incidence."""
    r = (1 - n) / (1 + n)
    phase = np.exp(4j * np.pi * n * d / np.asarray(wavelength))
    R = np.abs(r * (1 - phase) / (1 - r * r * phase)) ** 2
    return R, 1 - R
