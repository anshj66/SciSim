"""Lyapunov exponents, separation of nearby trajectories and Kaplan-Yorke dimension."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..solvers import fast
from ..solvers.ode import get_solver


@dataclass
class LyapunovResult:
    """Lyapunov spectrum in inverse time units, largest exponent first."""

    exponents: np.ndarray
    stderr: np.ndarray
    times: np.ndarray
    history: np.ndarray  # running averages, shape (n_records, k)
    final_state: np.ndarray

    @property
    def largest(self) -> float:
        return float(self.exponents[0])

    @property
    def dimension(self) -> float:
        """Kaplan-Yorke dimension, with exponents that are zero within their error set to zero."""
        lam = self.exponents
        return kaplan_yorke(np.where(np.abs(lam) < np.maximum(3 * self.stderr, 1e-3), 0.0, lam))


def kaplan_yorke(exponents) -> float:
    """Kaplan-Yorke dimension: j + (sum of the first j exponents) / |lambda_{j+1}|."""
    lam = np.sort(np.asarray(exponents, dtype=float))[::-1]
    total = np.cumsum(lam)
    j = int(np.sum(total >= 0))
    if j == 0:
        return 0.0
    if j == lam.size:
        return float(lam.size)
    return j + float(total[j - 1] / abs(lam[j]))


def _tangent_numpy(system, y, t0, h, n, renorm, V):
    """Same algorithm as the compiled loop, in NumPy."""
    core, logs = system.n_core, np.empty((n // renorm, V.shape[1]))
    f, jvp = system.rhs, system.jvp
    for i in range(n):
        t = t0 + i * h
        k1, d1 = f(t, y), jvp(t, y, V)
        a, A = y + h / 2 * k1, V + h / 2 * d1
        k2, d2 = f(t + h / 2, a), jvp(t + h / 2, a, A)
        a, A = y + h / 2 * k2, V + h / 2 * d2
        k3, d3 = f(t + h / 2, a), jvp(t + h / 2, a, A)
        a, A = y + h * k3, V + h * d3
        k4, d4 = f(t + h, a), jvp(t + h, a, A)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V = V + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        if (i + 1) % renorm == 0:
            Q, R = np.linalg.qr(V[:core])
            sign = np.sign(np.diag(R))
            logs[(i + 1) // renorm - 1] = np.log(np.abs(np.diag(R)))
            V = np.zeros_like(V)
            V[:core] = Q * sign
    return y, V, logs


def lyapunov_spectrum(
    system, y0=None, *, t_total=500.0, transient=50.0, dt=None, n_exponents=None, renorm_time=0.2, compiled="auto"
) -> LyapunovResult:
    """Lyapunov spectrum by evolving tangent vectors (Benettin et al., Shimada-Nagashima).

    The state is advanced with RK4 together with ``n_exponents`` tangent vectors obeying
    the linearised equations. Re-orthonormalising them at regular intervals and averaging
    the logarithms of the stretching factors gives the exponents. Standard errors come
    from 20 blocks of the record, so they include the attractor's own fluctuations.
    """
    y = system.space.pack(y0)
    h = float(dt or system.default_dt)
    core = system.n_core
    k = core if n_exponents is None else int(n_exponents)
    if not 1 <= k <= core:
        raise ValueError(f"n_exponents must be between 1 and {core}")
    V = np.zeros((system.n, k))
    V[:core, :k] = np.linalg.qr(np.random.default_rng(3).normal(size=(core, core)))[0][:, :k]
    renorm = max(1, round(renorm_time / h))
    use_compiled = fast.HAVE_NUMBA and type(system).kernel is not None and (compiled is True or compiled == "auto")
    advance = fast.tangent if use_compiled else _tangent_numpy
    t0 = 0.0
    with np.errstate(all="ignore"):
        if transient > 0:
            n = renorm * max(1, int(np.ceil(transient / h / renorm)))
            y, V, _ = advance(system, y, t0, h, n, renorm, V)
            t0 += n * h
        n = renorm * max(20, int(np.ceil(t_total / h / renorm)))
        y, V, logs = advance(system, y, t0, h, n, renorm, V)
    if not np.isfinite(logs).all():
        raise FloatingPointError(f"{system.title}: the trajectory diverged during the Lyapunov calculation")
    span = renorm * h
    times = span * np.arange(1, len(logs) + 1)
    history = np.cumsum(logs, axis=0) / times[:, None]
    blocks = np.array([b.mean(axis=0) / span for b in np.array_split(logs, 20)])
    lam, err = history[-1], blocks.std(axis=0, ddof=1) / np.sqrt(20)
    order = np.argsort(lam)[::-1]
    return LyapunovResult(lam[order], err[order], times, history[:, order], y)


def separation_growth(system, y0=None, *, delta=1e-8, t_end=None, dt=None, solver="rk4", samples=800, direction=None):
    """Distance between two trajectories that start ``delta`` apart.

    Returns times, separations, and two fits over the range in which growth is linear, from
    ``10*delta`` to one per cent of the size of the motion: an exponential and a power of
    time. Regular motion separates too, but only in proportion to time (or its square where
    the motion accelerates), so ``rate`` is given only if the fitted power is above 2.2.
    """
    y = system.space.pack(y0)
    core = system.n_core
    if direction is None:
        direction = np.zeros(system.n)
        direction[0] = 1.0
    pair = np.stack([y, y + delta * direction / np.linalg.norm(direction)], axis=1)
    solver = get_solver(solver)
    solver.check(system)
    h = float(dt or system.default_dt)
    t_end = float(t_end or system.default_t_end)
    n = max(1, int(np.ceil(t_end / h)))
    every = max(1, n // samples)
    step = solver.make_step(system, solver.rate(system))
    times, sep, path = [0.0], [delta], [pair]
    for i in range(n):
        pair = step(i * h, pair, h)
        if (i + 1) % every == 0:
            times.append((i + 1) * h)
            sep.append(float(np.linalg.norm(pair[:core, 1] - pair[:core, 0])))
            path.append(pair)
    times, sep, path = np.array(times), np.array(sep), np.array(path)
    size = float(np.max(np.ptp(path[:, :core, 0], axis=0)))
    top = 0.01 * size
    end = int(np.argmax(sep > top)) if np.any(sep > top) else len(sep)
    start = int(np.argmax(sep > 10 * delta)) if np.any(sep > 10 * delta) else 0
    rate = power = np.nan
    if end - start >= 10 and sep[end - 1] / max(sep[start], 1e-300) > 20:
        x, z = times[start:end], np.log(sep[start:end])
        power = float(np.polyfit(np.log(np.maximum(x, h)), z, 1)[0])
        if power > 2.2:
            rate = float(np.polyfit(x, z, 1)[0])
    return {
        "t": times,
        "separation": sep,
        "paths": path,
        "rate": rate,
        "power": power,
        "fit": (start, end),
        "size": size,
    }


def largest_exponent_two_trajectories(
    system, y0=None, *, delta=1e-7, t_total=300.0, transient=50.0, dt=None, renorm_time=0.5
):
    """Largest exponent by the two-trajectory method; independent of the tangent equations."""
    y = system.space.pack(y0)
    h, core = float(dt or system.default_dt), system.n_core
    solver = get_solver("rk4")
    step = solver.make_step(system, system.rhs)
    t = 0.0
    for i in range(int(np.ceil(transient / h))):
        y = step(t, y, h)
        t += h
    d = np.zeros(system.n)
    d[:core] = np.random.default_rng(5).normal(size=core)
    pair = np.stack([y, y + delta * d / np.linalg.norm(d)], axis=1)
    renorm, total, count = max(1, round(renorm_time / h)), 0.0, 0
    for i in range(int(np.ceil(t_total / h / renorm)) * renorm):
        pair = step(t, pair, h)
        t += h
        if (i + 1) % renorm == 0:
            diff = pair[:core, 1] - pair[:core, 0]
            dist = np.linalg.norm(diff)
            total += np.log(dist / delta)
            count += renorm
            pair[:, 1] = pair[:, 0]
            pair[:core, 1] += diff * delta / dist
    return total / (count * h)


def batch_system(system, name, values):
    """Copy of ``system`` whose parameter ``name`` is an array, one entry per ensemble member."""
    spec = next(s for s in system.params if s.name == name)
    values = np.asarray(values, dtype=float)
    for v in (values.min(), values.max()):
        spec.validate(v)
    clone = system.with_params()
    setattr(clone.p, name, values)
    return clone


def lyapunov_batch(system, Y0, *, t_total=150.0, transient=80.0, dt=None, renorm=20, progress=None):
    """Largest exponent of many trajectories at once; ``Y0`` has shape ``(n, m)``.

    ``system`` may also carry one parameter value per column (see :func:`batch_system`).
    The tangent vector travels in the imaginary part of the state, so one complex
    right-hand side gives the trajectory and its exact linearisation together.
    """
    Y0 = np.asarray(Y0, dtype=float)
    m, h, core = Y0.shape[1], float(dt or system.default_dt), system.n_core
    v = np.zeros_like(Y0)
    v[:core] = np.random.default_rng(3).normal(size=(core, 1))
    v /= np.linalg.norm(v[:core], axis=0)
    eps = 1e-30
    n0, n = renorm * int(np.ceil(transient / h / renorm)), renorm * int(np.ceil(t_total / h / renorm))
    logs, rate = np.zeros(m), system.rhs
    z = Y0 + 1j * eps * v
    with np.errstate(all="ignore"):
        for i in range(-n0, n):
            t = (i + n0) * h
            k1 = rate(t, z)
            k2 = rate(t + h / 2, z + h / 2 * k1)
            k3 = rate(t + h / 2, z + h / 2 * k2)
            k4 = rate(t + h, z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if (i + 1) % renorm == 0:
                v = z.imag / eps
                size = np.linalg.norm(v[:core], axis=0)
                if i >= 0:
                    logs += np.log(size)
                v = v / size
                v[core:] = 0
                z = z.real + 1j * eps * v
            if progress is not None and i % 1000 == 0:
                progress((i + n0) / (n + n0))
    return logs / (n * h)


def lyapunov_sweep(system, name, values, *, y0=None, **options):
    """Largest Lyapunov exponent for many values of one parameter, computed together."""
    Y0 = np.repeat(system.space.pack(y0)[:, None], len(values), axis=1)
    return lyapunov_batch(batch_system(system, name, values), Y0, **options)
