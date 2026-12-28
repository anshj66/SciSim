"""The logistic map x -> r x (1 - x)."""

from __future__ import annotations

import numpy as np

TITLE = "Logistic map"
EQUATIONS = (r"x_{n+1} = r\,x_n(1-x_n)", r"\lambda(r) = \lim_{N\to\infty}\frac1N\sum_{n=1}^{N}\ln|r(1-2x_n)|")
DERIVATION = (
    r"A population grows in proportion to its size $x$ and to the room left, $1-x$. The fixed point $x^*=1-1/r$ has slope "
    r"$f'(x^*)=2-r$, so it is stable for $1<r<3$. Beyond $r=3$ the period doubles repeatedly, at intervals that shrink by "
    r"Feigenbaum's factor $\delta=4.6692$, until chaos sets in at $r_\infty=3.569946$."
)
ASSUMPTIONS = (
    "Discrete generations",
    "x is a dimensionless population fraction, 0 <= x <= 1",
    "0 <= r <= 4, otherwise x leaves the interval",
)
LIMITS = (
    r"$r<1$: extinction",
    r"$1<r<3$: steady state $1-1/r$",
    r"$3<r<1+\sqrt6$: period 2",
    r"$r=1+\sqrt8$: period-3 window opens",
    r"$r=4$: fully chaotic with $\lambda=\ln2$",
)
REFERENCES = ("R. M. May, Nature 261, 459 (1976)", "M. J. Feigenbaum, J. Stat. Phys. 19, 25 (1978)")

FEIGENBAUM_DELTA = 4.669201609102990671853203821578
R_INFINITY = 3.569945672


def step(x, r):
    return r * x * (1 - x)


def iterate(r, x0=0.2, n=200) -> np.ndarray:
    """Orbit ``x_0 ... x_n``."""
    if not 0 <= r <= 4 or not 0 <= x0 <= 1:
        raise ValueError("the logistic map needs 0 <= r <= 4 and 0 <= x0 <= 1")
    out = np.empty(n + 1)
    out[0] = x = float(x0)
    for i in range(n):
        x = r * x * (1 - x)
        out[i + 1] = x
    return out


def bifurcation(r_min=2.5, r_max=4.0, columns=1200, transient=1000, keep=200, x0=0.3137):
    """Attractor samples for each r: arrays ``r`` and ``x`` of equal length."""
    r = np.linspace(r_min, r_max, columns)
    x = np.full(columns, x0)
    for _ in range(transient):
        x = r * x * (1 - x)
    out = np.empty((keep, columns))
    for i in range(keep):
        x = r * x * (1 - x)
        out[i] = x
    return np.tile(r, keep), out.ravel()


def lyapunov(r, x0=0.3137, transient=1000, n=20000):
    """Lyapunov exponent per iteration, for a scalar or an array of r."""
    r = np.asarray(r, dtype=float)
    x = np.full(r.shape, x0)
    for _ in range(transient):
        x = r * x * (1 - x)
    total = np.zeros(r.shape)
    with np.errstate(divide="ignore"):
        for _ in range(n):
            total += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-300))
            x = r * x * (1 - x)
    return total / n


def period(r, max_period=64, transient=20000, tol=1e-9, x0=0.3137) -> int:
    """Period of the attracting cycle, or 0 if none up to ``max_period`` is found."""
    x = float(x0)
    for _ in range(transient):
        x = r * x * (1 - x)
    ref = x
    for k in range(1, max_period + 1):
        x = r * x * (1 - x)
        if abs(x - ref) < tol:
            return k
    return 0


def superstable_parameters(levels=10):
    """Parameters R_n at which x = 1/2 belongs to a cycle of period 2**n (n = 0, 1, ...)."""
    R = [2.0, 1 + np.sqrt(5.0)]
    for n in range(2, levels + 1):
        delta = FEIGENBAUM_DELTA if n < 3 else (R[-2] - R[-3]) / (R[-1] - R[-2])
        r = R[-1] + (R[-1] - R[-2]) / delta
        for _ in range(60):  # Newton iteration on f^(2^n)(1/2; r) - 1/2 = 0
            x, dx = 0.5, 0.0
            for _ in range(2**n):
                x, dx = r * x * (1 - x), x * (1 - x) + r * (1 - 2 * x) * dx
            change = (x - 0.5) / dx
            r -= change
            if abs(change) < 1e-15:
                break
        R.append(r)
    return np.array(R)


def feigenbaum_estimates(levels=10):
    """Successive estimates of Feigenbaum's delta from superstable parameters."""
    R = superstable_parameters(levels)
    return R, (R[1:-1] - R[:-2]) / (R[2:] - R[1:-1])
