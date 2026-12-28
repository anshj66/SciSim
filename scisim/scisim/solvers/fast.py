"""Compiled integration loops for long runs (used when Numba is installed).

They implement the same formulas as :mod:`scisim.solvers.ode`; the test-suite compares
the two step by step. A model opts in by providing ``kernel(t, y, p, out)``.
"""

from __future__ import annotations

import numpy as np

from ..core.accel import HAVE_NUMBA, jit


@jit
def _euler(rhs, y0, t0, h, n, every, p):
    y, k = y0.copy(), np.zeros_like(y0)
    out = np.empty((n // every + 1, y0.size))
    out[0] = y
    for i in range(n):
        rhs(t0 + i * h, y, p, k)
        for j in range(y.size):
            y[j] += h * k[j]
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _midpoint(rhs, y0, t0, h, n, every, p):
    y, k, tmp = y0.copy(), np.zeros_like(y0), np.zeros_like(y0)
    out = np.empty((n // every + 1, y0.size))
    out[0] = y
    for i in range(n):
        t = t0 + i * h
        rhs(t, y, p, k)
        for j in range(y.size):
            tmp[j] = y[j] + 0.5 * h * k[j]
        rhs(t + 0.5 * h, tmp, p, k)
        for j in range(y.size):
            y[j] += h * k[j]
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _rk4(rhs, y0, t0, h, n, every, p):
    y, tmp = y0.copy(), np.zeros_like(y0)
    k1, k2, k3, k4 = np.zeros_like(y0), np.zeros_like(y0), np.zeros_like(y0), np.zeros_like(y0)
    out = np.empty((n // every + 1, y0.size))
    out[0] = y
    for i in range(n):
        t = t0 + i * h
        rhs(t, y, p, k1)
        for j in range(y.size):
            tmp[j] = y[j] + 0.5 * h * k1[j]
        rhs(t + 0.5 * h, tmp, p, k2)
        for j in range(y.size):
            tmp[j] = y[j] + 0.5 * h * k2[j]
        rhs(t + 0.5 * h, tmp, p, k3)
        for j in range(y.size):
            tmp[j] = y[j] + h * k3[j]
        rhs(t + h, tmp, p, k4)
        for j in range(y.size):
            y[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _symplectic_euler(rhs, y0, t0, h, n, every, p):
    y, k = y0.copy(), np.zeros_like(y0)
    nq = y.size // 2
    out = np.empty((n // every + 1, y0.size))
    out[0] = y
    for i in range(n):
        rhs(t0 + i * h, y, p, k)
        for j in range(nq):
            y[nq + j] += h * k[nq + j]
            y[j] += h * y[nq + j]
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _composition(rhs, y0, t0, h, n, every, p, weights):
    y, k = y0.copy(), np.zeros_like(y0)
    nq = y.size // 2
    out = np.empty((n // every + 1, y0.size))
    out[0] = y
    rhs(t0, y, p, k)
    for i in range(n):
        for w in weights:
            for j in range(nq):
                y[nq + j] += 0.5 * w * h * k[nq + j]
            for j in range(nq):
                y[j] += w * h * y[nq + j]
            rhs(t0 + i * h, y, p, k)
            for j in range(nq):
                y[nq + j] += 0.5 * w * h * k[nq + j]
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _gauss_newton(rhs, y, t, h, p, A, b, c, K):
    """Newton iteration for the Gauss stages, for steps too large for the fixed point.

    The Jacobian comes from complex-step differentiation. ``K`` is updated in place;
    returns True on convergence.
    """
    s, dim = b.size, y.size
    M, R = np.zeros((s * dim, s * dim)), np.zeros(s * dim)
    stage, f = np.zeros(dim), np.zeros(dim)
    zc, fc = np.zeros(dim, dtype=np.complex128), np.zeros(dim, dtype=np.complex128)
    size = 1.0
    for j in range(dim):
        size = max(size, 1.0 + abs(y[j]))
    for _ in range(25):
        for a in range(s):
            for j in range(dim):
                acc = 0.0
                for d in range(s):
                    acc += A[a, d] * K[d, j]
                stage[j] = y[j] + h * acc
            rhs(t + c[a] * h, stage, p, f)
            for j in range(dim):
                R[a * dim + j] = f[j] - K[a, j]
            for q in range(dim):
                for j in range(dim):
                    zc[j] = complex(stage[j], 1e-30 if j == q else 0.0)
                rhs(t + c[a] * h, zc, p, fc)
                for d in range(s):
                    for j in range(dim):
                        M[a * dim + j, d * dim + q] = -h * A[a, d] * fc[j].imag / 1e-30 + (
                            1.0 if a == d and j == q else 0.0
                        )
        delta = np.linalg.solve(M, R)
        change = 0.0
        for a in range(s):
            for j in range(dim):
                K[a, j] += delta[a * dim + j]
                change = max(change, abs(h * delta[a * dim + j]))
        if not np.isfinite(change):
            return False
        if change <= 1e-14 * size:
            return True
    return False


@jit
def _gauss(rhs, y0, t0, h, n, every, p, A, b, c):
    """Gauss-Legendre collocation; NaN from the first step whose stages cannot be solved."""
    s, dim = b.size, y0.size
    y, tmp, k = y0.copy(), np.zeros_like(y0), np.zeros_like(y0)
    K, new = np.zeros((s, dim)), np.zeros((s, dim))
    out = np.empty((n // every + 1, dim))
    out[0] = y
    for i in range(n):
        t = t0 + i * h
        rhs(t, y, p, k)
        size = 1.0
        for j in range(dim):
            size = max(size, 1.0 + abs(y[j]))
            for a in range(s):
                K[a, j] = k[j]
        previous, converged = np.inf, False
        for iteration in range(40):
            change = 0.0
            for a in range(s):
                for j in range(dim):
                    acc = 0.0
                    for d in range(s):
                        acc += A[a, d] * K[d, j]
                    tmp[j] = y[j] + h * acc
                rhs(t + c[a] * h, tmp, p, k)
                for j in range(dim):
                    new[a, j] = k[j]
            for a in range(s):
                for j in range(dim):
                    change = max(change, abs(h * (new[a, j] - K[a, j])))
                    K[a, j] = new[a, j]
            if change <= 1e-15 * size or (iteration > 4 and change >= previous and change < 1e-13 * size):
                converged = True
                break
            if not np.isfinite(change):
                break
            previous = change
        if not converged:
            rhs(t, y, p, k)
            for a in range(s):
                for j in range(dim):
                    K[a, j] = k[j]
            converged = _gauss_newton(rhs, y, t, h, p, A, b, c, K)
        for j in range(dim):
            acc = 0.0
            for a in range(s):
                acc += b[a] * K[a, j]
            y[j] = y[j] + h * acc if converged else np.nan
        if (i + 1) % every == 0:
            out[(i + 1) // every] = y
    return out


@jit
def _tangent_rk4(rhs, y0, t0, h, n, renorm, p, V0, core):
    """RK4 for the state and ``k`` tangent vectors, re-orthonormalised by Gram-Schmidt.

    Jacobian-vector products use a complex step of 1e-30. Only the first ``core``
    components enter the norms. Returns the final state, the final tangent vectors and
    the logarithm of every stretching factor.
    """
    dim, k = V0.shape
    eps = 1e-30
    y, V = y0.copy(), V0.copy()
    logs = np.empty((n // renorm, k))
    Y = np.zeros((4, dim))
    dV = np.zeros((4, dim, k))
    fy = np.zeros(dim)
    yc, fc = np.zeros(dim, dtype=np.complex128), np.zeros(dim, dtype=np.complex128)
    ys, Vs = np.zeros(dim), np.zeros((dim, k))
    frac = np.array([0.0, 0.5, 0.5, 1.0])
    for i in range(n):
        t = t0 + i * h
        for s in range(4):
            for a in range(dim):
                ys[a] = y[a] + (frac[s] * h * Y[s - 1, a] if s > 0 else 0.0)
                for c in range(k):
                    Vs[a, c] = V[a, c] + (frac[s] * h * dV[s - 1, a, c] if s > 0 else 0.0)
            ts = t + frac[s] * h
            rhs(ts, ys, p, fy)
            for a in range(dim):
                Y[s, a] = fy[a]
            for c in range(k):
                for a in range(dim):
                    yc[a] = complex(ys[a], eps * Vs[a, c])
                rhs(ts, yc, p, fc)
                for a in range(dim):
                    dV[s, a, c] = fc[a].imag / eps
        for a in range(dim):
            y[a] += h / 6 * (Y[0, a] + 2 * Y[1, a] + 2 * Y[2, a] + Y[3, a])
            for c in range(k):
                V[a, c] += h / 6 * (dV[0, a, c] + 2 * dV[1, a, c] + 2 * dV[2, a, c] + dV[3, a, c])
        if (i + 1) % renorm == 0:
            row = (i + 1) // renorm - 1
            for c in range(k):
                for d in range(c):
                    dot = 0.0
                    for a in range(core):
                        dot += V[a, d] * V[a, c]
                    for a in range(core):
                        V[a, c] -= dot * V[a, d]
                norm = 0.0
                for a in range(core):
                    norm += V[a, c] ** 2
                norm = np.sqrt(norm)
                logs[row, c] = np.log(norm)
                for a in range(core):
                    V[a, c] /= norm
    return y, V, logs


def supports(solver, system) -> bool:
    return (
        HAVE_NUMBA
        and type(system).kernel is not None
        and (
            solver.id in ("euler", "midpoint", "rk4", "symplectic-euler")
            or hasattr(solver, "weights")
            or solver.family == "implicit"
        )
    )


def integrate(solver, system, y0, t0, h, n, every) -> np.ndarray:
    """Fixed-step integration with compiled loops; returns ``(n_states, n // every + 1)``."""
    args = (system.kernel, np.asarray(y0, dtype=float), float(t0), float(h), int(n), int(every), system.kernel_params())
    if hasattr(solver, "weights"):
        out = _composition(*args, np.array(solver.weights, dtype=float))
    elif solver.family == "implicit":
        tab = solver.tableau
        out = _gauss(*args, tab.A, tab.b, tab.c)
    else:
        out = {"euler": _euler, "midpoint": _midpoint, "rk4": _rk4, "symplectic-euler": _symplectic_euler}[solver.id](
            *args
        )
    return out.T


def tangent(system, y0, t0, h, n, renorm, V0):
    """Compiled tangent-space evolution on the full state of ``system``."""
    return _tangent_rk4(
        system.kernel,
        np.asarray(y0, dtype=float),
        float(t0),
        float(h),
        int(n),
        int(renorm),
        system.kernel_params(),
        np.asarray(V0, dtype=float),
        int(system.n_core),
    )
