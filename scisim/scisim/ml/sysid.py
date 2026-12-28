r"""System identification: discovering equations of motion from time series.

``SINDy`` (sparse identification of nonlinear dynamics) looks for a few active terms in a
library of candidate functions. ``NeuralField`` fits the same vector field with a network
and no structure. Both are judged by how well they predict new trajectories.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.signal import savgol_filter

from .network import Regressor

EQUATIONS = (
    r"\dot{\mathbf X}=\Theta(\mathbf X)\,\Xi,\qquad \min_\Xi\|\dot{\mathbf X}-\Theta\Xi\|^2\ \text{with small entries of }\Xi\text{ removed}",
)
ASSUMPTIONS = (
    "The full state is measured",
    "The true terms are in the candidate library",
    "Derivatives are estimated from the data, so noise and sampling rate matter",
)


def polynomial_library(X, degree=2, names=None):
    """Monomials up to ``degree`` evaluated on ``X`` of shape ``(samples, n)``."""
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    names = names or [f"x{i + 1}" for i in range(n)]
    columns, labels = [np.ones(len(X))], ["1"]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            columns.append(np.prod(X[:, combo], axis=1))
            labels.append(
                " ".join(
                    names[i] if combo.count(i) == 1 else f"{names[i]}^{combo.count(i)}" for i in sorted(set(combo))
                )
            )
    return np.stack(columns, axis=1), labels


def estimate_derivatives(X, dt, window=None, order=4):
    """Smoothed states and derivatives by local polynomial fits (Savitzky-Golay).

    ``window`` is in samples; 5 reproduces plain fourth-order finite differences. Points
    within half a window of the ends are dropped, where the fit is one-sided.
    """
    window = window or 5
    window += 1 - window % 2
    half = window // 2
    smooth = savgol_filter(X, window, order, axis=0) if window > 5 else X
    slope = savgol_filter(X, window, order, deriv=1, delta=dt, axis=0)
    return smooth[half:-half], slope[half:-half]


@dataclass
class SparseModel:
    """Sparse polynomial model ``dx/dt = Theta(x) Xi``."""

    coefficients: np.ndarray  # (terms, n)
    labels: list
    degree: int
    names: list
    threshold: float
    seconds: float

    def derivative(self, X):
        return polynomial_library(np.atleast_2d(X), self.degree)[0] @ self.coefficients

    @property
    def active(self) -> int:
        return int(np.count_nonzero(self.coefficients))

    def equations(self, digits=3) -> list[str]:
        out = []
        for j, name in enumerate(self.names):
            terms = [
                f"{c:+.{digits}f} {lab}" if lab != "1" else f"{c:+.{digits}f}"
                for c, lab in zip(self.coefficients[:, j], self.labels)
                if c != 0
            ]
            out.append(f"d{name}/dt = " + (" ".join(terms) if terms else "0"))
        return out


def sindy(X, dt, *, degree=2, threshold=0.1, names=None, window=None, iterations=20, ridge=1e-8) -> SparseModel:
    """Sequentially thresholded least squares.

    Columns of the library are normalised for conditioning, but the threshold applies to
    the physical coefficients. ``X`` is one trajectory ``(samples, n)`` or a list of them.
    """
    started = time.perf_counter()
    runs = X if isinstance(X, (list, tuple)) else [X]
    pairs = [estimate_derivatives(np.asarray(r, dtype=float), dt, window) for r in runs]
    states, slopes = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])
    n = states.shape[1]
    names = names or [f"x{i + 1}" for i in range(n)]
    theta, labels = polynomial_library(states, degree, names)
    size = np.linalg.norm(theta, axis=0)
    A = theta / size

    def solve(cols, b):
        G = A[:, cols]
        return np.linalg.solve(G.T @ G + ridge * np.eye(len(cols)), G.T @ b) / size[cols]

    Xi = np.zeros((theta.shape[1], n))
    for j in range(n):
        cols = np.arange(theta.shape[1])
        c = solve(cols, slopes[:, j])
        for _ in range(iterations):
            keep = np.abs(c) >= threshold
            if keep.all() or not keep.any():
                break
            cols = cols[keep]
            c = solve(cols, slopes[:, j])
        c[np.abs(c) < threshold] = 0
        Xi[cols, j] = c
    return SparseModel(Xi, labels, degree, list(names), threshold, time.perf_counter() - started)


class NeuralField:
    """Black-box vector field: a network trained on (state, derivative) pairs."""

    def __init__(self, hidden=(32, 32), seed=0, max_iter=1500):
        self.reg = Regressor(hidden, seed, l2=1e-9, max_iter=max_iter)

    def fit(self, X, dt, window=None, max_samples=3000):
        runs = X if isinstance(X, (list, tuple)) else [X]
        pairs = [estimate_derivatives(np.asarray(r, dtype=float), dt, window) for r in runs]
        states, slopes = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])
        if len(states) > max_samples:
            pick = np.linspace(0, len(states) - 1, max_samples).astype(int)
            states, slopes = states[pick], slopes[pick]
        self.reg.fit(states, slopes)
        self.seconds = self.reg.training_time
        return self

    def derivative(self, X):
        return self.reg.predict(X)


def rollout(derivative, y0, dt, steps, limit=1e6):
    """RK4 trajectory of a learned model; stops early if it blows up."""
    y, out = np.asarray(y0, dtype=float), [np.asarray(y0, dtype=float)]
    f = lambda v: derivative(v[None])[0]  # noqa: E731
    with np.errstate(all="ignore"):
        for _ in range(steps):
            k1 = f(y)
            k2 = f(y + dt / 2 * k1)
            k3 = f(y + dt / 2 * k2)
            k4 = f(y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.isfinite(y).all() or np.max(np.abs(y)) > limit:
                break
            out.append(y)
    return np.array(out)


def valid_time(model_path, true_path, dt, tolerance=0.2) -> float:
    """Time until the error exceeds ``tolerance`` times the spread of the true trajectory."""
    n = min(len(model_path), len(true_path))
    size = np.sqrt(((true_path - true_path.mean(axis=0)) ** 2).sum(axis=1).mean())
    err = np.linalg.norm(model_path[:n] - true_path[:n], axis=1) / size
    bad = np.nonzero(err > tolerance)[0]
    return float((bad[0] if len(bad) else n - 1) * dt)


def true_coefficients(system, degree, labels) -> np.ndarray:
    """Exact library coefficients of a polynomial system, by fitting noise-free derivatives."""
    X = np.random.default_rng(11).uniform(-3, 3, size=(40 * len(labels), system.n))
    theta, _ = polynomial_library(X, degree)
    Xi = np.linalg.lstsq(theta, system.rhs(0.0, X.T).T, rcond=None)[0]
    Xi[np.abs(Xi) < 1e-9] = 0
    return Xi


def lorenz_experiment(
    noise=0.0,
    dt=0.005,
    T=20.0,
    threshold=0.1,
    degree=2,
    window=None,
    seed=0,
    neural=True,
    system=None,
    y0=(-8.0, 7.0, 27.0),
    progress=None,
):
    """Identify the Lorenz equations from one noisy trajectory and test the result.

    ``noise`` is the standard deviation added to every measured component. Models are
    tested on the vector field on and off the attractor and on a new trajectory.
    """
    from ..core.simulation import simulate
    from ..nonlinear.flows import Lorenz

    system = system or Lorenz()
    n = int(round(T / dt))
    run = simulate(system, y0, t_end=n * dt, dt=dt / 4, solver="rk4", samples=n, error="none")
    clean = run.y.T
    X = clean + noise * np.random.default_rng(seed).normal(size=clean.shape)
    window = window or (5 if noise == 0 else 21)
    names = run.names
    sparse = sindy(X, dt, degree=degree, threshold=threshold, names=names, window=window)
    truth = true_coefficients(system, degree, sparse.labels)
    if progress is not None:
        progress(0.2)
    test = simulate(system, (5.0, -5.0, 20.0), t_end=6.0, dt=0.001, solver="rk4", samples=1200, error="none").y.T
    step = 6.0 / (len(test) - 1)
    rng = np.random.default_rng(seed + 1)
    on = clean[rng.integers(0, len(clean), 600)]
    centre, spread = clean.mean(axis=0), np.ptp(clean, axis=0)
    off = centre + spread * rng.uniform(-1.5, 1.5, size=(4000, 3))
    off = off[np.max(np.abs(off - centre) / spread, axis=1) > 0.8][:600]  # outside the box the data covers

    def score(model):
        out = {}
        for key, pts in (("on attractor", on), ("off attractor", off)):
            f = system.rhs(0.0, pts.T).T
            out[f"vector field error, {key}"] = float(np.linalg.norm(model.derivative(pts) - f) / np.linalg.norm(f))
        path = rollout(model.derivative, test[0], step, len(test) - 1)
        out["valid prediction time"] = valid_time(path, test, step)
        out["path"] = path
        return out

    result = {
        "t": run.t,
        "clean": clean,
        "noisy": X,
        "sparse": sparse,
        "truth": truth,
        "test": test,
        "test_dt": step,
        "structure_correct": bool(np.array_equal(sparse.coefficients != 0, truth != 0)),
        "coefficient_error": float(np.max(np.abs(sparse.coefficients - truth)[truth != 0] / np.abs(truth[truth != 0]))),
        "scores": {"SINDy": {**score(sparse), "training time": sparse.seconds}},
    }
    if neural:
        net = NeuralField().fit(X, dt, window=window)
        result["scores"]["Neural network"] = {**score(net), "training time": net.seconds}
    return result
