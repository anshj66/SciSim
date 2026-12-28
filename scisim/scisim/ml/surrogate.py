r"""Surrogate models: cheap approximations of an expensive simulation.

The example simulation returns the period of a pendulum for a given amplitude and rod
length by integrating the equation of motion. The exact answer (an elliptic integral) is
known, so every surrogate can be judged against the truth, also outside its training range.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.special import ellipk

from ..core.threads import one_blas_thread
from .network import Regressor
from .pinn import relative_l2

EQUATIONS = (
    r"T(\theta_0,L)=4\sqrt{L/g}\;K\!\left(\sin^2\tfrac{\theta_0}{2}\right)",
    r"\hat T(\mathbf p)\approx T(\mathbf p)\ \text{fitted to } N \text{ simulations}",
)
ASSUMPTIONS = (
    "The surrogate only knows the training simulations",
    "Smooth dependence on the parameters inside the training range",
)
g = 9.81


def exact_period(P):
    P = np.atleast_2d(P)
    return 4 * np.sqrt(P[:, 1] / g) * ellipk(np.sin(P[:, 0] / 2) ** 2)


def simulated_period(P, steps=400):
    """Period from direct integration: RK4 to the first passage through the vertical.

    All parameter sets are advanced together. The quarter period is found by inverse
    interpolation at the zero crossing. This is the "expensive" model.
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    w2 = g / P[:, 1]
    # step proportional to each pendulum's own time scale; the crossing is always inside the window
    h = 2.2 * np.sqrt(1 / w2) * (1 + np.log(1 / np.cos(np.clip(P[:, 0], 0, 3.13) / 2))) / steps
    q, v, t = P[:, 0].copy(), np.zeros(len(P)), np.zeros(len(P))
    out, waiting = np.full(len(P), np.nan), np.ones(len(P), dtype=bool)
    for _ in range(3 * steps):
        k1q, k1v = v, -w2 * np.sin(q)
        k2q, k2v = v + h / 2 * k1v, -w2 * np.sin(q + h / 2 * k1q)
        k3q, k3v = v + h / 2 * k2v, -w2 * np.sin(q + h / 2 * k2q)
        k4q, k4v = v + h * k3v, -w2 * np.sin(q + h * k3q)
        q1, v1 = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hit = waiting & (q1 <= 0)
        if hit.any():  # Newton steps on the pendulum itself from the state after the crossing
            tau, qq, vv = t[hit] + h[hit], q1[hit], v1[hit]
            for _ in range(3):
                d = -qq / vv
                a = -w2[hit] * np.sin(qq)
                qq, vv, tau = qq + d * vv + 0.5 * d * d * a, vv + d * a, tau + d
            out[hit] = 4 * tau
            waiting &= ~hit
            if not waiting.any():
                break
        q, v, t = q1, v1, t + h
    return out


class PolynomialSurrogate:
    """Least-squares polynomial in scaled inputs (Chebyshev basis).

    The degree is chosen by leave-one-out cross-validation, so the method gets the same
    chance to adapt to the data as a trained network.
    """

    def __init__(self, degree=None, max_degree=14):
        self.degree, self.max_degree = degree, max_degree

    def _basis(self, X, degree):
        Z = 2 * (X - self.low) / (self.high - self.low) - 1
        T = [np.polynomial.chebyshev.chebvander(Z[:, i], degree) for i in range(2)]
        return np.stack([T[0][:, i] * T[1][:, j] for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)

    def fit(self, X, y):
        self.low, self.high = X.min(axis=0), X.max(axis=0)
        if self.degree is None:
            best = np.inf
            for degree in range(1, self.max_degree + 1):
                A = self._basis(X, degree)
                if A.shape[1] > 0.75 * len(X):
                    break
                Q, _ = np.linalg.qr(A)
                residual = y - Q @ (Q.T @ y)
                loo = float(np.mean((residual / (1 - (Q**2).sum(axis=1))) ** 2))  # exact leave-one-out error
                if loo < best:
                    best, self.degree = loo, degree
        self.coef = np.linalg.lstsq(self._basis(X, self.degree), y, rcond=None)[0]
        return self

    def predict(self, X):
        return self._basis(X, self.degree) @ self.coef


@dataclass
class SurrogateScore:
    name: str
    training_time: float
    query_time: float  # seconds per 1000 queries
    error_inside: float
    max_inside: float
    error_outside: float


@one_blas_thread()
def experiment(samples=60, theta_max=2.2, seed=0, hidden=(20, 20), progress=None):
    """Train three surrogates on the same simulations and compare them with the simulation.

    Training covers amplitudes 0.1 ... ``theta_max`` rad and rod lengths 0.2 ... 2 m. The
    outside test uses amplitudes from ``theta_max`` to 3.0 rad, where the period diverges
    logarithmically towards pi.
    """
    from scipy.stats import qmc

    low, high = np.array([0.1, 0.2]), np.array([theta_max, 2.0])
    X = low + qmc.Sobol(2, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(samples))))[:samples] * (
        high - low
    )
    started = time.perf_counter()
    y = simulated_period(X)
    data_time = time.perf_counter() - started
    rng = np.random.default_rng(seed + 1)
    inside = low + rng.uniform(size=(1000, 2)) * (high - low)
    outside = np.array([theta_max, 0.2]) + rng.uniform(size=(1000, 2)) * np.array([3.0 - theta_max, 1.8])
    truth_in, truth_out = exact_period(inside), exact_period(outside)

    def timed(fn, *args):
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            value = fn(*args)
            best = min(best, time.perf_counter() - t0)
        return value, best

    scores, models = [], {}

    def add(name, model, seconds, predict):
        p, q = timed(predict, inside)
        po = predict(outside)
        models[name] = predict
        scores.append(
            SurrogateScore(
                name,
                seconds,
                q,
                relative_l2(p, truth_in),
                float(np.max(np.abs(p / truth_in - 1))),
                relative_l2(po, truth_out),
            )
        )

    p, q = timed(simulated_period, inside)
    scores.append(
        SurrogateScore(
            "Direct simulation",
            0.0,
            q,
            relative_l2(p, truth_in),
            float(np.max(np.abs(p / truth_in - 1))),
            relative_l2(simulated_period(outside), truth_out),
        )
    )
    t0 = time.perf_counter()
    poly = PolynomialSurrogate().fit(X, y)
    add(f"Polynomial, degree {poly.degree}", poly, time.perf_counter() - t0, poly.predict)
    t0 = time.perf_counter()
    scaled = lambda Z: 2 * (Z - low) / (high - low) - 1  # noqa: E731
    rbf = RBFInterpolator(scaled(X), y, kernel="cubic")
    add("Cubic radial basis functions", rbf, time.perf_counter() - t0, lambda Z: rbf(scaled(Z)))
    if progress is not None:
        progress(0.3)
    net = Regressor(hidden, seed, l2=1e-10, max_iter=4000).fit(X, y)
    add(f"Neural network {'x'.join(map(str, hidden))}", net, net.training_time, lambda Z: net.predict(Z)[:, 0])
    return {
        "X": X,
        "y": y,
        "data_time": data_time,
        "scores": scores,
        "models": models,
        "theta_max": theta_max,
        "low": low,
        "high": high,
    }
