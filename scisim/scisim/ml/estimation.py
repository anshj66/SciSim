r"""Parameter estimation from noisy data: least squares with an ODE solver, and inverse PINNs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from . import pinn

EQUATIONS = (
    r"\hat p=\arg\min_p\sum_i\frac{|y(t_i;p)-y_i^{\rm obs}|^2}{\sigma^2}",
    r"\mathrm{Cov}(\hat p)\approx s^2\,(J^{\mathsf T}J)^{-1},\qquad s^2=\frac{\|r\|^2}{n-n_p}",
)
ASSUMPTIONS = (
    "Independent Gaussian measurement noise with equal variance",
    "The model structure is known; only its coefficients are not",
    "Standard errors come from the linearised model at the optimum",
)


@dataclass
class Estimate:
    """Fitted parameter values with their uncertainty and cost."""

    method: str
    values: dict
    stderr: dict | None
    seconds: float
    evaluations: int
    prediction: np.ndarray
    converged: bool

    def relative_errors(self, truth) -> dict:
        return {k: abs(v / truth[k] - 1) for k, v in self.values.items()}


def synthetic_data(system, y0, t, observed=(0,), noise=0.02, seed=0):
    """Observations of selected components with Gaussian noise.

    ``noise`` is relative to the standard deviation of each observed component.
    Returns ``(noisy, clean, sigma)``, each of shape ``(len(observed), len(t))`` or ``(len(observed),)``.
    """
    clean = trajectory(system, y0, t)[list(observed)]
    sigma = noise * clean.std(axis=1)
    rng = np.random.default_rng(seed)
    return clean + sigma[:, None] * rng.normal(size=clean.shape), clean, sigma


def trajectory(system, y0, t, rtol=1e-8):
    """Solution at the times ``t``; the first entry of ``y0`` is the state at ``t[0]``."""
    sol = solve_ivp(
        system.rhs, (t[0], t[-1]), np.asarray(y0, dtype=float), t_eval=t, method="DOP853", rtol=rtol, atol=1e-10
    )
    if not sol.success or sol.y.shape[1] != len(t):
        return np.full((system.n, len(t)), 1e6)
    return sol.y


def fit_least_squares(system, names, t, data, guess, y0, observed=(0,), sigma=None) -> Estimate:
    """Levenberg-type fit in which every residual evaluation solves the ODE.

    Parameters are searched in logarithms, so they stay positive and badly scaled guesses
    are harmless.
    """
    observed, weight = list(observed), 1.0 if sigma is None else 1 / np.asarray(sigma)[:, None]
    calls = 0

    def residuals(logs):
        nonlocal calls
        calls += 1
        clone = system.with_params()
        for name, value in zip(names, np.exp(logs)):
            setattr(clone.p, name, float(value))
        return ((trajectory(clone, y0, t)[observed] - data) * weight).ravel()

    started = time.perf_counter()
    start = np.log([float(guess[n]) for n in names])
    fit = least_squares(residuals, start, x_scale=1.0, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    seconds = time.perf_counter() - started
    dof = max(1, fit.fun.size - len(names))
    values = np.exp(fit.x)
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (fit.fun @ fit.fun) / dof
        err = dict(zip(names, (np.sqrt(np.diag(cov)) * values).tolist()))
    except np.linalg.LinAlgError:
        err = None
    prediction = (fit.fun.reshape(len(observed), -1) / weight) + data
    return Estimate(
        "Least squares with ODE solver",
        dict(zip(names, values.tolist())),
        err,
        seconds,
        calls,
        prediction,
        bool(fit.success),
    )


def fit_inverse_pinn(
    problem,
    t,
    data,
    guess,
    *,
    data_weight=None,
    seed=0,
    adam=1000,
    lbfgs=3000,
    width=20,
    progress=None,
    time_limit=None,
) -> Estimate:
    """Learn the unknown coefficients of a PINN problem together with the solution.

    The initial state is taken as known, exactly as in :func:`fit_least_squares`.
    """
    names = problem.unknown
    X = np.asarray(t, dtype=float)[:, None]
    result = pinn.train(
        problem,
        unknown=names,
        guess=guess,
        data=(X, np.asarray(data, dtype=float)),
        data_weight=data_weight or 1.0,
        adam=adam,
        lbfgs=lbfgs,
        seed=seed,
        width=width,
        progress=progress,
        time_limit=time_limit,
    )
    return Estimate(
        "Inverse PINN", result.learned, None, result.training_time, result.evaluations, result.predict(X)[None], True
    )


def oscillator_experiment(omega=3.0, gamma=0.25, T=4.0, samples=40, noise=0.05, seed=0, guess=None, progress=None):
    """Recover frequency and damping from noisy positions, by both methods on the same data."""
    from ..mechanics.oscillators import DampedOscillator

    problem = pinn.Oscillator(omega=omega, gamma=gamma, T=T)
    truth = {"omega": omega, "gamma": gamma}
    guess = guess or {"omega": 1.4 * omega, "gamma": 3 * max(gamma, 0.05)}
    t = np.linspace(0, T, samples + 1)
    clean = problem.exact(t[:, None])
    sigma = noise * clean.std()
    data = clean + sigma * np.random.default_rng(seed).normal(size=t.size)

    class Model(DampedOscillator):
        """Damped oscillator parametrised by omega and gamma."""

        def rhs(self, time_, y):
            return np.stack([y[1], -(self.p.omega**2) * y[0] - 2 * self.p.gamma * y[1], 0 * y[0]])

        def with_params(self, **changes):
            clone = type(self)()
            vars(clone.p).update({**vars(self.p), **changes})
            return clone

    model = Model()
    model.p.omega, model.p.gamma = omega, gamma
    classic = fit_least_squares(
        model, ("omega", "gamma"), t, data[None], guess, [1.0, 0.0, 0.0], sigma=[max(sigma, 1e-12)]
    )
    neural = fit_inverse_pinn(problem, t, data, guess, seed=seed, progress=progress)
    return {
        "t": t,
        "data": data,
        "clean": clean,
        "sigma": sigma,
        "truth": truth,
        "guess": guess,
        "estimates": [classic, neural],
    }
