"""Time integrators, written from their defining formulas.

Every solver provides ``make_step(system, f)`` returning ``step(t, y, h) -> y_new``.
The step functions accept a single state ``(n,)`` or an ensemble ``(n, m)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class SolverError(RuntimeError):
    """The integration could not continue (no convergence, step size underflow)."""


class SolverNotApplicable(ValueError):
    """The solver's assumptions do not hold for this system."""


@dataclass(frozen=True)
class Tableau:
    """Butcher tableau of a Runge-Kutta method, with an optional embedded error estimate."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    b_err: np.ndarray | None = None  # b - b_hat
    error_order: int = 0

    def stability_function(self, z):
        """R(z) such that one step on y' = lambda*y multiplies y by R(h*lambda)."""
        z = np.asarray(z, dtype=complex)
        s = len(self.b)
        one = np.ones(s)
        out = np.empty(z.shape, dtype=complex)
        for idx, value in np.ndenumerate(z):
            out[idx] = 1 + value * self.b @ np.linalg.solve(np.eye(s) - value * self.A, one)
        return out


class CountedFunction:
    """Wraps a right-hand side and counts how often it is evaluated."""

    __slots__ = ("fn", "calls")

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.fn(*args)


@dataclass
class OdeSolver:
    """Metadata shared by all integrators."""

    id: str
    name: str
    order: int
    family: str  # explicit, symplectic, implicit, adaptive, reference
    formula: str
    summary: str
    stability: str
    evals_per_step: int
    symplectic: bool = False
    adaptive: bool = False
    needs_separable: bool = False
    tableau: Tableau | None = None

    def check(self, system) -> None:
        if self.needs_separable and "separable" not in system.traits:
            raise SolverNotApplicable(
                f"{self.name} needs forces that depend on position only (q'' = a(q)); "
                f"{system.title or system.id} does not have that form. "
                "Use implicit midpoint for non-separable Hamiltonians, or RK4 or adaptive RK otherwise."
            )

    def rate(self, system):
        """The function this solver evaluates: accelerations or the full right-hand side."""
        return system.accel if self.needs_separable else system.rhs

    def make_step(self, system, f):
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "order": self.order,
            "family": self.family,
            "formula": self.formula,
            "summary": self.summary,
            "stability": self.stability,
            "evals_per_step": self.evals_per_step,
            "symplectic": self.symplectic,
            "adaptive": self.adaptive,
        }


# --------------------------------------------------------------------------------------
# Explicit Runge-Kutta methods with a fixed step
# --------------------------------------------------------------------------------------


class Euler(OdeSolver):
    def make_step(self, system, f):
        def step(t, y, h):
            return y + h * f(t, y)

        return step


class Midpoint(OdeSolver):
    def make_step(self, system, f):
        def step(t, y, h):
            return y + h * f(t + h / 2, y + h / 2 * f(t, y))

        return step


class RungeKutta4(OdeSolver):
    def make_step(self, system, f):
        def step(t, y, h):
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h / 2 * k1)
            k3 = f(t + h / 2, y + h / 2 * k2)
            k4 = f(t + h, y + h * k3)
            return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        return step


# --------------------------------------------------------------------------------------
# Symplectic methods
# --------------------------------------------------------------------------------------


class SymplecticEuler(OdeSolver):
    def make_step(self, system, f):
        def step(t, y, h):
            n = y.shape[0] // 2
            v = y[n:] + h * f(y[:n])
            return np.concatenate([y[:n] + h * v, v])

        return step


@dataclass
class VerletComposition(OdeSolver):
    """Symmetric composition of Störmer-Verlet steps with sub-steps ``w_i * h``.

    ``weights = (1,)`` is Störmer-Verlet itself; Yoshida's weights cancel the leading
    error terms and raise the order while keeping the map symplectic.
    """

    weights: tuple = (1.0,)

    def make_step(self, system, f):
        kicks = [w for w in self.weights]
        cache = {"y": None, "a": None}

        def step(t, y, h):
            n = y.shape[0] // 2
            q, v = y[:n], y[n:]
            a = cache["a"] if cache["y"] is y else f(q)
            for w in kicks:
                v = v + 0.5 * w * h * a
                q = q + w * h * v
                a = f(q)
                v = v + 0.5 * w * h * a
            out = np.concatenate([q, v])
            cache["y"], cache["a"] = out, a
            return out

        return step


@dataclass
class GaussCollocation(OdeSolver):
    """Gauss-Legendre collocation: symplectic for every Hamiltonian, separable or not.

    The stage equations are solved by fixed-point iteration, with Newton iteration as a
    fallback when the step is too large for the fixed point to contract.
    """

    def make_step(self, system, f):
        A, b, c = self.tableau.A, self.tableau.b, self.tableau.c
        s = len(b)

        def newton(t, y, h, K):
            n = y.shape[0]
            for _ in range(12):
                stages = [y + h * sum(A[i, j] * K[j] for j in range(s)) for i in range(s)]
                residual = np.concatenate([K[i] - f(t + c[i] * h, stages[i]) for i in range(s)])
                jacs = [system.jacobian(t + c[i] * h, stages[i]) for i in range(s)]
                M = np.eye(s * n)
                for i in range(s):
                    for j in range(s):
                        M[i * n : (i + 1) * n, j * n : (j + 1) * n] -= h * A[i, j] * jacs[i]
                delta = np.linalg.solve(M, -residual).reshape(s, n)
                K = K + delta
                if np.max(np.abs(h * delta)) <= 1e-14 * (1 + np.max(np.abs(y))):
                    return K
            raise SolverError(f"{self.name}: stage equations did not converge at t = {t:g}; reduce the time step")

        def step(t, y, h):
            k = f(t, y)
            K = np.stack([k] * s)
            previous = np.inf
            for iteration in range(60):
                new = np.stack([f(t + c[i] * h, y + h * np.tensordot(A[i], K, axes=1)) for i in range(s)])
                change = np.max(np.abs(h * (new - K)))
                K = new
                if not np.isfinite(change):
                    break
                if change <= 1e-15 * (1 + np.max(np.abs(y))) or (
                    iteration > 4 and change >= previous and change < 1e-13 * (1 + np.max(np.abs(y)))
                ):
                    return y + h * np.tensordot(b, K, axes=1)
                previous = change
            if y.ndim > 1:
                raise SolverError(f"{self.name}: fixed-point iteration did not converge; reduce the time step")
            return y + h * np.tensordot(b, newton(t, y, h, np.stack([k] * s)), axes=1)

        return step


# --------------------------------------------------------------------------------------
# Adaptive embedded pairs
# --------------------------------------------------------------------------------------


@dataclass
class EmbeddedRungeKutta(OdeSolver):
    """Embedded Runge-Kutta pair with proportional-integral step-size control."""

    interpolant: np.ndarray | None = field(default=None, repr=False)

    def make_step(self, system, f):
        """A fixed step of the propagating formula (used for order and stability tests)."""
        A, b, c = self.tableau.A, self.tableau.b, self.tableau.c

        def step(t, y, h):
            K = [f(t, y)]
            for i in range(1, len(b)):
                K.append(f(t + c[i] * h, y + h * sum(a * k for a, k in zip(A[i], K) if a)))
            return y + h * sum(bi * k for bi, k in zip(b, K) if bi)

        return step

    def integrate(
        self,
        f,
        y0,
        t0,
        t1,
        t_eval,
        rtol,
        atol,
        *,
        first_step=None,
        max_step=np.inf,
        max_steps=2_000_000,
        stop=None,
        progress=None,
    ):
        """Integrate from ``t0`` to ``t1``; returns values at ``t_eval`` and the step log."""
        A, b, c = self.tableau.A, self.tableau.b, self.tableau.c
        e = self.tableau.b_err
        s, k_err = len(b), self.tableau.error_order + 1
        direction = 1.0 if t1 >= t0 else -1.0
        n = y0.size
        K = np.zeros((s, n))
        y, t = y0.astype(float).copy(), float(t0)
        K[0] = f(t, y)

        def norm(x, scale):
            return math.sqrt(float(np.mean((x / scale) ** 2)))

        if first_step is None:  # Hairer, Norsett and Wanner, algorithm II.4
            scale = atol + rtol * np.abs(y)
            d0, d1 = norm(y, scale), norm(K[0], scale)
            h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
            h0 = min(h0, abs(t1 - t0))
            f1 = f(t + direction * h0, y + direction * h0 * K[0])
            d2 = norm(f1 - K[0], scale) / h0
            h1 = max(1e-6, h0 * 1e-3) if max(d1, d2) <= 1e-15 else (0.01 / max(d1, d2)) ** (1 / k_err)
            h = min(100 * h0, h1, abs(t1 - t0), max_step)
        else:
            h = min(first_step, max_step)

        out = np.empty((n, len(t_eval)))
        filled = 0
        while filled < len(t_eval) and direction * (t_eval[filled] - t0) <= 0:
            out[:, filled] = y
            filled += 1
        log_t, log_h, log_e = [], [], []
        rejected, status = 0, "completed"
        err_prev, just_rejected = 1.0, False

        while direction * (t1 - t) > 0:
            if len(log_t) >= max_steps:
                status = f"diverged: more than {max_steps} steps needed (stopped at t = {t:g})"
                break
            h = min(h, max_step, abs(t1 - t))
            if h < 1e-15 * max(1.0, abs(t)) * 10:
                status = f"diverged: step size underflow at t = {t:g} (singularity or stiffness)"
                break
            hs = direction * h
            for i in range(1, s):
                K[i] = f(t + c[i] * hs, y + hs * (A[i, :i] @ K[:i]))
            y_new = y + hs * (b @ K)
            scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
            local = hs * (e @ K)
            err = norm(local, scale)
            if not math.isfinite(err):
                rejected += 1
                h *= 0.1
                just_rejected = True
                continue
            if err > 1.0:
                rejected += 1
                h *= max(0.2, 0.9 * err ** (-1 / k_err))
                just_rejected = True
                continue
            t_new = t1 if abs(t1 - (t + hs)) < 1e-14 * max(1.0, abs(t1)) else t + hs
            f_new = K[-1] if self.tableau.c[-1] == 1.0 and np.array_equal(A[-1], b) else f(t_new, y_new)
            while filled < len(t_eval) and direction * (t_eval[filled] - t_new) <= 0:
                theta = (t_eval[filled] - t) / hs
                out[:, filled] = self._dense(y, y_new, K, f_new, hs, theta)
                filled += 1
            log_t.append(t_new)
            log_h.append(h)
            log_e.append(float(np.max(np.abs(local))))
            t, y = t_new, y_new
            K[0] = f_new
            if stop is not None:
                reason = stop(t, y)
                if reason:
                    status = f"stopped: {reason} at t = {t:g}"
                    break
            grow = 0.9 * max(err, 1e-10) ** (-0.7 / k_err) * err_prev ** (0.4 / k_err)
            h *= min(1.0 if just_rejected else 5.0, max(0.2, grow))
            err_prev, just_rejected = max(err, 1e-4), False
            if progress is not None and len(log_t) % 500 == 0:
                progress(abs((t - t0) / (t1 - t0)))
        log = {"t": np.array(log_t), "h": np.array(log_h), "local_error": np.array(log_e)}
        if status.startswith("stopped"):
            log["end"] = (t, y)
        return out[:, :filled], filled, status, rejected, log

    def _dense(self, y0, y1, K, f1, h, theta):
        if theta >= 1.0:
            return y1.copy()
        if self.interpolant is not None:
            powers = theta ** np.arange(1, self.interpolant.shape[1] + 1)
            return y0 + h * (self.interpolant @ powers) @ K
        # cubic Hermite interpolation, third-order accurate
        d = y1 - y0
        return (
            (1 - theta) * y0
            + theta * y1
            + theta * (theta - 1) * ((1 - 2 * theta) * d + (theta - 1) * h * K[0] + theta * h * f1)
        )


@dataclass
class ScipySolver(OdeSolver):
    """SciPy integrators, kept as an implementation independent of the ones above."""

    method: str = "DOP853"

    def integrate(self, f, y0, t0, t1, t_eval, rtol, atol, *, jac=None, stop=None, **_):
        from scipy.integrate import solve_ivp

        events = None
        if stop is not None:

            def ended(t, y):
                return 0.0 if stop(t, y) else 1.0

            ended.terminal = True
            events = ended
        kwargs = {"jac": jac} if self.method == "Radau" and jac is not None else {}
        sol = solve_ivp(
            f,
            (t0, t1),
            y0,
            method=self.method,
            t_eval=t_eval,
            rtol=max(rtol, 2.3e-14),
            atol=atol,
            dense_output=False,
            events=events,
            **kwargs,
        )
        if not sol.success:
            status = f"diverged: {sol.message}"
        elif sol.status == 1:
            status = f"stopped: {stop(sol.t_events[0][0] + 1e-9, sol.y_events[0][0]) or 'end condition'} at t = {sol.t_events[0][0]:g}"
        else:
            status = "completed"
        end = {"end": (float(sol.t_events[0][0]), sol.y_events[0][0])} if sol.status == 1 else {}
        return sol.y, sol.y.shape[1], status, 0, end

    def make_step(self, system, f):
        raise SolverNotApplicable(f"{self.name} chooses its own steps; use it through simulate()")


# --------------------------------------------------------------------------------------
# Coefficients
# --------------------------------------------------------------------------------------


def _tab(A, b, c, b_hat=None, error_order=0):
    s = len(b)
    full = np.zeros((s, s))
    for i, row in enumerate(A):
        full[i, : len(row)] = row
    b = np.array(b, dtype=float)
    return Tableau(
        full, b, np.array(c, dtype=float), None if b_hat is None else b - np.array(b_hat, dtype=float), error_order
    )


_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_B = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0]
_DP_BHAT = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]
# Shampine's fourth-order interpolant for the Dormand-Prince pair
_DP_P = np.array(
    [
        [1, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432],
        [0, 0, 0, 0],
        [0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799],
        [0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072],
        [0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632],
        [0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
        [0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423],
    ]
)


def _yoshida(*w):
    """Symmetric weights (w_m, ..., w_1, w_0, w_1, ..., w_m) with w_0 = 1 - 2*sum(w)."""
    return tuple(reversed(w)) + (1 - 2 * sum(w),) + tuple(w)


_CBRT2 = 2 ** (1 / 3)
_SQ3 = math.sqrt(3)

_ALL = [
    Euler(
        "euler",
        "Euler",
        1,
        "explicit",
        r"y_{n+1} = y_n + h\,f(t_n, y_n)",
        "One slope per step. Useful as the simplest reference point; its energy error grows without bound on oscillators.",
        r"Stable only inside |1+z| < 1. Unstable for any h on undamped oscillations (z = i\omega h).",
        1,
        tableau=_tab([[]], [1], [0]),
    ),
    Midpoint(
        "midpoint",
        "Explicit midpoint",
        2,
        "explicit",
        r"y_{n+1} = y_n + h\,f\!\left(t_n+\tfrac h2,\; y_n+\tfrac h2 f(t_n,y_n)\right)",
        "Second order for two evaluations per step.",
        r"Real axis limit z = -2. Weakly unstable on the imaginary axis (growth of order (\omega h)^4/8 per step).",
        2,
        tableau=_tab([[], [0.5]], [0, 1], [0, 0.5]),
    ),
    RungeKutta4(
        "rk4",
        "Runge-Kutta 4",
        4,
        "explicit",
        r"y_{n+1} = y_n + \tfrac h6 (k_1 + 2k_2 + 2k_3 + k_4)",
        "The usual general-purpose fixed-step method: accurate over short and moderate times, with a slow secular energy drift.",
        r"Real axis limit z = -2.785; imaginary axis limit |z| = 2\sqrt{2} = 2.828.",
        4,
        tableau=_tab([[], [0.5], [0, 0.5], [0, 0, 1]], [1 / 6, 1 / 3, 1 / 3, 1 / 6], [0, 0.5, 0.5, 1]),
    ),
    SymplecticEuler(
        "symplectic-euler",
        "Symplectic Euler",
        1,
        "symplectic",
        r"v_{n+1} = v_n + h\,a(q_n),\quad q_{n+1} = q_n + h\,v_{n+1}",
        "First order, but it conserves phase-space area exactly, so the energy error stays bounded.",
        r"Stable for \omega h < 2 on a harmonic oscillator.",
        1,
        symplectic=True,
        needs_separable=True,
    ),
    VerletComposition(
        "verlet",
        "Störmer-Verlet",
        2,
        "symplectic",
        r"v_{n+\frac12} = v_n + \tfrac h2 a(q_n),\; q_{n+1} = q_n + h v_{n+\frac12},\; v_{n+1} = v_{n+\frac12} + \tfrac h2 a(q_{n+1})",
        "Second order, symplectic and time-reversible for one force evaluation per step. The workhorse of orbital and molecular dynamics.",
        r"Stable for \omega h < 2 on a harmonic oscillator.",
        1,
        symplectic=True,
        needs_separable=True,
        weights=(1.0,),
    ),
    VerletComposition(
        "yoshida4",
        "Yoshida 4",
        4,
        "symplectic",
        r"S_4(h) = S_2(w_1h)\,S_2(w_0h)\,S_2(w_1h),\quad w_1=\frac{1}{2-2^{1/3}},\; w_0=1-2w_1",
        "Fourth order and symplectic: three Verlet sub-steps, the middle one backwards in time.",
        r"Stable for \omega h < 1.573 on a harmonic oscillator.",
        3,
        symplectic=True,
        needs_separable=True,
        weights=_yoshida(1 / (2 - _CBRT2)),
    ),
    VerletComposition(
        "yoshida6",
        "Yoshida 6",
        6,
        "symplectic",
        r"S_6(h) = \prod_i S_2(w_i h)\quad\text{(7 sub-steps, Yoshida's solution A)}",
        "Sixth order and symplectic; pays off when the target error is small.",
        r"Limited to \omega h of roughly 1 to 2 by its negative sub-steps.",
        7,
        symplectic=True,
        needs_separable=True,
        weights=_yoshida(-1.17767998417887, 0.235573213359357, 0.784513610477560),
    ),
    VerletComposition(
        "yoshida8",
        "Yoshida 8",
        8,
        "symplectic",
        r"S_8(h) = \prod_i S_2(w_i h)\quad\text{(15 sub-steps, Yoshida's solution D)}",
        "Eighth order and symplectic; used here to push truncation error below round-off.",
        r"Limited to moderate \omega h by its negative sub-steps.",
        15,
        symplectic=True,
        needs_separable=True,
        weights=_yoshida(
            0.102799849391985,
            -1.96061023297549,
            1.93813913762276,
            -0.158240635368243,
            -1.44485223686048,
            0.253693336566229,
            0.914844246229740,
        ),
    ),
    GaussCollocation(
        "implicit-midpoint",
        "Implicit midpoint",
        2,
        "implicit",
        r"y_{n+1} = y_n + h\,f\!\left(t_n+\tfrac h2,\; \tfrac{y_n+y_{n+1}}{2}\right)",
        "Second order and symplectic for every Hamiltonian, including non-separable ones such as the double pendulum in canonical variables.",
        r"A-stable: |R(z)| \le 1 for all Re z \le 0, and |R(i\omega h)| = 1 exactly.",
        8,
        symplectic=True,
        tableau=_tab([[0.5]], [1], [0.5]),
    ),
    GaussCollocation(
        "gauss4",
        "Gauss-Legendre 4",
        4,
        "implicit",
        r"\text{two-stage collocation at } c = \tfrac12 \mp \tfrac{\sqrt3}{6}",
        "Fourth order, symplectic for every Hamiltonian and A-stable; each step solves for two implicit stages.",
        r"A-stable, with |R(i\omega h)| = 1 exactly.",
        16,
        symplectic=True,
        tableau=Tableau(
            np.array([[1 / 4, 1 / 4 - _SQ3 / 6], [1 / 4 + _SQ3 / 6, 1 / 4]]),
            np.array([0.5, 0.5]),
            np.array([0.5 - _SQ3 / 6, 0.5 + _SQ3 / 6]),
        ),
    ),
    EmbeddedRungeKutta(
        "rk45",
        "Adaptive RK 5(4)",
        5,
        "adaptive",
        r"h_{\rm new} = 0.9\,h\,\varepsilon_n^{-0.7/5}\,\varepsilon_{n-1}^{0.4/5}",
        "Dormand-Prince pair. It estimates the local error at every step and picks the step size to meet the tolerance.",
        r"Explicit: the controller cuts the step when stiffness limits stability.",
        6,
        adaptive=True,
        tableau=_tab(_DP_A, _DP_B, [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1], _DP_BHAT, 4),
        interpolant=_DP_P,
    ),
    EmbeddedRungeKutta(
        "rk23",
        "Adaptive RK 3(2)",
        3,
        "adaptive",
        r"h_{\rm new} = 0.9\,h\,\varepsilon_n^{-0.7/3}\,\varepsilon_{n-1}^{0.4/3}",
        "Bogacki-Shampine pair, efficient at loose tolerances.",
        r"Explicit: the controller cuts the step when stiffness limits stability.",
        3,
        adaptive=True,
        tableau=_tab(
            [[], [1 / 2], [0, 3 / 4], [2 / 9, 1 / 3, 4 / 9]],
            [2 / 9, 1 / 3, 4 / 9, 0],
            [0, 1 / 2, 3 / 4, 1],
            [7 / 24, 1 / 4, 1 / 3, 1 / 8],
            2,
        ),
    ),
    ScipySolver(
        "dop853",
        "SciPy DOP853",
        8,
        "reference",
        r"\text{Dormand-Prince } 8(5,3)",
        "SciPy's eighth-order adaptive method. An independent implementation used as the reference solution.",
        "Explicit.",
        12,
        adaptive=True,
        method="DOP853",
    ),
    ScipySolver(
        "radau",
        "SciPy Radau IIA",
        5,
        "reference",
        r"\text{three-stage implicit Radau IIA}",
        "SciPy's implicit fifth-order method for stiff problems.",
        "L-stable.",
        9,
        adaptive=True,
        method="Radau",
    ),
]

SOLVERS = {s.id: s for s in _ALL}


def get_solver(solver) -> OdeSolver:
    if isinstance(solver, OdeSolver):
        return solver
    try:
        return SOLVERS[solver]
    except KeyError:
        raise ValueError(f"unknown solver {solver!r}; available: {', '.join(SOLVERS)}") from None
