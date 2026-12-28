"""Scientific machine-learning checks."""

import numpy as np

from ..ml import estimation, pinn, surrogate, sysid
from ..ml.network import JetMLP
from .registry import check

LAB = "machine learning"


@check(LAB, "Network derivatives", "cross-check", "Input derivatives of the network against central differences", 1e-6)
def network_jets():
    net = JetMLP((2, 12, 12, 1), [0, 0], [1, 2], (0, 1), (0, 1))
    th, X, h = net.init(3), np.random.default_rng(0).uniform(0.1, 0.9, (20, 2)), 1e-4
    J, _ = net.forward(th, X)
    f = lambda d: net(th, X + d)[:, 0]  # noqa: E731
    e = np.eye(2) * h
    num = np.stack(
        [
            f(0),
            (f(e[0]) - f(-e[0])) / (2 * h),
            (f(e[1]) - f(-e[1])) / (2 * h),
            (f(e[0]) - 2 * f(0) + f(-e[0])) / h**2,
            (f(e[1]) - 2 * f(0) + f(-e[1])) / h**2,
        ]
    )
    return J[:, :, 0], num


@check(LAB, "PINN loss", "cross-check", "Gradient of the loss against central differences for every problem", 1e-6)
def loss_gradients():
    worst = 0.0
    for cls in pinn.PROBLEMS.values():
        p = cls()
        for constraint in ("hard", "soft") if getattr(p, "hard", True) else ("soft",):
            X = pinn.collocation_points(p, 16, 1)
            net = JetMLP((len(p.inputs), 6, 6, 1), p.low, p.high, p.first, p.second)
            loss = pinn.Loss(p, net, X, constraint, data=(X[:5], np.ones(5)), unknown=p.unknown)
            z = np.concatenate([net.init(2), 0.1 * np.ones(len(p.unknown))])
            _, g = loss(z)
            pick = np.random.default_rng(0).choice(len(z), 25, replace=False)
            num = [(loss(z + 1e-6 * np.eye(len(z))[k])[0] - loss(z - 1e-6 * np.eye(len(z))[k])[0]) / 2e-6 for k in pick]
            worst = max(worst, float(np.max(np.abs(np.array(num) - g[pick])) / np.max(np.abs(g))))
    return worst, 0.0


@check(
    LAB, "PINN", "analytic", "Hard-constraint ansatz satisfies initial and boundary data exactly", 1e-12, absolute=True
)
def ansatz_exact():
    worst = 0.0
    for name in ("decay", "oscillator", "pendulum", "heat", "burgers", "poisson"):
        p = pinn.PROBLEMS[name]()
        net = JetMLP((len(p.inputs), 6, 1), p.low, p.high, p.first, p.second)
        for X, jet, target in p.conditions():
            u = pinn._fields(p, X, [j[:, 0] for j in net.forward(net.init(5), X)[0]], "hard")[jet]
            worst = max(worst, float(np.max(np.abs(u - target))))
    return worst, 0.0


@check(
    LAB,
    "PINN",
    "analytic",
    "Trained solutions of the decay and heat equations (relative L2 error)",
    1e-3,
    absolute=True,
    slow=True,
)
def pinn_solutions():
    return [pinn.train(name, adam=200, lbfgs=600).metrics["relative_l2"] for name in ("decay", "heat")], [0.0, 0.0]


@check(LAB, "Parameter estimation", "analytic", "Noise-free data return the true coefficients (least squares)", 1e-6)
def estimation_exact():
    p = estimation.oscillator_experiment.__defaults__
    omega, gamma = p[0], p[1]
    t = np.linspace(0, 4, 41)
    problem = pinn.Oscillator(omega=omega, gamma=gamma, T=4.0)
    data = problem.exact(t[:, None])
    from ..mechanics.oscillators import DampedOscillator

    fit = estimation.fit_least_squares(
        DampedOscillator(m=1.0, k=omega**2, c=2 * gamma), ("k", "c"), t, data[None], {"k": 15.0, "c": 1.0}, [1.0, 0, 0]
    )
    return [fit.values["k"], fit.values["c"]], [omega**2, 2 * gamma]


@check(
    LAB,
    "Parameter estimation",
    "cross-check",
    "Quoted standard errors cover the truth at the expected rate (68 % within one)",
    0.12,
    absolute=True,
    slow=True,
)
def estimation_coverage():
    from ..mechanics.oscillators import DampedOscillator

    s, t = DampedOscillator(m=1.0, k=9.0, c=0.5), np.linspace(0, 4, 31)
    hits = 0
    for seed in range(120):
        noisy, _, sigma = estimation.synthetic_data(s, [1.0, 0, 0], t, noise=0.05, seed=seed)
        fit = estimation.fit_least_squares(s, ("k", "c"), t, noisy, {"k": 10.0, "c": 0.6}, [1.0, 0, 0], sigma=sigma)
        hits += abs(fit.values["k"] - 9.0) < fit.stderr["k"]
    return hits / 120, 0.683


@check(
    LAB,
    "System identification",
    "published",
    "SINDy recovers the seven Lorenz coefficients from clean data",
    1e-3,
    source="Brunton et al. 2016",
)
def sindy_lorenz():
    r = sysid.lorenz_experiment(noise=0.0, neural=False)
    if not r["structure_correct"]:
        raise ValueError("wrong terms: " + "; ".join(r["sparse"].equations()))
    return r["sparse"].coefficients, r["truth"]


@check(
    LAB, "Surrogate models", "analytic", "The simulation being approximated is itself accurate (pendulum period)", 1e-6
)
def surrogate_simulation():
    P = np.array([[0.2, 0.5], [1.5, 1.0], [2.9, 2.0]])
    return surrogate.simulated_period(P) / surrogate.exact_period(P), np.ones(3)


@check(LAB, "Surrogate models", "limit", "Small swings have the period 2 pi sqrt(L/g)", 1e-6)
def surrogate_small():
    return surrogate.simulated_period(np.array([[0.001, 1.3]])), 2 * np.pi * np.sqrt(1.3 / surrogate.g)


@check(LAB, "System identification", "limit", "Coefficients of a linear system approach the truth as dt^4", 0.06)
def sindy_order():
    A = np.array([[-0.1, 2.0], [-2.0, -0.1]])

    def error(dt):
        t = np.arange(0, 6, dt)
        X = np.exp(-0.1 * t)[:, None] * np.stack([np.cos(2 * t), -np.sin(2 * t)], axis=1)
        m = sysid.sindy(X, dt, degree=1, threshold=0.05)
        return np.max(np.abs(m.coefficients[1:].T - A))

    e = [error(dt) for dt in (0.04, 0.02)]
    return np.log2(e[0] / e[1]), 4.0
