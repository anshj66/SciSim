"""The same equation solved twice: by training a network and by a conventional solver."""

import numpy as np
from _common import plt, save

from scisim.ml import pinn

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, omega in zip(axes, (4.0, 16.0)):
    problem = pinn.PROBLEMS["oscillator"](omega=omega)
    net = pinn.train(problem, adam=300, lbfgs=1000, seed=0)
    c = pinn.compare(net, repeats=2, max_seconds=0.5)
    t = np.linspace(problem.low[0], problem.high[0], 500)[:, None]
    ax.plot(t, np.ravel(problem.exact(t)), label="exact")
    ax.plot(t, np.ravel(net.predict(t)), "--", label="network")
    ax.set(xlabel="Time", title=f"Frequency {omega:g}: error {100 * net.metrics['relative_l2']:.2g} %")
    print(f"Frequency {omega:g}: {c['verdict']}")
axes[0].set_ylabel("Displacement")
axes[0].legend()
save(fig, "08_network_against_solver.png")
