"""Four solvers with the same number of force evaluations on the same orbit."""

import numpy as np
from _common import plt, save

from scisim import simulate
from scisim.catalog import get_system
from scisim.solvers.ode import SOLVERS

orbit, start = get_system("kepler"), {"x": 0.5, "y": 0.0, "vx": 0.0, "vy": 10.88}
fig, ax = plt.subplots(figsize=(6, 3.8))
for solver, style in (("euler", ":"), ("rk4", "-"), ("verlet", "--"), ("yoshida4", "-.")):
    dt = 0.002 * SOLVERS[solver].evals_per_step  # 500 evaluations per year for everyone
    r = simulate(orbit, start, t_end=200.0, dt=dt, solver=solver, samples=4000, error="none")
    drift = np.maximum.accumulate(np.abs(r.conservation[0].relative))
    ax.loglog(r.t[1:], drift[1:], style, label=SOLVERS[solver].name)
    print(f"{SOLVERS[solver].name:18s} energy drift after 200 years: {drift[-1]:.1e}")
ax.set(
    xlabel="Time (yr)", ylabel="Largest relative energy error so far", title="Same cost, different long-term behaviour"
)
ax.legend()
save(fig, "02_energy_and_solvers.png")
