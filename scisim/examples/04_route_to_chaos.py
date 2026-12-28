"""Period doubling in the logistic map, and the constant hidden in it."""

import numpy as np
from _common import plt, save

from scisim.nonlinear import logistic

r, x = logistic.bifurcation(2.8, 4.0, columns=900, keep=150)
grid = np.linspace(2.8, 4.0, 900)
fig, (top, low) = plt.subplots(2, 1, figsize=(7.2, 5), sharex=True, height_ratios=(2, 1))
top.plot(r, x, ",", color="#257de0", alpha=0.6, rasterized=True)
top.set(ylabel="Long-term values of x", title="Logistic map")
low.plot(grid, logistic.lyapunov(grid, n=4000), lw=1)
low.axhline(0, color="#191919", lw=0.8)
low.set(xlabel="Parameter r", ylabel="Lyapunov exponent", ylim=(-2, 0.8))
save(fig, "04_route_to_chaos.png")
_, ratios = logistic.feigenbaum_estimates(9)
print(
    "Ratios of successive period-doubling intervals:",
    ", ".join(f"{v:.5f}" for v in ratios[-4:]),
    "(Feigenbaum's constant: 4.66920)",
)
