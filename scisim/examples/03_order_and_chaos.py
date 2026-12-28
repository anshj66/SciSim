"""Nearby starts: linear separation in regular motion, exponential separation in chaos."""

from _common import plt, save

from scisim.catalog import get_system
from scisim.nonlinear import lyapunov

pendulum = get_system("double-pendulum")
fig, ax = plt.subplots(figsize=(6, 3.8))
for name, start, style in (
    ("small swing", {"theta1": 0.2, "theta2": 0.28}, "--"),
    ("large swing", {"theta1": 2.0, "theta2": 2.5}, "-"),
):
    pair = lyapunov.separation_growth(pendulum, start, delta=1e-9, t_end=20)
    spectrum = lyapunov.lyapunov_spectrum(pendulum, start, t_total=300, transient=0)
    ax.semilogy(
        pair["t"],
        pair["separation"],
        style,
        label=f"{name}, exponent {spectrum.largest:.3f} ± {spectrum.stderr[0]:.3f} per second",
    )
    print(f"{name}: exponents", ", ".join(f"{v:.3f}" for v in spectrum.exponents))
ax.set(
    xlabel="Time (s)",
    ylabel="Distance between the two runs",
    title="Double pendulum, two starts one part in a billion apart",
)
ax.legend()
save(fig, "03_order_and_chaos.png")
