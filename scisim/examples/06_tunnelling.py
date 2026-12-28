"""A wave packet meets a barrier that is higher than its energy."""

import numpy as np
from _common import plt, save

from scisim.quantum import tunnelling

k0, sigma, V0, a = 3.0, 2.0, 6.0, 1.0
run, transmitted, reflected = tunnelling.simulate_packet(k0=k0, sigma=sigma, V0=V0, a=a, n=2048, frames=120)
plane = float(tunnelling.rectangular(k0**2 / 2, V0, a))
average = tunnelling.packet_average(lambda E: tunnelling.rectangular(E, V0, a), k0, sigma)
print(f"Packet energy {k0**2 / 2:.2f}, barrier {V0:.0f}")
print(
    f"Transmitted: simulation {transmitted:.4f}, exact formula averaged over the packet {average:.4f}, plane wave at the mean energy {plane:.4f}"
)
print(
    f"Transmitted plus reflected: {transmitted + reflected:.10f}; largest norm error {np.abs(run.norm - 1).max():.0e}"
)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for i, style in ((0, "-"), (len(run.t) // 2, "--"), (-1, "-.")):
    ax.plot(run.x, run.density[i], style, label=f"t = {run.t[i]:.1f}")
ax.axvspan(-a / 2, a / 2, color="#d5e7dc", label="barrier")
ax.set(
    xlim=(-45, 45),
    xlabel="Position",
    ylabel="Probability density",
    title=f"{100 * transmitted:.1f} % of the packet gets through",
)
ax.legend()
save(fig, "06_tunnelling.png")
