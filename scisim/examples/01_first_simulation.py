"""Run one model, read its checks and save the data."""

from _common import OUT, plt, save

from scisim import simulate
from scisim.catalog import get_system

# The planet's year is one year long; at e = 0.5 it moves three times faster at its closest point.
orbit = get_system("kepler")
result = simulate(orbit, {"x": 0.5, "y": 0.0, "vx": 0.0, "vy": 10.88}, t_end=5.0, dt=0.001, solver="verlet")

print(result.status, "after", result.stats["steps"], "steps")
for check in result.conservation:
    print(f"  {check.name}: largest relative drift {check.max_drift:.1e}")
print(f"  global error at most {result.error.maximum:.1e} ({result.error.description})")
print("  data:", result.export(OUT / "01_orbit.csv"))

fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.2))
left.plot(result.y[0], result.y[1])
left.plot(0, 0, "o", color="#191919")
left.set(aspect="equal", xlabel="x (AU)", ylabel="y (AU)", title="Orbit around the Sun")
right.semilogy(result.t[1:], result.error.values[1:], label="global error")
right.semilogy(result.t[1:], abs(result.conservation[0].relative[1:]), "--", label="energy drift")
right.set(xlabel="Time (yr)", ylabel="Relative size", title="How far the computed orbit can be trusted")
right.legend()
save(fig, "01_orbit.png")
