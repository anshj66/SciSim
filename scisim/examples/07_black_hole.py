"""Where Newton's theory stops working: orbits, light and clocks near a mass."""

import numpy as np
from _common import plt, save

from scisim import simulate
from scisim.catalog import get_system
from scisim.relativity import astro
from scisim.relativity import schwarzschild as sch

L, E = 3.9, 0.9667
run = simulate(get_system("schwarzschild-orbit", L=L, E=E), t_end=4000.0)
r, phi = run.y[0], run.y[1]
b = np.geomspace(5.25, 200, 80)
exact = np.array([float(sch.deflection_integral(v)) for v in b])
fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.4))
left.plot(r * np.cos(phi), r * np.sin(phi), lw=0.8)
left.add_patch(plt.Circle((0, 0), 2, color="#191919"))
left.set(aspect="equal", xlabel="x (GM/c²)", ylabel="y (GM/c²)", title="Bound orbit in the exact metric")
right.loglog(b, np.degrees(exact), label="exact")
right.loglog(b, np.degrees(4 / b), "--", label="weak field, 4GM/(c²b)")
right.loglog(b, np.degrees(2 / b), ":", label="Newtonian particle at speed c")
right.set(xlabel="Impact parameter (GM/c²)", ylabel="Deflection of light (degrees)", title="Light passing the hole")
right.legend()
save(fig, "07_black_hole.png")
print(f"Mercury: {astro.advance_per_century('Mercury'):.2f} arcseconds per century (observed relativistic part: 43.0)")
print(f"Light at the Sun's edge: {astro.solar_deflection():.3f} arcseconds")
print(f"Relative energy error along the orbit: {run.conservation[0].max_drift:.0e}")
