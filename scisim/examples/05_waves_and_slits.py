"""Two slits, computed from the wave equation, against the sum of Huygens' wavelets."""

import numpy as np
from _common import plt, save

from scisim.em import optics, waves
from scisim.viz import style

lam, d, a = 0.01, 0.036, 0.006
run = waves.wave2d(scene="double-slit", wavelength=lam, separation=d, slit=a, Lx=0.16, Ly=0.16, per_wavelength=10)
column = int(np.argmin(np.abs(run["x"] - (run["x"][run["barrier_index"]] + 0.07))))
measured, y = run["intensity"][column], run["y"] - run["y"].mean()
theory = np.asarray(optics.huygens(y, 0.07, lam, a, d, 2))
fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.3), width_ratios=(1, 1.15))
u = run["u"][-1]
left.pcolormesh(
    100 * run["x"],
    100 * y,
    u.T,
    cmap=style.DIVERGING,
    vmin=-np.percentile(np.abs(u), 99.5),
    vmax=np.percentile(np.abs(u), 99.5),
    rasterized=True,
)
left.set(aspect="equal", xlabel="x (cm)", ylabel="y (cm)", title="Displacement at the end")
left.grid(False)
right.plot(100 * y, measured / measured.max(), label="wave equation")
right.plot(100 * y, theory / theory.max(), "--", label="Huygens' construction")
right.set(xlabel="y (cm)", ylabel="Intensity (largest = 1)", title="Seven centimetres behind the slits", xlim=(-6, 6))
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
save(fig, "05_waves_and_slits.png")
print(f"Points per wavelength 10, steps {run['steps']}, Courant number {run['courant']:.2f}")
