"""Add a model of your own: a magnetic pendulum bob on a spring with a cubic term."""

import numpy as np
from _common import OUT

from scisim import simulate
from scisim.core.parameters import Param
from scisim.core.state import StateVar
from scisim.core.system import Invariant, SecondOrderSystem, check_dimensions


class CubicSpring(SecondOrderSystem):
    """m x'' = -k x - b x^3. ``SecondOrderSystem`` needs only the acceleration."""

    id, title, lab = "cubic-spring", "Cubic spring", "mechanics"
    params = (
        Param("m", 0.5, "kg", "Mass", "m", 0.01, 10),
        Param("k", 4.0, "N/m", "Stiffness", "k", 0, 100),
        Param("b", 3.0, "N/m^3", "Cubic stiffness", "b", 0, 100),
    )
    states = (StateVar("x", 1.0, "m", "Position", "x", -5, 5), StateVar("v", 0.0, "m/s", "Velocity", "v", -20, 20))
    default_t_end, default_dt, default_solver = 20.0, 0.005, "verlet"

    def accel(self, q):
        p = self.p
        return -(p.k * q + p.b * q**3) / p.m

    def energy(self, t, y):
        p, (x, v) = self.p, y
        return p.m * v**2 / 2 + p.k * x**2 / 2 + p.b * x**4 / 4

    def invariants(self):
        return [Invariant("Energy", "J", self.energy, "E")]


model = CubicSpring()
for check in check_dimensions(model):  # adding newtons to metres would fail here
    print(f"{'ok ' if check.ok else 'BAD'} {check.item}")
run = simulate(model)
print(
    f"energy drift {run.conservation[0].max_drift:.1e}, global error {run.error.maximum:.1e} ({run.error.description})"
)
crossings = run.t[:-1][(run.y[0, :-1] < 0) & (run.y[0, 1:] >= 0)]
print(
    f"period {np.diff(crossings).mean():.4f} s; without the cubic term it would be {2 * np.pi * np.sqrt(0.5 / 4):.4f} s"
)
run.export(OUT / "10_cubic_spring.csv")
