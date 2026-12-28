# User guide

## The explorer

`python -m scisim` starts a small server on your computer and opens the explorer in your browser. Press Ctrl+C in the terminal to stop it.

The page has three parts. On the left you choose a model; the search box filters by name and topic. In the middle are the results. On the right you set up the run. On a phone or a narrow window, *Models* and *Set-up* open the outer parts.

**Set up a run.** Select an example to load a complete set of values, or change single ones. Quick models recompute after every change. Slow ones wait for *Run* and show their progress; *Cancel* stops them. A value outside its allowed range is marked and not used.

**Play it.** *Play*, *Pause*, *Reset*, the slider and the speed menu control one clock for the whole page: the animation, the marks on the time series and the point in the phase portrait move together. The space bar toggles playback.

**See how far to trust it.** The scale below the player runs from 1 (the error is as large as the quantity itself) to 10⁻¹⁶ (machine precision). Its marks move with the clock: the global error of the trajectory at this moment, and the drift of every conserved quantity. In chaotic motion you can watch the correct digits disappear. A note tells you when the error passes a tenth of the motion.

**Choose the solver.** The menu groups the solvers by how well they suit this model and gives the reason. Solvers that cannot be applied, such as Verlet for a system with friction, cannot be selected. Fixed-step solvers take a time step, adaptive ones a tolerance.

**Go further.** Below the results of every mechanical and nonlinear model:

| Button | What it does |
|---|---|
| Nearby start | Runs a second trajectory with a tiny offset, plots the distance and says whether it grows exponentially or like a power of time |
| Lyapunov exponents | Averages the growth rates of small deviations and classifies the motion as chaotic, regular or contracting |
| Equilibria | Lists the known equilibria with their eigenvalues and type |
| Step-size test | Repeats the run with smaller steps and measures the order of the error |
| Compare solvers | Runs every applicable solver with the same step and tolerance |

**Keep it.** *Save experiment* stores the settings and the key numbers. Opening a saved experiment runs it again and tells you whether the numbers were reproduced. *CSV*, *JSON* and *NPZ* download the data at full precision. *Image* saves a plot as PNG, and *Numbers* shows the values behind it.

Under **Theory** every model states its equations, where they come from, assumptions, limiting cases, a table of solvers with reasons, and references.

### Your own potential

*Bound states* and *Wave-packet motion* accept a formula such as `0.5*x**2 + 6*exp(-3*x**2)`. Allowed are numbers, `x`, `+ - * / **`, comparisons, `pi`, `e` and the functions `sin cos tan exp log sqrt abs sinh cosh tanh sign min max step where`. Nothing else is evaluated.

### Research studies and validation

*Research studies* runs the three investigations and shows the report. The quick size takes 15 seconds to two minutes. The full size takes about two minutes for the first two studies and about 20 for the one on neural networks. Reports that you make are listed under *Reports* next to the supplied ones. *Numerical methods, Validation* runs the comparisons with known results.

## The command line

```
python -m scisim                                   open the explorer
python -m scisim list                              models and solvers
python -m scisim solvers double-pendulum           which solver suits a model, and why
python -m scisim run kepler -s x=0.5 -s vy=10.88 --solver yoshida4 --dt 0.001 --time 100 -o orbit.csv
python -m scisim run lorenz -p rho=24 --time 200 --error none
python -m scisim run lorenz -o lorenz.html         interactive plots in one file that needs no internet
python -m scisim validate --report validation.md   every comparison with known results
python -m scisim research a --quick                study a, b, c or all; without --quick the full size
python -m scisim docs                              write docs/MODELS.md and docs/SOLVERS.md
```

`-p name=value` sets a parameter and `-s name=value` an initial condition. `python -m scisim run --help` lists everything else.

## Python

```python
from scisim import simulate
from scisim.catalog import get_system

system = get_system("double-pendulum", m1=2.0)
result = simulate(system, {"theta1": 2.0, "theta2": 2.5}, t_end=10, solver="gauss4", dt=0.002)

result.t, result.y  # times, and an array of shape (states, times)
result.status  # "completed", "diverged at ...", "stopped: ..."
result.error.maximum  # largest global error, relative
result.invariant("Energy")  # drift of a conserved quantity
result.export("run.npz")  # or .csv, .json
```

The labs are ordinary modules:

```python
from scisim.nonlinear.lyapunov import lyapunov_spectrum
from scisim.nonlinear.poincare import poincare_section
from scisim.em.waves import wave1d, wave2d, fdtd1d
from scisim.quantum.stationary import solve_tise
from scisim.quantum.dynamics import evolve
from scisim.relativity import schwarzschild, astro
from scisim.ml import pinn, sysid, estimation, surrogate
```

`examples/` has ten complete scripts. `examples/10_your_own_model.py` shows how to add a model: name the parameters and state variables with their units, write the right-hand side once with NumPy, and the checks for units, conservation and errors come with it.
