# SciSim

A laboratory for computational physics and scientific machine learning that runs on an ordinary computer. It simulates 14 dynamical systems and more than 20 field, quantum, relativity and learning problems, shows how far every result can be trusted, and compares its models with known solutions.

![The explorer with the double pendulum](docs/images/explorer.png)

## Start

**Windows:** unpack the archive and double-click `start_windows.bat`.
**macOS, Linux:** run `sh start.sh` in the folder.

The first start installs the packages into a private folder. By hand it is:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt "numba>=0.59"      (Windows)
.venv/bin/python -m pip install -r requirements.txt "numba>=0.59"          (macOS, Linux)
```

and then `python -m scisim` with that Python. You need Python 3.11 or newer; it was tested up to 3.15. There is no account, no cloud service and no GPU code, and after the installation no internet connection is needed. Details and help are in [docs/INSTALL.md](docs/INSTALL.md).

## What is in it

| Lab | Contents |
|---|---|
| Classical mechanics | Simple and double pendulum, coupled, damped and driven oscillators, central forces, Kepler orbits, N-body gravity with the solar system, three-body and restricted three-body problem |
| Nonlinear dynamics | Lorenz, Rössler and Hénon-Heiles systems, logistic map, bifurcation diagrams, Poincaré sections, Lyapunov exponents, regular against chaotic motion |
| Electromagnetism and waves | Fields of charges, conductors and coils, waves on strings and in two dimensions, resonance, interference, diffraction, coupled waves, Maxwell's equations in one dimension |
| Quantum mechanics | Wells, oscillator, double well, Morse and user-defined potentials by four eigenvalue methods; wave packets with split-step and Crank-Nicolson; tunnelling |
| Relativity | Schwarzschild orbits, light rays and shadow, perihelion precession, lensing, time dilation and satellite clocks, escape speed and stability, always next to the Newtonian result |
| Machine learning | Physics-informed networks for eight equations, parameter estimation, discovery of equations, surrogate models, each measured against a conventional solver |
| Numerical methods | Convergence orders, stability regions, accuracy against cost, round-off, speed and memory, validation |

Fourteen time integrators are available: Euler, midpoint, Runge-Kutta 4, five symplectic methods up to order 8, two implicit symplectic methods, two adaptive Runge-Kutta pairs, and SciPy's DOP853 and Radau. The program rates each one for the model at hand and says why.

## How far can the numbers be trusted?

- Every run reports the drift of each conserved quantity and a global error, from the analytic solution where one exists and from an independent high-accuracy solver otherwise.
- Equations are checked for consistent units by the program itself.
- 218 comparisons with analytic solutions, limiting cases, conservation laws, other units, published values and independent methods are listed with their measured errors in [docs/VALIDATION.md](docs/VALIDATION.md). Run them yourself with `python -m scisim validate`.
- The test suite derives the equations of motion again with SymPy and compares trajectories with SciPy.

## Three studies

The reports are written by the program from what it computed. Repeat them with `python -m scisim research all`.

**[How does integration error affect long-term energy conservation?](reports/study_a/report.md)** Over 100,000 periods of four systems, 10 of 11 runs with symplectic solvers kept the energy error bounded, and none of the 12 others did. At equal cost, Runge-Kutta 4 starts out more accurate, drifts in proportion to time and falls behind Störmer-Verlet after 6 to 273 periods. Taking the step from the current position spoils the advantage of a symplectic solver.

**[How does sensitivity to initial conditions change with parameters?](reports/study_b/report.md)** It grows on average, but not steadily: non-chaotic windows cover 10 to 16 % of the chaotic ranges of the logistic map, the Lorenz system and the Rössler system. Just above its onset, the exponent of the logistic map follows the universal power law (measured 0.4492 ± 0.0005, theory 0.4498). For some parameters of the Lorenz system the starting point decides between chaos and rest.

**[When do physics-informed networks beat conventional solvers?](reports/study_c/report.md)** Not for a single solution in these tests: a conventional solver matched the network in all 21 runs, 577 to 23,693 times faster, and the networks lost accuracy with higher frequency, faster transport and more dimensions. For many repeated evaluations of the same problem a small network was the best surrogate when only 16 to 64 training simulations were available; with more, a polynomial was better.

## Use it from Python

```python
from scisim import simulate
from scisim.catalog import get_system

result = simulate(get_system("double-pendulum"), {"theta1": 2.0, "theta2": 2.5}, t_end=10, solver="gauss4", dt=0.002)
print(result.status, result.error.maximum, result.invariant("Energy").max_drift)
result.export("run.csv")
```

Ten complete scripts are in [examples/](examples/), their results in [outputs/](outputs/). [benchmarks/](benchmarks/) measures accuracy, speed and memory on your machine.

## Documents

| | |
|---|---|
| [Installation](docs/INSTALL.md) | Windows, macOS, Linux, optional parts, troubleshooting |
| [User guide](docs/USER_GUIDE.md) | Explorer, command line, Python |
| [Models](docs/MODELS.md) | Equations, derivations, units, assumptions, limiting cases and checks of every model |
| [Solvers](docs/SOLVERS.md) | How each method works, where it is stable, which one to choose |
| [Validation](docs/VALIDATION.md) | Measured errors of every check |
| [Architecture](docs/ARCHITECTURE.md) | How the code is organised and how to extend it |
| [Build status](BUILD_STATUS.md) | What was tested where, and what the program does not do |

## Limits

Relativity means test particles and light in the fixed field of one non-rotating mass; the program does not solve Einstein's equations. Quantum models have one particle in one dimension. Maxwell's equations are solved in one dimension, scalar waves in two. The neural networks are small and trained on the CPU. The full list is in [BUILD_STATUS.md](BUILD_STATUS.md).

MIT licence. KaTeX and the Barlow typeface are included with their own licences in `scisim/app/static/vendor/`.
