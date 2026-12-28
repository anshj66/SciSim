# Build status

Version 1.0.0, 27 December 2026. This file says what is finished, what was tested and where, and what the program does not do.

## Requirements

| Part of the specification | Status | Where |
|---|---|---|
| Simulation engine: states, parameters, units, boundary conditions, error estimates, conservation checks, export | complete | `scisim/core` |
| Solvers: Euler, midpoint, Runge-Kutta 4, adaptive Runge-Kutta, symplectic, implicit | complete, 14 methods | `scisim/solvers/ode.py` |
| Finite differences, finite elements | complete for the listed equations; elements in 1D and on triangles in 2D | `scisim/solvers/fd.py`, `fem.py`, `pde.py` |
| Advice which solver suits which model | complete, with a reason for every pair | `scisim/solvers/guide.py`, `docs/SOLVERS.md` |
| Classical mechanics | complete, 10 systems | `scisim/mechanics` |
| Nonlinear dynamics | complete | `scisim/nonlinear` |
| Electromagnetism and waves | complete; Maxwell's equations in one dimension only | `scisim/em` |
| Quantum mechanics | complete for one particle in one dimension | `scisim/quantum` |
| Relativity and astrophysics | complete for test particles and light around one non-rotating mass | `scisim/relativity` |
| Scientific machine learning | complete: 8 equations with physics-informed networks, estimation, identification, surrogates | `scisim/ml` |
| Numerical methods laboratory | complete | `scisim/numerics`, `benchmarks` |
| Interface | complete, 49 pages | `scisim/app` |
| Validation of every model | complete, 218 checks, all passed | `scisim/validation`, `docs/VALIDATION.md` |
| Three research studies | complete, full-size reports from computed results | `scisim/research`, `reports` |
| Documentation, tests, examples, benchmarks, sample outputs, installation guide | complete | `docs`, `tests`, `examples`, `benchmarks`, `outputs` |

## What was tested

All tests ran on one 64-bit Linux computer with two processor cores, without a GPU.

| Environment | Tests | Passed | Skipped | Failed |
|---|---|---|---|---|
| Linux, Python 3.12.3, newest packages, Chrome 159 | all | 573 | 23 | 0 |
| Linux, Python 3.13.18, newest packages | all but the browser | 568 | 24 | 0 |
| Linux, Python 3.14.6, newest packages | all but the browser | 568 | 24 | 0 |
| Linux, Python 3.15.3, newest packages | all but the browser | 568 | 24 | 0 |
| Linux, Python 3.11.18, oldest supported packages | all but the browser | 568 | 24 | 0 |
| Linux, Python 3.12.3, Numba switched off | the quick ones | 478 | 68 | 0 |
| Linux, Python 3.12.3 with PyTorch 2.16 on the processor | machine learning | 21 | 0 | 0 |
| Windows build of Python 3.12.13 under Wine 9, newest packages | all but the browser | 568 | 23 | 0 |
| Windows build of Python 3.15.3 under Wine 9, newest packages | all but the browser | 568 | 23 | 0 |
| Windows build of Python 3.12.13 under Wine 9, oldest supported packages | all but the browser | 568 | 23 | 0 |

*Newest packages*: the versions in `requirements-tested.txt`. *Oldest supported packages*: NumPy 1.26.4, SciPy 1.11.4, SymPy 1.12, Matplotlib 3.8.4, Plotly 5.18.0 and Numba 0.59.1.

Skipped tests are pairs of solver and model that do not fit together, compiled loops where Numba is switched off, the comparison with PyTorch where PyTorch is missing, and the browser tests, counted as one, where no browser was set up.

Also tried by hand or by script: all 49 pages in Chrome 159, light and dark, wide and phone-sized; the 44 model pages and a complete session in WebKitGTK 2.52, which has the same engine as Safari; saving, reopening, deleting and exporting experiments; both start scripts, first and second start, in a folder with a space in its name, with several Python installations and with none; the packaged wheel in an empty environment; all ten examples; the benchmark script.

**Windows.** No Windows computer was available. The Windows build of Python and the Windows packages were run under Wine, a program that runs Windows software on Linux: `start_windows.bat` from the first start on, the test suite, and the interface driven from Chrome. Wine 9 lacks a few functions that Windows has: the C library's functions for complex numbers and, for Python 3.15, one way of copying files and one date format. The test setup works around them; nothing of this is part of SciSim. These runs found one problem that Linux did not show, and it is fixed. A real Windows computer can still differ, for example in the security prompt for downloaded files.

## What was not tested

- **A real Windows computer, and macOS.** `.github/workflows/tests.yml` runs the tests on Windows and Linux with Python 3.11, 3.12 and 3.15 once the project is on GitHub.
- **Firefox, Edge and Safari themselves.** Edge has the engine of Chrome, and Safari that of WebKitGTK. Firefox has its own; the interface uses only standard features of 2023 or later.

## Known limits

**Engine.** One model class for ordinary differential equations; no differential-algebraic, delay or stochastic equations. A fixed-step run is limited to five million steps by default. In chaotic motion the reference solution is itself unreliable after some time, so the global error then only shows that the trajectory is lost, not by how much exactly.

**Mechanics.** N-body forces are summed over all pairs, which suits up to about a hundred bodies. There is no regularisation of close encounters; the adaptive solver shortens its step instead.

**Nonlinear dynamics.** Lyapunov exponents are averages over a finite time. Weak chaos, long transients and narrow periodic windows can be classified wrongly near a transition. Bifurcation diagrams follow one starting point per parameter value.

**Electromagnetism.** Static fields of thin wires and charges in vacuum, Poisson's equation on rectangles and rings, scalar waves in two dimensions, Maxwell's equations in one dimension without absorption or dispersion of the material. The damped layers of the two-dimensional wave solver reflect about one per cent.

**Quantum mechanics.** One non-relativistic particle in one dimension, no spin, no time-dependent potential.

**Relativity.** Exact geodesics of the Schwarzschild metric and formulas derived from it. No rotating black holes, no gravitational waves, no spacetime dynamics, no relativistic many-body motion. Lensing uses the thin-lens, weak-field approximation. Every page names its level of theory.

**Machine learning.** Small networks trained for seconds to minutes in double precision. Physics-informed training is not guaranteed to succeed, and the examples include cases where it fails. Sparse regression needs all state variables to be measured and the true terms to be in its library.

**Interface.** For one person on one computer: no accounts, no encryption. At most two runs work at the same time. Results stay in memory until 24 newer ones replace them; save experiments that you want to keep.

**Studies.** Run times in the reports come from the test machine and will differ on yours. Orders, exponents and errors should not, apart from the last digits.

## Time and memory

Measured on the test machine (Intel Xeon, 2.3 GHz, one or two cores in use).

| Task | Time | Memory |
|---|---|---|
| Result of a page with its default settings | median 0.2 s; 33 of 45 pages below 1 s, the slowest (speed test) 16 s | 280 MB after opening every page |
| `python -m scisim validate` | 62 s | |
| Tests without the slow ones | 2 minutes | |
| All tests | 6 to 8 minutes | |
| Study A, full size | 90 s | below 1 GB |
| Study B, full size | 82 s | below 1 GB |
| Study C, full size | 17 minutes | about 700 MB |
| `benchmarks/run_benchmarks.py` | 99 s | |
