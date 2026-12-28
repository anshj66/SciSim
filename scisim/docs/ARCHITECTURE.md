# Architecture

```
scisim/
  core/          units, parameters, states, systems, simulate(), results, safe formulas, BLAS threads
  solvers/       time integrators, compiled loops, finite differences, finite elements, PDE steppers, solver advice
  mechanics/     pendula, oscillators, orbits, N-body, three-body
  nonlinear/     Lorenz, Rössler, Hénon-Heiles, logistic map, Lyapunov exponents, sections, bifurcations, stability
  em/            charges, conductors, coils, waves, Maxwell in one dimension, diffraction
  quantum/       potentials, stationary states, time evolution, tunnelling
  relativity/    Schwarzschild geodesics, light, precession, lensing, clocks; Newtonian counterparts kept separate
  ml/            network with exact derivatives, physics-informed training, estimation, sparse regression, surrogates
  numerics/      convergence orders, stability limits, benchmarks, error propagation
  validation/    comparisons with known results
  research/      three studies that write their own reports
  viz/           Matplotlib style and Plotly helpers
  app/           tools, jobs, store, server and the browser interface
```

Dependencies point downwards only: the physics does not know the interface, and the interface contains no physics. Everything it shows was computed by a Python function that also works without it.

## A model is one class

A model of the kind y' = f(t, y) is a subclass of `DynamicalSystem`. It lists its parameters and state variables with units and gives one right-hand side in NumPy. That single function is used in five ways:

1. **Integration** of one trajectory.
2. **Ensembles**: states of shape `(n, m)` advance m copies at once, for sensitivity and Lyapunov sweeps.
3. **Jacobians** by complex-step differentiation, exact to round-off without a hand-written derivative.
4. **Dimensional analysis**: the function is called with numbers that carry units. An equation that adds metres to seconds raises an error.
5. **Checking** the optional compiled kernel, which must return the same numbers.

`SecondOrderSystem` needs only the acceleration and marks the model as separable, which opens the explicit symplectic solvers. Conserved quantities, analytic solutions, equilibria and end conditions are optional methods; whatever a model supplies is evaluated in every run.

## simulate()

`simulate(system, y0, ...)` checks the input, picks the compiled or the NumPy loop, integrates, evaluates the invariants, estimates the global error and returns a `SimulationResult`. A run that blows up is returned with the status `diverged at t = ...` and the finite part of the trajectory; it is never shown as complete.

## Tools, jobs and server

A *tool* (`app/tools/`) turns a request into panels, numbers, notes and a clock. Tools know nothing about HTTP and can be called from Python:

```python
from scisim.app.tools import all_tools

payload = all_tools()["tunnelling"].execute({"params": {"V0": 8.0}})
```

`app/jobs.py` runs tools in two worker threads, reports progress and cancels. `app/server.py` is built on Python's own `http.server`. The browser part is plain JavaScript without a build step: `app.js` builds the controls, `panels.js` draws. Arrays travel as base64-encoded 32-bit floats for drawing; downloads contain the original 64-bit numbers.

| Request | Answer |
|---|---|
| `GET /api/catalog` | every tool with parameters, equations, presets and solver advice |
| `POST /api/run` | starts a run; returns the result if it is ready within 0.35 s, otherwise a job |
| `GET /api/jobs/<id>`, `POST /api/jobs/<id>/cancel` | state, progress, result |
| `GET /api/jobs/<id>/export?format=csv` | data as csv, json or npz |
| `GET`, `POST`, `DELETE /api/experiments` | saved experiments, one JSON file each |
| `GET /api/reports`, `GET /reports/...` | reports supplied with the program and made by you |

**Security.** The server listens on this computer only. It answers only requests addressed to a known host name, which stops other websites from reaching it through DNS tricks, and it changes nothing without a request header that other websites cannot send. File requests cannot leave the allowed folders. Formulas typed by the user are parsed into a syntax tree with a short list of allowed operations; `eval` is not used. The page loads nothing from the internet, and its content security policy forbids it. SciSim has no accounts and no encryption, so do not put it on a public address as it is; `--read-only` switches off saving and long studies for a demonstration on a trusted network.

## Physics-informed networks without a framework

`ml/network.py` propagates the value, first and second derivatives of every layer together (a truncated Taylor expansion), so u, u_x and u_xx are exact for the network. The backward pass through this expansion is written out by hand. The residual of the equation is differentiated by a small tape in `ml/autodiff.py`. Tests compare the gradient with finite differences and, if PyTorch is installed, with PyTorch's.

Training runs on one BLAS thread (`core/threads.py`). The matrices are so small that sharing each product between the processor cores takes longer than computing it; `benchmarks/` measures the difference.

## Reports

A study is a module with a configuration, `run()`, `figures()` and `report()`. `run()` returns plain numbers that are saved as `data.json`; the other two read only that file. The sentences of the report are chosen and filled in by code from the numbers, so another configuration can lead to another conclusion. Every report ends with the command, a fingerprint of the configuration, versions and run time.

## Adding something

- **A model**: write the class, add it to `SYSTEMS` in `catalog.py`. It then has a page with all analyses, appears on the command line and in the reference document.
- **A tool**: write a function that returns `core.result(...)` and list it in the `tools()` of its module.
- **A check**: decorate a function that returns `(measured, expected)` with `@check(...)` in `validation/`. It is then part of the report, the explorer and the test suite.
- After changing equations or parameters, run `python -m scisim docs`; a test fails if the reference is out of date.
