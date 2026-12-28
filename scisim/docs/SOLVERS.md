# Solvers

Which method the program offers, how each one works, where it is stable and which model it suits. The tables of methods and ratings are written by `python -m scisim docs` from the code.

## How to choose

| Problem | Use | Why |
|---|---|---|
| Conservative motion over many periods (pendulum, orbits, Hénon-Heiles) | Störmer-Verlet or Yoshida 4 | Symplectic: the energy error stays bounded instead of growing with time |
| Conservative, but forces depend on momentum (double pendulum) | Implicit midpoint or Gauss-Legendre 4 | Symplectic for every Hamiltonian, at the price of solving equations in each step |
| Friction or a periodic drive (damped, driven and Duffing oscillators) | Runge-Kutta 4 | No energy to conserve, so accuracy per evaluation decides |
| Close encounters, very uneven motion (three-body, restricted three-body) | Adaptive RK 5(4) | The step shrinks where the motion is fast; a fixed step would miss the encounter |
| Chaotic flows (Lorenz, Rössler) | Runge-Kutta 4 or adaptive RK 5(4) | No solver keeps the exact trajectory for long; averages, exponents and attractors are still reliable |
| Stiff decay (very different time scales) | Radau IIA or implicit midpoint | Explicit methods would need tiny steps only for stability |
| One trajectory as accurate as possible | SciPy DOP853 with a tight tolerance | Order 8 with error control |
| Showing what goes wrong | Euler | Gains energy on every oscillation |

Adaptive Runge-Kutta methods control the error of each step, not the energy. Over long conservative runs their energy error grows steadily, which is why they are not the first choice there even at tight tolerances. Study A in `reports/` measures this.

## Time integrators

| Method | Id | Order | Evaluations per step | Symplectic | Adaptive |
|---|---|---|---|---|---|
| Euler | `euler` | 1 | 1 | no | no |
| Explicit midpoint | `midpoint` | 2 | 2 | no | no |
| Runge-Kutta 4 | `rk4` | 4 | 4 | no | no |
| Symplectic Euler | `symplectic-euler` | 1 | 1 | yes | no |
| Störmer-Verlet | `verlet` | 2 | 1 | yes | no |
| Yoshida 4 | `yoshida4` | 4 | 3 | yes | no |
| Yoshida 6 | `yoshida6` | 6 | 7 | yes | no |
| Yoshida 8 | `yoshida8` | 8 | 15 | yes | no |
| Implicit midpoint | `implicit-midpoint` | 2 | 8 | yes | no |
| Gauss-Legendre 4 | `gauss4` | 4 | 16 | yes | no |
| Adaptive RK 5(4) | `rk45` | 5 | 6 | no | yes |
| Adaptive RK 3(2) | `rk23` | 3 | 3 | no | yes |
| SciPy DOP853 | `dop853` | 8 | 12 | no | yes |
| SciPy Radau IIA | `radau` | 5 | 9 | no | yes |

Implicit methods solve their equations by iteration, so their numbers of evaluations are typical values. Adaptive methods also spend evaluations on rejected steps.

### Euler

One slope per step. Useful as the simplest reference point; its energy error grows without bound on oscillators.

$$
y_{n+1} = y_n + h\,f(t_n, y_n)
$$

Stability: Stable only inside |1+z| < 1. Unstable for any h on undamped oscillations (z = iωh).

### Explicit midpoint

Second order for two evaluations per step.

$$
y_{n+1} = y_n + h\,f\!\left(t_n+\tfrac h2,\; y_n+\tfrac h2 f(t_n,y_n)\right)
$$

Stability: Real axis limit z = -2. Weakly unstable on the imaginary axis (growth of order (ωh)^4/8 per step).

### Runge-Kutta 4

The usual general-purpose fixed-step method: accurate over short and moderate times, with a slow secular energy drift.

$$
y_{n+1} = y_n + \tfrac h6 (k_1 + 2k_2 + 2k_3 + k_4)
$$

Stability: Real axis limit z = -2.785; imaginary axis limit |z| = 2√2 = 2.828.

### Symplectic Euler

First order, but it conserves phase-space area exactly, so the energy error stays bounded.

$$
v_{n+1} = v_n + h\,a(q_n),\quad q_{n+1} = q_n + h\,v_{n+1}
$$

Stability: Stable for ωh < 2 on a harmonic oscillator.

### Störmer-Verlet

Second order, symplectic and time-reversible for one force evaluation per step. The workhorse of orbital and molecular dynamics.

$$
v_{n+\frac12} = v_n + \tfrac h2 a(q_n),\; q_{n+1} = q_n + h v_{n+\frac12},\; v_{n+1} = v_{n+\frac12} + \tfrac h2 a(q_{n+1})
$$

Stability: Stable for ωh < 2 on a harmonic oscillator.

### Yoshida 4

Fourth order and symplectic: three Verlet sub-steps, the middle one backwards in time.

$$
S_4(h) = S_2(w_1h)\,S_2(w_0h)\,S_2(w_1h),\quad w_1=\frac{1}{2-2^{1/3}},\; w_0=1-2w_1
$$

Stability: Stable for ωh < 1.573 on a harmonic oscillator.

### Yoshida 6

Sixth order and symplectic; pays off when the target error is small.

$$
S_6(h) = \prod_i S_2(w_i h)\quad\text{(7 sub-steps, Yoshida's solution A)}
$$

Stability: Limited to ωh of roughly 1 to 2 by its negative sub-steps.

### Yoshida 8

Eighth order and symplectic; used here to push truncation error below round-off.

$$
S_8(h) = \prod_i S_2(w_i h)\quad\text{(15 sub-steps, Yoshida's solution D)}
$$

Stability: Limited to moderate ωh by its negative sub-steps.

### Implicit midpoint

Second order and symplectic for every Hamiltonian, including non-separable ones such as the double pendulum in canonical variables.

$$
y_{n+1} = y_n + h\,f\!\left(t_n+\tfrac h2,\; \tfrac{y_n+y_{n+1}}{2}\right)
$$

Stability: A-stable: |R(z)| ≤ 1 for all Re z ≤ 0, and |R(iωh)| = 1 exactly.

### Gauss-Legendre 4

Fourth order, symplectic for every Hamiltonian and A-stable; each step solves for two implicit stages.

$$
\text{two-stage collocation at } c = \tfrac12 \mp \tfrac{\sqrt3}{6}
$$

Stability: A-stable, with |R(iωh)| = 1 exactly.

### Adaptive RK 5(4)

Dormand-Prince pair. It estimates the local error at every step and picks the step size to meet the tolerance.

$$
h_{\rm new} = 0.9\,h\,\varepsilon_n^{-0.7/5}\,\varepsilon_{n-1}^{0.4/5}
$$

Stability: Explicit: the controller cuts the step when stiffness limits stability.

### Adaptive RK 3(2)

Bogacki-Shampine pair, efficient at loose tolerances.

$$
h_{\rm new} = 0.9\,h\,\varepsilon_n^{-0.7/3}\,\varepsilon_{n-1}^{0.4/3}
$$

Stability: Explicit: the controller cuts the step when stiffness limits stability.

### SciPy DOP853

SciPy's eighth-order adaptive method. An independent implementation used as the reference solution.

$$
\text{Dormand-Prince } 8(5,3)
$$

Stability: Explicit.

### SciPy Radau IIA

SciPy's implicit fifth-order method for stiff problems.

$$
\text{three-stage implicit Radau IIA}
$$

Stability: L-stable.

## Which solver for which model

The same ratings appear in the explorer next to the solver menu, with a reason for each.

| Model | Recommended | With caution | Does not apply |
|---|---|---|---|
| Simple pendulum | Störmer-Verlet, Yoshida 4 | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Double pendulum | Implicit midpoint, Gauss-Legendre 4 | Euler, Explicit midpoint, SciPy Radau IIA | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Coupled oscillators | Störmer-Verlet, Yoshida 4 | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Damped harmonic oscillator | Runge-Kutta 4, Adaptive RK 5(4) | Euler, Explicit midpoint | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Driven oscillator | Runge-Kutta 4 | Euler, Explicit midpoint | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Central-force motion | Störmer-Verlet, Yoshida 4 | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Kepler orbit | Störmer-Verlet, Yoshida 4 | Euler, Explicit midpoint, SciPy Radau IIA | none |
| N-body gravity | Adaptive RK 5(4) | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Three-body problem | Adaptive RK 5(4) | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Restricted three-body problem | Implicit midpoint, Gauss-Legendre 4, Adaptive RK 5(4) | Euler, Explicit midpoint, SciPy Radau IIA | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Lorenz system | Runge-Kutta 4, Adaptive RK 5(4) | Euler, Explicit midpoint | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Rössler system | Runge-Kutta 4, Adaptive RK 5(4) | Euler, Explicit midpoint | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |
| Hénon-Heiles system | Störmer-Verlet, Yoshida 4 | Euler, Explicit midpoint, SciPy Radau IIA | none |
| Orbit around a black hole | Implicit midpoint, Gauss-Legendre 4 | Euler, Explicit midpoint, SciPy Radau IIA | Symplectic Euler, Störmer-Verlet, Yoshida 4, Yoshida 6, Yoshida 8 |

## How errors are estimated

- **Analytic solution.** Used whenever the model has one (pendulum, linear oscillators, Kepler orbits and others).
- **Reference solution.** Otherwise the run is compared with SciPy's DOP853 at a relative tolerance of 1e-12, a separate implementation of a different method. If the trajectory is chaotic, this reference is itself reliable only until its own error has grown to the size of the motion.
- **Step doubling.** `simulate(..., error="richardson")` repeats the run with half the step and scales the difference with the order of the method.
- **Conservation.** The drift of every conserved quantity is reported relative to its natural size, for example the sum of kinetic and potential energy. A small drift is necessary for a good solution but not sufficient: a symplectic method can keep the energy well and still be late along the orbit.

The reported global error is the largest deviation of any state variable, divided by the largest value that this variable takes. Adaptive solvers use a proportional-integral controller on the root-mean-square local error and reject steps above the tolerance.

## Fields on grids

| Equation | Discretisation | Order | Stable for | Boundary conditions | Code |
|---|---|---|---|---|---|
| Poisson, 2D | Five-point stencil, sparse direct solver; also Jacobi, Gauss-Seidel, SOR | 2 | always | Dirichlet, Neumann, electrodes inside | `solvers/fd.py` |
| Poisson, 1D and 2D | Finite elements: linear and quadratic in 1D, linear triangles in 2D | 2 or 3 | always | Dirichlet, Neumann | `solvers/fem.py` |
| Wave equation, 1D | Leapfrog | 2 | $c\,\Delta t/\Delta x\le1$ | fixed, free, absorbing (Mur), periodic | `em/waves.py` |
| Wave equation, 2D | Leapfrog with damped layers | 2 | $c\,\Delta t/h\le1/\sqrt2$ | absorbing layers | `em/waves.py` |
| Coupled waves | Leapfrog for both strings | 2 | $\Delta t\le2/\omega_{\max}$ | fixed | `em/waves.py` |
| Maxwell, 1D | Staggered (Yee) scheme | 2 | $c\,\Delta t/\Delta x\le1$ | absorbing | `em/waves.py` |
| Heat equation | FTCS, BTCS, Crank-Nicolson | 1 or 2 in time, 2 in space | FTCS: $\alpha\Delta t/\Delta x^2\le1/2$; others always | Dirichlet | `solvers/pde.py` |
| Advection | Upwind, Lax-Wendroff | 1, 2 | $c\,\Delta t/\Delta x\le1$ | periodic | `solvers/pde.py` |
| Burgers | Finite differences with Runge-Kutta in time | 2 | convective and diffusive limits, chosen automatically | Dirichlet | `solvers/pde.py` |
| Schrödinger, stationary | Finite differences (order 2 or 4), finite elements, Numerov shooting | 2 or 4 | always | hard walls | `quantum/stationary.py` |
| Schrödinger, time-dependent | Split-step Fourier | 2 in time, spectral in space | norm: always; energy: see below | periodic, absorbing mask | `quantum/dynamics.py` |
| Schrödinger, time-dependent | Crank-Nicolson | 2 | always | hard walls | `quantum/dynamics.py` |

**A limit of the split-step method.** The scheme conserves the norm for any step, but it sees kinetic energies only modulo $2\pi\hbar/\Delta t$. If the step exceeds $4mh^2/(\pi\hbar)$ on a grid of spacing $h$, waves near the grid's shortest wavelength become resonant with the packet, and a potential with sharp edges feeds them. The density hardly changes, but the energy does. In the validation run at a square barrier the drift is about 2e-5 at 0.9 of the limit and more than 1e-2 at 1.1. The program picks its step below the limit and says so when a chosen step is above it. Smooth potentials are not affected.

**Boundary conditions.** Dirichlet fixes the value (a string end, a grounded conductor). Neumann fixes the normal derivative and is applied through a mirrored ghost node, which keeps second order. Absorbing ends use Mur's first-order condition in one dimension, exact at the Courant number 1, and damped layers in two dimensions, which reflect about one per cent.

## Compiled loops

Fixed-step runs with more than 150,000 evaluations use loops compiled with Numba if it is installed. They implement the same formulas, and tests compare both versions. Set the environment variable `SCISIM_NUMBA=0` to switch them off.
