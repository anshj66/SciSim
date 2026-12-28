# Benchmark results

Written by `python benchmarks/run_benchmarks.py` in 99 s on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1. Times and speed-ups depend on the machine; orders, errors and limits do not.

## Convergence orders

Slope of the error against the step in the range where it is neither saturated nor round-off.

| Method | Theory | Measured | Standard error |
|---|---|---|---|
| Euler | 1 | 1.048 | 0.0099 |
| Explicit midpoint | 2 | 1.932 | 0.017 |
| Runge-Kutta 4 | 4 | 3.901 | 0.026 |
| Symplectic Euler | 1 | 1.007 | 0.0014 |
| Störmer-Verlet | 2 | 2.001 | 0.00033 |
| Yoshida 4 | 4 | 4.000 | 0.00011 |
| Yoshida 6 | 6 | 5.988 | 0.0029 |
| Yoshida 8 | 8 | 8.030 | 0.0032 |
| Implicit midpoint | 2 | 1.996 | 0.0013 |
| Gauss-Legendre 4 | 4 | 3.999 | 0.00052 |
| Adaptive RK 5(4) | 5 | 5.297 | 0.058 |
| Adaptive RK 3(2) | 3 | 3.065 | 0.012 |
| First derivative, 3-point | 2 | 1.996 | 0.0015 |
| Second derivative, 3-point | 2 | 1.997 | 0.0011 |
| Second derivative, 5-point | 4 | 3.960 | 0.016 |
| Second derivative, 7-point | 6 | 5.864 | 0.05 |
| FEM 1D linear, L2 error | 2 | 1.996 | 0.0017 |
| FEM 1D linear, H1 error | 1 | 0.997 | 0.0013 |
| FEM 1D quadratic, L2 error | 3 | 2.997 | 0.0011 |
| FEM 1D quadratic, H1 error | 2 | 1.997 | 0.0011 |
| FEM 2D triangles, L2 error | 2 | 1.956 | 0.016 |
| Poisson 2D, five-point | 2 | 1.986 | 0.0059 |
| Heat, FTCS (dt ~ dx^2) | 2 | 2.004 | 0.0017 |
| Heat, BTCS (dt ~ dx) | 1 | 0.951 | 0.0098 |
| Heat, Crank-Nicolson (dt ~ dx) | 2 | 2.005 | 0.002 |
| Wave equation, leapfrog | 2 | 2.011 | 0.0043 |
| Schrödinger, 3-point energy | 2 | 2.007 | 0.0015 |
| Schrödinger, 5-point energy | 4 | 3.970 | 0.0063 |
| Schrödinger, linear FEM energy | 2 | 1.998 | 0.00039 |
| Schrödinger, Numerov energy | 4 | 4.014 | 0.0033 |
| Schrödinger, split-step in time | 2 | 2.003 | 0.00033 |

## Accuracy against cost

Kepler orbit with eccentricity 0.5 over 10 years, compared with the analytic solution. Run times are those of the NumPy loops.

![Error against work and time](work_precision.png)

| Error at most | Cheapest solver | Cheapest fixed-step solver |
|---|---|---|
| 1e-02 | SciPy DOP853, 1,220 evaluations, 9.31 ms | Yoshida 6, 9,997 evaluations, 47.6 ms |
| 1e-04 | SciPy DOP853, 4,760 evaluations, 33 ms | Yoshida 6, 9,997 evaluations, 47.6 ms |
| 1e-06 | SciPy DOP853, 7,460 evaluations, 50.9 ms | Yoshida 6, 29,996 evaluations, 141 ms |
| 1e-08 | Adaptive RK 5(4), 27,746 evaluations, 214 ms | Yoshida 6, 99,996 evaluations, 469 ms |
| 1e-10 | Yoshida 6, 99,996 evaluations, 469 ms | Yoshida 6, 99,996 evaluations, 469 ms |

All measured points are in `benchmarks.json`. A short run rewards accuracy per evaluation. Over thousands of periods the order changes, because symplectic methods keep the energy: see study A in `reports/`.

## Stability limits

Largest product of step and rate for which the linear test problem stays bounded, found by bisection.

| Method | Oscillation (ω h) | Decay (rate times h) |
|---|---|---|
| Euler | 0 | 2.001 |
| Explicit midpoint | 0 | 2.001 |
| Runge-Kutta 4 | 2.828 | 2.786 |
| Symplectic Euler | 2 | - |
| Störmer-Verlet | 2 | - |
| Yoshida 4 | 1.573 | - |
| Yoshida 6 | 2.269 | - |
| Yoshida 8 | 2.357 | - |
| Implicit midpoint | no limit | no limit |
| Gauss-Legendre 4 | no limit | no limit |
| Adaptive RK 5(4) | 0.9972 | 3.307 |
| Adaptive RK 3(2) | 1.732 | 2.513 |

## Compiled loops

Runge-Kutta 4, same formulas and same step.

| Model | Steps | NumPy (s) | Compiled (s) | Speed-up | Largest difference |
|---|---|---|---|---|---|
| Simple pendulum | 100,000 | 1.11 | 0.00517 | 214 | 0 |
| Lorenz system | 100,000 | 1.68 | 0.00326 | 515 | 0 |
| Kepler orbit | 100,000 | 1.8 | 0.00842 | 214 | 0 |
| Double pendulum | 50,000 | 1.23 | 0.0106 | 116 | 0 |
| N-body gravity | 5,000 | 0.232 | 0.00366 | 63 | 3e-12 |

## Threads for small matrices

Training a network with two layers of 20 units took 1.91 s with the 2 BLAS threads that NumPy uses by default and 0.725 s with one. SciSim therefore trains on one thread.

## Memory

Storage of the one-dimensional Laplacian.

| Grid points | Sparse (KiB) | Dense (KiB) |
|---|---|---|
| 100 | 4 | 78 |
| 200 | 8 | 312 |
| 400 | 16 | 1,250 |
| 800 | 31 | 5,000 |
| 1,600 | 62 | 20,000 |
| 3,200 | 125 | 80,000 |

## Round-off

Smallest error reached for y' = -y + cos t, and the number of steps where it occurs. With more steps, round-off makes the result worse or no better.

| Method | Precision | Smallest error | At steps |
|---|---|---|---|
| Euler | single | 6.1e-06 | 35,287 |
| Euler | double | 4.3e-07 | 316,227, still falling there |
| Explicit midpoint | single | 6.6e-09 | 1,315 |
| Explicit midpoint | double | 2.1e-13 | 316,227, still falling there |
| Runge-Kutta 4 | single | 6.6e-09 | 16 |
| Runge-Kutta 4 | double | 2.5e-16 | 11,787 |

![Error against the number of steps in single and double precision](roundoff.png)
