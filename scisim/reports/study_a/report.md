# How does integration error affect long-term energy conservation?

**Question.** How does numerical integration error affect long-term energy conservation in Hamiltonian systems?

## Method

Four Hamiltonian systems were integrated for 100,000 characteristic periods. All methods got the same budget of 240 right-hand-side evaluations per period, so a method with four stages takes steps four times longer than a one-stage method. (The double pendulum gets four times this budget, because its internal motion is much faster than its small-angle period.) The implicit methods are the exception: their budget counts 8 and 16 evaluations per step, close to what the fixed-point iteration uses. The energy error is the largest deviation from the initial energy so far, divided by the energy scale of the system. Its growth is summarised by the exponent q of a power law, error proportional to time to the power q: q = 0 means bounded, q = 1 a steady drift. The fit covers the last two decades of time in which the error is still below 0.1. Beyond that the orbit has become a different one, and the energy counts as lost; no exponent is given if this happens within 20 periods.

## Findings

- **Symplectic methods.** 10 of 11 symplectic runs kept a bounded energy error over 100,000 periods (growth exponent below 0.15 and error below 0.1). Exception: Gauss-Legendre 4 (Double pendulum, chaotic, 60 steps per period) lost the energy after 8,692 periods.
- **Non-symplectic methods.** 0 of 12 stayed bounded, and 11 lost the energy, meaning an error above 0.1. The exponents of RK4 before that point were 1.00 (Pendulum), 1.02 (Kepler, e = 0.5), 0.98 (Hénon-Heiles, chaotic), 1.03 (Double pendulum, chaotic); 1 is a steady drift. RK4 lost the energy after 892 periods (Kepler, e = 0.5), after 46,482 periods (Hénon-Heiles, chaotic), after 15,880 periods (Double pendulum, chaotic).
- **Most accurate at this cost.** Pendulum: Yoshida 4 (3.1×10⁻⁶); Kepler, e = 0.5: Yoshida 4 (1.9×10⁻⁴); Hénon-Heiles, chaotic: Yoshida 4 (4.2×10⁻⁶); Double pendulum, chaotic: Implicit midpoint (0.0241).
- **Short against long runs.** Pendulum: RK4 starts out more accurate and falls behind Störmer-Verlet after about 273 periods. Kepler, e = 0.5: RK4 starts out more accurate and falls behind Störmer-Verlet after about 6 periods. Hénon-Heiles, chaotic: RK4 starts out more accurate and falls behind Störmer-Verlet after about 62 periods. Double pendulum, chaotic: RK4 starts out more accurate and falls behind Implicit midpoint after about 2894 periods.
- **Step-size control.** On the Kepler orbit, Verlet with a constant step had growth exponent 0.00; choosing the step from the current radius changed it to 0.86. Adaptive Runge-Kutta gave 1.01.
- **Round-off.** With an eighth-order symplectic method and 200 steps per period, the error in the first periods was only 1.0×10⁻¹⁴, so what follows is round-off. The RMS energy error of 32 pendulum orbits grew as time to the power 0.52 (± 0.06, from resampling the orbits). A random walk of independent rounding errors would give 0.5, a systematic bias 1.

## Growth in time

![Energy error against time for four systems](fig1_growth.png)

*Largest relative energy error so far, at equal cost. Lines that end early belong to runs that failed or whose energy error exceeded 1000 times the energy scale.*

| System | Method | Symplectic | Steps per period | Largest error | Exponent q | Verdict |
|---|---|---|---|---|---|---|
| Pendulum | Euler | no | 240 | above 0.1 | - | energy lost after 1 period |
| Pendulum | Explicit midpoint | no | 120 | above 0.1 | 0.97 ± 0.00 | energy lost after 1,404 periods |
| Pendulum | Runge-Kutta 4 | no | 60 | 0.056 | 1.00 ± 0.00 | grows |
| Pendulum | Symplectic Euler | yes | 240 | 0.0109 | 0.00 ± 0.00 | bounded |
| Pendulum | Störmer-Verlet | yes | 240 | 1.3×10⁻⁴ | 0.00 ± 0.00 | bounded |
| Pendulum | Yoshida 4 | yes | 80 | 3.1×10⁻⁶ | 0.00 ± 0.00 | bounded |
| Kepler, e = 0.5 | Euler | no | 240 | above 0.1 | - | energy lost after 2 periods |
| Kepler, e = 0.5 | Explicit midpoint | no | 120 | above 0.1 | 0.94 ± 0.03 | energy lost after 111 periods |
| Kepler, e = 0.5 | Runge-Kutta 4 | no | 60 | above 0.1 | 1.02 ± 0.01 | energy lost after 892 periods |
| Kepler, e = 0.5 | Symplectic Euler | yes | 240 | 0.0106 | 0.00 ± 0.00 | bounded |
| Kepler, e = 0.5 | Störmer-Verlet | yes | 240 | 4.7×10⁻⁴ | 0.00 ± 0.00 | bounded |
| Kepler, e = 0.5 | Yoshida 4 | yes | 80 | 1.9×10⁻⁴ | 0.00 ± 0.00 | bounded |
| Hénon-Heiles, chaotic | Euler | no | 240 | above 0.1 | - | energy lost after 0.5 periods |
| Hénon-Heiles, chaotic | Explicit midpoint | no | 120 | above 0.1 | 1.00 ± 0.00 | energy lost after 308 periods |
| Hénon-Heiles, chaotic | Runge-Kutta 4 | no | 60 | above 0.1 | 0.98 ± 0.00 | energy lost after 46,482 periods |
| Hénon-Heiles, chaotic | Symplectic Euler | yes | 240 | 0.0156 | 0.00 ± 0.00 | bounded |
| Hénon-Heiles, chaotic | Störmer-Verlet | yes | 240 | 1.1×10⁻⁴ | 0.00 ± 0.00 | bounded |
| Hénon-Heiles, chaotic | Yoshida 4 | yes | 80 | 4.2×10⁻⁶ | 0.01 ± 0.00 | bounded |
| Double pendulum, chaotic | Euler | no | 960 | above 0.1 | - | energy lost after 2 periods |
| Double pendulum, chaotic | Explicit midpoint | no | 480 | above 0.1 | 0.87 ± 0.02 | energy lost after 2,076 periods |
| Double pendulum, chaotic | Runge-Kutta 4 | no | 240 | above 0.1 | 1.03 ± 0.01 | energy lost after 15,880 periods |
| Double pendulum, chaotic | Implicit midpoint | yes | 120 | 0.0241 | 0.04 ± 0.01 | bounded |
| Double pendulum, chaotic | Gauss-Legendre 4 | yes | 60 | above 0.1 | 0.52 ± 0.05 | energy lost after 8,692 periods |

## Size against step

![Energy error against force evaluations per period](fig2_refinement.png)

*Largest energy error over 200 periods as the budget grows.*

| System | Method | Order of the method | Measured order of the energy error |
|---|---|---|---|
| Pendulum | Euler | 1 | not in the asymptotic range |
| Pendulum | Explicit midpoint | 2 | 2.96 ± 0.01 |
| Pendulum | Runge-Kutta 4 | 4 | 4.98 ± 0.00 |
| Pendulum | Symplectic Euler | 1 | 1.01 ± 0.00 |
| Pendulum | Störmer-Verlet | 2 | 2.00 ± 0.00 |
| Pendulum | Yoshida 4 | 4 | 3.99 ± 0.00 |
| Kepler, e = 0.5 | Euler | 1 | not in the asymptotic range |
| Kepler, e = 0.5 | Explicit midpoint | 2 | 3.01 ± 0.00 |
| Kepler, e = 0.5 | Runge-Kutta 4 | 4 | 5.00 ± 0.01 |
| Kepler, e = 0.5 | Symplectic Euler | 1 | 1.15 ± 0.03 |
| Kepler, e = 0.5 | Störmer-Verlet | 2 | 2.01 ± 0.00 |
| Kepler, e = 0.5 | Yoshida 4 | 4 | 3.89 ± 0.05 |
| Hénon-Heiles, chaotic | Euler | 1 | not in the asymptotic range |
| Hénon-Heiles, chaotic | Explicit midpoint | 2 | 3.04 ± 0.03 |
| Hénon-Heiles, chaotic | Runge-Kutta 4 | 4 | 4.99 ± 0.02 |
| Hénon-Heiles, chaotic | Symplectic Euler | 1 | 1.01 ± 0.00 |
| Hénon-Heiles, chaotic | Störmer-Verlet | 2 | 2.00 ± 0.00 |
| Hénon-Heiles, chaotic | Yoshida 4 | 4 | 4.02 ± 0.01 |
| Double pendulum, chaotic | Euler | 1 | not in the asymptotic range |
| Double pendulum, chaotic | Explicit midpoint | 2 | 2.80 ± 0.06 |
| Double pendulum, chaotic | Runge-Kutta 4 | 4 | 4.90 ± 0.04 |
| Double pendulum, chaotic | Implicit midpoint | 2 | 2.03 ± 0.04 |
| Double pendulum, chaotic | Gauss-Legendre 4 | 4 | 4.99 ± 0.49 |

For RK4 the energy error shrank with an average order of 5.0, faster than the order 4 of its trajectory error: on an oscillation the leading dissipative error term of RK4 is of fifth order.

## Step-size control and round-off

![Constant and varying steps, and round-off growth](fig3_steps_and_roundoff.png)

*Left: Kepler orbit with e = 0.5. Right: pendulum orbits integrated with an eighth-order symplectic method.*

## Related work

- A symplectic step close to the identity follows the exact flow of a slightly changed Hamiltonian, up to exponentially small terms. This is the usual explanation for bounded energy errors: G. Benettin, A. Giorgilli, J. Stat. Phys. 74, 1117 (1994); E. Hairer, C. Lubich, Numer. Math. 76, 441 (1997).
- Whether a variable step spoils a symplectic method was asked by R. D. Skeel, C. W. Gear, Physica D 60, 311 (1992). The run with a radius-dependent step above is an example.
- Independent rounding errors make the energy error grow as the square root of time (Brouwer's law): D. Brouwer, Astron. J. 46, 149 (1937). Implicit methods need care to reach it: E. Hairer, R. I. McLachlan, A. Razakarivony, BIT 48, 231 (2008).

## Limits of this study

- One orbit per system in the main comparison; other initial conditions change the size of the error, and near a separatrix also its growth.
- The ± of the exponents q is the standard error of a straight-line fit. The points of a running maximum depend on each other, so the true uncertainty is larger.
- Energy is only one measure. A run can conserve energy and still have a large phase error, and in the two chaotic systems no method follows the true trajectory for long.
- The budget counts function evaluations, not run time; the implicit methods need extra work per evaluation.

## Reproducing this report

| Item | Value |
|---|---|
| Command | `python -m scisim research a --full` |
| Configuration id | `0f2a32cada40` |
| SciSim | 1.0.0 |
| Python, NumPy, SciPy, Numba | 3.12.3, 2.5.5, 1.18.1, 0.68.1 |
| Machine | Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 |
| Run time | 89.8 s |

All numbers above are in `data.json` next to this file. Physical results repeat exactly for the same configuration on the same machine; run times depend on the hardware.
