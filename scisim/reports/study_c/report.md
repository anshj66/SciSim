# When do physics-informed networks beat conventional solvers?

**Question.** Under which conditions do physics-informed neural networks outperform or underperform conventional numerical solvers?

## Method

Networks have two hidden layers of 20 tanh units (32 for the d-dimensional problem) and are trained in double precision with 300 Adam steps followed by up to 1500 L-BFGS iterations, 3 random seeds per case. Initial and boundary conditions are built into the ansatz where possible; for advection and the d-dimensional problem they are part of the loss. Each network is compared with a conventional solver on the same machine, both on one processor core, where networks of this size train fastest. To avoid a weak opponent, second-order schemes are also run with Richardson extrapolation, and the faster variant counts; the polynomial surrogate picks its degree by cross-validation. “Same accuracy” means the coarsest tested resolution whose relative L2 error is at or below the network's. Errors are against exact solutions.

## Findings

- **Forward problems, few dimensions: conventional solvers were faster.** In 21 of 21 runs a conventional solver reached the network's accuracy, and it needed 577 to 23,693 times less time (median 15,863).
- **No failures at moderate difficulty.** None of these runs had an error above 10 %.
- **Accuracy falls with difficulty.** Oscillator frequency from 2 to 32: error 7.9×10⁻⁵ to 1.08 (conventional solver at 1 % of the time: 4.7×10⁻⁷); advection speed from 1 to 30: error 0.00133 to 0.657 (conventional solver at 1 % of the time: 1.8×10⁻⁴); viscosity (Burgers) from 0.5 to 0.0032: error 9.8×10⁻⁴ to 0.118 (conventional solver at 1 % of the time: 4.4×10⁻⁴); Poisson wavenumber from 1 to 6: error 1.8×10⁻⁶ to 0.0203 (conventional solver at 1 % of the time: 7.9×10⁻⁶).
- **More dimensions.** Up to d = 6 the grid method still matched the network's error, in 0.18 ms against 32 s at the highest dimension. The network's error grew from 3.2×10⁻⁷ (d = 1) to 0.316 (d = 6) at fixed size and training budget. Memory does limit the grid eventually: with 17 points per direction, d = 8 would need 21 GB per array.
- **Inverse problem.** Over 6 combinations of noise and sample size, the damping estimate was more accurate with least squares in 0, with the network in 0, and equal within 10 % (or below 0.1 %) in 6. Median time: 0.19 s against 4.5 s.
- **Many queries of the same problem.** The network was the most accurate surrogate with 16, 32, 64 training simulations (at 64: error 4.3×10⁻⁵ against 1.5×10⁻⁴ for the polynomial). With 128, 256 simulations the polynomial was better (at 256: 9.9×10⁻⁷ against 1.3×10⁻⁵). Counting training, the network became cheaper than direct simulation after 38,248 to 82,448 queries, the polynomial after 346 to 1,087. Outside the training range the network's error was 0.0425 to 0.131; the simulation's was 6.5×10⁻⁸.
- **Learning unknown dynamics.** At the highest noise level (1), sparse regression reproduced the Lorenz vector field to 1.2 % on the attractor and 1.5 % away from it; a network without structure reached 7.8 % and 94 %.

## Summary by condition

| Condition | Better choice here | Evidence |
|---|---|---|
| One forward solution, few dimensions | conventional solver | 15,863 times faster at equal accuracy (median) |
| Oscillatory, transport-dominated or sharp solutions | conventional solver | network error at the hardest setting: 0.0203 to 1.08 |
| Known model, unknown coefficients | neither | similar estimates; 23 times more computing for the network |
| Same problem for thousands of parameter values | network surrogate with 16, 32, 64 training runs; polynomial with 128, 256 | network errors 1.3×10⁻⁵ to 0.00298 inside the training range |
| Prediction outside the training range | simulation | surrogate errors of 0.0425 or more; the simulation stays at 6.5×10⁻⁸ |

## Forward problems

![Accuracy and time of networks and conventional solvers](fig1_forward.png)

*Each dot is one training run. Squares: the conventional solver with one per cent of the training time (left) and at the network's accuracy (right).*

| Problem | Network error | Training | Conventional solver, same accuracy | Time ratio | Residual (RMS) | Error beyond the training time |
|---|---|---|---|---|---|---|
| Exponential decay | 3.7×10⁻⁶ | 0.96 s | 0.081 ms | 13,207 | 5.3×10⁻⁶ | 0.00317 |
| Damped oscillator | 0.00688 | 1.2 s | 0.072 ms | 16,607 | 0.00491 | 11.2 |
| Nonlinear pendulum | 1.1×10⁻⁵ | 1.2 s | 0.062 ms | 19,464 | 9.2×10⁻⁵ | 0.267 |
| Heat equation | 6.2×10⁻⁶ | 4.8 s | 0.31 ms | 15,863 | 7.5×10⁻⁵ | 0.0012 |
| Viscous Burgers equation | 0.001 | 5.1 s | 3.2 ms | 1,582 | 0.0108 | 0.135 |
| Advection equation | 0.00133 | 5.7 s | 0.3 ms | 19,513 | 0.00159 | 0.00718 |
| Poisson equation in 2D | 1.8×10⁻⁶ | 5.7 s | 3.1 ms | 1,817 | 4.3×10⁻⁵ | - |

## Raising the difficulty

![Error against difficulty for four problems](fig2_difficulty.png)

*Dotted line: an error of 100 %, no better than predicting zero.*

## Dimensions and surrogates

![Error against dimension, and surrogate error against training simulations](fig3_dimension_and_surrogates.png)

*Left: fixed network and training budget. Right: solid lines inside the training range, dotted lines outside it.*

| Dimensions | Network error | Training | Grid with the same accuracy | Grid time |
|---|---|---|---|---|
| 1 | 3.2×10⁻⁷ | 6.5 s | 33 per direction | 0.12 ms |
| 2 | 7.3×10⁻⁴ | 10.4 s | 5 per direction | 0.12 ms |
| 3 | 0.00691 | 16.4 s | 17 per direction | 0.14 ms |
| 4 | 0.0426 | 20.9 s | 9 per direction | 0.15 ms |
| 5 | 0.129 | 25.9 s | 5 per direction | 0.14 ms |
| 6 | 0.316 | 32.1 s | 3 per direction | 0.18 ms |

| Training simulations | Method | Error inside | Error outside | Training | Time per 1000 queries | Break-even queries |
|---|---|---|---|---|---|---|
| 16 | Direct simulation | 1.3×10⁻⁸ | 6.5×10⁻⁸ | 0 s | 17 ms | - |
| 16 | Polynomial | 0.00418 | 0.115 | 6.8×10⁻⁴ s | 0.074 ms | 346 |
| 16 | Cubic radial basis functions | 0.00764 | 0.188 | 1.7×10⁻⁴ s | 0.11 ms | 317 |
| 16 | Neural network | 0.00298 | 0.131 | 0.642 s | 0.15 ms | 38,248 |
| 32 | Direct simulation | 1.3×10⁻⁸ | 6.5×10⁻⁸ | 0 s | 17 ms | - |
| 32 | Polynomial | 6.9×10⁻⁴ | 0.0591 | 9.4×10⁻⁴ s | 0.11 ms | 386 |
| 32 | Cubic radial basis functions | 0.00327 | 0.176 | 1.5×10⁻⁴ s | 0.15 ms | 340 |
| 32 | Neural network | 1.0×10⁻⁴ | 0.0425 | 0.948 s | 0.15 ms | 57,508 |
| 64 | Direct simulation | 1.3×10⁻⁸ | 6.5×10⁻⁸ | 0 s | 17 ms | - |
| 64 | Polynomial | 1.5×10⁻⁴ | 0.0443 | 0.00214 s | 0.16 ms | 476 |
| 64 | Cubic radial basis functions | 0.00168 | 0.15 | 1.9×10⁻⁴ s | 0.24 ms | 363 |
| 64 | Neural network | 4.3×10⁻⁵ | 0.0547 | 1 s | 0.19 ms | 59,530 |
| 128 | Direct simulation | 1.3×10⁻⁸ | 6.5×10⁻⁸ | 0 s | 17 ms | - |
| 128 | Polynomial | 9.5×10⁻⁶ | 0.0212 | 0.00435 s | 0.34 ms | 673 |
| 128 | Cubic radial basis functions | 9.1×10⁻⁴ | 0.143 | 5.3×10⁻⁴ s | 0.45 ms | 444 |
| 128 | Neural network | 2.0×10⁻⁵ | 0.0531 | 1.12 s | 0.16 ms | 67,762 |
| 256 | Direct simulation | 1.3×10⁻⁸ | 6.5×10⁻⁸ | 0 s | 17 ms | - |
| 256 | Polynomial | 9.9×10⁻⁷ | 0.0554 | 0.00939 s | 0.52 ms | 1,087 |
| 256 | Cubic radial basis functions | 2.7×10⁻⁴ | 0.139 | 0.00105 s | 0.81 ms | 590 |
| 256 | Neural network | 1.3×10⁻⁵ | 0.0485 | 1.38 s | 0.14 ms | 82,448 |

## Inverse problem

Two coefficients of a damped oscillator were estimated from noisy positions. Values are median relative errors.

| Noise | Samples | Least squares: ω | γ | Time | Network: ω | γ | Time |
|---|---|---|---|---|---|---|---|
| 0 % | 8 | 8.6×10⁻⁸ % | 1.4×10⁻⁶ % | 0.18 s | 0.00158 % | 0.0118 % | 4.1 s |
| 0 % | 40 | 8.0×10⁻⁸ % | 1.0×10⁻⁶ % | 0.18 s | 0.00505 % | 0.021 % | 4.6 s |
| 5 % | 8 | 0.139 % | 6.57 % | 0.2 s | 0.149 % | 6.62 % | 4.4 s |
| 5 % | 40 | 0.0364 % | 2.86 % | 0.28 s | 0.0404 % | 2.91 % | 5.3 s |
| 20 % | 8 | 0.481 % | 23.7 % | 0.21 s | 0.433 % | 23.6 % | 4.3 s |
| 20 % | 40 | 0.146 % | 11 % | 0.25 s | 0.124 % | 11 % | 4.9 s |

## Unknown dynamics

| Noise | Method | Error on the attractor | Error away from it | Valid prediction time | Correct terms found |
|---|---|---|---|---|---|
| 0 | SINDy | 2.0×10⁻⁴ % | 3.2×10⁻⁴ % | 6.00 | yes |
| 0 | Neural network | 0.125 % | 81.1 % | 1.88 | - |
| 0.1 | SINDy | 0.122 % | 0.163 % | 6.00 | yes |
| 0.1 | Neural network | 0.445 % | 80.6 % | 1.87 | - |
| 0.5 | SINDy | 0.407 % | 0.438 % | 1.98 | no |
| 0.5 | Neural network | 2.55 % | 92.2 % | 0.03 | - |
| 1 | SINDy | 1.19 % | 1.49 % | 1.80 | no |
| 1 | Neural network | 7.8 % | 93.9 % | 0.07 | - |

## Related work

- T. G. Grossmann, U. J. Komorowska, J. Latz, C.-B. Schönlieb, IMA J. Appl. Math. 89, 143 (2024) compared physics-informed networks with finite elements on elliptic, reaction-diffusion and Schrödinger problems. The networks did not win in solution time and accuracy there; in some experiments they were faster at evaluating a solution once trained.
- A. Krishnapriyan et al., NeurIPS 34, 26548 (2021) showed that such networks can fail on slightly harder convection, reaction and diffusion problems, and that the cause is the optimisation, not the size of the network. They also give remedies, which were not used here.
- N. McGreivy, A. Hakim, Nat. Mach. Intell. 6, 1256 (2024) traced overoptimistic claims for machine learning on fluid equations to weak baselines and reporting biases. The extrapolated and cross-validated baselines here are meant to avoid that.

## Limits of this study

- Small networks and short training on a CPU. Larger networks, longer training, adaptive weights or curriculum training can lower the errors, at a higher cost.
- All test problems have smooth or known solutions on simple domains. Complicated geometry, where meshing is the bottleneck, was not tested.
- The d-dimensional grid solver exploits the box shape of the domain. On irregular domains the comparison would shift towards the network.
- One example of each kind of task; the numbers do not transfer to other problems without testing.

## Reproducing this report

| Item | Value |
|---|---|
| Command | `python -m scisim research c --full` |
| Configuration id | `242f227fbe85` |
| SciSim | 1.0.0 |
| Python, NumPy, SciPy, Numba | 3.12.3, 2.5.5, 1.18.1, 0.68.1 |
| Machine | Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 |
| Run time | 990.8 s |

All numbers above are in `data.json` next to this file. Physical results repeat exactly for the same configuration on the same machine; run times depend on the hardware.
