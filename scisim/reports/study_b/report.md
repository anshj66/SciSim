# How does sensitivity to initial conditions change with parameters?

**Question.** How does initial-condition sensitivity change with parameters in a chaotic system?

## Method

Sensitivity is measured by the largest Lyapunov exponent λ, the average rate at which the distance between two nearby trajectories grows. It is computed from the linearised equations, solved together with the trajectory. λ > 0 means exponential sensitivity, λ = 0 a periodic or quasi-periodic motion, λ < 0 a steady state. One map and two flows were swept over a parameter, and the double pendulum over its energy with 64 random starting states at each value.

## Findings

- **No simple trend.** Logistic map: above the first chaotic value (3.57), 24 non-chaotic windows were found at this resolution, covering 10 % of the range. Lorenz: above the first chaotic value (22.88), 9 non-chaotic windows were found at this resolution, covering 14 % of the range. Rössler: above the first chaotic value (4.207), 10 non-chaotic windows were found at this resolution, covering 16 % of the range.
- **Growing on average.** Within the chaotic ranges, the rank correlation between parameter and exponent was 0.93 (Logistic map), 0.69 (Lorenz), 0.73 (Rössler). A value of 1 would mean that the exponent always rises with the parameter.
- **Universal onset.** Just above the onset of chaos in the logistic map, the upper envelope of the exponent followed a power law with exponent 0.4492 ± 0.0005. Renormalisation theory predicts ln 2 / ln δ = 0.4498; the difference is 5.7×10⁻⁴, within two standard errors. The exponents are averages over 160,000 iterations. With 20,000 the fit gave 0.441: the largest of many noisy averages comes out too high, and more so where the exponent itself is small.
- **The starting point matters, not only the parameter.** In the Lorenz system for ρ between 23.42 and 24.64, a trajectory started far away was still chaotic after 2000 time units while one started next to the steady state settled on it. The steady state loses stability at ρ = 24.7368.
- **Energy as the parameter.** For the double pendulum the share of random starting states with an exponent above 0.15 1/s was 0 % at 1 J, 0 % at 2.42 J, 0 % at 5.85 J, 12 % at 14.1 J, 100 % at 34.2 J, 98 % at 82.7 J, 55 % at 200 J. The median exponent was largest at 53.2 J (1.34 1/s). At the highest energy 45 % of the states were regular again. This fits the limit of very high energy: gravity then hardly matters, and without gravity the double pendulum is integrable.
- **What an exponent means in practice.** At ρ = 28 each extra correct digit in the initial state extended the forecast by 2.52 time units. That corresponds to a growth rate of 0.915, against 0.906 ± 0.001 from the tangent equations.

## Exponents over the whole range

![Largest Lyapunov exponent against the parameter of three systems](fig1_exponents.png)

*Shaded: parameter values with exponential sensitivity. Values below the lower axis limit are cut off.*

| System | Range | First chaotic value | Non-chaotic windows | Share of windows | Largest exponent | Rank correlation |
|---|---|---|---|---|---|---|
| Logistic map | 2.8 to 4 | 3.57 | 24 | 10 % | 0.693 at 4 | 0.93 |
| Lorenz | 0.5 to 200 | 22.88 | 9 | 14 % | 2.254 at 175.2 | 0.69 |
| Rössler | 2 to 10 | 4.207 | 10 | 16 % | 0.115 at 9.799 | 0.73 |

## Onset of chaos

![Coexisting outcomes in the Lorenz system and scaling in the logistic map](fig2_onset.png)

*Left: the same equations and parameter with two starting points. Right: universal scaling above the onset.*

## Check: exponents add up to the divergence

The Lorenz flow contracts volumes at the constant rate −(σ + 1 + β), so the three exponents must add up to that number. This tests the calculation independently of any published value.

| ρ | Exponents | Error of the first | Kaplan-Yorke dimension | Sum | Divergence | Motion |
|---|---|---|---|---|---|---|
| 10 | -0.5955, -0.5955, -12.4757 | 0.0001 | 0.000 | -13.66667 | -13.66667 | steady state |
| 28 | 0.9057, -0.0000, -14.5723 | 0.0013 | 2.062 | -13.66666 | -13.66667 | chaotic |
| 60 | 1.4097, 0.0002, -15.0766 | 0.0059 | 2.094 | -13.66666 | -13.66667 | chaotic |
| 99.65 | -0.0001, -0.0601, -13.6065 | 0.0004 | 1.000 | -13.66666 | -13.66667 | periodic or quasi-periodic |
| 160 | 0.0001, -1.2068, -12.4599 | 0.0005 | 1.000 | -13.66667 | -13.66667 | periodic or quasi-periodic |

## Energy and forecasts

![Double pendulum exponents against energy and forecast horizon of the Lorenz system](fig3_energy_and_horizon.png)

*Left: each dot is one random starting state. Right: time until the error reaches one tenth of the attractor's size.*

| Energy (J) | Median exponent (1/s) | Range | Share above threshold |
|---|---|---|---|
| 1 | 0.01 | 0.00 to 0.01 | 0 % |
| 1.56 | 0.01 | 0.00 to 0.01 | 0 % |
| 2.42 | 0.01 | 0.00 to 0.01 | 0 % |
| 3.76 | 0.01 | 0.00 to 0.01 | 0 % |
| 5.85 | 0.01 | 0.00 to 0.01 | 0 % |
| 9.09 | 0.01 | 0.00 to 0.01 | 0 % |
| 14.1 | 0.01 | 0.00 to 0.18 | 12 % |
| 22 | 0.45 | 0.01 to 0.56 | 97 % |
| 34.2 | 1.12 | 0.98 to 1.24 | 100 % |
| 53.2 | 1.34 | 0.01 to 1.53 | 95 % |
| 82.7 | 0.99 | 0.01 to 1.16 | 98 % |
| 129 | 0.99 | 0.00 to 1.37 | 64 % |
| 200 | 1.16 | 0.00 to 1.60 | 55 % |

## Related work

- The exponent 0.4498 for the growth of λ above a period-doubling cascade was derived by B. A. Huberman, J. Rudnick, Phys. Rev. Lett. 45, 154 (1980).
- Below ρ ≈ 24.06 chaos in the Lorenz system is only a transient (S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed., section 9.5). J. L. Kaplan, J. A. Yorke, Commun. Math. Phys. 67, 93 (1979) described these transients, and J. A. Yorke, E. D. Yorke, J. Stat. Phys. 21, 263 (1979) measured how long they last. A run of finite length mistakes the long ones for sustained chaos. The first chaotic value of the sweep and the lower end of the coexistence interval found here therefore lie below 24.06 and depend on the transient time.
- Chaos of the double pendulum at high energy was measured and simulated by T. Shinbrot, C. Grebogi, J. Wisdom, J. A. Yorke, Am. J. Phys. 60, 491 (1992).

## Limits of this study

- Exponents are finite-time averages. Close to a transition, very long chaotic transients cannot be told from sustained chaos.
- Windows narrower than the parameter spacing are missed, so their number is a lower bound.
- One starting point per parameter value was used for the maps and flows; other attractors may coexist.

## Reproducing this report

| Item | Value |
|---|---|
| Command | `python -m scisim research b --full` |
| Configuration id | `fed29fbaad54` |
| SciSim | 1.0.0 |
| Python, NumPy, SciPy, Numba | 3.12.3, 2.5.5, 1.18.1, 0.68.1 |
| Machine | Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 |
| Run time | 82.3 s |

All numbers above are in `data.json` next to this file. Physical results repeat exactly for the same configuration on the same machine; run times depend on the hardware.
