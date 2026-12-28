# Validation report

218 of 218 checks passed. This file is written by `python -m scisim validate`; every number was computed in that run (Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1).

An error is relative to the expected value unless marked *abs*. Where a check compares many values, the worst one is shown.

## What is covered

Number of checks of each kind. An empty field means that the kind does not apply or is covered by another row: orders of convergence, for example, are measured once for each numerical method, under *Numerics*.

| Model | Analytic solution | Limiting case | Conservation law | Dimensions and units | Independent method | Published value |
|---|---|---|---|---|---|---|
| Simple pendulum | 2 | 1 | 1 | 1 |  |  |
| Double pendulum |  | 1 | 1 | 1 | 1 |  |
| Coupled oscillators | 2 | 1 | 1 | 1 |  |  |
| Damped harmonic oscillator | 1 | 1 | 1 | 1 |  |  |
| Driven oscillator | 1 | 1 | 1 | 1 |  | 1 |
| Central-force motion | 1 | 1 | 1 | 1 |  |  |
| Kepler orbit | 2 | 1 | 1 | 1 |  |  |
| N-body gravity |  | 1 | 1 | 1 |  | 1 |
| Three-body problem | 1 | 1 | 1 | 1 | 1 | 2 |
| Restricted three-body problem | 2 | 1 | 1 | 1 |  |  |
| Logistic map | 4 | 1 |  |  |  | 1 |
| Lorenz system | 1 | 1 | 1 | 1 | 1 | 2 |
| Rössler system |  | 1 |  | 1 | 1 | 2 |
| Hénon-Heiles system | 1 | 1 | 1 | 1 |  |  |
| Regular and chaotic motion |  |  |  |  | 1 |  |
| Charge distributions | 1 | 1 | 1 | 1 | 1 |  |
| Potentials | 2 | 1 |  | 1 | 1 |  |
| Magnetic fields | 2 | 1 | 1 | 1 |  |  |
| Waves in one dimension | 3 | 1 | 1 | 1 |  |  |
| Coupled waves | 1 | 1 | 1 | 1 |  |  |
| Maxwell equations, 1D | 1 | 1 | 1 | 1 |  |  |
| Waves in two dimensions | 1 |  |  | 1 | 1 |  |
| Diffraction | 3 | 1 |  | 1 | 1 |  |
| Infinite square well | 1 | 1 |  | 1 |  |  |
| Finite well | 1 | 1 |  | 1 |  |  |
| Harmonic oscillator | 2 | 1 |  | 1 |  |  |
| Morse potential | 1 | 1 |  | 1 |  |  |
| Eigenstates |  | 1 | 1 | 1 | 1 |  |
| Wave packet | 2 | 1 | 3 | 1 | 1 |  |
| Tunnelling | 2 | 1 | 1 | 1 | 1 |  |
| Orbital precession |  | 1 |  | 1 | 1 | 1 |
| Orbit around a black hole | 2 | 1 | 1 | 1 |  |  |
| Photon trajectories | 1 | 1 |  | 1 | 1 | 1 |
| Gravitational lensing | 2 | 1 |  | 1 | 1 | 1 |
| Time dilation |  | 1 |  | 1 |  | 1 |
| Escape and stability | 2 | 1 |  | 1 |  |  |
| Network derivatives |  |  |  |  | 1 |  |
| PINN loss |  |  |  |  | 1 |  |
| PINN | 2 |  |  |  |  |  |
| Parameter estimation | 1 |  |  |  | 1 |  |
| System identification |  | 1 |  | 1 |  | 1 |
| Surrogate models | 1 | 1 |  | 1 |  |  |

## Engine

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Simple pendulum | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Double pendulum | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Coupled oscillators | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Damped harmonic oscillator | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Driven oscillator | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Central-force motion | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Kepler orbit | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| N-body gravity | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Three-body problem | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Restricted three-body problem | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Lorenz system | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Rössler system | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Hénon-Heiles system | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| Orbit around a black hole | Dimensions and units | Every term of the equations and every invariant has consistent units | 0 | 0 | 0 abs | 0 | pass |
| All models | Independent method | Compiled and NumPy right-hand sides agree for random states | 2.012e-16 | 0 | 2.012e-16 abs | 1.000e-13 | pass |
| All models | Independent method | Complex-step Jacobians agree with central differences | 6.708e-09 | 0 | 6.708e-09 abs | 2.000e-06 | pass |

## Mechanics

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Simple pendulum | Analytic solution | Swinging trajectory against Jacobi elliptic functions | 4.470e-14 | 0 | 4.470e-14 abs | 1.000e-09 | pass |
| Simple pendulum | Analytic solution | Rotating trajectory against Jacobi elliptic functions | 1.719e-13 | 0 | 1.719e-13 abs | 1.000e-09 | pass |
| Simple pendulum | Limiting case | Period at 0.01 rad tends to the harmonic value | 2.00608 | 2.00607 | 6.250e-06 | 1.000e-05 | pass |
| Simple pendulum | Conservation law | Verlet energy error stays below (omega h)^2 over 1000 periods | 0.190908 | 0 | 0.190908 abs | 1 | pass |
| Double pendulum | Limiting case | Small-angle normal frequencies equal sqrt((2 -+ sqrt 2) g/L) | 2.3972 | 2.3972 | 5.371e-16 | 1.000e-09 | pass |
| Double pendulum | Conservation law | Without gravity the total angular momentum is constant | 2.132e-15 | 0 | 2.132e-15 abs | 1.000e-12 | pass |
| Double pendulum | Independent method | Chaotic motion for 5 s: Gauss-Legendre 4 against SciPy DOP853 | 1.039e-08 | 0 | 1.039e-08 abs | 1.000e-06 | pass |
| Coupled oscillators | Analytic solution | Eight masses against the normal-mode solution | 6.064e-11 | 0 | 6.064e-11 abs | 1.000e-08 | pass |
| Coupled oscillators | Analytic solution | Mode frequencies against (k + 2 kc (1 - cos(j pi/N)))/m | 3.29092 | 3.29092 | 1.349e-16 | 1.000e-12 | pass |
| Damped harmonic oscillator | Analytic solution | Under-, critically and over-damped motion against closed forms | 8.260e-09 | 0 | 8.260e-09 abs | 1.000e-08 | pass |
| Damped harmonic oscillator | Conservation law | Energy lost equals heat produced | 1.997e-10 | 0 | 1.997e-10 abs | 1.000e-09 | pass |
| Driven oscillator | Analytic solution | Steady amplitude against the resonance formula | 0.973769 | 0.973769 | 4.845e-08 | 1.000e-06 | pass |
| Driven oscillator | Limiting case | Slow drive gives the static displacement F0/k | 0.250155 | 0.25 | 6.183e-04 | 0.001 | pass |
| Driven oscillator | Conservation law | Energy gained equals net work, with the cubic spring on | 7.014e-10 | 0 | 7.014e-10 abs | 1.000e-07 | pass |
| Central-force motion | Analytic solution | Apsidal angle of near-circular orbits is pi/sqrt(n+3) for n = -2.5 ... 2 | 4.44297 | 4.44288 | 1.895e-05 | 1.000e-04 | pass |
| Kepler orbit | Analytic solution | Eccentric orbit (e = 0.7) against Kepler's equation | 1.275e-11 | 0 | 1.275e-11 abs | 1.000e-09 | pass |
| Kepler orbit | Analytic solution | Kepler's third law: T = a^(3/2) years for a = 0.387, 1 and 5.2 AU | 1 | 1 | 2.121e-14 | 1.000e-07 | pass |
| Kepler orbit | Conservation law | Eccentricity vector, energy and angular momentum are constant | 6.953e-14 | 0 | 6.953e-14 abs | 1.000e-09 | pass |
| N-body gravity | Limiting case | Two bodies follow the Kepler solution with mu = G(m1+m2) | 2.402e-13 | 0 | 2.402e-13 abs | 1.000e-09 | pass |
| N-body gravity | Conservation law | Solar system for 10 years: energy, momentum and angular momentum | 6.380e-10 | 0 | 6.380e-10 abs | 1.000e-07 | pass |
| N-body gravity | Published value | Orbital period of Jupiter from the simulation (years) (JPL mean elements: 11.862 yr) | 11.854 | 11.862 | 6.727e-04 | 0.002 | pass |
| Three-body problem | Published value | The figure-eight orbit closes after T = 6.32591398 (Chenciner and Montgomery 2000) | 3.896e-08 | 0 | 3.896e-08 abs | 1.000e-06 | pass |
| Three-body problem | Analytic solution | Equilateral triangle rotates rigidly | 5.685e-13 | 0 | 5.685e-13 abs | 1.000e-09 | pass |
| Three-body problem | Published value | Pythagorean problem: the lightest body has positive two-body energy at t = 70, the other two form a binary (Szebehely and Peters 1967) | 1 | 1 | 0 abs | 0 | pass |
| Restricted three-body problem | Analytic solution | Earth-Moon points L1, L2, L3 against the roots of Euler's quintic equations | 1.15568 | 1.15568 | 1.921e-16 | 1.000e-09 | pass |
| Restricted three-body problem | Analytic solution | L4 loses stability at the Routh mass ratio (1 - sqrt(23/27))/2 | 0.0385209 | 0.0385209 | 8.261e-12 | 1.000e-06 | pass |
| Restricted three-body problem | Conservation law | Jacobi constant over 20 time units | 3.695e-12 | 0 | 3.695e-12 abs | 1.000e-09 | pass |
| Three-body problem | Independent method | Floquet multipliers of the figure-eight multiply to 1 (symplectic map) | 1 | 1 | 1.241e-12 | 1.000e-06 | pass |
| Coupled oscillators | Limiting case | Without coupling every mass swings at sqrt(k/m) | 1.22474 | 1.22474 | 0 | 1.000e-12 | pass |
| Coupled oscillators | Conservation law | Energy of eight masses over 100 s | 2.305e-13 | 0 | 2.305e-13 abs | 1.000e-09 | pass |
| Damped harmonic oscillator | Limiting case | Without friction the motion is x0 cos(sqrt(k/m) t) | -0.00985352 | -0.00985352 | 5.147e-10 | 1.000e-08 | pass |
| Central-force motion | Limiting case | An inverse-square force gives the Kepler ellipse | -0.0381644 | -0.0381644 | 9.414e-13 | 1.000e-09 | pass |
| Central-force motion | Conservation law | Energy and angular momentum for n = 1.5 | 6.680e-14 | 0 | 6.680e-14 abs | 1.000e-09 | pass |
| Kepler orbit | Limiting case | At e = 0 the orbit is a circle with speed sqrt(mu/r) | 1 | 1 | 1.270e-13 | 1.000e-10 | pass |
| Three-body problem | Limiting case | A third body without mass moves as in the restricted three-body problem | -0.574376 | -0.574376 | 5.423e-12 | 1.000e-08 | pass |
| Three-body problem | Conservation law | Energy, momentum and angular momentum of the figure-eight | 5.195e-14 | 0 | 5.195e-14 abs | 1.000e-08 | pass |
| Restricted three-body problem | Limiting case | For a light second body L1 and L2 lie at the distance (mu/3)^(1/3) | 0.00321484 | 0.0032183 | 0.00107389 | 0.002 | pass |

## Nonlinear

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Logistic map | Analytic solution | Exponent at r = 4 equals ln 2 | 0.693152 | 0.693147 | 6.517e-06 | 0.002 | pass |
| Logistic map | Analytic solution | Orbit at r = 4 equals sin^2(2^n arcsin sqrt(x0)) for 15 steps | 0.176954 | 0.176954 | 1.204e-13 | 1.000e-09 | pass |
| Logistic map | Analytic solution | Period doubles at r = 3 and r = 1 + sqrt 6 | 2.99998 | 3 | 7.078e-06 | 1.000e-04 | pass |
| Logistic map | Published value | Feigenbaum's delta from superstable cycles (4.669201609) | 4.6692 | 4.6692 | 1.143e-07 | 1.000e-06 | pass |
| Logistic map | Analytic solution | The period-3 window opens at 1 + sqrt 8 | 3.82843 | 3.82843 | 2.103e-13 | 1.000e-06 | pass |
| Lorenz system | Published value | Largest exponent at the classic parameters (Sprott 2003: 0.9056) | 0.905861 | 0.90564 | 2.443e-04 | 0.015 | pass |
| Lorenz system | Published value | Kaplan-Yorke dimension (Sprott 2003: 2.0622) | 2.06227 | 2.06215 | 5.701e-05 | 0.003 | pass |
| Lorenz system | Conservation law | Exponents add up to the divergence -(sigma + 1 + beta) | -13.6667 | -13.6667 | 4.523e-07 | 1.000e-04 | pass |
| Lorenz system | Independent method | Tangent equations and two nearby trajectories give the same exponent | 0.904156 | 0.904901 | 8.235e-04 | 0.05 | pass |
| Lorenz system | Analytic solution | Steady states lose stability at rho = 470/19 | 24.7368 | 24.7368 | 1.436e-15 | 1.000e-09 | pass |
| Lorenz system | Limiting case | Below rho = 1 every trajectory decays to the origin | 7.573e-14 | 0 | 7.573e-14 abs | 1.000e-06 | pass |
| Rössler system | Published value | Largest exponent at a = b = 0.2, c = 5.7 (Sprott 2003: 0.0714) | 0.0722393 | 0.0714 | 0.0117552 | 0.05 | pass |
| Rössler system | Published value | First period doubling at c = 2.8324 (Wilczak and Zgliczyński 2009) | 2.83119 | 2.83244 | 4.446e-04 | 0.003 | pass |
| Driven oscillator | Published value | Ueda's case: largest exponent of x'' + 0.05 x' + x^3 = 7.5 cos t (Sprott 2003: 0.1034) | 0.101492 | 0.1034 | 0.0184556 | 0.03 | pass |
| Hénon-Heiles system | Analytic solution | Escape saddles sit at energy 1/6 | 0.166667 | 0.166667 | 1.665e-16 | 1.000e-12 | pass |
| Hénon-Heiles system | Conservation law | Section points lie on the energy surface | 0.0833333 | 0.0833333 | 7.472e-09 | 1.000e-06 | pass |
| Regular and chaotic motion | Independent method | Exponent of a Kepler orbit vanishes while the double pendulum's does not (ratio below 0.05) | 0.0308066 | 0 | 0.0308066 abs | 0.05 | pass |
| Logistic map | Limiting case | Below r = 1 the population dies out and the exponent is ln r | -0.693147 | -0.693147 | 6.695e-14 | 1.000e-06 | pass |
| Rössler system | Limiting case | Both equilibria merge at x = c/2 when c^2 tends to 4 a b | 0.399943 | 0.4 | 1.414e-04 | 0.001 | pass |
| Rössler system | Independent method | The three exponents add up to the mean divergence a + <x> - c along the orbit | -5.32253 | -5.32264 | 1.984e-05 | 0.01 | pass |
| Hénon-Heiles system | Limiting case | Small motions are harmonic with frequency 1 | -0.495717 | -0.495803 | 8.665e-05 | 0.005 | pass |

## Electromagnetism

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Charge distributions | Analytic solution | On-axis field of a ring, a disk and a line | 1 | 1 | 5.995e-15 | 1.000e-10 | pass |
| Charge distributions | Conservation law | Gauss's law: flux equals enclosed charge over eps0 | 3.000e-09 | 3.000e-09 | 1.379e-16 | 1.000e-10 | pass |
| Charge distributions | Limiting case | Far from a dipole the potential is k p cos(theta)/r^2 | 0.0741778 | 0.0741775 | 5.073e-06 | 1.000e-04 | pass |
| Charge distributions | Independent method | E equals minus the numerical gradient of the potential | 1536.26 | 1536.26 | 2.367e-08 | 1.000e-07 | pass |
| Potentials | Analytic solution | Box with one side at V against its Fourier series | 0.616229 | 0.616351 | 1.616e-04 | 0.001 | pass |
| Potentials | Analytic solution | Capacitance of a coaxial line by finite elements | 4.014e-11 | 4.013e-11 | 3.573e-04 | 0.001 | pass |
| Potentials | Independent method | Finite differences and finite elements agree on a charged box | 1.84017 | 1.83656 | 0.00196309 | 0.002 | pass |
| Magnetic fields | Analytic solution | Finite wire, loop on its axis, Helmholtz pair and solenoid | 1 | 1 | 5.388e-08 | 1.000e-06 | pass |
| Magnetic fields | Analytic solution | Loop off its axis against complete elliptic integrals | 1.014e-04 | 1.014e-04 | 1.694e-10 | 1.000e-06 | pass |
| Magnetic fields | Conservation law | Ampere's law round a wire and round empty space | 1 | 1 | 2.220e-16 abs | 1.000e-09 | pass |
| Waves in one dimension | Analytic solution | Pulse with fixed, mixed and free ends against d'Alembert's solution | 3.975e-04 | 0 | 3.975e-04 abs | 0.001 | pass |
| Waves in one dimension | Conservation law | Discrete energy with fixed, free and periodic ends | 7.832e-15 | 0 | 7.832e-15 abs | 1.000e-12 | pass |
| Waves in one dimension | Analytic solution | Standing-wave frequency obeys the scheme's dispersion relation | 1.49989 | 1.49989 | 1.390e-08 | 1.000e-06 | pass |
| Waves in one dimension | Limiting case | An absorbing end reflects less than 0.1 % of the amplitude | 2.134e-06 | 0 | 2.134e-06 abs | 0.001 | pass |
| Waves in one dimension | Analytic solution | Reflection and transmission where the speed halves | -0.333286 | -0.333333 | 4.747e-05 abs | 0.002 | pass |
| Coupled waves | Analytic solution | Energy exchange between two strings against the normal-mode solution | 2.119e-04 | 0 | 2.119e-04 abs | 0.001 | pass |
| Coupled waves | Conservation law | Total energy of the coupled strings | 1.427e-14 | 0 | 1.427e-14 abs | 1.000e-12 | pass |
| Maxwell equations, 1D | Analytic solution | Slab reflectance against the Fabry-Perot formula | 0.0843999 | 0.0854152 | 0.00101522 abs | 0.003 | pass |
| Maxwell equations, 1D | Conservation law | Reflected plus transmitted energy equals the incident energy | 0.999554 | 1 | 4.455e-04 | 0.002 | pass |
| Waves in two dimensions | Analytic solution | Amplitude round a point source follows the Hankel function | 0.0738254 | 0.0729456 | 0.0110733 | 0.05 | pass |
| Waves in two dimensions | Independent method | Double-slit maxima sit where Huygens' construction puts them (degrees) | -29.9684 | -29.5763 | 0.392107 abs | 0.8 | pass |
| Diffraction | Limiting case | Huygens sum tends to the Fraunhofer formula far away | 0.258376 | 0.258462 | 8.626e-05 abs | 0.001 | pass |
| Diffraction | Analytic solution | Near-field slit pattern against Fresnel integrals | 0.640369 | 0.64037 | 1.543e-06 abs | 1.000e-04 | pass |
| Diffraction | Analytic solution | Intensity at a straight shadow edge is one quarter | 0.25 | 0.25 | 0 | 1.000e-12 | pass |
| Diffraction | Independent method | Angular-spectrum field behind a rectangular opening against Fresnel integrals | 1.79315 | 1.79883 | 0.00567238 abs | 0.03 | pass |
| Diffraction | Analytic solution | First dark ring of a circular aperture at 1.2197 lambda/D | 0.00121967 | 0.00121967 | 8.199e-08 | 1.000e-04 | pass |
| Potentials | Limiting case | Between wide, close plates the field tends to V/d | 10000 | 10000 | 5.969e-09 | 0.001 | pass |
| Magnetic fields | Limiting case | Far from a loop the field is that of a dipole, mu0 I a^2 / (2 z^3) | 1.256e-10 | 1.257e-10 | 1.500e-04 | 2.000e-04 | pass |
| Coupled waves | Limiting case | Without coupling the second string stays at rest | -0.587789 | -0.587785 | 4.104e-06 abs | 0.001 | pass |
| Maxwell equations, 1D | Limiting case | A slab of index 1 lets everything pass | 0.999583 | 1 | 4.167e-04 abs | 0.001 | pass |
| Charge distributions | Dimensions and units | Field changes as Q/L^2 and potential as Q/L | 0.780822 | 0.780822 | 8.531e-16 | 1.000e-12 | pass |
| Potentials | Dimensions and units | Potential changes as V and field as V/L, with charge in the box | -64.2789 | -64.2789 | 1.895e-15 | 1.000e-09 | pass |
| Magnetic fields | Dimensions and units | Field changes as I/L | 1.90444 | 1.90444 | 3.498e-16 | 1.000e-12 | pass |
| Waves in one dimension | Dimensions and units | Same motion of a damped string in other units | -0.157022 | -0.157022 | 1.551e-14 | 1.000e-10 | pass |
| Coupled waves | Dimensions and units | Same exchange of energy in other units | -0.129633 | -0.129633 | 1.282e-14 | 1.000e-10 | pass |
| Maxwell equations, 1D | Dimensions and units | A larger slab reflects the same at a longer wavelength | 0.147472 | 0.147472 | 1.921e-15 | 1.000e-06 | pass |
| Waves in two dimensions | Dimensions and units | Same double-slit pattern in other units | 0.858606 | 0.858606 | 3.664e-15 | 1.000e-09 | pass |
| Diffraction | Dimensions and units | Patterns depend only on ratios of lengths | 0.26419 | 0.26419 | 1.531e-10 | 1.000e-09 | pass |

## Quantum

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Infinite square well | Analytic solution | First five energies with all four methods | 1.00013 | 1 | 1.285e-04 | 2.000e-04 | pass |
| Finite well | Analytic solution | Bound-state energies against the matching conditions | 1.0002 | 1 | 2.035e-04 | 3.000e-04 | pass |
| Finite well | Limiting case | A very deep well approaches the infinite well | 44.0186 | 44.4132 | 0.00888528 | 0.02 | pass |
| Harmonic oscillator | Analytic solution | First six energies (n + 1/2) hbar omega, fourth-order methods | 1 | 1 | 1.708e-07 | 1.000e-06 | pass |
| Harmonic oscillator | Analytic solution | Uncertainty product (n + 1/2) hbar | 4.5 | 4.5 | 1.166e-07 | 1.000e-05 | pass |
| Morse potential | Analytic solution | Anharmonic energies against the closed form | 9.58224 | 9.58224 | 1.150e-07 | 1.000e-06 | pass |
| Eigenstates | Conservation law | Normalised and mutually orthogonal in a double well | 4.881e-16 | 0 | 4.881e-16 abs | 1.000e-09 | pass |
| Eigenstates | Independent method | Finite-element energies lie above the exact ones (variational principle) | 0 | 0 | 0 abs | 0 | pass |
| Wave packet | Analytic solution | Free spreading packet with the split-step method | 1.949e-14 | 0 | 1.949e-14 abs | 1.000e-10 | pass |
| Wave packet | Analytic solution | Displaced ground state keeps its shape in a harmonic well | 0.385465 | 0.385469 | 4.666e-06 abs | 1.000e-05 | pass |
| Wave packet | Conservation law | Norm and energy with both propagators over 2000 steps | 7.985e-06 | 0 | 7.985e-06 abs | 1.000e-04 | pass |
| Wave packet | Conservation law | Split-step keeps the energy at a sharp barrier while the step is below the resonance limit | 2.000e-05 | 0 | 2.000e-05 abs | 1.000e-04 | pass |
| Wave packet | Limiting case | Above the limit the same run gains energy, as the theory predicts (drift above 1 %) | 1 | 1 | 0 abs | 0.5 | pass |
| Wave packet | Independent method | Split-step and Crank-Nicolson agree on scattering from a barrier | 3.663e-04 | 0 | 3.663e-04 abs | 0.01 | pass |
| Wave packet | Conservation law | Ehrenfest: d<x>/dt equals <p>/m | -1.04822 | -1.04825 | 2.907e-05 abs | 0.002 | pass |
| Tunnelling | Analytic solution | Transfer matrix against the rectangular-barrier formula | 0.898157 | 0.898157 | 6.661e-16 | 1.000e-10 | pass |
| Tunnelling | Conservation law | Transmission plus reflection equals one for a double barrier | 1 | 1 | 8.882e-15 | 1.000e-09 | pass |
| Tunnelling | Analytic solution | Perfect transmission above a barrier when a whole number of half waves fits | 1 | 1 | 0 | 1.000e-12 | pass |
| Tunnelling | Limiting case | WKB exponent for a thick barrier: ln T(WKB)/ln T(exact) tends to 1 | 1.00189 | 1 | 0.00189201 | 0.02 | pass |
| Tunnelling | Independent method | Packet simulation against the spectrum-averaged plane-wave result | 0.105972 | 0.1057 | 0.0025673 | 0.01 | pass |
| Infinite square well | Limiting case | High states fill the well evenly: <x^2> tends to L^2/3 | 0.333302 | 0.333333 | 9.499e-05 | 2.000e-04 | pass |
| Harmonic oscillator | Limiting case | A weak term lambda x^4 lifts the ground level by 3 lambda/4 | 0.749738 | 0.75 | 3.497e-04 | 0.001 | pass |
| Morse potential | Limiting case | In a wide, deep well the lowest levels become those of an oscillator | 14.9888 | 15 | 7.500e-04 | 0.002 | pass |
| Eigenstates | Limiting case | A higher wall between two wells closes the splitting of the lowest pair | 5.211e-07 | 0 | 5.211e-07 abs | 0.001 | pass |
| Eigenstates | Dimensions and units | All methods: energies change as M L^2/T^2, wave functions as L^(-1/2) | 1.7695 | 1.7695 | 1.668e-13 | 1.000e-06 | pass |
| Infinite square well | Dimensions and units | Formula: energies change as hbar^2/(m L^2) | 19.7392 | 19.7392 | 7.999e-17 | 1.000e-12 | pass |
| Finite well | Dimensions and units | Bound-state condition gives the same levels in other units | 14.0022 | 14.0022 | 1.779e-16 | 1.000e-09 | pass |
| Harmonic oscillator | Dimensions and units | Potential and levels change as m omega^2 x^2 and hbar omega | 3.38 | 3.38 | 1.314e-16 | 1.000e-12 | pass |
| Morse potential | Dimensions and units | Same number of levels and same energies in other units | 4.00408 | 4.00408 | 1.490e-16 | 1.000e-12 | pass |
| Wave packet | Dimensions and units | Both methods: same motion over a barrier in other units | 0.226458 | 0.226458 | 1.178e-14 | 1.000e-09 | pass |
| Tunnelling | Dimensions and units | Transmission is a pure number: closed form, transfer matrix and WKB | 0.0413053 | 0.0413053 | 5.040e-16 | 1.000e-09 | pass |

## Relativity

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Orbital precession | Published value | Perihelion advance of Mercury (arcseconds per century) (Will 2014: 42.98) | 42.9807 | 42.98 | 1.534e-05 | 0.001 | pass |
| Orbital precession | Independent method | Integrated geodesic against the elliptic integral, weak and strong field | 1 | 1 | 2.921e-13 | 1.000e-09 | pass |
| Orbital precession | Limiting case | Far from the centre the advance tends to 6 pi GM/(c^2 p) | 1.885e-05 | 1.885e-05 | 4.540e-06 | 1.000e-05 | pass |
| Orbit around a black hole | Conservation law | Energy recomputed from the metric condition along a precessing orbit | 3.135e-14 | 0 | 3.135e-14 abs | 1.000e-10 | pass |
| Orbit around a black hole | Analytic solution | Radial fall: radius against proper time on the cycloid | 15.9145 | 15.9145 | 1.908e-13 | 1.000e-08 | pass |
| Orbit around a black hole | Analytic solution | Circular orbits: a small push grows inside 6M and stays bounded outside | 2 | 2 | 0 abs | 0 | pass |
| Orbit around a black hole | Limiting case | Radial frequency ratio tends to sqrt(1 - 6M/r) | 0.894427 | 0.894427 | 3.791e-10 | 1.000e-04 | pass |
| Photon trajectories | Independent method | Traced deflection against the exact integral for b = 5.2 ... 1000 | 1 | 1 | 2.732e-11 | 1.000e-08 | pass |
| Photon trajectories | Analytic solution | Capture sets in at b = 3 sqrt 3 GM/c^2 | 5.19615 | 5.19615 | 4.183e-09 | 1.000e-06 | pass |
| Photon trajectories | Limiting case | Weak-field series to second order at b = 10^4 | 4.001e-04 | 4.001e-04 | 1.067e-07 | 1.000e-06 | pass |
| Photon trajectories | Published value | Strong-deflection limit just outside the critical impact parameter (Bozza 2002) | 8.81049 | 8.81011 | 4.268e-05 | 0.001 | pass |
| Gravitational lensing | Published value | Light deflection at the solar limb (arcseconds) (Will 2014: 1.7505) | 1.75119 | 1.7505 | 3.944e-04 | 0.001 | pass |
| Gravitational lensing | Analytic solution | Newtonian deflection of a particle at speed c is half the relativistic value | 8.490e-06 | 8.490e-06 | 1.502e-12 | 1.000e-05 | pass |
| Gravitational lensing | Independent method | Area of the ray-traced image of a disc against the averaged point-lens magnification | 2.20858 | 2.2078 | 3.549e-04 | 0.002 | pass |
| Gravitational lensing | Analytic solution | Image positions solve the lens equation, magnifications add up | 2.83952 | 2.83952 | 6.256e-16 | 1.000e-12 | pass |
| Time dilation | Published value | Net drift of a GPS clock (microseconds per day) (Ashby 2003: 38.575) | 38.61 | 38.575 | 9.067e-04 | 0.002 | pass |
| Time dilation | Limiting case | Weak-field rate at the Earth's surface | 6.961e-10 | 6.961e-10 | 0 | 1.000e-09 | pass |
| Escape and stability | Analytic solution | Escape speed measured by a static observer equals c at the horizon | 2.998e+08 | 2.998e+08 | 0 | 1.000e-09 | pass |
| Escape and stability | Analytic solution | Extrema of the effective potential against the exact circular radii | 13.8072 | 13.8072 | 9.510e-10 | 1.000e-06 | pass |
| Gravitational lensing | Limiting case | Far from the lens: one image at the source, magnification 1 | 1.0001 | 1 | 9.999e-05 | 2.000e-04 | pass |
| Escape and stability | Limiting case | Far away the circular orbit is Newton's: L = sqrt(G M r) | 1 | 1 | 1.500e-06 | 1.000e-05 | pass |
| Orbital precession | Dimensions and units | Advance per orbit depends only on GM/(c^2 a) and e | 5.019e-07 | 5.019e-07 | 2.109e-16 | 1.000e-09 | pass |
| Photon trajectories | Dimensions and units | Deflection depends only on GM/(c^2 b) | 1.7512 | 1.7512 | 0 | 1.000e-12 | pass |
| Gravitational lensing | Dimensions and units | Einstein angle depends on ratios; image angles change with it, magnifications do not | 1 | 1 | 3.650e-16 | 1.000e-12 | pass |
| Time dilation | Dimensions and units | Clock rates depend only on GM/(c^2 r) | 0.923221 | 0.923221 | 0 | 1.000e-14 | pass |
| Escape and stability | Dimensions and units | Newtonian speeds change as L/T, the orbital period as T | 0.41 | 0.41 | 3.118e-18 | 1.000e-12 | pass |

## Machine learning

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Network derivatives | Independent method | Input derivatives of the network against central differences | -0.868101 | -0.868101 | 6.450e-08 | 1.000e-06 | pass |
| PINN loss | Independent method | Gradient of the loss against central differences for every problem | 2.285e-10 | 0 | 2.285e-10 abs | 1.000e-06 | pass |
| PINN | Analytic solution | Hard-constraint ansatz satisfies initial and boundary data exactly | 1.225e-16 | 0 | 1.225e-16 abs | 1.000e-12 | pass |
| PINN | Analytic solution | Trained solutions of the decay and heat equations (relative L2 error) | 4.007e-05 | 0 | 4.007e-05 abs | 0.001 | pass |
| Parameter estimation | Analytic solution | Noise-free data return the true coefficients (least squares) | 9 | 9 | 7.145e-10 | 1.000e-06 | pass |
| Parameter estimation | Independent method | Quoted standard errors cover the truth at the expected rate (68 % within one) | 0.716667 | 0.683 | 0.0336667 abs | 0.12 | pass |
| System identification | Published value | SINDy recovers the seven Lorenz coefficients from clean data (Brunton et al. 2016) | 27.9998 | 28 | 5.824e-06 | 0.001 | pass |
| Surrogate models | Analytic solution | The simulation being approximated is itself accurate (pendulum period) | 1 | 1 | 8.075e-10 | 1.000e-06 | pass |
| Surrogate models | Limiting case | Small swings have the period 2 pi sqrt(L/g) | 2.28727 | 2.28727 | 6.364e-08 | 1.000e-06 | pass |
| System identification | Limiting case | Coefficients of a linear system approach the truth as dt^4 | 3.84508 | 4 | 0.0387311 | 0.06 | pass |
| System identification | Dimensions and units | Discovered coefficients change as 1/T with the unit of time | -0.1 | -0.1 | 1.233e-14 | 1.000e-09 | pass |
| Surrogate models | Dimensions and units | Four times the length doubles the simulated period | 2.86564 | 2.86564 | 0 | 1.000e-08 | pass |

## Numerics

| Model | Type of check | What is checked | Measured | Expected | Error | Allowed | Result |
|---|---|---|---|---|---|---|---|
| Euler | Convergence order | Order 1 on a large pendulum swing with exact solution | 1.04828 | 1 | 0.0482777 abs | 0.12 | pass |
| Explicit midpoint | Convergence order | Order 2 on a large pendulum swing with exact solution | 1.93204 | 2 | 0.0679582 abs | 0.12 | pass |
| Runge-Kutta 4 | Convergence order | Order 4 on a large pendulum swing with exact solution | 3.90056 | 4 | 0.099442 abs | 0.12 | pass |
| Symplectic Euler | Convergence order | Order 1 on a large pendulum swing with exact solution | 1.00662 | 1 | 0.00662323 abs | 0.12 | pass |
| Störmer-Verlet | Convergence order | Order 2 on a large pendulum swing with exact solution | 2.00087 | 2 | 8.677e-04 abs | 0.12 | pass |
| Yoshida 4 | Convergence order | Order 4 on a large pendulum swing with exact solution | 3.99992 | 4 | 7.542e-05 abs | 0.12 | pass |
| Yoshida 6 | Convergence order | Order 6 on a large pendulum swing with exact solution | 5.98788 | 6 | 0.0121243 abs | 0.12 | pass |
| Yoshida 8 | Convergence order | Order 8 on a large pendulum swing with exact solution | 8.0295 | 8 | 0.0295017 abs | 0.12 | pass |
| Implicit midpoint | Convergence order | Order 2 on a large pendulum swing with exact solution | 1.99649 | 2 | 0.00351329 abs | 0.12 | pass |
| Gauss-Legendre 4 | Convergence order | Order 4 on a large pendulum swing with exact solution | 3.99864 | 4 | 0.00136264 abs | 0.12 | pass |
| Adaptive RK 5(4) | Convergence order | Order 5 on a large pendulum swing with exact solution | 5.29736 | 5 | 0.297359 abs | 0.4 | pass |
| Adaptive RK 3(2) | Convergence order | Order 3 on a large pendulum swing with exact solution | 3.06496 | 3 | 0.0649594 abs | 0.12 | pass |
| First derivative | Convergence order | First derivative, 3-point: order 2 | 1.9962 | 2 | 0.00379861 abs | 0.15 | pass |
| Second derivative | Convergence order | Second derivative, 3-point: order 2 | 1.99714 | 2 | 0.00285618 abs | 0.15 | pass |
| Second derivative | Convergence order | Second derivative, 5-point: order 4 | 3.96049 | 4 | 0.0395102 abs | 0.15 | pass |
| Second derivative | Convergence order | Second derivative, 7-point: order 6 | 5.86423 | 6 | 0.13577 abs | 0.15 | pass |
| FEM 1D linear | Convergence order | FEM 1D linear, L2 error: order 2 | 1.99567 | 2 | 0.00432998 abs | 0.15 | pass |
| FEM 1D linear | Convergence order | FEM 1D linear, H1 error: order 1 | 0.9967 | 1 | 0.00330019 abs | 0.15 | pass |
| FEM 1D quadratic | Convergence order | FEM 1D quadratic, L2 error: order 3 | 2.9971 | 3 | 0.00290318 abs | 0.15 | pass |
| FEM 1D quadratic | Convergence order | FEM 1D quadratic, H1 error: order 2 | 1.99717 | 2 | 0.00283164 abs | 0.15 | pass |
| FEM 2D triangles | Convergence order | FEM 2D triangles, L2 error: order 2 | 1.95568 | 2 | 0.0443247 abs | 0.15 | pass |
| Poisson 2D | Convergence order | Poisson 2D, five-point: order 2 | 1.98643 | 2 | 0.0135689 abs | 0.15 | pass |
| Heat | Convergence order | Heat, FTCS (dt ~ dx^2): order 2 | 2.00441 | 2 | 0.00440601 abs | 0.15 | pass |
| Heat | Convergence order | Heat, BTCS (dt ~ dx): order 1 | 0.951062 | 1 | 0.0489385 abs | 0.15 | pass |
| Heat | Convergence order | Heat, Crank-Nicolson (dt ~ dx): order 2 | 2.00529 | 2 | 0.00528512 abs | 0.15 | pass |
| Wave equation | Convergence order | Wave equation, leapfrog: order 2 | 2.011 | 2 | 0.0109959 abs | 0.15 | pass |
| Schrödinger | Convergence order | Schrödinger, 3-point energy: order 2 | 2.00661 | 2 | 0.00661066 abs | 0.15 | pass |
| Schrödinger | Convergence order | Schrödinger, 5-point energy: order 4 | 3.97045 | 4 | 0.0295507 abs | 0.15 | pass |
| Schrödinger | Convergence order | Schrödinger, linear FEM energy: order 2 | 1.99822 | 2 | 0.0017848 abs | 0.15 | pass |
| Schrödinger | Convergence order | Schrödinger, Numerov energy: order 4 | 4.01444 | 4 | 0.0144444 abs | 0.15 | pass |
| Schrödinger | Convergence order | Schrödinger, split-step in time: order 2 | 2.00324 | 2 | 0.00323683 abs | 0.15 | pass |
| Stability limits | Analytic solution | Oscillator limits: RK4 2 sqrt 2, Verlet 2, symplectic Euler 2 | 2.82843 | 2.82843 | 1.406e-10 | 1.000e-06 | pass |
| Stability limits | Analytic solution | Amplitude growth per step at omega h = 0.1: Euler (wh)^2/2, midpoint (wh)^4/8, RK4 -(wh)^6/144 | 0.997512 | 1 | 0.00248758 | 0.01 | pass |
| Stability limits | Analytic solution | Explicit heat scheme is stable up to alpha dt/dx^2 = 1/2 | 0.50133 | 0.5 | 0.00265943 | 0.005 | pass |
| Stability limits | Analytic solution | Upwind scheme: stable at Courant number 1, unstable at 1.05 | 1 | 1 | 2.220e-16 abs | 1.000e-09 | pass |
| Error propagation | Independent method | Monte Carlo spread against linear propagation for small uncertainties | 1.05413 | 1 | 0.054131 | 0.15 | pass |
| Error propagation | Limiting case | In single precision, more Euler steps stop helping before 10^6 steps | 1 | 1 | 0 abs | 0 | pass |
