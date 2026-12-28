# Models and methods

Governing equations, units, assumptions, limiting cases and checks for every page of the explorer. This file is written by `python -m scisim docs` from the code, so it matches what the program computes.

Conventions: quantities have SI units unless a table says otherwise. Orbits use astronomical units, years and solar masses. Quantum models use natural units with ħ = m = 1. Relativistic orbits use G = c = 1 and lengths in GM/c². The unit system is checked by the program: every right-hand side and every conserved quantity is evaluated once with dimensioned numbers, and adding metres to seconds is an error. Fields, waves, quantum states and the relativity formulas are computed twice, the second time in other units, and must agree.

The last column of each check table is the largest error the check accepts. [VALIDATION.md](VALIDATION.md) lists the errors that were measured.

## Contents

- **Classical mechanics**: [Simple pendulum](#simple-pendulum), [Double pendulum](#double-pendulum), [Coupled oscillators](#coupled-oscillators), [Damped harmonic oscillator](#damped-harmonic-oscillator), [Driven oscillator](#driven-oscillator), [Central-force motion](#central-force-motion), [Kepler orbit](#kepler-orbit), [N-body gravity](#n-body-gravity), [Three-body problem](#three-body-problem), [Restricted three-body problem](#restricted-three-body-problem)
- **Nonlinear dynamics**: [Lorenz system](#lorenz-system), [Rössler system](#rössler-system), [Hénon-Heiles system](#hénon-heiles-system), [Logistic map](#logistic-map), [Logistic bifurcation diagram](#logistic-bifurcation-diagram), [Bifurcation diagrams of flows](#bifurcation-diagrams-of-flows), [Regular against chaotic motion](#regular-against-chaotic-motion), [Poincaré sections](#poincaré-sections)
- **Electromagnetism and waves**: [Electric field of charges](#electric-field-of-charges), [Potential between conductors](#potential-between-conductors), [Magnetic field of coils](#magnetic-field-of-coils), [Wave on a string](#wave-on-a-string), [Standing waves and resonance](#standing-waves-and-resonance), [Waves in two dimensions](#waves-in-two-dimensions), [Diffraction by slits](#diffraction-by-slits), [Coupled wave equations](#coupled-wave-equations), [Maxwell's equations in one dimension](#maxwells-equations-in-one-dimension)
- **Quantum mechanics**: [Bound states](#bound-states), [Wave-packet motion](#wave-packet-motion), [Tunnelling probability](#tunnelling-probability)
- **Relativity and astrophysics**: [Orbit around a black hole](#orbit-around-a-black-hole), [Perihelion precession](#perihelion-precession), [Light near a black hole](#light-near-a-black-hole), [Gravitational lensing](#gravitational-lensing), [Gravitational time dilation](#gravitational-time-dilation), [Escape speed and orbital stability](#escape-speed-and-orbital-stability)
- **Machine learning**: [Physics-informed networks](#physics-informed-networks), [Parameter estimation](#parameter-estimation), [System identification](#system-identification), [Surrogate models](#surrogate-models)

## Classical mechanics

### Simple pendulum

A point mass on a rigid massless rod. The full restoring force, proportional to sin θ, is kept, so the period depends on the amplitude.

Level of theory: Newtonian.

$$
\ddot\theta = -\frac{g}{L}\sin\theta
$$

$$
E = \tfrac12 m L^2\dot\theta^2 + m g L (1-\cos\theta)
$$

**Where it comes from.** With one coordinate $\theta$ the Lagrangian is $\mathcal L=\tfrac12 mL^2\dot\theta^2-mgL(1-\cos\theta)$. The Euler-Lagrange equation $\frac{d}{dt}(mL^2\dot\theta)=-mgL\sin\theta$ gives the equation of motion. Its solution is $\theta=2\arcsin[k\,\mathrm{sn}(\sqrt{g/L}\,t+u_0,k)]$ with $k=\sin(\theta_{\max}/2)$.

**Assumptions**

- Rigid, massless rod; point mass
- No friction or air drag
- Uniform gravity, planar motion

**Limiting cases**

- Small angles: harmonic motion with $T_0=2\pi\sqrt{L/g}$
- Any amplitude: $T = 4\sqrt{L/g}\,K(k)$, which diverges as $\theta_{\max}\to\pi$
- $E > 2mgL$: the pendulum rotates instead of swinging

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Bob mass | $m$ | 1 | kg | 0.01 to 100 |
| Rod length | $L$ | 1 | m | 0.05 to 50 |
| Gravity | $g$ | 9.81 | m/s² | 0.1 to 50 |

State variables: Angle $\theta$ in rad; Angular velocity $\omega$ in 1/s.

Conservation check during every run: energy. Recommended solvers: Störmer-Verlet, Yoshida 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Swinging trajectory against Jacobi elliptic functions | analytic solution | 1e-09 |
| Rotating trajectory against Jacobi elliptic functions | analytic solution | 1e-09 |
| Period at 0.01 rad tends to the harmonic value | limiting case | 1e-05 |
| Verlet energy error stays below (omega h)^2 over 1000 periods | conservation law | 1 |

References: H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002).


### Double pendulum

Two linked pendula: regular at low energy, chaotic at high energy. Written in canonical variables.

Level of theory: Newtonian.

$$
\dot\theta_1 = \frac{L_2 p_1 - L_1 p_2\cos\Delta}{L_1^2L_2\,(m_1+m_2\sin^2\Delta)},\qquad \Delta=\theta_1-\theta_2
$$

$$
\dot\theta_2 = \frac{(m_1+m_2)L_1p_2 - m_2L_2p_1\cos\Delta}{m_2L_1L_2^2\,(m_1+m_2\sin^2\Delta)}
$$

$$
\dot p_1 = -m_2L_1L_2\dot\theta_1\dot\theta_2\sin\Delta-(m_1+m_2)gL_1\sin\theta_1
$$

$$
\dot p_2 = \phantom{-}m_2L_1L_2\dot\theta_1\dot\theta_2\sin\Delta-m_2gL_2\sin\theta_2
$$

**Where it comes from.** From $\mathcal L=\tfrac12(m_1+m_2)L_1^2\dot\theta_1^2+\tfrac12m_2L_2^2\dot\theta_2^2+m_2L_1L_2\dot\theta_1\dot\theta_2\cos\Delta+(m_1+m_2)gL_1\cos\theta_1+m_2gL_2\cos\theta_2$, the momenta are $p_i=\partial\mathcal L/\partial\dot\theta_i$ and $\dot p_i=\partial\mathcal L/\partial\theta_i$. The kinetic energy depends on $\Delta$, so the Hamiltonian is not separable. The test-suite re-derives these equations with SymPy.

**Assumptions**

- Rigid massless rods; point masses
- No friction
- Planar motion

**Limiting cases**

- Small angles, equal masses and rods: normal modes $\omega^2=(2\mp\sqrt2)\,g/L$
- $g=0$: total angular momentum $p_1+p_2$ is conserved and the motion is regular
- $m_2\to0$: the upper pendulum is a simple pendulum

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Upper mass | $m_1$ | 1 | kg | 0.05 to 20 |
| Lower mass | $m_2$ | 1 | kg | 0.05 to 20 |
| Upper rod | $L_1$ | 1 | m | 0.1 to 10 |
| Lower rod | $L_2$ | 1 | m | 0.1 to 10 |
| Gravity | $g$ | 9.81 | m/s² | 0 to 50 |

State variables: Upper angle $\theta_1$ in rad; Lower angle $\theta_2$ in rad; Upper momentum $p_1$ in kg m²/s; Lower momentum $p_2$ in kg m²/s.

Conservation check during every run: energy. Recommended solvers: Implicit midpoint, Gauss-Legendre 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Small-angle normal frequencies equal sqrt((2 -+ sqrt 2) g/L) | limiting case | 1e-09 |
| Without gravity the total angular momentum is constant | conservation law | 1e-12 |
| Chaotic motion for 5 s: Gauss-Legendre 4 against SciPy DOP853 | independent method | 1e-06 |

References: T. Stachowiak, T. Okada, Chaos, Solitons & Fractals 29, 417 (2006); T. Shinbrot, C. Grebogi, J. Wisdom, J. A. Yorke, Am. J. Phys. 60, 491 (1992).


### Coupled oscillators

Equal masses, each tied to its own rest position and to its neighbours by springs. Energy travels between them.

Level of theory: Newtonian.

$$
m\ddot x_i = -k x_i - k_c\,(x_i-x_{i-1}) - k_c\,(x_i-x_{i+1})
$$

$$
\omega_j^2 = \frac{k + 2k_c\,(1-\cos(j\pi/N))}{m},\quad j=0,\dots,N-1
$$

**Where it comes from.** The potential is $V=\tfrac k2\sum x_i^2+\tfrac{k_c}2\sum(x_{i+1}-x_i)^2$, so $m\ddot{\mathbf x}=-\mathbf K\mathbf x$ with $\mathbf K=k\mathbf I+k_c\mathbf L$ and $\mathbf L$ the Laplacian of a path of $N$ nodes. Its eigenvectors are the normal modes.

**Assumptions**

- Ideal linear springs
- Identical masses, motion along one line
- No friction

**Limiting cases**

- $k_c=0$: independent oscillators at $\sqrt{k/m}$
- Weak coupling, $N=2$: beats at $\omega_1-\omega_0\approx k_c/\sqrt{km}$
- $k=0$: the lowest mode is free translation

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Number of masses | $N$ | 2 |  | 2 to 8 |
| Mass | $m$ | 1 | kg | 0.05 to 20 |
| Anchor spring | $k$ | 10 | N/m | 0 to 500 |
| Coupling spring | $k_c$ | 1 | N/m | 0 to 500 |

State variables: Position 1 $x_1$ in m; Position 2 $x_2$ in m; Velocity 1 $v_1$ in m/s; Velocity 2 $v_2$ in m/s.

Conservation check during every run: energy. Recommended solvers: Störmer-Verlet, Yoshida 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Eight masses against the normal-mode solution | analytic solution | 1e-08 |
| Mode frequencies against (k + 2 kc (1 - cos(j pi/N)))/m | analytic solution | 1e-12 |
| Without coupling every mass swings at sqrt(k/m) | limiting case | 1e-12 |
| Energy of eight masses over 100 s | conservation law | 1e-09 |

References: H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002).


### Damped harmonic oscillator

Linear friction drains the energy. The dissipated heat is integrated too, so the energy balance can be checked.

Level of theory: Newtonian.

$$
m\ddot x + c\dot x + kx = 0
$$

$$
\dot Q = c\,\dot x^2,\qquad E + Q = \text{const}
$$

**Where it comes from.** With $\gamma=c/2m$ and $\omega_0^2=k/m$, trying $x=e^{st}$ gives $s=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}$: oscillation with a decaying envelope for $\gamma<\omega_0$, two real decay rates for $\gamma>\omega_0$. Since $\dot E=-c\dot x^2$, the sum of $E$ and the heat $Q$ is conserved.

**Assumptions**

- Friction proportional to velocity
- Ideal linear spring

**Limiting cases**

- $c=0$: harmonic motion at $\omega_0=\sqrt{k/m}$
- $c=2\sqrt{km}$: critical damping
- $c\gg2\sqrt{km}$: slow decay at rate $k/c$ (stiff for explicit solvers)

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mass | $m$ | 1 | kg | 0.05 to 20 |
| Spring constant | $k$ | 25 | N/m | 0 to 500 |
| Damping | $c$ | 0.6 | kg/s | 0 to 100 |

State variables: Position $x$ in m; Velocity $v$ in m/s.

Conservation check during every run: energy + heat. Recommended solvers: Runge-Kutta 4, Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Under-, critically and over-damped motion against closed forms | analytic solution | 1e-08 |
| Energy lost equals heat produced | conservation law | 1e-09 |
| Without friction the motion is x0 cos(sqrt(k/m) t) | limiting case | 1e-08 |

References: L. D. Landau, E. M. Lifshitz, Mechanics, 3rd ed. (Butterworth-Heinemann, 1976).


### Driven oscillator

A damped oscillator pushed by a periodic force. An optional cubic spring term turns it into the Duffing oscillator.

Level of theory: Newtonian.

$$
m\ddot x + c\dot x + kx + \beta x^3 = F_0\cos(\omega_d t)
$$

$$
\dot W = F_0\cos(\omega_dt)\,\dot x - c\dot x^2,\qquad E - W = \text{const}
$$

$$
A = \frac{F_0}{\sqrt{(k-m\omega_d^2)^2+(c\,\omega_d)^2}}\quad(\beta=0)
$$

**Where it comes from.** For $\beta=0$, inserting $x=\mathrm{Re}\,\tilde Ae^{i\omega_dt}$ gives $\tilde A=F_0/(k-m\omega_d^2+ic\omega_d)$. The complete solution adds the free damped motion that matches the initial conditions. With $E=\tfrac12m\dot x^2+\tfrac12kx^2+\tfrac14\beta x^4$, the work theorem reads $\dot E=\dot W$.

**Assumptions**

- Friction proportional to velocity
- The drive is unaffected by the oscillator
- Cubic spring law when beta is not zero

**Limiting cases**

- $\beta=0$: amplitude and phase from the linear response formula
- $\omega_d\to0$: static displacement $F_0/k$
- $F_0=0$: the damped oscillator
- $k<0,\ \beta>0$: double well with chaotic bands (Duffing)

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mass | $m$ | 1 | kg | 0.05 to 20 |
| Spring constant | $k$ | 4 | N/m | -10 to 100 |
| Damping | $c$ | 0.3 | kg/s | 0 to 10 |
| Cubic stiffness | $\beta$ | 0 | N/m³ | 0 to 50 |
| Drive amplitude | $F_0$ | 1 | N | 0 to 20 |
| Drive frequency | $\omega_d$ | 1.9 | 1/s | 0.05 to 20 |

State variables: Position $x$ in m; Velocity $v$ in m/s.

Conservation check during every run: energy - work. Recommended solvers: Runge-Kutta 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Steady amplitude against the resonance formula | analytic solution | 1e-06 |
| Slow drive gives the static displacement F0/k | limiting case | 0.001 |
| Energy gained equals net work, with the cubic spring on | conservation law | 1e-07 |
| Ueda's case: largest exponent of x'' + 0.05 x' + x^3 = 7.5 cos t (Sprott 2003: 0.1034) | published value | 0.03 |

References: S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015); Y. Ueda, J. Stat. Phys. 20, 181 (1979); J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003).


### Central-force motion

Attraction towards a fixed centre with any power law. Only the inverse-square and linear laws close every bound orbit.

Level of theory: Newtonian.

$$
m\ddot{\mathbf r} = -k\left(\frac{r}{r_0}\right)^{n}\hat{\mathbf r}
$$

$$
E=\tfrac12 mv^2+\frac{k r_0}{n+1}\left(\frac r{r_0}\right)^{n+1},\qquad L = m(xv_y-yv_x)
$$

**Where it comes from.** The torque $\mathbf r\times\mathbf F$ vanishes, so $L$ is constant and the motion is planar. The radius then moves in $V_{\rm eff}(r)=V(r)+L^2/2mr^2$. Expanding about a circular orbit gives a radial frequency $\kappa=\sqrt{n+3}\,\Omega$, hence an apsidal angle $\pi/\sqrt{n+3}$.

**Assumptions**

- The force centre is fixed
- Point particle, no friction

**Limiting cases**

- $n=-2$: Kepler ellipses
- $n=1$: ellipses centred on the force centre
- $n\le-3$: circular orbits are unstable

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mass | $m$ | 1 | kg | 0.05 to 20 |
| Force at the reference radius | $k$ | 1 | N | 0.01 to 50 |
| Force exponent | $n$ | -1.5 |  | -4 to 4 |
| Reference radius | $r_0$ | 1 | m | 0.1 to 10 |

State variables: Position x $x$ in m; Position y $y$ in m; Velocity x $v_x$ in m/s; Velocity y $v_y$ in m/s.

Conservation check during every run: energy, angular momentum. Recommended solvers: Störmer-Verlet, Yoshida 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Apsidal angle of near-circular orbits is pi/sqrt(n+3) for n = -2.5 ... 2 | analytic solution | 0.0001 |
| An inverse-square force gives the Kepler ellipse | limiting case | 1e-09 |
| Energy and angular momentum for n = 1.5 | conservation law | 1e-09 |

References: H. Goldstein, C. Poole, J. Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002), sec. 3.6.


### Kepler orbit

The two-body problem reduced to one body around a fixed centre, in astronomical units and years.

Level of theory: Newtonian.

$$
\ddot{\mathbf r} = -\frac{\mu}{r^3}\,\mathbf r
$$

$$
T = 2\pi\sqrt{a^3/\mu},\qquad \mathbf e = \frac{\mathbf v\times\mathbf h}{\mu}-\hat{\mathbf r}
$$

**Where it comes from.** Separating the centre of mass leaves the relative vector $\mathbf r$ with $\mu=G(m_1+m_2)$. Energy, angular momentum $h=xv_y-yv_x$ and the eccentricity vector are conserved; the last one points at perihelion. The position follows from Kepler's equation $M=E-e\sin E$, used here as the analytic solution.

**Assumptions**

- Two point masses
- Newtonian gravity: no perihelion precession
- No other bodies

**Limiting cases**

- $e=0$: uniform circular motion
- $E\ge0$: open parabolic or hyperbolic path

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Gravitational parameter GM | $\mu$ | 39.4784 | AU³/yr² | 0.1 to 1000 |

State variables: Position x $x$ in AU; Position y $y$ in AU; Velocity x $v_x$ in AU/yr; Velocity y $v_y$ in AU/yr.

Conservation check during every run: specific energy, specific angular momentum, eccentricity. Recommended solvers: Störmer-Verlet, Yoshida 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Eccentric orbit (e = 0.7) against Kepler's equation | analytic solution | 1e-09 |
| Kepler's third law: T = a^(3/2) years for a = 0.387, 1 and 5.2 AU | analytic solution | 1e-07 |
| Eccentricity vector, energy and angular momentum are constant | conservation law | 1e-09 |
| At e = 0 the orbit is a circle with speed sqrt(mu/r) | limiting case | 1e-10 |

References: C. D. Murray, S. F. Dermott, Solar System Dynamics (Cambridge University Press, 1999).


### N-body gravity

Direct summation of every pairwise attraction: the solar system, or a random star cluster.

Level of theory: Newtonian.

$$
\ddot{\mathbf r}_i = G\sum_{j\ne i} m_j\,\frac{\mathbf r_j-\mathbf r_i}{(r_{ij}^2+\epsilon^2)^{3/2}}
$$

**Where it comes from.** Pairwise potentials $-Gm_im_j/\sqrt{r_{ij}^2+\epsilon^2}$ depend only on separations. Translation, rotation and time-shift symmetry then conserve total momentum, angular momentum and energy. The cost is $N(N-1)/2$ force pairs per step.

**Assumptions**

- Point masses; Newtonian gravity
- Planet positions from mean J2000 elements, not an ephemeris
- The Moon is merged with Earth
- Direct summation, so practical up to a few hundred bodies

**Limiting cases**

- $N=2$: Kepler orbit with $\mu=G(m_1+m_2)$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Scene |  | Sun and inner planets |  | Sun and inner planets, Sun and all planets, Sun and giant planets, Random star cluster |
| Stars in the cluster | $N$ | 12 |  | 3 to 60 |
| Random seed |  | 1 |  | 0 to 9999 |
| Softening length | $\epsilon$ | 0 | AU | 0 to 1 |
| Gravitational constant | $G$ | 39.4784 | AU³/(Msun yr²) | 0.1 to 100 |

Conservation check during every run: energy, total momentum, angular momentum. Recommended solvers: Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Two bodies follow the Kepler solution with mu = G(m1+m2) | limiting case | 1e-09 |
| Solar system for 10 years: energy, momentum and angular momentum | conservation law | 1e-07 |
| Orbital period of Jupiter from the simulation (years) (JPL mean elements: 11.862 yr) | published value | 0.002 |

References: E. M. Standish, J. G. Williams, Approximate Positions of the Planets, JPL Solar System Dynamics; S. J. Aarseth, Gravitational N-Body Simulations (Cambridge University Press, 2003).


### Three-body problem

Three gravitating bodies in a plane, from the periodic figure-eight to the chaotic Pythagorean problem.

Level of theory: Newtonian.

$$
\ddot{\mathbf r}_i = G\sum_{j\ne i} m_j\,\frac{\mathbf r_j-\mathbf r_i}{r_{ij}^3},\quad i=1,2,3
$$

**Where it comes from.** The same Hamiltonian as the N-body problem with $N=3$. Ten classical integrals are known (energy, momentum, centre of mass, angular momentum), which is too few to solve the general case, so individual solutions are computed numerically.

**Assumptions**

- Point masses moving in one plane
- Scaled units with G = 1 by default
- No softening: close encounters need adaptive steps

**Limiting cases**

- $m_3\to0$: restricted three-body problem
- Equilateral triangle: rigid rotation at $\omega^2=G(m_1+m_2+m_3)/d^3$
- The triangle is stable only if $(\sum m)^2 > 27\,(m_1m_2+m_2m_3+m_3m_1)$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Starting arrangement |  | Figure-eight choreography |  | Figure-eight choreography, Lagrange triangle, Pythagorean (3-4-5) problem, Binary with a distant companion |
| Mass 1 | $m_1$ | 1 | kg | 0.001 to 100 |
| Mass 2 | $m_2$ | 1 | kg | 0.001 to 100 |
| Mass 3 | $m_3$ | 1 | kg | 0.001 to 100 |
| Gravitational constant | $G$ | 1 | m³/(kg s²) | 0.01 to 100 |
| Nudge body 1 in x | $\delta x$ | 0 | m | -0.5 to 0.5 |

Conservation check during every run: energy, total momentum, angular momentum. Recommended solvers: Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| The figure-eight orbit closes after T = 6.32591398 (Chenciner and Montgomery 2000) | published value | 1e-06 (absolute) |
| Equilateral triangle rotates rigidly | analytic solution | 1e-09 |
| Pythagorean problem: the lightest body has positive two-body energy at t = 70, the other two form a binary (Szebehely and Peters 1967) | published value | 0 (absolute) |
| Floquet multipliers of the figure-eight multiply to 1 (symplectic map) | independent method | 1e-06 |
| A third body without mass moves as in the restricted three-body problem | limiting case | 1e-08 |
| Energy, momentum and angular momentum of the figure-eight | conservation law | 1e-08 |

References: A. Chenciner, R. Montgomery, Annals of Mathematics 152, 881 (2000); V. Szebehely, C. F. Peters, Astronomical Journal 72, 876 (1967).


### Restricted three-body problem

A massless probe near two bodies on circular orbits, seen in the co-rotating frame with its five Lagrange points.

Level of theory: Newtonian.

$$
\ddot x - 2\dot y = \partial_x\Omega,\qquad \ddot y + 2\dot x = \partial_y\Omega
$$

$$
\Omega = \tfrac12(x^2+y^2)+\frac{1-\mu}{r_1}+\frac{\mu}{r_2},\qquad C_J = 2\Omega - \dot x^2-\dot y^2
$$

**Where it comes from.** Lengths are in units of the primaries' separation and times in units of (period)$/2\pi$. Going to the rotating frame adds the centrifugal potential and the Coriolis terms. The energy in this frame gives the Jacobi constant $C_J$, the only known integral.

**Assumptions**

- The probe does not affect the two primaries
- The primaries move on circles
- Planar motion

**Limiting cases**

- $\mu\to0$: Kepler motion in a rotating frame
- $L_4,L_5$ are linearly stable for $\mu<\tfrac12(1-\sqrt{23/27})=0.03852$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mass ratio m2/(m1+m2) | $\mu$ | 0.0121506 |  | 1e-07 to 0.5 |

State variables: Position x $x$; Position y $y$; Velocity x $v_x$; Velocity y $v_y$.

Conservation check during every run: jacobi constant. Recommended solvers: Implicit midpoint, Gauss-Legendre 4, Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Earth-Moon points L1, L2, L3 against the roots of Euler's quintic equations | analytic solution | 1e-09 |
| L4 loses stability at the Routh mass ratio (1 - sqrt(23/27))/2 | analytic solution | 1e-06 |
| Jacobi constant over 20 time units | conservation law | 1e-09 |
| For a light second body L1 and L2 lie at the distance (mu/3)^(1/3) | limiting case | 0.002 |

References: C. D. Murray, S. F. Dermott, Solar System Dynamics (Cambridge University Press, 1999), ch. 3; B. Sicardy, Celest. Mech. Dyn. Astron. 107, 145 (2010).


## Nonlinear dynamics

### Lorenz system

A three-mode model of thermal convection. At the classic parameters every trajectory settles on a strange attractor.

Level of theory: Reduced model.

$$
\dot x = \sigma(y-x)
$$

$$
\dot y = x(\rho-z)-y
$$

$$
\dot z = xy-\beta z
$$

**Where it comes from.** Lorenz kept one velocity mode and two temperature modes of Rayleigh-Bénard convection between plates. The divergence of the flow is the constant $-(\sigma+1+\beta)$, so phase volumes shrink exponentially and the Lyapunov exponents must sum to exactly that number.

**Assumptions**

- Three-mode truncation: not a quantitative model of real convection away from onset
- Dimensionless variables and time

**Limiting cases**

- $\rho<1$: every trajectory tends to the origin (no convection)
- $1<\rho<\rho_H$: two steady rolls $C_\pm$ are stable
- $\rho_H=\sigma(\sigma+\beta+3)/(\sigma-\beta-1)=24.74$: $C_\pm$ lose stability

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Prandtl number | $\sigma$ | 10 |  | 0.1 to 50 |
| Rayleigh number (scaled) | $\rho$ | 28 |  | 0 to 350 |
| Geometric factor | $\beta$ | 2.66667 |  | 0.1 to 10 |

State variables: Convection rate $x$; Horizontal temperature variation $y$; Vertical temperature variation $z$.

Conservation check during every run: none; the flow is dissipative. Recommended solvers: Runge-Kutta 4, Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Largest exponent at the classic parameters (Sprott 2003: 0.9056) | published value | 0.015 |
| Kaplan-Yorke dimension (Sprott 2003: 2.0622) | published value | 0.003 |
| Exponents add up to the divergence -(sigma + 1 + beta) | conservation law | 0.0001 |
| Tangent equations and two nearby trajectories give the same exponent | independent method | 0.05 |
| Steady states lose stability at rho = 470/19 | analytic solution | 1e-09 |
| Below rho = 1 every trajectory decays to the origin | limiting case | 1e-06 (absolute) |

References: E. N. Lorenz, J. Atmos. Sci. 20, 130 (1963); J. L. Kaplan, J. A. Yorke, Commun. Math. Phys. 67, 93 (1979); J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003).


### Rössler system

The simplest folded-band attractor: a single nonlinear term and a clean period-doubling route to chaos.

Level of theory: Reduced model.

$$
\dot x = -y-z
$$

$$
\dot y = x+ay
$$

$$
\dot z = b+z(x-c)
$$

**Where it comes from.** For small $z$ the $(x,y)$ plane is an unstable spiral with growth rate about $a/2$. When $x$ exceeds $c$, $z$ grows quickly and folds the trajectory back towards the centre: stretching plus folding.

**Assumptions**

- A mathematical model, not derived from a specific physical system
- Dimensionless variables and time

**Limiting cases**

- $c\approx2.8324$ ($a=b=0.2$): first period doubling
- $c\approx3.8374$: second period doubling
- $c=5.7$: chaotic band

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| a | $a$ | 0.2 |  | 0 to 0.6 |
| b | $b$ | 0.2 |  | 0 to 2 |
| c | $c$ | 5.7 |  | 0.5 to 45 |

State variables: x $x$; y $y$; z $z$.

Conservation check during every run: none; the flow is dissipative. Recommended solvers: Runge-Kutta 4, Adaptive RK 5(4).

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Largest exponent at a = b = 0.2, c = 5.7 (Sprott 2003: 0.0714) | published value | 0.05 |
| First period doubling at c = 2.8324 (Wilczak and Zgliczyński 2009) | published value | 0.003 |
| Both equilibria merge at x = c/2 when c^2 tends to 4 a b | limiting case | 0.001 |
| The three exponents add up to the mean divergence a + <x> - c along the orbit | independent method | 0.01 |

References: O. E. Rössler, Phys. Lett. A 57, 397 (1976); D. Wilczak, P. Zgliczyński, Found. Comput. Math. 9, 611 (2009); J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003).


### Hénon-Heiles system

A star in a galaxy's mean potential. Regular islands and a chaotic sea coexist, and the sea grows with energy.

Level of theory: Reduced model.

$$
H=\tfrac12(p_x^2+p_y^2+x^2+y^2)+\lambda\left(x^2y-\tfrac13y^3\right)
$$

$$
\ddot x=-x-2\lambda xy,\qquad \ddot y=-y-\lambda(x^2-y^2)
$$

**Where it comes from.** The cubic term is the lowest-order departure from a harmonic potential with threefold symmetry. Whether a second integral besides $H$ exists decides if a Poincaré section shows curves or scattered points.

**Assumptions**

- Dimensionless model potential
- Bounded motion only for $H<1/6$ (with $\lambda=1$)

**Limiting cases**

- $\lambda=0$: two independent oscillators
- $H=1/12$: almost all section curves are smooth
- $H=1/8$: about half of the section is chaotic
- $H\to1/6$: chaos nearly everywhere

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Coupling | $\lambda$ | 1 |  | 0 to 1 |

State variables: x $x$; y $y$; Momentum x $p_x$; Momentum y $p_y$.

Conservation check during every run: energy. Recommended solvers: Störmer-Verlet, Yoshida 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Escape saddles sit at energy 1/6 | analytic solution | 1e-12 |
| Section points lie on the energy surface | conservation law | 1e-06 |
| Small motions are harmonic with frequency 1 | limiting case | 0.005 |

References: M. Hénon, C. Heiles, Astronomical Journal 69, 73 (1964).


### Logistic map

The simplest route to chaos: one multiplication and one parameter.

Level of theory: Reduced model.

$$
x_{n+1} = r\,x_n(1-x_n)
$$

$$
\lambda(r) = \lim_{N\to\infty}\frac1N\sum_{n=1}^{N}\ln|r(1-2x_n)|
$$

**Where it comes from.** A population grows in proportion to its size $x$ and to the room left, $1-x$. The fixed point $x^*=1-1/r$ has slope $f'(x^*)=2-r$, so it is stable for $1<r<3$. Beyond $r=3$ the period doubles repeatedly, at intervals that shrink by Feigenbaum's factor $\delta=4.6692$, until chaos sets in at $r_\infty=3.569946$.

**Assumptions**

- Discrete generations
- x is a dimensionless population fraction, 0 <= x <= 1
- 0 <= r <= 4, otherwise x leaves the interval

**Limiting cases**

- $r<1$: extinction
- $1<r<3$: steady state $1-1/r$
- $3<r<1+\sqrt6$: period 2
- $r=1+\sqrt8$: period-3 window opens
- $r=4$: fully chaotic with $\lambda=\ln2$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Growth parameter | $r$ | 3.7 |  | 0 to 4 |
| Starting value | $x_0$ | 0.2 |  | 0 to 1 |
| Iterations | $n$ | 120 |  | 5 to 2000 |

| Check | Kind | Error allowed |
|---|---|---|
| Exponent at r = 4 equals ln 2 | analytic solution | 0.002 |
| Orbit at r = 4 equals sin^2(2^n arcsin sqrt(x0)) for 15 steps | analytic solution | 1e-09 |
| Period doubles at r = 3 and r = 1 + sqrt 6 | analytic solution | 0.0001 |
| Feigenbaum's delta from superstable cycles (4.669201609) | published value | 1e-06 |
| The period-3 window opens at 1 + sqrt 8 | analytic solution | 1e-06 |
| Below r = 1 the population dies out and the exponent is ln r | limiting case | 1e-06 |

References: R. M. May, Nature 261, 459 (1976); M. J. Feigenbaum, J. Stat. Phys. 19, 25 (1978).


### Logistic bifurcation diagram

Long-term behaviour of the logistic map for a whole range of r, with Feigenbaum's constant measured from it.

Level of theory: Reduced model.

$$
x_{n+1} = r\,x_n(1-x_n)
$$

$$
\lambda(r) = \lim_{N\to\infty}\frac1N\sum_{n=1}^{N}\ln|r(1-2x_n)|
$$

$$
\delta=\lim_{n\to\infty}\frac{r_n-r_{n-1}}{r_{n+1}-r_n}=4.669201609\ldots
$$

**Where it comes from.** A population grows in proportion to its size $x$ and to the room left, $1-x$. The fixed point $x^*=1-1/r$ has slope $f'(x^*)=2-r$, so it is stable for $1<r<3$. Beyond $r=3$ the period doubles repeatedly, at intervals that shrink by Feigenbaum's factor $\delta=4.6692$, until chaos sets in at $r_\infty=3.569946$.

**Assumptions**

- Discrete generations
- x is a dimensionless population fraction, 0 <= x <= 1
- 0 <= r <= 4, otherwise x leaves the interval

**Limiting cases**

- $r<1$: extinction
- $1<r<3$: steady state $1-1/r$
- $3<r<1+\sqrt6$: period 2
- $r=1+\sqrt8$: period-3 window opens
- $r=4$: fully chaotic with $\lambda=\ln2$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Lower limit |  | 2.8 |  | 0 to 3.99 |
| Upper limit |  | 4 |  | 0.1 to 4 |

Checked together with *Logistic map*.

References: R. M. May, Nature 261, 459 (1976); M. J. Feigenbaum, J. Stat. Phys. 19, 25 (1978).


### Bifurcation diagrams of flows

Sweep a parameter of the Lorenz, Rössler or Duffing system and watch periodic motion turn chaotic.

Level of theory: Reduced model.

$$
\lambda(p)=\lim_{t\to\infty}\frac1t\ln\frac{|\delta\mathbf x(t)|}{|\delta\mathbf x(0)|}
$$

**Where it comes from.** For each parameter value the transient is discarded. Then the local maxima of one variable, or its value once per drive period, are plotted. A periodic orbit leaves a few points, a chaotic one a band.

**Assumptions**

- One initial state per parameter value: coexisting attractors are not shown
- Long transients can look like sustained chaos

**Limiting cases**

- Rössler, $c<2.8$: a simple loop, one maximum per turn
- Lorenz, $\rho<24.06$: steady convection is the only attractor
- Duffing without a drive: the mass comes to rest in one well

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Sweep |  | Rössler: c |  | Rössler: c, Lorenz: Rayleigh number, Duffing: drive amplitude, Duffing: drive frequency |
| From |  | 2 |  | 1 to 30 |
| To |  | 7 |  | 1.1 to 40 |
| From |  | 20 |  | 1 to 300 |
| To |  | 200 |  | 2 to 350 |
| From |  | 0.2 | N | 0 to 5 |
| To |  | 0.65 | N | 0.01 to 6 |
| From |  | 0.6 | 1/s | 0.2 to 5 |
| To |  | 1.6 | 1/s | 0.3 to 6 |
| Parameter values |  | 300 |  | 40 to 900 |

Checked together with *Lorenz system*.

References: S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015).


### Regular against chaotic motion

The same model twice, once regular and once chaotic: growth of small errors, exponents, phase portraits and spectra.

Level of theory: Newtonian and reduced models.

$$
|\delta\mathbf x(t)|\sim e^{\lambda t}\ \text{(chaotic)},\qquad |\delta\mathbf x(t)|\sim t^{\,p},\ p\le2\ \text{(regular)}
$$

**Where it comes from.** Both runs use the same solver and step. A second trajectory starts one part in a billion away, and the distance is followed. The exponent is averaged over forty times the length of the example, and the spectrum uses 4096 equally spaced samples.

**Assumptions**

- One regular and one chaotic example per model; other starting points can behave differently
- Finite averaging time: a very weakly chaotic orbit can look regular

**Limiting cases**

- $\lambda>0$: errors grow exponentially, prediction is limited in time
- $\lambda=0$: periodic or quasi-periodic motion
- $\lambda<0$: the system comes to rest or locks onto its drive

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Model |  | Hénon-Heiles system |  | Hénon-Heiles system, Double pendulum, Duffing oscillator, Rössler system, Lorenz system |
| Length of the error test (1: as in the example) |  | 2 |  | 0.2 to 5 |

| Check | Kind | Error allowed |
|---|---|---|
| Exponent of a Kepler orbit vanishes while the double pendulum's does not (ratio below 0.05) | independent method | 0.05 (absolute) |

References: S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (Westview, 2015); J. C. Sprott, Chaos and Time-Series Analysis (Oxford University Press, 2003).


### Poincaré sections

Replace a flow by the points where it crosses a plane. Order shows up as curves, chaos as scattered points.

Level of theory: Reduced model.

$$
\Sigma=\{\mathbf x:\ g(\mathbf x)=0,\ \dot g>0\},\qquad \mathbf x_{n+1}=P(\mathbf x_n)
$$

**Where it comes from.** Crossings are located on the cubic interpolant between two steps and then moved onto the plane with one short step.

**Assumptions**

- Finite number of crossings: thin chaotic layers can look regular

**Limiting cases**

- $H=1/12$: curves almost everywhere
- $H=1/8$: islands in a chaotic sea
- $H\to1/6$: chaos nearly everywhere

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| System |  | Hénon-Heiles |  | Hénon-Heiles, Rössler, Duffing oscillator, Ueda oscillator |
| Energy | $H$ | 0.125 |  | 0.01 to 0.1666 |
| Starting points |  | 12 |  | 3 to 40 |
| Parameter c | $c$ | 5.7 |  | 1 to 40 |
| Drive amplitude | $F_0$ | 0.5 | N | 0 to 2 |
| Crossings per orbit |  | 200 |  | 20 to 2000 |

Checked together with *Hénon-Heiles system*.

References: M. Hénon, C. Heiles, Astronomical Journal 69, 73 (1964).


## Electromagnetism and waves

### Electric field of charges

Potential, field lines and far-field decay of simple charge arrangements.

Level of theory: Classical electrostatics.

$$
\mathbf E(\mathbf r)=\frac{1}{4\pi\varepsilon_0}\sum_i q_i\frac{\mathbf r-\mathbf r_i}{|\mathbf r-\mathbf r_i|^3}
$$

$$
\phi(\mathbf r)=\frac{1}{4\pi\varepsilon_0}\sum_i\frac{q_i}{|\mathbf r-\mathbf r_i|},\qquad \mathbf E=-\nabla\phi
$$

**How it works.** The field of a point charge follows from Gauss's law and symmetry. Superposition adds the contributions, because the equations are linear.

**Assumptions**

- Static charges in vacuum, no magnetic or radiative effects
- Continuous distributions are replaced by many point charges (quadrature)
- The map is a plane through three-dimensional space

**Limiting cases**

- Far away the lowest non-vanishing multipole dominates

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Arrangement |  | Dipole |  | Dipole, Two equal charges, Charges 3 and -1, Quadrupole, Charged line, Two charged strips |
| Charge (nC) | $q$ | 1 |  | 0.01 to 1000 |
| Separation or length | $d$ | 0.1 | m | 0.01 to 10 |

| Check | Kind | Error allowed |
|---|---|---|
| On-axis field of a ring, a disk and a line | analytic solution | 1e-10 |
| Gauss's law: flux equals enclosed charge over eps0 | conservation law | 1e-10 |
| Far from a dipole the potential is k p cos(theta)/r^2 | limiting case | 0.0001 |
| E equals minus the numerical gradient of the potential | independent method | 1e-07 |
| Field changes as Q/L^2 and potential as Q/L | dimensions and units | 1e-12 |

References: D. J. Griffiths, Introduction to Electrodynamics, 4th ed. (Cambridge University Press, 2017).


### Potential between conductors

Poisson's equation on a grid with electrodes, grounded or insulating walls and an optional charge cloud.

Level of theory: Classical electrostatics.

$$
-\nabla^2\phi=\rho/\varepsilon_0,\qquad \mathbf E=-\nabla\phi
$$

$$
\frac{4\phi_{ij}-\phi_{i+1,j}-\phi_{i-1,j}-\phi_{i,j+1}-\phi_{i,j-1}}{h^2}=\frac{\rho_{ij}}{\varepsilon_0}
$$

**How it works.** Central differences turn the Laplacian into a sparse linear system. Prescribed potentials are eliminated; an insulating wall uses a mirror point outside the grid.

**Assumptions**

- Two-dimensional: everything extends uniformly along z
- Perfect conductors at fixed potential
- Linear, uniform dielectric (vacuum)

**Limiting cases**

- One side at V: Fourier series
- Coaxial line: logarithmic potential

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Electrodes |  | Parallel plates |  | Parallel plates, Round wire, Plate with a free edge, Box with one side at V |
| Voltage | $V$ | 100 | V | -10000 to 10000 |
| Box size |  | 0.1 | m | 0.001 to 10 |
| Gap or size (share of the box) |  | 0.3 |  | 0.05 to 0.8 |
| Walls |  | Grounded (potential 0) |  | Grounded (potential 0), Insulating (no normal field) |
| Charge cloud (nC per metre) |  | 0 |  | -1000 to 1000 |
| Grid points per side | $n$ | 121 |  | 21 to 301 |

| Check | Kind | Error allowed |
|---|---|---|
| Box with one side at V against its Fourier series | analytic solution | 0.001 |
| Capacitance of a coaxial line by finite elements | analytic solution | 0.001 |
| Finite differences and finite elements agree on a charged box | independent method | 0.002 |
| Between wide, close plates the field tends to V/d | limiting case | 0.001 |
| Potential changes as V and field as V/L, with charge in the box | dimensions and units | 1e-09 |

References: D. J. Griffiths, Introduction to Electrodynamics, 4th ed. (Cambridge University Press, 2017).


### Magnetic field of coils

Wires, loops and solenoids by the Biot-Savart law, checked against closed formulas.

Level of theory: Classical magnetostatics.

$$
\mathbf B(\mathbf r)=\frac{\mu_0 I}{4\pi}\oint\frac{d\boldsymbol\ell\times(\mathbf r-\mathbf r')}{|\mathbf r-\mathbf r'|^3}
$$

$$
\mathbf B_{\rm seg}=\frac{\mu_0 I}{4\pi}\,\frac{(R_1+R_2)\;\mathbf R_1\times\mathbf R_2}{R_1R_2\,(R_1R_2+\mathbf R_1\cdot\mathbf R_2)}
$$

**How it works.** The Biot-Savart integral over a straight piece of wire has a closed form. Curved wires are polygons with many sides.

**Assumptions**

- Steady currents in thin wires, vacuum
- Curved wires are polygons; each straight piece is integrated exactly
- No magnetic materials, no induction

**Limiting cases**

- On the axis of a loop: $B=\mu_0IR^2/2(R^2+z^2)^{3/2}$
- Helmholtz pair: $B=(4/5)^{3/2}\mu_0I/R$ at the centre

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Conductor |  | Helmholtz pair |  | Long wire, Two opposite wires, Circular loop, Helmholtz pair, Solenoid |
| Current | $I$ | 10 | A | 0.01 to 10000 |
| Radius or half distance | $R$ | 0.05 | m | 0.005 to 2 |
| Solenoid length |  | 0.2 | m | 0.02 to 5 |
| Turns | $N$ | 16 |  | 2 to 60 |

| Check | Kind | Error allowed |
|---|---|---|
| Finite wire, loop on its axis, Helmholtz pair and solenoid | analytic solution | 1e-06 |
| Loop off its axis against complete elliptic integrals | analytic solution | 1e-06 |
| Ampere's law round a wire and round empty space | conservation law | 1e-09 (absolute) |
| Far from a loop the field is that of a dipole, mu0 I a^2 / (2 z^3) | limiting case | 0.0002 |
| Field changes as I/L | dimensions and units | 1e-12 |

References: D. J. Griffiths, Introduction to Electrodynamics, 4th ed. (Cambridge University Press, 2017).


### Wave on a string

Pulses, reflections, damping and a change of medium, next to d'Alembert's exact solution.

Level of theory: Classical waves.

$$
\rho(x)\,\partial_t^2u = T\,\partial_x^2u-2\gamma\rho\,\partial_tu,\qquad c=\sqrt{T/\rho}
$$

$$
u_i^{n+1}=2u_i^n-u_i^{n-1}+C_i^2\,(u_{i+1}^n-2u_i^n+u_{i-1}^n),\qquad C=\frac{c\,\Delta t}{\Delta x}\le1
$$

**How it works.** Newton's second law for a small piece of string under tension gives the wave equation. Replacing both second derivatives by central differences gives the leapfrog scheme, which conserves a discrete energy exactly.

**Assumptions**

- Small transverse displacements: the wave equation is linear
- Constant tension; the wave speed may jump at an interface
- Second-order leapfrog scheme, stable for a Courant number up to 1

**Limiting cases**

- Fixed end: the pulse returns inverted; free end: upright
- Interface: $r=(c_2-c_1)/(c_2+c_1)$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Initial shape |  | Smooth pulse |  | Smooth pulse, Plucked string, Standing mode |
| Position |  | 0.25 |  | 0.05 to 0.95 |
| Pulse width |  | 0.05 |  | 0.02 to 0.3 |
| Mode number | $n$ | 2 |  | 1 to 12 |
| Initial motion |  | Released from rest |  | Released from rest, Travelling right, Travelling left |
| Left end |  | Fixed |  | Fixed, Free, Open (absorbing), Periodic |
| Right end |  | Fixed |  | Fixed, Free, Open (absorbing), Periodic |
| Speed in the right half | $c_2/c_1$ | 1 |  | 0.2 to 3 |
| Damping | $\gamma$ | 0 | 1/s | 0 to 10 |
| Duration |  | 2 | s | 0.1 to 20 |
| Grid points |  | 401 |  | 41 to 2001 |
| Courant number | $C$ | 0.9 |  | 0.1 to 1 |

| Check | Kind | Error allowed |
|---|---|---|
| Pulse with fixed, mixed and free ends against d'Alembert's solution | analytic solution | 0.001 (absolute) |
| Discrete energy with fixed, free and periodic ends | conservation law | 1e-12 |
| Standing-wave frequency obeys the scheme's dispersion relation | analytic solution | 1e-06 |
| An absorbing end reflects less than 0.1 % of the amplitude | limiting case | 0.001 (absolute) |
| Reflection and transmission where the speed halves | analytic solution | 0.002 (absolute) |
| Same motion of a damped string in other units | dimensions and units | 1e-10 |

References: A. P. French, Vibrations and Waves (W. W. Norton, 1971); R. Courant, K. Friedrichs, H. Lewy, Mathematische Annalen 100, 32 (1928).


### Standing waves and resonance

Modes of a string, and its response when one end is shaken at different frequencies.

Level of theory: Classical waves.

$$
u_n(x,t)=\sin\frac{n\pi x}{L}\cos(2\pi f_nt),\qquad f_n=\frac{nc}{2L}
$$

**How it works.** Fixed ends admit only whole numbers of half waves. A drive at one of these frequencies feeds energy in step with the motion, and the amplitude grows until damping balances it.

**Assumptions**

- Small transverse displacements: the wave equation is linear
- Constant tension; the wave speed may jump at an interface
- Second-order leapfrog scheme, stable for a Courant number up to 1

**Limiting cases**

- Weak damping: narrow peaks at the mode frequencies
- Slow drive: the string follows the moving end as a straight line

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mode to show | $n$ | 2 |  | 1 to 10 |
| Damping | $\gamma$ | 0.15 | 1/s | 0.05 to 2 |

Checked together with *Wave on a string*.

References: A. P. French, Vibrations and Waves (W. W. Norton, 1971); R. Courant, K. Friedrichs, H. Lewy, Mathematische Annalen 100, 32 (1928).


### Waves in two dimensions

Interference, slits and edges computed from the wave equation itself, with a comparison to Huygens' construction.

Level of theory: Classical waves.

$$
\partial_t^2u=c^2\nabla^2u-\sigma(x,y)\,\partial_tu+s(x,y,t)
$$

$$
C=\frac{c\,\Delta t}{h}\le\frac{1}{\sqrt2}
$$

**How it works.** The two-dimensional leapfrog scheme advances the whole field. Damped layers at the edges absorb outgoing waves.

**Assumptions**

- Scalar waves in two dimensions (ripples, sound, or one polarisation of light)
- Barriers are perfectly reflecting (u = 0)
- Damped layers at the edges imitate an open domain; about 1 % of the amplitude is reflected

**Limiting cases**

- Maxima of the double slit at $\sin\theta=n\lambda/d$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Scene |  | Double slit |  | Double slit, Single slit, Two point sources, One point source, Half-open screen |
| Wavelength (cm) | $\lambda$ | 1 |  | 0.5 to 4 |
| Separation (cm) | $d$ | 3.6 |  | 0.5 to 10 |
| Slit width (cm) | $a$ | 0.6 |  | 0.2 to 6 |
| Points per wavelength |  | 10 |  | 6 to 20 |

| Check | Kind | Error allowed |
|---|---|---|
| Amplitude round a point source follows the Hankel function | analytic solution | 0.05 |
| Double-slit maxima sit where Huygens' construction puts them (degrees) | independent method | 0.8 (absolute) |
| Same double-slit pattern in other units | dimensions and units | 1e-09 |

References: J. W. Goodman, Introduction to Fourier Optics, 4th ed. (W. H. Freeman, 2017).


### Diffraction by slits

Light through one or more slits, with exact path lengths and in the far-field approximation.

Level of theory: Scalar wave optics.

$$
I(\theta)=I_0\left(\frac{\sin\beta}{\beta}\right)^2\left(\frac{\sin N\gamma}{N\sin\gamma}\right)^2,\quad \beta=\frac{\pi a\sin\theta}{\lambda},\ \gamma=\frac{\pi d\sin\theta}{\lambda}
$$

$$
U(P)=\frac{1}{\sqrt{i\lambda}}\int_{\rm slits}\frac{e^{ikr}}{\sqrt r}\,ds
$$

**How it works.** Every point of a slit sends out a wavelet; the screen adds them with their phases. If the screen is far away, the phase is linear in the position and the integral becomes a Fourier transform.

**Assumptions**

- Monochromatic, coherent light arriving as a plane wave
- Scalar theory with the Kirchhoff condition: undisturbed field in the slits, zero behind the screen
- Slits much longer than wide, so the problem is two-dimensional
- The Fraunhofer formula needs a Fresnel number $W^2/(\lambda z)\ll1$

**Limiting cases**

- Far away: Fraunhofer pattern
- Close by: geometric shadow with fringes

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Number of slits | $N$ | 2 |  | 1 to 12 |
| Wavelength (nm) | $\lambda$ | 550 |  | 200 to 2000 |
| Slit width (micrometres) | $a$ | 40 |  | 2 to 2000 |
| Slit spacing (micrometres) | $d$ | 160 |  | 4 to 4000 |
| Screen distance (m) | $z$ | 1 |  | 0.005 to 100 |

| Check | Kind | Error allowed |
|---|---|---|
| Huygens sum tends to the Fraunhofer formula far away | limiting case | 0.001 (absolute) |
| Near-field slit pattern against Fresnel integrals | analytic solution | 0.0001 (absolute) |
| Intensity at a straight shadow edge is one quarter | analytic solution | 1e-12 |
| Angular-spectrum field behind a rectangular opening against Fresnel integrals | independent method | 0.03 (absolute) |
| First dark ring of a circular aperture at 1.2197 lambda/D | analytic solution | 0.0001 |
| Patterns depend only on ratios of lengths | dimensions and units | 1e-09 |

References: J. W. Goodman, Introduction to Fourier Optics, 4th ed. (W. H. Freeman, 2017).


### Coupled wave equations

Two strings joined by an elastic layer trade their energy back and forth.

Level of theory: Classical waves.

$$
\partial_t^2u=c^2\partial_x^2u-\kappa(u-v),\qquad \partial_t^2v=c^2\partial_x^2v-\kappa(v-u)
$$

$$
\omega_+^2=c^2k^2,\qquad \omega_-^2=c^2k^2+2\kappa
$$

**How it works.** Sum and difference of the two displacements obey separate equations. The sum moves as a free string, the difference is stiffer. Beating between them moves the energy.

**Assumptions**

- Two identical strings joined by a uniform elastic layer
- Small displacements, no friction
- Fixed ends

**Limiting cases**

- $\kappa=0$: independent strings
- Weak coupling: the energy moves over completely after $\pi/(\omega_--\omega_+)$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Coupling | $\kappa$ | 20 | 1/s² | 0 to 2000 |
| Initial shape |  | Standing mode |  | Standing mode, Pulse |
| Mode number | $n$ | 1 |  | 1 to 8 |
| Duration |  | 6 | s | 0.5 to 40 |
| Grid points |  | 301 |  | 41 to 1001 |

| Check | Kind | Error allowed |
|---|---|---|
| Energy exchange between two strings against the normal-mode solution | analytic solution | 0.001 (absolute) |
| Total energy of the coupled strings | conservation law | 1e-12 |
| Without coupling the second string stays at rest | limiting case | 0.001 (absolute) |
| Same exchange of energy in other units | dimensions and units | 1e-10 |

References: A. P. French, Vibrations and Waves (W. W. Norton, 1971); R. Courant, K. Friedrichs, H. Lewy, Mathematische Annalen 100, 32 (1928).


### Maxwell's equations in one dimension

Coupled electric and magnetic waves crossing a glass slab, by the finite-difference time-domain method.

Level of theory: Classical electrodynamics.

$$
\varepsilon_r\,\partial_tE=c\,\partial_xH,\qquad \partial_tH=c\,\partial_xE\quad(\text{scaled units},\ E\ \text{in units of}\ \sqrt{\mu_0/\varepsilon_0}\,H)
$$

$$
r=\frac{n_1-n_2}{n_1+n_2},\qquad R_{\rm slab}=\left|\frac{r\,(1-e^{2i\delta})}{1-r^2e^{2i\delta}}\right|^2,\quad \delta=\frac{2\pi nd}{\lambda}
$$

**How it works.** Faraday's and Ampère's laws are staggered in space and time, so each field is advanced with centred differences of the other.

**Assumptions**

- Plane waves at normal incidence, one polarisation
- Lossless, dispersion-free dielectric
- Yee grid: E and H are staggered by half a cell and half a step

**Limiting cases**

- Slab a whole number of half waves thick: no reflection

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Refractive index | $n$ | 1.5 |  | 1 to 4 |
| Slab thickness (nm) | $d$ | 1000 |  | 50 to 2500 |
| Centre wavelength (nm) | $\lambda$ | 600 |  | 400 to 1500 |
| Grid points |  | 1201 |  | 401 to 3001 |

| Check | Kind | Error allowed |
|---|---|---|
| Slab reflectance against the Fabry-Perot formula | analytic solution | 0.003 (absolute) |
| Reflected plus transmitted energy equals the incident energy | conservation law | 0.002 |
| A slab of index 1 lets everything pass | limiting case | 0.001 (absolute) |
| A larger slab reflects the same at a longer wavelength | dimensions and units | 1e-06 |

References: D. J. Griffiths, Introduction to Electrodynamics, 4th ed. (Cambridge University Press, 2017).


## Quantum mechanics

### Bound states

Energies and wavefunctions of a particle in a potential, by four independent methods.

Level of theory: Non-relativistic quantum mechanics.

$$
-\frac{\hbar^2}{2m}\frac{d^2\psi}{dx^2}+V(x)\,\psi=E\,\psi,\qquad \int|\psi|^2dx=1
$$

$$
-\frac{\hbar^2}{2m}\frac{\psi_{i+1}-2\psi_i+\psi_{i-1}}{h^2}+V_i\psi_i=E\psi_i
$$

**How it works.** Writing the second derivative as a finite difference turns the Schrödinger equation into an eigenvalue problem for a symmetric banded matrix. Its lowest eigenvectors are the stationary states.

**Assumptions**

- One particle in one dimension, non-relativistic, no spin
- The grid ends are impenetrable walls (psi = 0): bound states must decay before reaching them
- Natural units with hbar = m = 1 unless stated

**Limiting cases**

- Infinite well: $E_n=n^2\pi^2/2L^2$
- Oscillator: $E_n=(n+\tfrac12)\,\omega$
- $V_0\to\infty$: the finite well becomes the infinite one

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Potential |  | Finite well |  | Infinite square well, Finite well, Harmonic oscillator, Double well, Morse (molecular bond), Your own formula |
| Well width | $L$ | 2 |  | 0.2 to 20 |
| Well depth | $V_0$ | 20 |  | 0.5 to 500 |
| Frequency | $\omega$ | 1 |  | 0.1 to 10 |
| Barrier height | $V_b$ | 8 |  | 0 to 100 |
| Half distance of the wells | $a$ | 1.6 |  | 0.5 to 5 |
| Bond energy | $D$ | 12 |  | 1 to 200 |
| Bond stiffness | $\alpha$ | 0.6 |  | 0.2 to 3 |
| V(x) = |  | 0.5*x**2 + 6*exp(-3*x**2) |  |  |
| Left wall |  | -6 |  | -100 to 100 |
| Right wall |  | 6 |  | -100 to 100 |
| Number of states |  | 5 |  | 1 to 12 |
| Show |  | Wavefunction |  | Wavefunction, Probability density |
| Method |  | Finite differences, 5-point (order 4) |  | Finite differences, 3-point (order 2), Finite differences, 5-point (order 4), Finite elements, linear (order 2, energies from above), Numerov shooting (order 4) |
| Grid points | $n$ | 801 |  | 51 to 4001 |

| Check | Kind | Error allowed |
|---|---|---|
| First five energies with all four methods | analytic solution | 0.0002 |
| Bound-state energies against the matching conditions | analytic solution | 0.0003 |
| A very deep well approaches the infinite well | limiting case | 0.02 |
| First six energies (n + 1/2) hbar omega, fourth-order methods | analytic solution | 1e-06 |
| Uncertainty product (n + 1/2) hbar | analytic solution | 1e-05 |
| Anharmonic energies against the closed form | analytic solution | 1e-06 |
| Normalised and mutually orthogonal in a double well | conservation law | 1e-09 (absolute) |
| Finite-element energies lie above the exact ones (variational principle) | independent method | 0 (absolute) |
| High states fill the well evenly: <x^2> tends to L^2/3 | limiting case | 0.0002 |
| A weak term lambda x^4 lifts the ground level by 3 lambda/4 | limiting case | 0.001 |
| In a wide, deep well the lowest levels become those of an oscillator | limiting case | 0.002 |
| A higher wall between two wells closes the splitting of the lowest pair | limiting case | 0.001 (absolute) |
| All methods: energies change as M L^2/T^2, wave functions as L^(-1/2) | dimensions and units | 1e-06 |
| Formula: energies change as hbar^2/(m L^2) | dimensions and units | 1e-12 |
| Bound-state condition gives the same levels in other units | dimensions and units | 1e-09 |
| Potential and levels change as m omega^2 x^2 and hbar omega | dimensions and units | 1e-12 |
| Same number of levels and same energies in other units | dimensions and units | 1e-12 |

References: D. J. Griffiths, D. F. Schroeter, Introduction to Quantum Mechanics, 3rd ed. (Cambridge University Press, 2018).


### Wave-packet motion

Solve the time-dependent Schrödinger equation: spreading, reflection, tunnelling and oscillation.

Level of theory: Non-relativistic quantum mechanics.

$$
i\hbar\,\partial_t\psi=-\frac{\hbar^2}{2m}\partial_x^2\psi+V\psi
$$

$$
\psi^{n+1}=e^{-iV\Delta t/2\hbar}\,\mathcal F^{-1}e^{-i\hbar k^2\Delta t/2m}\,\mathcal F\,e^{-iV\Delta t/2\hbar}\,\psi^n
$$

$$
\left(1+\tfrac{i\Delta t}{2\hbar}H\right)\psi^{n+1}=\left(1-\tfrac{i\Delta t}{2\hbar}H\right)\psi^n
$$

$$
\Delta t<\frac{4mh^2}{\pi\hbar}\quad\text{(split-step, potentials with sharp edges)}
$$

**How it works.** The split-step method applies the potential in position space and the kinetic energy in momentum space, where each is a simple phase. Crank-Nicolson uses a rational approximation of the evolution operator. Both are exactly unitary.

**Assumptions**

- One non-relativistic particle in one dimension, time-independent potential
- Split-step: the domain is periodic, so the packet must stay away from the edges or be absorbed there
- Split-step: above the resonance step the kinetic phases of short waves pass a full turn, and a sharp edge in the potential feeds those waves
- Crank-Nicolson: hard walls at the edges
- Natural units with hbar = m = 1 unless stated

**Limiting cases**

- Free packet: $\sigma(t)=\sigma\sqrt{1+(t/2\sigma^2)^2}$
- Harmonic well: a displaced ground state keeps its shape

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Potential |  | Barrier |  | None (free particle), Barrier, Step, Double barrier, Harmonic well, Your own formula |
| Height | $V_0$ | 5 |  | -50 to 100 |
| Barrier width | $a$ | 0.8 |  | 0.1 to 10 |
| Frequency | $\omega$ | 0.5 |  | 0.05 to 5 |
| V(x) = |  | 0.02*x**2 + 4*exp(-x**2) |  |  |
| Starting position | $x_0$ | -12 |  | -100 to 100 |
| Momentum | $k_0$ | 2.8 |  | -20 to 20 |
| Packet width | $\sigma$ | 1.8 |  | 0.2 to 10 |
| Duration |  | 9 |  | 0.1 to 200 |
| Method |  | Split-step Fourier (periodic, spectral in space) |  | Split-step Fourier (periodic, spectral in space), Crank-Nicolson (hard walls, order 2 in space) |
| Time step (0: automatic) | $\Delta t$ | 0 |  | 0 to 0.1 |
| Grid points |  | 2048 |  | 128 to 8192 |
| Half width of the domain |  | 40 |  | 5 to 200 |
| Edges |  | Periodic or walls (conserves the norm) |  | Periodic or walls (conserves the norm), Absorbing |

| Check | Kind | Error allowed |
|---|---|---|
| Free spreading packet with the split-step method | analytic solution | 1e-10 (absolute) |
| Displaced ground state keeps its shape in a harmonic well | analytic solution | 1e-05 (absolute) |
| Norm and energy with both propagators over 2000 steps | conservation law | 0.0001 |
| Split-step keeps the energy at a sharp barrier while the step is below the resonance limit | conservation law | 0.0001 (absolute) |
| Above the limit the same run gains energy, as the theory predicts (drift above 1 %) | limiting case | 0.5 (absolute) |
| Split-step and Crank-Nicolson agree on scattering from a barrier | independent method | 0.01 (absolute) |
| Ehrenfest: d<x>/dt equals <p>/m | conservation law | 0.002 (absolute) |
| Both methods: same motion over a barrier in other units | dimensions and units | 1e-09 |

References: D. J. Griffiths, D. F. Schroeter, Introduction to Quantum Mechanics, 3rd ed. (Cambridge University Press, 2018).


### Tunnelling probability

Transmission through barriers: exact, semiclassical and from a wave packet.

Level of theory: Non-relativistic quantum mechanics.

$$
T(E)=\left[1+\frac{V_0^2\sinh^2\kappa a}{4E(V_0-E)}\right]^{-1},\qquad \kappa=\frac{\sqrt{2m(V_0-E)}}{\hbar}
$$

$$
T_{\rm WKB}=\exp\!\left(-2\int\kappa(x)\,dx\right)
$$

$$
T_{\rm packet}=\int|\tilde\psi_0(k)|^2\,T(E_k)\,dk
$$

**How it works.** Inside each layer of constant potential the wave is known exactly. Matching value and slope at the interfaces gives a product of 2x2 matrices and from it the transmitted amplitude.

**Assumptions**

- Plane-wave formula: the same potential (zero) on both sides of the barrier
- WKB: thick, smooth barriers with transmission much smaller than 1
- Packet simulation: periodic grid with absorbing edges

**Limiting cases**

- Thick barrier: $T\propto e^{-2\kappa a}$
- $E>V_0$ with $ka=n\pi$: perfect transmission

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Barrier |  | Rectangular |  | Rectangular, Gaussian, Double barrier |
| Height | $V_0$ | 6 |  | 0.5 to 100 |
| Width | $a$ | 1 |  | 0.1 to 10 |
| Gap between barriers |  | 2 |  | 0.2 to 10 |
| Largest energy |  | 15 |  | 1 to 200 |
| Energy of the test packet | $E_0$ | 4.5 |  | 0.5 to 100 |
| Logarithmic scale |  | off |  |  |

| Check | Kind | Error allowed |
|---|---|---|
| Transfer matrix against the rectangular-barrier formula | analytic solution | 1e-10 |
| Transmission plus reflection equals one for a double barrier | conservation law | 1e-09 |
| Perfect transmission above a barrier when a whole number of half waves fits | analytic solution | 1e-12 |
| WKB exponent for a thick barrier: ln T(WKB)/ln T(exact) tends to 1 | limiting case | 0.02 |
| Packet simulation against the spectrum-averaged plane-wave result | independent method | 0.01 |
| Transmission is a pure number: closed form, transfer matrix and WKB | dimensions and units | 1e-09 |

References: D. J. Griffiths, D. F. Schroeter, Introduction to Quantum Mechanics, 3rd ed. (Cambridge University Press, 2018).


## Relativity and astrophysics

### Orbit around a black hole

A freely falling test mass in the exact Schwarzschild metric: precessing orbits, whirls and plunges.

Level of theory: Exact Schwarzschild geodesic (test particle).

$$
\ddot r=-\frac{\kappa M}{r^2}+\frac{L^2}{r^3}-\frac{3ML^2}{r^4},\qquad \dot\varphi=\frac{L}{r^2},\qquad \dot t=\frac{E}{1-2M/r}
$$

$$
\dot r^2+\left(1-\frac{2M}{r}\right)\left(\kappa+\frac{L^2}{r^2}\right)=E^2
$$

**How it works.** The metric does not depend on $t$ or $\varphi$, so $E=(1-2M/r)\,\dot t$ and $L=r^2\dot\varphi$ are constant along a geodesic. Inserting them in $g_{\mu\nu}\dot x^\mu\dot x^\nu=-\kappa$ gives the first-order radial equation ($\kappa=1$ for matter, 0 for light); differentiating it gives the second-order form integrated here, which passes smoothly through turning points. The first two terms are Newton's; the last, $-3ML^2/r^4$, is the relativistic one.

**Assumptions**

- Test particle: its own gravity is ignored
- Non-rotating, uncharged black hole; vacuum outside
- Geodesic motion: no radiation, no other forces
- Coordinate time diverges at the horizon, so runs stop just outside it

**Limiting cases**

- $r\gg M$: Newtonian orbit
- $L^2<12M^2$: no turning point, every bound particle plunges
- Circular orbits: stable for $r>6M$, unstable for $3M<r<6M$, none below $3M$

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Particle type | $\kappa$ | Massive particle |  | Massive particle, Light ray |
| Angular momentum L/(m c r_g) | $L$ | 3.9 |  | 0 to 60 |
| Energy E/(m c^2) | $E$ | 0.9667 |  | 0.05 to 20 |
| Start moving inwards |  | on |  |  |

State variables: Radius (GM/c^2) $r$; Azimuth $\varphi$.

Conservation check during every run: energy from the metric condition. Recommended solvers: Implicit midpoint, Gauss-Legendre 4.

| Check | Kind | Error allowed |
|---|---|---|
| Every term of the equations and every invariant has consistent units | dimensions and units | 0 (absolute) |
| Energy recomputed from the metric condition along a precessing orbit | conservation law | 1e-10 |
| Radial fall: radius against proper time on the cycloid | analytic solution | 1e-08 |
| Circular orbits: a small push grows inside 6M and stays bounded outside | analytic solution | 0 (absolute) |
| Radial frequency ratio tends to sqrt(1 - 6M/r) | limiting case | 0.0001 |

References: C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973), ch. 25; S. Chandrasekhar, The Mathematical Theory of Black Holes (Oxford University Press, 1983), ch. 3.


### Perihelion precession

How far an orbit's closest point moves per revolution, in three levels of theory.

Level of theory: Exact Schwarzschild geodesic, weak field and Newtonian.

$$
\Delta\varphi_{\rm weak}=\frac{6\pi GM}{c^2a(1-e^2)}
$$

$$
\Delta\varphi=\frac{4K(k^2)}{\sqrt{1-(6-2e)/p}}-2\pi,\quad k^2=\frac{4e}{p-6+2e}
$$

**How it works.** With $u=1/r$ the geodesic equation becomes $u''+u=GM/L^2+3GMu^2/c^2$. The last term is absent in Newton's theory, where the ellipse closes. It shifts the perihelion a little on every revolution.

**Assumptions**

- Test particles and light rays in a fixed Schwarzschild metric; Einstein's field equations are not solved
- Non-rotating, spherical mass in vacuum
- Newtonian, weak-field and exact Schwarzschild results are listed side by side

**Limiting cases**

- $p\to\infty$: weak-field formula
- $p\to6+2e$: the orbit whirls round the centre many times

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Semi-major axis | $a$ | 0.387099 | AU | 1e-09 to 1000 |
| Eccentricity | $e$ | 0.2056 |  | 0.001 to 0.95 |
| Mass (solar masses) | $M$ | 1 |  | 0.1 to 1e+10 |
| Exaggerate the drawing by |  | 200000 |  | 1 to 1e+07 |
| Revolutions to draw |  | 5 |  | 1 to 20 |

| Check | Kind | Error allowed |
|---|---|---|
| Perihelion advance of Mercury (arcseconds per century) (Will 2014: 42.98) | published value | 0.001 |
| Integrated geodesic against the elliptic integral, weak and strong field | independent method | 1e-09 |
| Far from the centre the advance tends to 6 pi GM/(c^2 p) | limiting case | 1e-05 |
| Advance per orbit depends only on GM/(c^2 a) and e | dimensions and units | 1e-09 |

References: C. M. Will, Living Reviews in Relativity 17, 4 (2014); C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973).


### Light near a black hole

Trace rays in the exact metric, find the shadow and compare deflection formulas.

Level of theory: Exact Schwarzschild geodesic.

$$
\frac{d^2u}{d\varphi^2}+u=\frac{3GM}{c^2}u^2
$$

$$
\alpha\approx\frac{4GM}{c^2b},\qquad b_c=3\sqrt3\,\frac{GM}{c^2}
$$

**How it works.** Light follows null geodesics. The integration starts at infinity (u = 0) and stops when u returns to zero or the ray crosses the horizon, so the deflection needs no correction for a finite distance.

**Assumptions**

- Test particles and light rays in a fixed Schwarzschild metric; Einstein's field equations are not solved
- Non-rotating, spherical mass in vacuum
- Newtonian, weak-field and exact Schwarzschild results are listed side by side

**Limiting cases**

- $b\gg GM/c^2$: weak-field deflection
- $b\to b_c$: logarithmic divergence

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Smallest impact parameter | $b_{min}$ | 3 |  | 0.1 to 50 |
| Largest impact parameter | $b_{max}$ | 12 |  | 0.2 to 200 |
| Rays |  | 14 |  | 2 to 40 |
| Half width of the view |  | 16 |  | 6 to 200 |

| Check | Kind | Error allowed |
|---|---|---|
| Traced deflection against the exact integral for b = 5.2 ... 1000 | independent method | 1e-08 |
| Capture sets in at b = 3 sqrt 3 GM/c^2 | analytic solution | 1e-06 |
| Weak-field series to second order at b = 10^4 | limiting case | 1e-06 |
| Strong-deflection limit just outside the critical impact parameter (Bozza 2002) | published value | 0.001 |
| Deflection depends only on GM/(c^2 b) | dimensions and units | 1e-12 |

References: C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973); V. Bozza, Phys. Rev. D 66, 103001 (2002).


### Gravitational lensing

A mass between us and a distant source bends its image into arcs or a ring.

Level of theory: Weak field, thin lens.

$$
\alpha=\frac{4GM}{c^2b},\qquad \beta=\theta-\frac{\theta_E^2}{\theta},\qquad \theta_E=\sqrt{\frac{4GM}{c^2}\frac{D_{LS}}{D_LD_S}}
$$

$$
\theta_\pm=\tfrac12\left(\beta\pm\sqrt{\beta^2+4\theta_E^2}\right),\qquad A=\frac{u^2+2}{u\sqrt{u^2+4}},\quad u=\beta/\theta_E
$$

**How it works.** Each pixel is traced backwards through the lens equation to the source plane. Surface brightness is unchanged, so the magnification is the ratio of image area to source area.

**Assumptions**

- Weak-field deflection in a single plane
- Point mass, no cosmological expansion
- Not valid close to a black hole

**Limiting cases**

- $\beta=0$: Einstein ring
- $\beta\gg\theta_E$: one undisturbed image

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Source offset (Einstein radii) | $\beta/\theta_E$ | 0.35 |  | 0 to 2 |
| Source radius (Einstein radii) |  | 0.2 |  | 0.02 to 0.8 |
| Lens mass (solar masses) | $M$ | 1 |  | 1e-06 to 1e+15 |
| Distance of the lens (kpc) | $D_L$ | 4 |  | 0.001 to 1e+06 |
| Distance of the source (kpc) | $D_S$ | 8 |  | 0.002 to 5e+06 |

| Check | Kind | Error allowed |
|---|---|---|
| Light deflection at the solar limb (arcseconds) (Will 2014: 1.7505) | published value | 0.001 |
| Newtonian deflection of a particle at speed c is half the relativistic value | analytic solution | 1e-05 |
| Area of the ray-traced image of a disc against the averaged point-lens magnification | independent method | 0.002 |
| Image positions solve the lens equation, magnifications add up | analytic solution | 1e-12 |
| Far from the lens: one image at the source, magnification 1 | limiting case | 0.0002 |
| Einstein angle depends on ratios; image angles change with it, magnifications do not | dimensions and units | 1e-12 |

References: C. M. Will, Living Reviews in Relativity 17, 4 (2014).


### Gravitational time dilation

Clocks near a mass run slow, and moving clocks slower still.

Level of theory: Exact Schwarzschild and weak field.

$$
\left.\frac{d\tau}{dt}\right|_{\rm rest}=\sqrt{1-\frac{2GM}{rc^2}},\qquad \left.\frac{d\tau}{dt}\right|_{\rm orbit}=\sqrt{1-\frac{3GM}{rc^2}}
$$

**How it works.** The Schwarzschild metric gives the proper time of a clock directly. For a circular orbit the orbital speed adds its own slowing.

**Assumptions**

- Test particles and light rays in a fixed Schwarzschild metric; Einstein's field equations are not solved
- Non-rotating, spherical mass in vacuum
- Newtonian, weak-field and exact Schwarzschild results are listed side by side

**Limiting cases**

- Far away: 1 - GM/(rc^2)

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Mass (solar masses) | $M$ | 1 |  | 0.1 to 1e+10 |
| Radius (GM/c^2) | $r$ | 6 |  | 2.001 to 1000 |

| Check | Kind | Error allowed |
|---|---|---|
| Net drift of a GPS clock (microseconds per day) (Ashby 2003: 38.575) | published value | 0.002 |
| Weak-field rate at the Earth's surface | limiting case | 1e-09 |
| Clock rates depend only on GM/(c^2 r) | dimensions and units | 1e-14 |

References: N. Ashby, Living Reviews in Relativity 6, 1 (2003).


### Escape speed and orbital stability

Where can a particle orbit, and where must it fall in? Newton and Einstein disagree close to the mass.

Level of theory: Exact Schwarzschild and Newtonian.

$$
V^2(r)=\left(1-\frac{2GM}{rc^2}\right)\left(1+\frac{L^2}{r^2}\right)
$$

$$
r_{\rm ISCO}=\frac{6GM}{c^2},\qquad v_{\rm esc}=\sqrt{2GM/r}
$$

**How it works.** The radial equation of a geodesic looks like motion in a one-dimensional potential. Its minimum is a stable circular orbit, its maximum an unstable one; they merge at the innermost stable orbit.

**Assumptions**

- Test particles and light rays in a fixed Schwarzschild metric; Einstein's field equations are not solved
- Non-rotating, spherical mass in vacuum
- Newtonian, weak-field and exact Schwarzschild results are listed side by side

**Limiting cases**

- $L^2<12$: no circular orbit
- Far away: Newtonian potential

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Angular momentum L/(m c r_g) | $L$ | 4 |  | 0 to 20 |
| Mass (solar masses) | $M$ | 1 |  | 0.1 to 1e+10 |

| Check | Kind | Error allowed |
|---|---|---|
| Escape speed measured by a static observer equals c at the horizon | analytic solution | 1e-09 |
| Extrema of the effective potential against the exact circular radii | analytic solution | 1e-06 |
| Far away the circular orbit is Newton's: L = sqrt(G M r) | limiting case | 1e-05 |
| Newtonian speeds change as L/T, the orbital period as T | dimensions and units | 1e-12 |

References: C. W. Misner, K. S. Thorne, J. A. Wheeler, Gravitation (W. H. Freeman, 1973).


## Machine learning

### Physics-informed networks

Train a network to satisfy a differential equation, then measure it against a conventional solver.

Level of theory: Machine learning.

$$
\mathcal L(\theta)=\frac1{N_r}\sum_{i=1}^{N_r}\left|\mathcal N[u_\theta](\mathbf x_i)\right|^2+\lambda\,\frac1{N_b}\sum_{j=1}^{N_b}\left|u_\theta(\mathbf x_j)-g_j\right|^2
$$

$$
u_\theta(\mathbf x)=A(\mathbf x)+B(\mathbf x)\,N_\theta(\mathbf x)\quad\text{(hard constraints)}
$$

$$
\text{Exponential decay: }\ u' + k\,u = 0,\qquad u(0)=1
$$

$$
\text{Damped oscillator: }\ u''+2\gamma u'+\omega^2u=0,\qquad u(0)=1,\ u'(0)=0
$$

$$
\text{Nonlinear pendulum: }\ u''+\Omega^2\sin u=0,\qquad u(0)=\theta_0,\ u'(0)=0
$$

$$
\text{Heat equation: }\ u_t=\alpha\,u_{xx},\qquad u(x,0)=\sin\pi x,\ u(0,t)=u(1,t)=0
$$

$$
\text{Viscous Burgers equation: }\ u_t+u\,u_x=\nu\,u_{xx},\qquad u(x,0)=-\sin\pi x,\ u(\pm1,t)=0
$$

$$
\text{Advection equation: }\ u_t+\beta\,u_x=0,\qquad u(x,0)=\sin x,\ \text{period }2\pi
$$

$$
\text{Poisson equation in 2D: }\ -(u_{xx}+u_{yy})=2\pi^2k^2\sin(k\pi x)\sin(k\pi y),\qquad u|_{\partial\Omega}=0
$$

$$
\text{Poisson equation in d dimensions: }\ -\sum_{i=1}^d\partial_i^2u=d\,\pi^2\prod_i\sin\pi x_i,\qquad u|_{\partial\Omega}=0
$$

**How it works.** The network's derivatives with respect to its inputs are propagated exactly through every layer. Its weights are adjusted until the equation holds at a set of points; no data from a solver are used.

**Assumptions**

- Small networks in double precision on the CPU
- The loss measures the residual, not the error: a small loss does not guarantee a good solution

**Limiting cases**

- Smooth, slowly varying solutions: accurate
- High frequencies, fast transport, thin layers: training often fails

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Equation |  | Exponential decay |  | Exponential decay, Damped oscillator, Nonlinear pendulum, Heat equation, Viscous Burgers equation, Advection equation, Poisson equation in 2D, Poisson equation in d dimensions |
| Decay rate | $k$ | 1 | 1/s | 0.05 to 50 |
| Duration | $T$ | 5 | s | 0.5 to 20 |
| Frequency | $\omega$ | 4 | 1/s | 0.5 to 60 |
| Damping rate | $\gamma$ | 0.2 | 1/s | 0 to 10 |
| Duration | $T$ | 4 | s | 0.5 to 20 |
| Small-angle frequency | $\Omega$ | 2 | 1/s | 0.5 to 20 |
| Initial angle | $\theta_0$ | 2 | rad | 0.1 to 3.1 |
| Duration | $T$ | 5 | s | 0.5 to 20 |
| Diffusivity | $\alpha$ | 0.2 |  | 0.01 to 2 |
| Viscosity | $\nu$ | 0.05 |  | 0.003 to 1 |
| Speed | $\beta$ | 1 |  | 0.1 to 60 |
| Wavenumber | $k$ | 1 |  | 1 to 6 |
| Dimensions | $d$ | 3 |  | 1 to 10 |
| Neurons per layer |  | 20 |  | 4 to 100 |
| Hidden layers |  | 2 |  | 1 to 5 |
| Adam steps |  | 300 |  | 0 to 20000 |
| L-BFGS iterations |  | 1000 |  | 0 to 20000 |
| Collocation points (0: automatic) |  | 0 |  | 0 to 20000 |
| Initial and boundary data |  | Automatic |  | Automatic, Built into the ansatz, Penalty in the loss |
| Random seed |  | 0 |  | 0 to 9999 |
| Backend |  | NumPy (built in) |  | NumPy (built in), PyTorch (if installed) |

| Check | Kind | Error allowed |
|---|---|---|
| Input derivatives of the network against central differences | independent method | 1e-06 |
| Gradient of the loss against central differences for every problem | independent method | 1e-06 |
| Hard-constraint ansatz satisfies initial and boundary data exactly | analytic solution | 1e-12 (absolute) |
| Trained solutions of the decay and heat equations (relative L2 error) | analytic solution | 0.001 (absolute) |

References: M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378, 686 (2019); A. Krishnapriyan et al., NeurIPS 34, 26548 (2021); T. G. Grossmann et al., IMA J. Appl. Math. 89, 143 (2024).


### Parameter estimation

Recover frequency and damping of an oscillator from noisy measurements, with least squares and with an inverse PINN.

Level of theory: Machine learning.

$$
\hat p=\arg\min_p\sum_i\frac{|y(t_i;p)-y_i^{\rm obs}|^2}{\sigma^2}
$$

$$
\mathrm{Cov}(\hat p)\approx s^2\,(J^{\mathsf T}J)^{-1},\qquad s^2=\frac{\|r\|^2}{n-n_p}
$$

**How it works.** Least squares solves the differential equation for every trial value and compares with the data. The inverse PINN treats the unknown coefficients as extra trainable weights.

**Assumptions**

- Independent Gaussian measurement noise with equal variance
- The model structure is known; only its coefficients are not
- Standard errors come from the linearised model at the optimum

**Limiting cases**

- No noise: both return the true values
- Large noise: the standard error grows with the noise and shrinks as one over the square root of the number of measurements

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| True frequency | $\omega$ | 3 | 1/s | 0.5 to 8 |
| True damping rate | $\gamma$ | 0.25 | 1/s | 0.02 to 2 |
| Noise (share of the signal) |  | 0.05 |  | 0 to 1 |
| Measurements |  | 40 |  | 5 to 400 |
| Duration |  | 4 | s | 1 to 10 |
| Random seed |  | 0 |  | 0 to 9999 |

| Check | Kind | Error allowed |
|---|---|---|
| Noise-free data return the true coefficients (least squares) | analytic solution | 1e-06 |
| Quoted standard errors cover the truth at the expected rate (68 % within one) | independent method | 0.12 (absolute) |

References: M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378, 686 (2019).


### System identification

Discover the Lorenz equations from a time series by sparse regression, next to a black-box network.

Level of theory: Machine learning.

$$
\dot{\mathbf X}=\Theta(\mathbf X)\,\Xi,\qquad \min_\Xi\|\dot{\mathbf X}-\Theta\Xi\|^2\ \text{with small entries of }\Xi\text{ removed}
$$

**How it works.** Derivatives are estimated from the smoothed record. A least-squares fit to a library of candidate terms is repeated after removing small coefficients, until only the essential terms are left.

**Assumptions**

- The full state is measured
- The true terms are in the candidate library
- Derivatives are estimated from the data, so noise and sampling rate matter

**Limiting cases**

- Clean data: exact equations

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Measurement noise | $\sigma$ | 0.1 |  | 0 to 5 |
| Length of the record |  | 20 |  | 2 to 100 |
| Sampling interval |  | 0.005 |  | 0.001 to 0.05 |
| Threshold | $\lambda$ | 0.1 |  | 0.001 to 2 |
| Polynomial degree of the library |  | 2 |  | 1 to 4 |
| Smoothing window in samples (0: automatic) |  | 0 |  | 0 to 201 |
| Random seed |  | 0 |  | 0 to 9999 |

| Check | Kind | Error allowed |
|---|---|---|
| SINDy recovers the seven Lorenz coefficients from clean data (Brunton et al. 2016) | published value | 0.001 |
| Coefficients of a linear system approach the truth as dt^4 | limiting case | 0.06 |
| Discovered coefficients change as 1/T with the unit of time | dimensions and units | 1e-09 |

References: S. L. Brunton, J. L. Proctor, J. N. Kutz, PNAS 113, 3932 (2016).


### Surrogate models

Replace a simulation by a fast approximation and find out where it can be trusted.

Level of theory: Machine learning.

$$
T(\theta_0,L)=4\sqrt{L/g}\;K\!\left(\sin^2\tfrac{\theta_0}{2}\right)
$$

$$
\hat T(\mathbf p)\approx T(\mathbf p)\ \text{fitted to } N \text{ simulations}
$$

**How it works.** Every model is trained on the same simulations: a polynomial whose degree is chosen by cross-validation, radial basis functions and a network. The exact period is known, so errors are measured, not estimated.

**Assumptions**

- The surrogate only knows the training simulations
- Smooth dependence on the parameters inside the training range

**Limiting cases**

- Inside the range: errors fall with more simulations
- Outside: every surrogate fails near the divergence at pi

| Parameter | Symbol | Default | Unit | Allowed |
|---|---|---|---|---|
| Training simulations | $N$ | 60 |  | 8 to 1000 |
| Largest training amplitude |  | 2.2 | rad | 0.5 to 2.9 |
| Neurons per layer |  | 20 |  | 4 to 64 |
| Random seed |  | 0 |  | 0 to 9999 |

| Check | Kind | Error allowed |
|---|---|---|
| The simulation being approximated is itself accurate (pendulum period) | analytic solution | 1e-06 |
| Small swings have the period 2 pi sqrt(L/g) | limiting case | 1e-06 |
| Four times the length doubles the simulated period | dimensions and units | 1e-08 |

References: A. I. J. Forrester, A. Sóbester, A. J. Keane, Engineering Design via Surrogate Modelling (Wiley, 2008).
