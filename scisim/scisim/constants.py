"""Physical constants in SI units (CODATA 2018/2022, IAU 2015 nominal values)."""

import math

c = 299_792_458.0  # speed of light, m/s (exact)
G = 6.67430e-11  # gravitational constant, m^3 kg^-1 s^-2
eps0 = 8.8541878188e-12  # vacuum permittivity, F/m
mu0 = 1.25663706127e-6  # vacuum permeability, H/m
k_e = 1 / (4 * math.pi * eps0)  # Coulomb constant, N m^2 C^-2
e = 1.602176634e-19  # elementary charge, C (exact)
hbar = 1.054571817e-34  # reduced Planck constant, J s
m_e = 9.1093837139e-31  # electron mass, kg
eV = e  # electronvolt, J

AU = 149_597_870_700.0  # astronomical unit, m (exact)
GM_sun = 1.3271244e20  # nominal solar mass parameter, m^3/s^2
R_sun = 6.957e8  # nominal solar radius, m
GM_earth = 3.986004418e14  # geocentric gravitational constant, m^3/s^2
R_earth = 6.3781366e6  # equatorial radius, m
kpc = 3.0856775814913673e19  # kiloparsec, m
M_sun = GM_sun / G  # solar mass, kg
yr = 365.25 * 86400  # Julian year, s
arcsec = math.pi / (180 * 3600)  # arcsecond, rad
