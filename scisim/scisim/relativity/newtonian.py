"""Newtonian gravity, kept apart from the relativistic results (SI units)."""

from __future__ import annotations

import numpy as np


def escape_velocity(GM, r):
    """Newtonian escape speed sqrt(2GM/r)."""
    return np.sqrt(2 * GM / r)


def circular_velocity(GM, r):
    return np.sqrt(GM / r)


def period(GM, a):
    return 2 * np.pi * np.sqrt(a**3 / GM)


def deflection(GM, b, speed):
    """Hyperbolic deflection of a particle of given speed at infinity: 2 arctan(GM/(b v^2)).

    For v = c the small-angle value is half the relativistic one.
    """
    return 2 * np.arctan(GM / (b * speed**2))
