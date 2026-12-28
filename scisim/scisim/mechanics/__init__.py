"""Classical mechanics laboratory (Newtonian)."""

from .oscillators import CoupledOscillators, DampedOscillator, DrivenOscillator
from .orbits import CentralForce, KeplerOrbit, NBody, RestrictedThreeBody, ThreeBody
from .pendulum import DoublePendulum, SimplePendulum

__all__ = [
    "SimplePendulum",
    "DoublePendulum",
    "CoupledOscillators",
    "DampedOscillator",
    "DrivenOscillator",
    "CentralForce",
    "KeplerOrbit",
    "NBody",
    "ThreeBody",
    "RestrictedThreeBody",
]
