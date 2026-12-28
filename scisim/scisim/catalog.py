"""Index of every ODE model, by id."""

from __future__ import annotations

from .mechanics import (
    CentralForce,
    CoupledOscillators,
    DampedOscillator,
    DoublePendulum,
    DrivenOscillator,
    KeplerOrbit,
    NBody,
    RestrictedThreeBody,
    SimplePendulum,
    ThreeBody,
)
from .nonlinear import HenonHeiles, Lorenz, Rossler
from .relativity.schwarzschild import SchwarzschildOrbit

SYSTEMS = {
    cls.id: cls
    for cls in (
        SimplePendulum,
        DoublePendulum,
        CoupledOscillators,
        DampedOscillator,
        DrivenOscillator,
        CentralForce,
        KeplerOrbit,
        NBody,
        ThreeBody,
        RestrictedThreeBody,
        Lorenz,
        Rossler,
        HenonHeiles,
        SchwarzschildOrbit,
    )
}


def get_system(system_id: str, **params):
    try:
        cls = SYSTEMS[system_id]
    except KeyError:
        raise ValueError(f"unknown system {system_id!r}; available: {', '.join(SYSTEMS)}") from None
    return cls(**params)
