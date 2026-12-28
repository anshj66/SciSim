"""Simulation results: trajectories, conservation checks, error estimates and export."""

from __future__ import annotations

import csv
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ConservationReport:
    """Drift of one invariant along a trajectory."""

    name: str
    unit: str
    symbol: str
    values: np.ndarray
    initial: float
    scale: float
    note: str = ""

    @property
    def relative(self) -> np.ndarray:
        return (self.values - self.initial) / self.scale

    @property
    def max_drift(self) -> float:
        finite = np.abs(self.relative[np.isfinite(self.relative)])
        return float(finite.max()) if finite.size else float("nan")

    @property
    def final_drift(self) -> float:
        return float(self.relative[-1])

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "unit": self.unit,
            "initial": self.initial,
            "scale": self.scale,
            "max_relative_drift": self.max_drift,
            "final_relative_drift": self.final_drift,
            "note": self.note,
        }


@dataclass
class ErrorReport:
    """Global error of a trajectory, as a dimensionless number at every saved time.

    Each component's error is divided by the largest absolute value that component takes
    in the comparison solution; the largest of these ratios is reported.
    """

    kind: str
    description: str
    values: np.ndarray

    @property
    def maximum(self) -> float:
        finite = self.values[np.isfinite(self.values)]
        return float(finite.max()) if finite.size else float("nan")

    @property
    def final(self) -> float:
        return float(self.values[-1])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "description": self.description, "max": self.maximum, "final": self.final}


@dataclass
class SimulationResult:
    """Everything one run produced. ``y`` has shape ``(n_states, n_times)``."""

    system_id: str
    solver_id: str
    t: np.ndarray
    y: np.ndarray
    names: list
    units: list
    time_unit: str
    params: dict
    settings: dict
    status: str = "completed"
    stats: dict = field(default_factory=dict)
    conservation: list = field(default_factory=list)
    error: ErrorReport | None = None
    steps: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "completed" or self.status.startswith("stopped")

    def __getitem__(self, name: str) -> np.ndarray:
        """``result["theta"]`` returns that component's time series."""
        return self.t if name == "t" else self.y[self.names.index(name)]

    def invariant(self, name: str) -> ConservationReport:
        return next(c for c in self.conservation if c.name == name)

    def summary(self) -> dict:
        return {
            "system": self.system_id,
            "solver": self.solver_id,
            "status": self.status,
            "parameters": self.params,
            "settings": self.settings,
            "stats": self.stats,
            "conservation": [c.to_dict() for c in self.conservation],
            "error": self.error.to_dict() if self.error else None,
        }

    # -- export ----------------------------------------------------------------------
    def to_csv(self, path) -> Path:
        path = Path(path)
        extra = [(f"drift_{c.name.lower().replace(' ', '_')}", "1", c.relative) for c in self.conservation]
        if self.error is not None:
            extra.append(("global_error", "1", self.error.values))
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [f"t [{self.time_unit}]"]
                + [f"{n} [{u}]" for n, u in zip(self.names, self.units)]
                + [f"{n} [{u}]" for n, u, _ in extra]
            )
            columns = [self.t, *self.y, *[c for _, _, c in extra]]
            for row in zip(*columns):
                writer.writerow([repr(float(v)) for v in row])
        return path

    def to_npz(self, path) -> Path:
        path = Path(path)
        arrays = {"t": self.t, "y": self.y, "names": np.array(self.names), "units": np.array(self.units)}
        for c in self.conservation:
            arrays["invariant_" + c.name.lower().replace(" ", "_")] = c.values
        if self.error is not None:
            arrays["global_error"] = self.error.values
        np.savez_compressed(path, summary=json.dumps(self.summary()), **arrays)
        return path

    def to_json(self, path) -> Path:
        path = Path(path)
        data = {
            **self.summary(),
            "time_unit": self.time_unit,
            "names": self.names,
            "units": self.units,
            "t": self.t.tolist(),
            "y": self.y.tolist(),
        }
        path.write_text(json.dumps(clean_json(data)), encoding="utf-8")
        return path

    def export(self, path) -> Path:
        """Write CSV, NPZ or JSON according to the file extension."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        writers = {".csv": self.to_csv, ".npz": self.to_npz, ".json": self.to_json}
        if path.suffix not in writers:
            raise ValueError(f"cannot export to {path.suffix!r}; use one of {sorted(writers)}")
        return writers[path.suffix](path)


def clean_json(value):
    """Make a value strictly JSON-serialisable: NaN and infinities become ``null``."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def environment() -> dict:
    """Versions and hardware that a benchmark or report depends on."""
    import scipy

    from .accel import HAVE_NUMBA

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": "not used",
    }
    if HAVE_NUMBA:
        import numba

        info["numba"] = numba.__version__
    return info
