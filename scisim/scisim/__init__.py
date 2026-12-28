"""SciSim: a computational physics and scientific machine learning laboratory."""

import sys

if sys.version_info < (3, 11):
    raise ImportError(
        "SciSim needs Python 3.11 or newer, and this is Python %d.%d. Install a newer Python, delete the folder "
        ".venv if there is one, and start again." % sys.version_info[:2]
    )

__version__ = "1.0.0"

from .core.results import SimulationResult  # noqa: E402
from .core.simulation import simulate  # noqa: E402

__all__ = ["simulate", "SimulationResult", "__version__"]
