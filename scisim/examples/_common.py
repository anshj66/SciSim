"""Output folder and plot style shared by the examples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # works without installing SciSim

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scisim.viz import style  # noqa: E402

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
style.use()


def save(fig, name):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"written: {path}")
