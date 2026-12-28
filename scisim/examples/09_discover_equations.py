"""Find the equations behind a noisy time series."""

from _common import OUT

from scisim.ml import sysid

result = sysid.lorenz_experiment(noise=0.1, T=20.0, seed=0, neural=False)
text = [
    "Found in 20 time units of data with noise of standard deviation 0.1:",
    *("  " + e for e in result["sparse"].equations()),
    "True system:",
    "  dx/dt = -10 x + 10 y",
    "  dy/dt = +28 x - 1 y - 1 x z",
    "  dz/dt = -2.667 z + 1 x y",
    f"Largest relative coefficient error: {result['coefficient_error']:.2%}",
]
print("\n".join(text))
(OUT / "09_equations.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
