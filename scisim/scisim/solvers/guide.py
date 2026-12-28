"""Which solver suits which problem, and why."""

from __future__ import annotations

from .ode import SOLVERS

RATINGS = ("recommended", "suitable", "caution", "unsuitable")


def advise(system) -> list[dict]:
    """Rate every solver for ``system`` with a reason. The best choices come first."""
    t = system.traits
    ham, sep, diss = "hamiltonian" in t, "separable" in t, "dissipative" in t
    close, chaotic, forced = "close-encounters" in t, "chaotic" in t, "forced" in t
    out = []
    for sid, s in SOLVERS.items():
        if s.needs_separable and not sep:
            rating = "unsuitable"
            reason = (
                "Forces here depend on velocity or time, so the explicit symplectic splitting does not apply."
                if diss or forced
                else "The kinetic energy depends on position, so the Hamiltonian cannot be split into kinetic and potential parts."
            )
        elif sid == "euler":
            rating, reason = (
                "caution",
                (
                    "Gains energy on every oscillation; shown for comparison."
                    if ham
                    else "First order: needs very small steps."
                ),
            )
        elif sid == "midpoint":
            rating, reason = (
                "caution",
                (
                    "Second order with slow energy growth on oscillations."
                    if ham
                    else "Second order; RK4 is usually more accurate at the same cost."
                ),
            )
        elif sid == "symplectic-euler":
            rating, reason = "suitable", "Bounded energy error, but only first-order accurate."
        elif sid == "verlet":
            rating = "suitable" if close else "recommended"
            reason = "Bounded energy error at one force evaluation per step." + (
                " A fixed step can miss close encounters." if close else " Best value for long runs."
            )
        elif sid in ("yoshida4", "yoshida6", "yoshida8"):
            rating = "recommended" if sid == "yoshida4" and not close else "suitable"
            reason = {
                "yoshida4": "Fourth order with bounded energy error.",
                "yoshida6": "Sixth order with bounded energy error; pays off for small errors.",
                "yoshida8": "Eighth order; useful when the error should approach round-off.",
            }[sid] + (" A fixed step can miss close encounters." if close else "")
        elif sid in ("implicit-midpoint", "gauss4"):
            if ham:
                rating = "suitable" if sep else "recommended"
                reason = (
                    "Symplectic although the Hamiltonian is not separable: energy error stays bounded."
                    if not sep
                    else "Symplectic, but the explicit symplectic methods are cheaper here."
                )
            else:
                rating, reason = "suitable", "Stable for any step on decaying solutions; each step solves equations."
        elif sid == "rk4":
            rating = "suitable" if ham else "recommended"
            reason = (
                "Accurate for short runs; its energy error drifts steadily over long ones."
                if ham
                else "Fourth order with a fixed step; a good match for smooth dissipative or driven motion."
            )
        elif sid == "rk45":
            rating = "recommended" if close or (diss and not forced) else "suitable"
            reason = (
                "Shrinks the step during close encounters and keeps the local error within the tolerance."
                if close
                else "Controls the local error automatically."
                + (" Not symplectic: energy drifts over long runs." if ham else "")
            )
        elif sid == "rk23":
            rating, reason = (
                "suitable",
                "Error control at loose tolerances; slower than the 5(4) pair when high accuracy is needed.",
            )
        elif sid == "dop853":
            rating, reason = (
                "suitable",
                "High-order reference from SciPy; the best choice for one very accurate trajectory.",
            )
        else:  # radau
            rating, reason = (
                ("caution" if ham else "suitable"),
                (
                    "Damps oscillations numerically; meant for stiff decay."
                    if ham
                    else "For stiff problems, where explicit methods need tiny steps."
                ),
            )
        if chaotic and rating == "recommended" and sid in ("rk4", "rk45"):
            reason += " In chaotic motion every solver loses the exact trajectory after some time; statistics stay meaningful."
        out.append({"id": sid, "name": s.name, "rating": rating, "reason": reason})
    out.sort(key=lambda r: RATINGS.index(r["rating"]))
    return out
