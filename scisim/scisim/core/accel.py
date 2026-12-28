"""Optional Numba acceleration.

If Numba is installed (and ``SCISIM_NUMBA`` is not ``0``) the kernels decorated with
:func:`jit` are compiled. Otherwise they run as ordinary Python. Results agree to
round-off either way; ``tests/test_solvers.py`` checks that.

Compiled code is not cached on disk: the loops take the model's kernel as an argument, and
Numba cannot reuse such specialisations between sessions. Compiling takes about a second
per model and session. The loops release Python's global lock, so the explorer stays
responsive while they run.
"""

from __future__ import annotations

import os

HAVE_NUMBA = False

if os.environ.get("SCISIM_NUMBA", "1") != "0":
    try:
        import numba as _numba

        HAVE_NUMBA = True
    except Exception:  # not installed, or a build that does not match this NumPy
        HAVE_NUMBA = False


def jit(fn):
    """``numba.njit`` when available, otherwise the function unchanged."""
    if HAVE_NUMBA:
        return _numba.njit(fastmath=False, cache=False, nogil=True)(fn)
    return fn
