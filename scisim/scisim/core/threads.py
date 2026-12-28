"""One BLAS thread for work on small matrices.

NumPy and SciPy bring their own copies of OpenBLAS, which divides even small matrix products between
all processor cores. For networks as small as the ones in this package, handing the work over costs
more than the other cores contribute, so training becomes several times slower. ``benchmarks/``
measures the effect. ``one_blas_thread`` switches to one thread for a block of code or a function and
restores the previous setting afterwards. With another BLAS library it does nothing.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import importlib
import threading
from pathlib import Path

_lock = threading.Lock()
_depth = 0
_before: list = []


@functools.lru_cache(maxsize=1)
def _controls():
    """The functions that read and set the number of threads, for each copy of OpenBLAS."""
    found = []
    for name in ("numpy", "scipy"):
        package = Path(importlib.import_module(name).__file__).parent
        for folder in (package.parent / f"{name}.libs", package / ".dylibs", package / ".libs"):
            for file in sorted(folder.glob("*openblas*")):
                try:
                    library = ctypes.CDLL(str(file))  # already loaded, so this only finds it again
                except OSError:
                    continue
                for prefix, suffix in (("scipy_", "64_"), ("scipy_", ""), ("", "64_"), ("", "")):
                    read = getattr(library, f"{prefix}openblas_get_num_threads{suffix}", None)
                    write = getattr(library, f"{prefix}openblas_set_num_threads{suffix}", None)
                    if read is not None and write is not None:
                        read.argtypes, read.restype = [], ctypes.c_int
                        write.argtypes, write.restype = [ctypes.c_int], None
                        found.append((read, write))
                        break
    return found


def blas_threads() -> list[int]:
    """Number of threads that each copy of OpenBLAS uses now."""
    return [read() for read, _ in _controls()]


@contextlib.contextmanager
def one_blas_thread():
    """Use one BLAS thread inside a ``with`` block. Blocks may be nested or overlap in several threads."""
    global _depth, _before
    with _lock:
        if _depth == 0:
            _before = [(write, read()) for read, write in _controls()]
            for write, _ in _before:
                write(1)
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                for write, number in _before:
                    write(number)
