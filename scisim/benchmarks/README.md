# Benchmarks

```
python benchmarks/run_benchmarks.py            # about 2 minutes
python benchmarks/run_benchmarks.py --quick    # about 30 seconds
```

The script measures accuracy, speed and memory on your computer and writes `results/benchmarks.json` (all numbers), `results/BENCHMARKS.md` (tables) and two figures. The committed results come from the machine named in the file.

| Part | Question |
|---|---|
| Convergence | Does the error of every method fall with the order that theory gives? |
| Accuracy against cost | Which solver is cheapest for a given error on a Kepler orbit? |
| Stability | How large may a step be on an oscillation and on a decay? |
| Compiled loops | How much faster are the Numba loops, and do they give the same numbers? |
| Threads | Do several BLAS threads help to train a small network? |
| Memory | How do dense and sparse matrices grow with the grid? |
| Error propagation | When does round-off overtake the truncation error? |

Orders, errors and stability limits are reproducible: they do not depend on the machine beyond the last digits. Run times and speed-ups do. Every time is the best of several repeats, and memory is the peak that Python's `tracemalloc` reports for the solver call.
