# Installation

SciSim runs on Windows, macOS and Linux with Python 3.11 or newer. It uses the CPU only, needs no account, no paid service and, once installed, no internet connection.

| Needed | Version | Why |
|---|---|---|
| Python | 3.11 or newer | tested with 3.11 to 3.15 |
| NumPy, SciPy | 1.26, 1.11 or newer | arrays, sparse solvers, special functions |
| SymPy | 1.12 or newer | derivations in the tests |
| Matplotlib | 3.8 or newer | figures of the reports |
| Plotly | 5.18 or newer | plots in the browser; its JavaScript file is served from your disk |
| Numba (optional) | 0.59 or newer | compiled loops, 50 to 500 times faster for long runs |
| PyTorch, CPU version (optional) | 2.2 or newer | second backend for physics-informed networks |

Disk space: about 600 MB with Numba; the CPU version of PyTorch adds roughly 1 GB. The explorer uses 200 to 400 MB of memory; the largest study stays below 1 GB.

## Windows

**The short way.** Unpack the archive and double-click `start_windows.bat`. The first start creates a private environment in the folder `.venv` and downloads the packages, which takes a few minutes. Later starts take a few seconds. Your browser opens by itself.

If Windows shows "Windows protected your PC", select *More info*, then *Run anyway*. The file is plain text; open it in Notepad to see what it does.

**By hand**, in PowerShell:

```powershell
cd path\to\scisim
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install "numba>=0.59"
.venv\Scripts\python -m scisim
```

These commands call Python directly, so no activation script has to run and the PowerShell execution policy does not matter.

## macOS and Linux

```sh
cd path/to/scisim
sh start.sh
```

or by hand:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt "numba>=0.59"
.venv/bin/python -m scisim
```

## Optional parts

```
python -m pip install "numba>=0.59"                                              # compiled loops
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu     # PyTorch without GPU files
python -m pip install -e ".[dev]"                                                # tests, editable install
```

Without Numba every result is the same to round-off, but long runs take longer: a Lorenz trajectory of 100,000 steps needs about two seconds instead of a few milliseconds. The slow studies and sweeps are the parts that really profit from it.

## Check the installation

```
python -m scisim validate --quick        # over 200 comparisons with known results, one minute
python -m pytest -m "not slow"           # test suite, two minutes (needs pytest)
```

## If something goes wrong

| Message or symptom | What to do |
|---|---|
| `Python was not found` on Windows | Install Python from python.org and tick *Add python.exe to PATH*, then start again |
| `No module named scisim` | Start the command inside the folder that contains `pyproject.toml`, or install with `pip install -e .` |
| `Port 8765 is in use; choosing a free one` | Nothing: another copy is running, and the new address is printed |
| The browser does not open | Copy the printed address, for example `http://localhost:8765/`, into the browser |
| Errors after a package was updated | Go back to the versions that were tested: `.venv\Scripts\python -m pip install -r requirements-tested.txt` (macOS, Linux: `.venv/bin/python`) |
| Numba cannot be installed | Leave it out; set `SCISIM_NUMBA=0` if a broken installation causes errors |
| The first long run of a model takes a second longer | Numba compiles its loop once per session |
| 3D plots stay empty | The browser has WebGL switched off; all other views work without it |

## Where files go

Saved experiments and reports that you make in the explorer are stored in `SciSim` in your home folder. Choose another place with `python -m scisim --home D:\my-experiments` or with the environment variable `SCISIM_HOME`. To remove SciSim, delete its folder and that one.
