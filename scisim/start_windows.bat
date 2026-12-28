@echo off
rem Double-click to install (first time only) and start SciSim.
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist ".venv\installed.txt" goto run

echo Setting up SciSim. This needs an internet connection once and takes a few minutes.
if exist "%PY%" goto packages
py -3.12 -m venv .venv 2>nul
if not exist "%PY%" py -3.11 -m venv .venv 2>nul
if not exist "%PY%" py -3 -m venv .venv 2>nul
if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto nopython

:packages
"%PY%" -c "import sys; sys.exit(sys.version_info < (3, 11))"
if errorlevel 1 goto nopython
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
rem Numba is optional. SciSim works without it, only slower.
"%PY%" -m pip install "numba>=0.59"
if errorlevel 1 echo Numba could not be installed. SciSim runs without it, only slower.
echo ready> ".venv\installed.txt"

:run
"%PY%" -m scisim %*
if errorlevel 1 pause
exit /b

:nopython
if exist .venv rmdir /s /q .venv
echo.
echo Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH". Then start this file again.
pause
exit /b 1

:failed
echo.
echo The installation did not finish. Read the messages above, then start this file again.
echo If that does not help, delete the folder .venv first.
pause
exit /b 1
