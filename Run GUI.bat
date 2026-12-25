@echo off
rem Double-click this file to open the optimizer playground (gui.py).
title Optimizer playground
cd /d "%~dp0"

if not exist gui.py (
    echo gui.py was not found. If this folder is still zipped, extract it first.
    pause
    exit /b 1
)

rem Prefer a Python that already has the packages.
echo Opening the playground, this can take a few seconds...
set "CHECK=import sys, tkinter; from importlib.util import find_spec as f; sys.exit(not (f('numpy') and f('matplotlib')))"
call python -c "%CHECK%" >nul 2>nul && (start "" pythonw gui.py & exit /b 0)
call py -3 -c "%CHECK%" >nul 2>nul && (start "" pyw -3 gui.py & exit /b 0)

rem Otherwise find any Python and offer to install them.
set "PY="
call py -3 -c "import tkinter" >nul 2>nul && set "PY=py -3"
call python -c "import tkinter" >nul 2>nul && set "PY=python"
if not defined PY (
    echo Python 3 was not found. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH", then open this file again.
    pause
    exit /b 1
)

echo The GUI needs the Python packages NumPy and Matplotlib.
choice /m "Install them now"
if errorlevel 2 exit /b 1
call %PY% -m pip install numpy matplotlib
if errorlevel 1 (
    echo The installation failed. See the message above.
    pause
    exit /b 1
)
call %PY% gui.py
if errorlevel 1 pause
