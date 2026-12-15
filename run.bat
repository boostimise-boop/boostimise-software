@echo off
rem Boostimise Enhancer - the AI Photo Enhancer, on this PC's own graphics card.
rem The first run sets up a private Python environment (.venv) with everything it needs.
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo First run: setting up, this takes a few minutes ...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo Could not create a Python environment. Install Python 3.10+ from python.org and try again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
)

rem Install or complete the packages when one is missing (also after requirements.txt changes).
".venv\Scripts\python.exe" packaging\setup_env.py --check >nul
if errorlevel 1 (
    echo Installing the required packages ...
    ".venv\Scripts\python.exe" packaging\setup_env.py || (pause & exit /b 1)
)

start "" ".venv\Scripts\pythonw.exe" "%~dp0app.py"
