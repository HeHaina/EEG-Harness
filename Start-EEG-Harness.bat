@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "PY_PROBE="
set "PY_LAUNCH="

if defined EEG_HARNESS_PYTHON (
    set "PY_PROBE=%EEG_HARNESS_PYTHON%"
    set "PY_LAUNCH=%EEG_HARNESS_PYTHON%"
)
if not defined PY_PROBE if exist "%ROOT%\.venv\Scripts\python.exe" (
    set "PY_PROBE=%ROOT%\.venv\Scripts\python.exe"
    if exist "%ROOT%\.venv\Scripts\pythonw.exe" (
        set "PY_LAUNCH=%ROOT%\.venv\Scripts\pythonw.exe"
    ) else (
        set "PY_LAUNCH=%PY_PROBE%"
    )
)
if not defined PY_PROBE if exist "%ROOT%\.venv\Scripts\pythonw.exe" (
    set "PY_PROBE=%ROOT%\.venv\Scripts\pythonw.exe"
    set "PY_LAUNCH=%ROOT%\.venv\Scripts\pythonw.exe"
)
if not defined PY_PROBE if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    set "PY_PROBE=%VIRTUAL_ENV%\Scripts\python.exe"
    if exist "%VIRTUAL_ENV%\Scripts\pythonw.exe" (
        set "PY_LAUNCH=%VIRTUAL_ENV%\Scripts\pythonw.exe"
    ) else (
        set "PY_LAUNCH=%PY_PROBE%"
    )
)
if not defined PY_PROBE if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    set "PY_PROBE=%CONDA_PREFIX%\python.exe"
    if exist "%CONDA_PREFIX%\pythonw.exe" (
        set "PY_LAUNCH=%CONDA_PREFIX%\pythonw.exe"
    ) else (
        set "PY_LAUNCH=%PY_PROBE%"
    )
)
rem Explorer does not inherit an activated terminal environment.
if not defined PY_PROBE if defined LOCALAPPDATA if exist "%LOCALAPPDATA%\EEG-Harness\python-path.txt" (
    set /p "PY_PROBE=" <"%LOCALAPPDATA%\EEG-Harness\python-path.txt"
)
if not defined PY_PROBE (
    where py >nul 2>nul
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
            if not defined PY_PROBE set "PY_PROBE=%%I"
        )
    )
)
if not defined PY_PROBE (
    where python >nul 2>nul
    if not errorlevel 1 (
        for /f "delims=" %%I in ('where python 2^>nul') do (
            if not defined PY_PROBE set "PY_PROBE=%%I"
        )
    )
)

if not defined PY_PROBE (
    echo [EEG-Harness] No Python interpreter found.
    echo [EEG-Harness] You can save the full path to python.exe on one line in "%LOCALAPPDATA%\EEG-Harness\python-path.txt".
    echo [EEG-Harness] Create a .venv in "%ROOT%" or set EEG_HARNESS_PYTHON to a Python 3.10+ executable.
    if not "%EEG_HARNESS_NO_PAUSE%"=="1" pause
    exit /b 1
)

if not exist "%PY_PROBE%" (
    echo [EEG-Harness] Python interpreter does not exist: "%PY_PROBE%"
    echo [EEG-Harness] Check EEG_HARNESS_PYTHON, "%LOCALAPPDATA%\EEG-Harness\python-path.txt", or recreate "%ROOT%\.venv".
    if not "%EEG_HARNESS_NO_PAUSE%"=="1" pause
    exit /b 1
)

if not defined PY_LAUNCH set "PY_LAUNCH=%PY_PROBE%"
for %%P in ("%PY_PROBE%") do (
    if /i "%%~nxP"=="pythonw.exe" (
        if exist "%%~dpPpython.exe" set "PY_PROBE=%%~dpPpython.exe"
    ) else if /i "%%~nxP"=="python.exe" (
        if exist "%%~dpPpythonw.exe" if not defined EEG_HARNESS_PYTHON set "PY_LAUNCH=%%~dpPpythonw.exe"
    )
)

set "CACHE_ROOT=%LOCALAPPDATA%\EEG-Harness\cache"
if not defined LOCALAPPDATA set "CACHE_ROOT=%TEMP%\EEG-Harness\cache"
set "NUMBA_CACHE_DIR=%CACHE_ROOT%\numba"
set "MPLCONFIGDIR=%CACHE_ROOT%\matplotlib"
if not exist "%NUMBA_CACHE_DIR%" mkdir "%NUMBA_CACHE_DIR%" >nul 2>nul
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%" >nul 2>nul
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"

if exist "%ROOT%\eeg_harness\__init__.py" (
    if defined PYTHONPATH (
        set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=%ROOT%"
    )
)

call "%PY_PROBE%" -c "import PySide6, mne, numpy, matplotlib, eeg_harness.desktop.app" >nul 2>nul
if errorlevel 1 (
    echo [EEG-Harness] Missing Python desktop dependencies in: "%PY_PROBE%"
    echo [EEG-Harness] Required packages: PySide6, mne, numpy, matplotlib, eeg_harness.desktop.app
    echo [EEG-Harness] Install in your environment with: "%PY_PROBE%" -m pip install -e "%ROOT%[desktop]"
    if not "%EEG_HARNESS_NO_PAUSE%"=="1" pause
    exit /b 1
)

if "%EEG_HARNESS_LAUNCHER_DRY_RUN%"=="1" (
    echo [EEG-Harness] DRY_RUN ok: "%PY_LAUNCH%" -m eeg_harness.desktop
    exit /b 0
)

start "" /D "%ROOT%" "%PY_LAUNCH%" -m eeg_harness.desktop %*
endlocal
