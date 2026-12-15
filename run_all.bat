
@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo Research Project - Reproducibility
echo Zhanel Serikova and Eldos Karabai
echo ========================================

echo [1/10] Creating Python environment...
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto error
)

set "PY=.venv\Scripts\python.exe"
set "MPLBACKEND=Agg"

echo [2/10] Installing dependencies...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo [3/10] Preparing dataset...
"%PY%" -m src.convert_raw
if errorlevel 1 goto error

echo [4/10] Processing data...
"%PY%" -m src.process_data
if errorlevel 1 goto error

echo [5/10] Comparing baseline models...
"%PY%" -m src.baselines
if errorlevel 1 goto error

echo [6/10] Running robustness analysis...
"%PY%" -m src.robustness
if errorlevel 1 goto error

echo [7/10] Generating research figures...
"%PY%" -m src.visualize
if errorlevel 1 goto error

if not exist paper\figures mkdir paper\figures
copy /Y reports\figures\*.pdf paper\figures\
if errorlevel 1 goto error

echo [8/10] Generating presentation figures...
"%PY%" -m src.slide_figures
if errorlevel 1 goto error

echo [9/10] Verifying paper results...
"%PY%" -m src.check_numbers
if errorlevel 1 goto error

echo [10/10] Running automated tests...
"%PY%" -m unittest discover -s tests -v
if errorlevel 1 goto error

echo ========================================
echo SUCCESS: All checks completed.
echo ========================================
pause
exit /b 0

:error
echo ========================================
echo ERROR: Reproducibility check failed.
echo Please review the output above.
echo ========================================
pause
exit /b 1
