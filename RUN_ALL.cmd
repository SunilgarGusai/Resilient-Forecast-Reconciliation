@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
"%PY%" -u run.py
if errorlevel 1 exit /b 1
"%PY%" -u verify_distance.py
if errorlevel 1 exit /b 1
"%PY%" -u household.py
if errorlevel 1 exit /b 1
"%PY%" -u matched_failures.py
if errorlevel 1 exit /b 1
"%PY%" -u design_frontier.py
if errorlevel 1 exit /b 1
"%PY%" -u full_frontier.py
if errorlevel 1 exit /b 1
"%PY%" -u exact_frontier.py
if errorlevel 1 exit /b 1
"%PY%" -u optimized_forecasts.py
if errorlevel 1 exit /b 1
"%PY%" -u make_figures.py
if errorlevel 1 exit /b 1
"%PY%" -u paired_uncertainty.py
if errorlevel 1 exit /b 1
echo Reproduction completed.
