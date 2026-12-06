@echo off
rem Starts the dashboard for the three public datasets and opens each one in the browser.
rem OULAD on port 8020, KU Leuven on 8021, SED on 8022. Close a dashboard by closing its window.
rem Needs Python 3.11+ with the packages from requirements-lock.txt.

cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

echo Starting the three dashboards...
start "OULAD dashboard - port 8020" cmd /k python -m studentpred serve --settings config\settings_oulad.json --port 8020
start "KU Leuven dashboard - port 8021" cmd /k python -m studentpred serve --settings config\settings_kuleuven.json --port 8021
start "SED dashboard - port 8022" cmd /k python -m studentpred serve --settings config\settings_sed.json --port 8022

call :open 8020 OULAD
call :open 8021 "KU Leuven"
call :open 8022 SED
echo.
echo All three dashboards are open:
echo   OULAD      http://localhost:8020
echo   KU Leuven  http://localhost:8021
echo   SED        http://localhost:8022
echo.
echo You can close this window. The dashboards keep running in their own windows.
pause
exit /b

:open
set /a tries=0
:wait
curl -s -o nul http://localhost:%1/api/status && goto ready
set /a tries+=1
if %tries% geq 45 (
  echo %~2 did not start on port %1. Check its window for the error.
  exit /b
)
timeout /t 2 /nobreak >nul
goto wait
:ready
echo %~2 is ready.
start "" http://localhost:%1
exit /b
