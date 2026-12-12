@echo off
setlocal
cd /d "%~dp0"
title AI-Based Sensor Reliability Assessment

echo ============================================================
echo   AI-BASED SENSOR RELIABILITY ASSESSMENT
echo   Hydraulic test rig - Local development launcher
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python was not found. Install Python 3.11 or 3.12 and add it to PATH.
  pause
  exit /b 1
)
where node >nul 2>nul
if errorlevel 1 (
  echo ERROR: Node.js was not found. Install Node.js 20 or later.
  pause
  exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
  echo ERROR: npm was not found. Reinstall Node.js with npm enabled.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/5] Creating Python virtual environment...
  python -m venv .venv
  if errorlevel 1 goto :failed
)

if not exist ".venv\.dependencies_ready" (
  echo [2/5] Installing Python packages. This may take a few minutes...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto :failed
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :failed
  type nul > .venv\.dependencies_ready
) else (
  echo [2/5] Python dependencies already installed.
)

if not exist "frontend\node_modules" (
  echo [3/5] Installing frontend packages. Internet is required for first setup...
  pushd frontend
  call npm install
  if errorlevel 1 (popd & goto :failed)
  popd
) else (
  echo [3/5] Frontend packages already installed.
)

echo [4/5] Starting Flask API on http://127.0.0.1:5001 ...
start "Hydraulic AI Backend" /D "%~dp0" cmd /k ".venv\Scripts\python.exe backend\app.py"

timeout /t 5 /nobreak >nul
echo [5/5] Starting React website on http://127.0.0.1:5173 ...
start "Hydraulic AI Frontend" /D "%~dp0frontend" cmd /k "npm run dev"

timeout /t 7 /nobreak >nul
start "" "http://127.0.0.1:5173"
echo.
echo Website launch requested. Keep both terminal windows open while using the app.
echo To stop the application, close the Backend and Frontend terminal windows.
echo.
exit /b 0

:failed
echo.
echo SETUP FAILED. Read the error above. Check Python, Node.js and internet access.
pause
exit /b 1
