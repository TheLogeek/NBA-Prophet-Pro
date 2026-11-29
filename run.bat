@echo off
echo ============================================
echo  NBA Prophet Pro - Local Launcher
echo ============================================
echo.

py --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.11+ not found. Install from python.org.
    pause
    exit /b 1
)

if not exist nba_prophet (
    echo ERROR: nba_prophet package not found. Run this from the project folder.
    pause
    exit /b 1
)

echo Checking dependencies...
py -m pip install -r requirements.txt --quiet --disable-pip-version-check

if not exist cache mkdir cache
if not exist models mkdir models
if not exist logs mkdir logs

echo.
echo Starting app at http://localhost:8501
echo Press Ctrl+C to stop.
echo.
py -m streamlit run main.py --server.headless false --server.port 8501 --browser.gatherUsageStats false

pause
