@echo off
REM ---------------------------------------------------------------
REM  Leafora backend - one click start
REM  Double-click this file to start the server on port 8000.
REM  Keep the window open while you use Leafora.
REM ---------------------------------------------------------------

cd /d "%~dp0backend"

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] The virtual environment .venv was not found.
    echo Expected it at: %~dp0.venv\Scripts\python.exe
    echo Fix it by running this once in the project folder:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    echo.
    pause
    exit /b 1
)

echo ==========================================
echo   Leafora backend starting on port 8000
echo   Browser:  http://localhost:8000/readings
echo   Stop it with Ctrl+C, or just close this window.
echo ==========================================
echo.

"%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000

echo.
echo ==========================================
echo   The server has stopped.
echo   If there is an error above, read it.
echo ==========================================
pause
