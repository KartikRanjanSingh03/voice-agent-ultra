@echo off
REM Voice Agent Pro - Startup Script
echo.
echo ============================================================
echo   Voice Agent Pro - Starting Services
echo ============================================================
echo.

REM Start Backend on port 8000
echo Starting Backend on port 8000...
start "Voice Agent Backend" cmd /k "C:\Python313\python.exe -m uvicorn backend.main:app --reload --reload-dir backend --reload-exclude backend\output\* --reload-exclude backend\history\* --port 8000"

REM Wait a few seconds for backend to start
timeout /t 4 /nobreak

REM Start Frontend on port 8501
echo Starting Frontend on port 8501...
start "Voice Agent Frontend" cmd /k "C:\Python313\python.exe -m streamlit run frontend\ui.py"

echo.
echo ============================================================
echo All services started!
echo.
echo Access the app at: http://localhost:8501
echo API at: http://localhost:8000
echo API Docs at: http://localhost:8000/docs
echo ============================================================
echo.
