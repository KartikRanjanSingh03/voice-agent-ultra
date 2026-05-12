#!/usr/bin/env python
"""
Startup script for Voice Agent Pro.
Starts both the FastAPI backend and Streamlit frontend.
"""

import subprocess
import sys
import time
import os

# ── Fix Windows console encoding (cp1252 can't print emojis) ──────────
if sys.platform == "win32":
    # Reconfigure stdout/stderr to UTF-8 so print() can handle emoji
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # Ensure child processes (uvicorn, streamlit) also use UTF-8
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

print("\n" + "="*60)
print("🎙️  VOICE AGENT PRO - Startup Script")
print("="*60 + "\n")

# Change to script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("📦 Checking dependencies...")
try:
    import fastapi
    import streamlit
    import langgraph
    import groq
    print("✅ All dependencies available\n")
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    sys.exit(1)

# Start backend
print("🚀 Starting FastAPI Backend on port 8000...")
backend_cmd = [
    sys.executable, "-m", "uvicorn", "backend.main:app",
    "--reload",
    # Only watch the source-code directory — output/ and history/ won't trigger reloads
    "--reload-dir", os.path.join("backend", "app"),
    "--reload-include", "*.py",
    "--port", "8000",
]
backend_process = subprocess.Popen(backend_cmd)
print(f"   Backend PID: {backend_process.pid}")

# Give backend time to start
time.sleep(3)

# Start frontend
print("\n🎨 Starting Streamlit Frontend on port 8501...")
frontend_cmd = [sys.executable, "-m", "streamlit", "run", "frontend/ui.py"]
frontend_process = subprocess.Popen(frontend_cmd)
print(f"   Frontend PID: {frontend_process.pid}")

print("\n" + "="*60)
print("✨ Voice Agent Pro is running!")
print("="*60)
print("\n📍 Access the app at: http://localhost:8501")
print("📍 Backend API at: http://localhost:8000")
print("📍 API Docs at: http://localhost:8000/docs\n")
print("Press Ctrl+C to stop both servers...\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\n\n🛑 Shutting down...")
    backend_process.terminate()
    frontend_process.terminate()
    print("✅ Servers stopped.")
    sys.exit(0)
