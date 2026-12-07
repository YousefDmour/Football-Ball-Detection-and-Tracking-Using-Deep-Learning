@echo off
cd /d "%~dp0"
if "%~1"=="" (
  ".venv\Scripts\python.exe" -B project.py demo --video samples\192.mp4 --frames 300
) else (
  ".venv\Scripts\python.exe" -B project.py demo --video "%~f1"
)
if errorlevel 1 (echo Processing failed. See the message above.) else (echo Open the latest folder inside runs for tracking.webm and tracks.csv.)
pause
