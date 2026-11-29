@echo off
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" ocr_smart.py
) else (
    python ocr_smart.py
)
pause
