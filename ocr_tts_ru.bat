@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Виртуальное окружение venv не найдено.
    echo Сначала выполните: python -m venv venv
    pause
    exit /b 1
)

"venv\Scripts\python.exe" "ocr_tts_ru.py"
pause