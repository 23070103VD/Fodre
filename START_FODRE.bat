@echo off
chcp 65001 >nul
title Fodre - AI Food Recognition Launcher
cd /d "%~dp0"

echo ============================================================
echo   FODRE - AI Food Recognition ^& Culinary Assistant
echo   ETH Zurich Food-101 ^| Red - White - Yellow Edition
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python tren may nay!
    echo Vui long tai va cai Python 3.12 tai: https://www.python.org/downloads/
    echo (Nho tick chon "Add python.exe to PATH" khi cai dat^)
    pause
    exit /b 1
)

if not exist ".venv\Scripts\streamlit.exe" (
    echo [1/2] Dang tao moi truong ao va cai dat thu vien lan dau (mat khoang 2-4 phut^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong the tao virtual environment.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [LOI] Cai dat thu vien that bai. Kiem tra ket noi mang roi thu lai.
        pause
        exit /b 1
    )
) else (
    echo [1/2] Moi truong .venv da san sang!
)

echo.
echo [2/2] Dang khoi dong Fodre tai http://localhost:8501 ...
echo (Giu cua so nay mo khi dang xem ung dung; bam Ctrl+C de tat^)
echo.
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause
