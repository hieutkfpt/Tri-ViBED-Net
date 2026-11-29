@echo off
REM ViBED-Net Fatigue Monitor - chay app tren Windows.
REM Tu tim ban Python CO DU thu vien cua app (uu tien 3.10), vi ban mac dinh cua may
REM (vd. 3.15) co the chua cai requirements.txt.
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set GLOG_minloglevel=2
set "CHECK=import numpy, cv2, mediapipe, PySide6"
set "PY="

for %%C in ("py -3.10" "py -3.11" "py -3.12" "python") do (
  if not defined PY (
    %%~C -c "!CHECK!" >nul 2>&1 && set "PY=%%~C"
  )
)
if not defined PY (
  if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" -c "!CHECK!" >nul 2>&1 && set "PY="%LOCALAPPDATA%\Programs\Python\Python310\python.exe""
  )
)
if not defined PY (
  echo Khong tim thay ban Python nao co du numpy + opencv + mediapipe + PySide6.
  echo Cai thu vien cho Python 3.10:  py -3.10 -m pip install -r requirements.txt
  pause
  exit /b 1
)

!PY! run.py %*
if errorlevel 1 (
  echo.
  echo App dung voi loi - xem logs\crash.log
  pause
)
