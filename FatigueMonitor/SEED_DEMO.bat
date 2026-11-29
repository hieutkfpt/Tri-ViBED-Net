@echo off
REM Tao lai du lieu mau cho trang quan tri: 30 nhan vien x 60 ngay.
REM Xoa du lieu mau cu truoc; du lieu nhan vien that giu nguyen. Nen dong app truoc.
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set "PY="
for %%C in ("py -3.10" "py -3.11" "py -3.12" "py -3" "python") do (
  if not defined PY (
    %%~C -c "import sqlite3" >nul 2>&1 && set "PY=%%~C"
  )
)
if not defined PY (
  if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python310\python.exe""
)
if not defined PY (
  echo Khong tim thay Python.
  pause
  exit /b 1
)
!PY! tools\seed_demo.py %*
echo.
pause
