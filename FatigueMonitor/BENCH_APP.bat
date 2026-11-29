@echo off
REM Do hieu nang FatigueMonitor tren may nay (cho bai bao). Khong ghi vao du lieu cua app.
REM Ket qua: logs\bench_<thoi diem>.json  (~8 phut)
REM Tu tim ban Python CO DU thu vien cua app (numpy, opencv, mediapipe, PySide6).
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set GLOG_minloglevel=2
set "CHECK=import numpy, cv2, mediapipe, PySide6"
set "PY="

for %%C in ("py -3.10" "py -3.11" "py -3.12" "python" "py") do (
  if not defined PY (
    %%~C -c "!CHECK!" >nul 2>&1 && set "PY=%%~C"
  )
)
for %%P in ("%LOCALAPPDATA%\Programs\Python\Python310\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "C:\Python310\python.exe" "C:\Program Files\Python310\python.exe" "%~dp0..\.venv\Scripts\python.exe" "%~dp0.venv\Scripts\python.exe") do (
  if not defined PY (
    if exist "%%~P" (
      "%%~P" -c "!CHECK!" >nul 2>&1 && set "PY="%%~P""
    )
  )
)

if not defined PY (
  echo Khong tim thay ban Python nao co du numpy + opencv + mediapipe + PySide6.
  echo Hay mo cua so lenh o thu muc nay va chay bang dung lenh van dung de mo app, vi du:
  echo     ^<duong dan python cua app^> tools\bench_pipeline.py
  echo Hoac cai thu vien:  python -m pip install -r requirements.txt
  pause
  exit /b 1
)

echo Dung Python: !PY!
!PY! -c "import sys; print(sys.executable, sys.version.split()[0])"
!PY! tools\bench_pipeline.py %*
echo.
echo Xong. Ket qua nam trong logs\bench_*.json moi nhat.
pause
