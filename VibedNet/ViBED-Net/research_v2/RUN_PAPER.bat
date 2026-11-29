@echo off
REM Runs every experiment reported in the paper (about 40-50 hours on one RTX 4060).
REM Can be closed and started again: finished stages are skipped.
REM Logs: research_v2\_stages_paper\   Results: research_v2\runs\
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set "CHECK=import numpy, sklearn, torch, cv2, mediapipe"
set "PY="
for %%C in ("py -3.10" "py -3.11" "python") do (
  if not defined PY (
    %%~C -c "!CHECK!" >nul 2>&1 && set "PY=%%~C"
  )
)
if not defined PY (
  echo No Python with numpy, scikit-learn, torch, opencv and mediapipe was found.
  echo Install the research environment:  py -3.10 -m pip install -r ..\..\..\requirements-research.txt
  pause
  exit /b 1
)
!PY! run_paper.py %*
echo.
pause
