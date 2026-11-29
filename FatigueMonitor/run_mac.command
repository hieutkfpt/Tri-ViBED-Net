#!/bin/bash
# ViBED-Net Fatigue Monitor — CHẠY APP trên macOS (sau khi đã chạy setup_mac.command)
cd "$(dirname "$0")" || exit 1
VPY="$(pwd)/.venv-mac/bin/python"
if [ ! -x "$VPY" ]; then
  echo "Chưa cài đặt — đang chạy setup_mac.command trước…"
  bash ./setup_mac.command || exit 1
fi
export PYTHONIOENCODING=utf-8
export GLOG_minloglevel=2
"$VPY" run.py "$@"
RC=$?
if [ $RC -ne 0 ]; then
  echo
  echo "App dừng với mã $RC — chi tiết trong logs/crash.log"
  read -r -p "Nhấn Enter để đóng…" _
fi
exit $RC
