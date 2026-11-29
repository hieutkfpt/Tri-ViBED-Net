# -*- coding: utf-8 -*-
"""
check_checkpoints.py — ĐÃ THAY bằng tools/check_models.py (bản 2026-10 không dùng
checkpoint .pt / torch nữa). Giữ tên cũ để lệnh quen tay vẫn chạy.
"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.argv[0] = str(Path(__file__).with_name("check_models.py"))
    runpy.run_path(sys.argv[0], run_name="__main__")
