# -*- coding: utf-8 -*-
"""
run.py — Chạy ứng dụng.

    python run.py

File này cố tình mỏng: mọi logic nằm trong `app/main.py`. Giữ điểm vào ở cấp thư mục
gốc giúp `python run.py` hoạt động mà không cần cài package hay chỉnh PYTHONPATH.
"""
import sys
from pathlib import Path

# Cho phép chạy từ bất kỳ thư mục nào (vd: nhấp đúp từ Explorer).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
