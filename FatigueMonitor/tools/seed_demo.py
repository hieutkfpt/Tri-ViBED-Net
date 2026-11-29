# -*- coding: utf-8 -*-
"""
seed_demo.py — Tạo lại / xoá DỮ LIỆU MẪU cho trang quản trị (không cần mở giao diện).

    python tools/seed_demo.py              # 30 nhân viên hư cấu × 60 ngày gần nhất
    python tools/seed_demo.py --days 30
    python tools/seed_demo.py --delete     # xoá toàn bộ tài khoản + số liệu mẫu

Mỗi lần tạo sẽ XOÁ dữ liệu mẫu cũ rồi sinh lại; dữ liệu của nhân viên thật giữ nguyên.
Tài khoản mẫu: nv01 … nv30, mật khẩu demo1234. (Cũng làm được trong app:
Quản trị > Tài khoản & cấu hình.) Nên đóng app trước khi chạy.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data import demo_seed  # noqa: E402
from app.data.store import Store  # noqa: E402

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "fatigue_monitor.db"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=demo_seed.DEFAULT_DAYS)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    st = Store(DB_PATH)
    if a.delete:
        st.delete_demo()
        st.audit(None, "xoá dữ liệu mẫu", None, "tools/seed_demo.py")
        print("Đã xoá dữ liệu mẫu.")
        return 0
    print(f"CSDL: {DB_PATH}")
    print(f"Đang tạo {len(demo_seed.PEOPLE)} nhân viên × {a.days} ngày … (khoảng 10–30 giây)")
    t = time.time()
    res = demo_seed.seed(st, a.days)
    st.audit(None, "tạo lại dữ liệu mẫu", None,
             f"{res['users']} người · {res['minutes']} phút (tools/seed_demo.py)")
    st.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    st.close()
    print(f"Xong sau {time.time() - t:.0f} s: {res['users']} nhân viên, {res['minutes']:,} phút, "
          f"{res['events']} sự kiện.")
    print(f"Đăng nhập thử: nv01 … nv{len(demo_seed.PEOPLE):02d} / {demo_seed.DEMO_PASSWORD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
