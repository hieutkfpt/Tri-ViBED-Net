# -*- coding: utf-8 -*-
"""
reset_admin.py — Đặt lại mật khẩu tài khoản QUẢN TRỊ khi quên (giữ nguyên mọi dữ liệu).

    python tools/reset_admin.py          (hoặc nhấp đúp RESET_ADMIN.bat)

  • Liệt kê các tài khoản quản trị trong data/fatigue_monitor.db, cho chọn một.
  • Nhập mật khẩu mới (gõ hai lần, không hiện ký tự). Bỏ trống -> sinh mật khẩu tạm,
    lần đăng nhập sau app buộc đổi.
  • Đồng thời mở khoá tài khoản (nếu đang bị khoá do sai 5 lần hoặc bị vô hiệu hoá).
  • Ghi một dòng vào Nhật ký truy cập. Không xoá hay thay đổi số liệu nào khác.
Chỉ dùng thư viện chuẩn của Python. Nên đóng app trước khi chạy.
"""
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "fatigue_monitor.db"


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def main() -> int:
    if not DB_PATH.exists():
        print(f"Chưa có cơ sở dữ liệu: {DB_PATH}")
        print("Mở app bình thường: lần đầu app sẽ hỏi tạo tài khoản quản trị.")
        return 1

    from app.data.auth import hash_password, password_problem, temp_password
    from app.data.store import Store

    st = Store(DB_PATH)
    admins = st.users(role="admin")
    if not admins:
        print("Chưa có tài khoản quản trị nào — mở app, app sẽ hỏi tạo tài khoản quản trị.")
        return 1

    print("Các tài khoản quản trị:")
    for i, u in enumerate(admins, 1):
        state = "đang hoạt động" if u["active"] else "ĐÃ BỊ KHOÁ"
        print(f"  {i}. {u['username']:<20} {u['full_name']}  ({state})")
    if len(admins) == 1:
        u = admins[0]
    else:
        s = ask(f"Chọn số thứ tự (1–{len(admins)}): ")
        if not s.isdigit() or not 1 <= int(s) <= len(admins):
            print("Lựa chọn không hợp lệ — không thay đổi gì.")
            return 1
        u = admins[int(s) - 1]

    print(f"\nĐặt lại mật khẩu cho: {u['username']}")
    print("Gõ mật khẩu mới (ký tự không hiện ra khi gõ). Bỏ trống + Enter = sinh mật khẩu tạm.")
    while True:
        pw = getpass.getpass("Mật khẩu mới: ")
        if not pw:
            pw, temp = temp_password(), True
            break
        p = password_problem(pw)
        if p:
            print(p)
            continue
        if getpass.getpass("Gõ lại mật khẩu mới: ") != pw:
            print("Hai lần gõ không khớp, thử lại.")
            continue
        temp = False
        break

    st.set_password(u["id"], hash_password(pw), must_change=temp)
    st.update_user(u["id"], active=1, failed_count=0, locked_until=None)
    st.audit(None, "đặt lại mật khẩu quản trị (RESET_ADMIN)", st.user(u["id"]),
             "chạy công cụ trên máy")
    st.close()

    print("\nXONG. Đăng nhập bằng:")
    print(f"   Tên đăng nhập: {u['username']}")
    if temp:
        print(f"   Mật khẩu tạm : {pw}")
        print("   (app sẽ yêu cầu đổi mật khẩu ngay sau khi đăng nhập)")
    else:
        print("   Mật khẩu     : mật khẩu vừa nhập")
    return 0


if __name__ == "__main__":
    sys.exit(main())
