# -*- coding: utf-8 -*-
"""
auth.py — Đăng nhập / mật khẩu (chỉ thư viện chuẩn).
======================================================
  • Mật khẩu lưu dạng PBKDF2-HMAC-SHA256, muối ngẫu nhiên 16 byte, 240 000 vòng.
    Không bao giờ lưu hay ghi log mật khẩu gốc.
  • So sánh hằng thời gian (hmac.compare_digest).
  • Sai MAX_FAILED lần liên tiếp -> khoá LOCK_SECONDS.
  • Đặt lại mật khẩu bởi quản trị viên -> sinh mật khẩu tạm, buộc đổi ở lần đăng nhập sau.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import string
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .store import Store

PBKDF2_ITER = 240_000
MAX_FAILED = 5
LOCK_SECONDS = 300
MIN_PASSWORD_LEN = 6


def hash_password(password: str, salt: Optional[bytes] = None,
                  iterations: int = PBKDF2_ITER) -> Tuple[str, str, int]:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return dk.hex(), salt.hex(), iterations


def verify_password(password: str, pw_hash: str, salt_hex: str, iterations: int) -> bool:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex),
                             int(iterations))
    return hmac.compare_digest(dk.hex(), pw_hash)


def password_problem(password: str) -> str:
    """'' nếu đạt yêu cầu, ngược lại là lý do."""
    if len(password) < MIN_PASSWORD_LEN:
        return f"Mật khẩu cần ít nhất {MIN_PASSWORD_LEN} ký tự."
    if password.strip() != password:
        return "Mật khẩu không được bắt đầu / kết thúc bằng dấu cách."
    return ""


def temp_password(n: int = 10) -> str:
    alphabet = string.ascii_letters + string.digits
    alphabet = "".join(c for c in alphabet if c not in "0O1lI")
    return "".join(secrets.choice(alphabet) for _ in range(n))


@dataclass
class LoginResult:
    user: Optional[object] = None      # sqlite3.Row
    error: str = ""


class Auth:
    def __init__(self, store: Store):
        self.store = store

    def needs_first_admin(self) -> bool:
        return self.store.count_admins(active_only=False) == 0

    def create_user(self, username: str, full_name: str, role: str, password: str,
                    department_id=None, must_change: bool = False, consent_at=None,
                    is_demo: bool = False) -> int:
        username = username.strip()
        if not username or any(c.isspace() for c in username):
            raise ValueError("Tên đăng nhập không được để trống hoặc chứa dấu cách.")
        if self.store.user_by_name(username) is not None:
            raise ValueError(f"Tên đăng nhập '{username}' đã tồn tại.")
        if not full_name.strip():
            raise ValueError("Họ tên không được để trống.")
        p = password_problem(password)
        if p:
            raise ValueError(p)
        return self.store.create_user(username, full_name, role, hash_password(password),
                                      department_id, must_change, consent_at, is_demo)

    def login(self, username: str, password: str, now: Optional[float] = None) -> LoginResult:
        now = time.time() if now is None else now
        u = self.store.user_by_name(username)
        # Cùng một câu báo cho "sai tên" và "sai mật khẩu" — không lộ tài khoản nào tồn tại.
        generic = "Tên đăng nhập hoặc mật khẩu không đúng."
        if u is None:
            return LoginResult(error=generic)
        if not u["active"]:
            return LoginResult(error="Tài khoản đã bị khoá. Liên hệ quản trị viên.")
        if u["locked_until"] and u["locked_until"] > now:
            left = int(u["locked_until"] - now + 59) // 60
            return LoginResult(error=f"Sai mật khẩu quá {MAX_FAILED} lần — thử lại sau "
                                     f"khoảng {left} phút.")
        if not verify_password(password, u["pw_hash"], u["pw_salt"], u["pw_iter"]):
            n = int(u["failed_count"] or 0) + 1
            if n >= MAX_FAILED:
                self.store.update_user(u["id"], failed_count=0, locked_until=now + LOCK_SECONDS)
                return LoginResult(error=f"Sai mật khẩu {MAX_FAILED} lần — tài khoản bị khoá "
                                         f"{LOCK_SECONDS // 60} phút.")
            self.store.update_user(u["id"], failed_count=n)
            return LoginResult(error=generic + f" (còn {MAX_FAILED - n} lần thử)")
        self.store.update_user(u["id"], failed_count=0, locked_until=None, last_login=now)
        return LoginResult(user=self.store.user(u["id"]))

    def change_password(self, user_id: int, old: str, new: str) -> str:
        u = self.store.user(user_id)
        if u is None:
            return "Không tìm thấy tài khoản."
        if not verify_password(old, u["pw_hash"], u["pw_salt"], u["pw_iter"]):
            return "Mật khẩu hiện tại không đúng."
        if new == old:
            return "Mật khẩu mới phải khác mật khẩu hiện tại."
        p = password_problem(new)
        if p:
            return p
        self.store.set_password(user_id, hash_password(new), must_change=False)
        return ""

    def reset_password(self, user_id: int) -> str:
        """Quản trị viên đặt lại — trả mật khẩu tạm (chỉ hiện MỘT lần trên màn hình)."""
        tmp = temp_password()
        self.store.set_password(user_id, hash_password(tmp), must_change=True)
        return tmp
