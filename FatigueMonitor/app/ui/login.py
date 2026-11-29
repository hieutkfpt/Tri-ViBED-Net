# -*- coding: utf-8 -*-
"""
login.py — Đăng nhập, tạo quản trị viên lần đầu, thông báo & đồng ý dữ liệu, đổi mật khẩu.
"""
from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QFrame,
                               QLabel, QLineEdit, QPushButton, QTextBrowser, QVBoxLayout)

from ..data.auth import MIN_PASSWORD_LEN, Auth, password_problem
from .theme import PALETTE, QSS

CONSENT_HTML = f"""
<h3>Thông báo về việc xử lý dữ liệu cá nhân</h3>
<p>Ứng dụng <b>ViBED-Net Fatigue Monitor</b> dùng camera của máy để ước lượng mức độ tập trung
và dấu hiệu mệt mỏi trong giờ làm việc.</p>
<p><b>Ứng dụng đo gì:</b> vị trí các điểm mốc trên khuôn mặt (mắt, miệng, tư thế đầu) được
xử lý NGAY TRÊN MÁY này để tính các chỉ số: điểm tập trung (0–100), điểm mệt mỏi, thời gian có
mặt, số lần ngáp / nhắm mắt lâu / nhìn ra ngoài.</p>
<p><b>Ứng dụng lưu gì:</b> chỉ <b>một bản ghi số mỗi phút</b> cùng thời điểm bắt đầu / kết
thúc phiên. <b>Không lưu hình ảnh, video hay đặc điểm nhận dạng khuôn mặt.</b></p>
<p><b>Ai được xem:</b> bạn (mục “Lịch sử của tôi”) và quản trị viên nhân sự. Mỗi lần quản trị
viên xem hoặc xuất dữ liệu của bạn đều được ghi nhật ký.</p>
<p><b>Lưu bao lâu:</b> tự động xoá sau thời hạn do quản trị viên cấu hình (mặc định 90 ngày).
Bạn có thể đề nghị xoá dữ liệu của mình.</p>
<p><b>Mục đích:</b> chỉ báo xu hướng để cải thiện điều kiện làm việc. Kết quả của mô hình có
sai số (khoảng 58 % đúng ở mức 1 phút với dấu hiệu buồn ngủ) nên
<b>không dùng để đánh giá hay kỷ luật cá nhân</b>.</p>
<p><b>Quyền của bạn:</b> bạn có thể tạm dừng giám sát bất kỳ lúc nào bằng nút
“Nghỉ giải lao”, hoặc đăng xuất.</p>
<p style="color:{PALETTE['text_faint']}">Căn cứ tham khảo: Luật Bảo vệ dữ liệu cá nhân số
91/2025/QH15 (hiệu lực từ 01/01/2026). Đây là bản demo nghiên cứu, không phải văn bản pháp lý.</p>
"""


def _pw_edit(placeholder: str = "") -> QLineEdit:
    e = QLineEdit()
    e.setEchoMode(QLineEdit.EchoMode.Password)
    if placeholder:
        e.setPlaceholderText(placeholder)
    return e


def _error_label() -> QLabel:
    lbl = QLabel("")
    lbl.setWordWrap(True)
    lbl.setStyleSheet(f"color: {PALETTE['danger']};")
    return lbl


class _Base(QDialog):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setStyleSheet(QSS)
        self.setModal(True)


class LoginDialog(_Base):
    """Trả `self.user` (sqlite3.Row) khi đăng nhập thành công."""

    def __init__(self, auth: Auth, message: str = "", parent=None):
        super().__init__("ViBED-Net · Đăng nhập", parent)
        self.auth = auth
        self.user = None
        self.setMinimumWidth(400)
        title = QLabel("ViBED-Net Fatigue Monitor")
        title.setObjectName("AppTitle")
        sub = QLabel("Đăng nhập — nhân viên vào màn hình giám sát, quản trị viên vào trang quản lý.")
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        self.username = QLineEdit()
        self.username.setPlaceholderText("tên đăng nhập")
        self.password = _pw_edit("mật khẩu")
        self.password.returnPressed.connect(self._try)
        self.username.returnPressed.connect(self.password.setFocus)
        self.error = _error_label()
        if message:
            self.error.setStyleSheet(f"color: {PALETTE['warn']};")
            self.error.setText(message)
        btn = QPushButton("Đăng nhập")
        btn.setObjectName("PrimaryButton")
        btn.setMinimumHeight(36)
        btn.clicked.connect(self._try)
        quit_btn = QPushButton("Thoát")
        quit_btn.setObjectName("GhostButton")
        quit_btn.clicked.connect(self.reject)
        form = QFormLayout()
        form.addRow("Tên đăng nhập", self.username)
        form.addRow("Mật khẩu", self.password)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(10)
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addSpacing(6)
        lay.addLayout(form)
        lay.addWidget(self.error)
        lay.addWidget(btn)
        lay.addWidget(quit_btn)

    def _try(self) -> None:
        res = self.auth.login(self.username.text(), self.password.text())
        if res.user is None:
            self.error.setStyleSheet(f"color: {PALETTE['danger']};")
            self.error.setText(res.error)
            self.password.selectAll()
            self.password.setFocus()
            return
        self.user = res.user
        self.accept()


class FirstRunDialog(_Base):
    """Lần chạy đầu: chưa có quản trị viên nào -> tạo tài khoản quản trị."""

    def __init__(self, auth: Auth, parent=None):
        super().__init__("ViBED-Net · Thiết lập lần đầu", parent)
        self.auth = auth
        self.user_id = None
        self.setMinimumWidth(460)
        title = QLabel("Tạo tài khoản quản trị viên")
        title.setObjectName("AppTitle")
        sub = QLabel("Ứng dụng chưa có tài khoản nào. Tài khoản quản trị dùng để vào trang quản "
                     "lý, tạo tài khoản nhân viên và xem số liệu tập trung.")
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        self.full_name = QLineEdit()
        self.username = QLineEdit("admin")
        self.pw1 = _pw_edit(f"ít nhất {MIN_PASSWORD_LEN} ký tự")
        self.pw2 = _pw_edit("nhập lại")
        self.seed = QCheckBox("Tạo dữ liệu mẫu (30 nhân viên hư cấu × 2 tháng) để trình bày")
        self.seed.setChecked(True)
        self.error = _error_label()
        form = QFormLayout()
        form.addRow("Họ tên", self.full_name)
        form.addRow("Tên đăng nhập", self.username)
        form.addRow("Mật khẩu", self.pw1)
        form.addRow("Nhập lại mật khẩu", self.pw2)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Tạo tài khoản")
        bb.accepted.connect(self._create)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(10)
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addLayout(form)
        lay.addWidget(self.seed)
        lay.addWidget(self.error)
        lay.addWidget(bb)

    def _create(self) -> None:
        if self.pw1.text() != self.pw2.text():
            self.error.setText("Hai lần nhập mật khẩu không khớp.")
            return
        try:
            self.user_id = self.auth.create_user(self.username.text(), self.full_name.text(),
                                                 "admin", self.pw1.text())
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if self.seed.isChecked():
            from ..data import demo_seed
            demo_seed.seed(self.auth.store)
        self.accept()


class ConsentDialog(_Base):
    """Nhân viên đọc thông báo và đồng ý trước khi bật giám sát lần đầu."""

    def __init__(self, user, parent=None):
        super().__init__("Thông báo xử lý dữ liệu cá nhân", parent)
        self.setMinimumSize(620, 600)
        hello = QLabel(f"Xin chào <b>{user['full_name']}</b> — vui lòng đọc trước khi bắt đầu.")
        text = QTextBrowser()
        text.setHtml(CONSENT_HTML)
        self.agree = QCheckBox("Tôi đã đọc, hiểu và đồng ý cho ứng dụng xử lý dữ liệu như trên.")
        bb = QDialogButtonBox()
        self.ok = bb.addButton("Đồng ý và tiếp tục", QDialogButtonBox.ButtonRole.AcceptRole)
        no = bb.addButton("Không đồng ý", QDialogButtonBox.ButtonRole.RejectRole)
        self.ok.setEnabled(False)
        self.agree.toggled.connect(self.ok.setEnabled)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        note = QLabel("Không đồng ý: bạn sẽ được đăng xuất và ứng dụng không bật camera.")
        note.setObjectName("Faint")
        lay = QVBoxLayout(self)
        lay.addWidget(hello)
        lay.addWidget(text, 1)
        lay.addWidget(self.agree)
        lay.addWidget(note)
        lay.addWidget(bb)


class ChangePasswordDialog(_Base):
    def __init__(self, auth: Auth, user, forced: bool = False, parent=None):
        super().__init__("Đổi mật khẩu", parent)
        self.auth = auth
        self.user = user
        self.setMinimumWidth(420)
        msg = QLabel("Bạn đang dùng mật khẩu tạm — hãy đặt mật khẩu mới để tiếp tục."
                     if forced else f"Đổi mật khẩu cho “{user['username']}”.")
        msg.setWordWrap(True)
        msg.setObjectName("Muted")
        self.old = _pw_edit()
        self.new1 = _pw_edit(f"ít nhất {MIN_PASSWORD_LEN} ký tự")
        self.new2 = _pw_edit()
        self.error = _error_label()
        form = QFormLayout()
        form.addRow("Mật khẩu hiện tại", self.old)
        form.addRow("Mật khẩu mới", self.new1)
        form.addRow("Nhập lại", self.new2)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._save)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(msg)
        lay.addLayout(form)
        lay.addWidget(self.error)
        lay.addWidget(bb)

    def _save(self) -> None:
        if self.new1.text() != self.new2.text():
            self.error.setText("Hai lần nhập mật khẩu mới không khớp.")
            return
        err = self.auth.change_password(int(self.user["id"]), self.old.text(), self.new1.text())
        if err:
            self.error.setText(err)
            return
        self.accept()
