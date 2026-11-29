# -*- coding: utf-8 -*-
"""
main.py — Điểm khởi động ứng dụng.
===================================
Trách nhiệm: dựng `QApplication`, nạp cấu hình, kiểm tra sớm các phụ thuộc, mở cửa sổ.

Bản 2026-10 KHÔNG cần torch / torchvision / scikit-learn: mô hình là mảng numpy xuất từ
research_v2 (models/*.npz). Chạy giống nhau trên Windows và macOS (Apple Silicon / Intel).

VÌ SAO KIỂM TRA PHỤ THUỘC NGAY TỪ ĐẦU: nếu thiếu `mediapipe` hay `PySide6`, lỗi sẽ chỉ
nổ ra khi người dùng bấm BẮT ĐẦU — nghĩa là giữa buổi demo. Kiểm tra trước và báo một
hộp thoại rõ ràng kèm câu lệnh cài đặt thì tệ nhất cũng chỉ mất 30 giây.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

# Bớt log rác của TensorFlow Lite (MediaPipe dùng bên dưới) — nó in hàng chục dòng
# cảnh báo XNNPACK mỗi lần khởi tạo, che mất log thật của mình.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from .config import CONFIG_PATH, DB_PATH, IS_MAC, LOG_DIR, MODELS_DIR, AppConfig
from .ui.main_window import MainWindow
from .ui.theme import PALETTE


# ⚠️ NẠP ĐÚNG THỨ SẼ DÙNG, KHÔNG PHẢI CHỈ TÊN GÓI.
#
# Bài học từ một lỗi thật: `import mediapipe` THÀNH CÔNG ngay cả khi gói con
# `mediapipe.python.solutions` gãy (thường do xung đột protobuf). Kiểm tra bằng
# `__import__("mediapipe")` sẽ báo "đủ thư viện", app mở bình thường, rồi mới chết
# giữa chừng ở `mp.solutions.face_mesh.FaceMesh(...)` — đúng lúc người dùng bấm BẮT ĐẦU.
#
# Vì vậy mỗi mục dưới đây nạp MODULE CỤ THỂ mà code thật sự gọi tới.
REQUIRED = [
    ("cv2", "opencv-python", "Đọc webcam và xử lý ảnh"),
    ("numpy", "numpy", "Tính toán mảng"),
    ("mediapipe.python.solutions.face_mesh", "mediapipe", "Face Mesh + Iris"),
    ("pyqtgraph", "pyqtgraph", "Biểu đồ thời gian thực"),
]

# Gợi ý sửa riêng cho từng gói hay hỏng, hiện luôn trong hộp thoại để người dùng
# không phải đi tìm.
FIX_HINTS = {
    "mediapipe": (
        'python -m pip install --force-reinstall --no-cache-dir '
        'mediapipe "protobuf>=4.25.3" "numpy<2"'
    ),
    "numpy": 'python -m pip install "numpy<2"  (MediaPipe 0.10.21 cần numpy 1.x)',
}


def check_dependencies() -> list:
    """Trả [(gói, mục đích, lỗi thật)] cho từng phụ thuộc không nạp được."""
    import importlib

    missing = []
    for module, package, purpose in REQUIRED:
        try:
            importlib.import_module(module)
        except Exception as exc:
            missing.append((package, purpose, f"{type(exc).__name__}: {exc}"))
    return missing


def _make_icon() -> QIcon:
    """Biểu tượng đơn giản vẽ tại chỗ — tránh phải kèm file ảnh."""
    from PySide6.QtGui import QColor, QPainter
    pm = QPixmap(64, 64)
    pm.fill(QColor(PALETTE["bg"]))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QColor(PALETTE["accent"]))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(8, 18, 48, 28)
    p.setBrush(QColor(PALETTE["accent"]))
    p.drawEllipse(24, 24, 16, 16)
    p.end()
    return QIcon(pm)


def _mac_camera_permission() -> None:
    """
    macOS: OpenCV chỉ XIN ĐƯỢC quyền Camera khi mở camera trên LUỒNG CHÍNH. App dò và mở
    camera ở luồng nền (QThread) -> lần chạy đầu tiên OpenCV báo
        "can not spin main run loop from other thread ..."
    và không thấy camera nào. Mở thử một lần ở luồng chính, trước khi dựng Qt, để macOS
    hiện hộp thoại cấp quyền cho Terminal. Đã có quyền thì lần sau bỏ qua (tệp đánh dấu).
    """
    from .config import PROFILES_DIR
    marker = PROFILES_DIR / ".mac_camera_ok"
    if marker.exists():
        return
    try:
        import cv2
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            PROFILES_DIR.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok", encoding="utf-8")
        else:
            print("[macOS] Chưa mở được camera — nếu vừa có hộp thoại xin quyền, hãy bấm "
                  "Cho phép rồi chạy lại app. Hoặc: Cài đặt hệ thống > Quyền riêng tư & "
                  "Bảo mật > Camera > bật cho Terminal.", file=sys.stderr)
    except Exception as exc:
        print(f"[macOS] kiểm tra quyền camera lỗi: {exc}", file=sys.stderr)


def run() -> int:
    if IS_MAC:
        _mac_camera_permission()

    # DPI cao: Qt6 đã tự xử lý phần lớn, dòng này giữ ảnh và icon nét trên màn 4K.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)
    app.setApplicationName("ViBED-Net Fatigue Monitor")
    app.setOrganizationName("ViBED-Net")
    app.setWindowIcon(_make_icon())

    # macOS tính cỡ chữ theo 72 dpi -> 9pt trông bé tí; dùng phông hệ thống 13pt.
    font = QFont(".AppleSystemUIFont", 13) if IS_MAC else QFont("Segoe UI", 9)
    app.setFont(font)

    missing = check_dependencies()
    if missing:
        blocks = []
        for pkg, why, err in missing:
            b = f"  • {pkg}  —  {why}\n      {err}"
            if pkg in FIX_HINTS:
                b += f"\n      Sửa: {FIX_HINTS[pkg]}"
            blocks.append(b)
        QMessageBox.critical(
            None, "Thiếu thư viện hoặc thư viện hỏng",
            "Các gói sau không nạp được trong môi trường Python hiện tại:\n\n"
            + "\n\n".join(blocks)
            + ("\n\nCài lại toàn bộ:\n    ./setup_mac.command\n\n" if IS_MAC else
               "\n\nCài lại toàn bộ:\n    pip install -r requirements.txt\n\n")
            + f"Python đang dùng:\n    {sys.executable}")
        return 1

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    config = AppConfig.load(CONFIG_PATH)

    # Cảnh báo sớm nếu chưa có mô hình xuất từ research_v2 — app vẫn chạy (chỉ số sinh lý,
    # điểm tập trung, chống giả mạo) nhưng hai đầu mô hình sẽ trống.
    if not (MODELS_DIR / "manifest.json").exists():
        QMessageBox.warning(
            None, "Chưa có mô hình",
            f"Không thấy {MODELS_DIR / 'manifest.json'}.\n\n"
            "Trên máy Windows có dữ liệu nghiên cứu, chạy:\n"
            "    VibedNet\\ViBED-Net\\research_v2\\EXPORT_APP_MODELS.bat\n"
            "rồi copy cả thư mục FatigueMonitor (gồm models/) sang máy này.\n\n"
            "Ứng dụng vẫn mở được: chỉ số sinh lý, điểm tập trung và chống giả mạo vẫn hoạt động.")

    # --- ĐĂNG NHẬP (bản 2026-11): nhân viên -> màn hình giám sát; quản trị -> trang quản lý.
    # Chạy `python run.py --no-login` để mở thẳng màn hình giám sát như bản cũ (không lưu CSDL).
    if "--no-login" in sys.argv:
        window = MainWindow(config)
        window.show()
        return app.exec()
    controller = AppController(app, config)
    if not controller.start():
        return 0
    return app.exec()


class AppController:
    """
    Điều phối cửa sổ: Đăng nhập -> (đổi mật khẩu) -> (đồng ý dữ liệu) -> cửa sổ theo vai trò
    -> Đăng xuất -> quay lại Đăng nhập. Đóng hẳn cửa sổ (nút X) = thoát ứng dụng.
    """

    def __init__(self, app: QApplication, config: AppConfig):
        from .data.auth import Auth
        from .data.store import Store
        self.app = app
        self.config = config
        self.store = Store(DB_PATH)
        self.auth = Auth(self.store)
        self.window = None
        try:
            self.store.purge_old()
            self.store.close_stale_sessions()
        except Exception:
            pass

    def start(self) -> bool:
        from .ui.login import FirstRunDialog
        if self.auth.needs_first_admin():
            if FirstRunDialog(self.auth).exec() != QDialog.DialogCode.Accepted:
                return False
        return self.show_login()

    def show_login(self, message: str = "") -> bool:
        from .ui.login import ChangePasswordDialog, ConsentDialog, LoginDialog
        self.app.setQuitOnLastWindowClosed(False)
        self._logging_out = True            # đang ở màn hình đăng nhập — chưa có cửa sổ chính
        while True:
            dlg = LoginDialog(self.auth, message)
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.user is None:
                self.app.quit()
                return False
            message = ""
            user = dlg.user
            if user["must_change_pw"]:
                if ChangePasswordDialog(self.auth, user, forced=True).exec() \
                        != QDialog.DialogCode.Accepted:
                    message = "Cần đổi mật khẩu tạm trước khi dùng ứng dụng."
                    continue
                user = self.store.user(int(user["id"]))
            if user["role"] == "employee" and not user["consent_at"]:
                if ConsentDialog(user).exec() != QDialog.DialogCode.Accepted:
                    message = "Bạn chưa đồng ý thông báo dữ liệu — chưa thể bật giám sát."
                    continue
                self.store.update_user(int(user["id"]), consent_at=time.time())
                user = self.store.user(int(user["id"]))
            self.open_window(user)
            return True

    def open_window(self, user) -> None:
        if user["role"] == "admin":
            from .ui.admin.admin_window import AdminWindow
            w = AdminWindow(self.store, self.auth, user)
            w.logout_requested.connect(self._after_logout)
        else:
            w = MainWindow(self.config, user=user, store=self.store)
            w.logout_requested.connect(lambda: self._after_logout(""))
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        w.destroyed.connect(self._on_window_destroyed)
        self.window = w
        self._logging_out = False
        w.show()

    # Ứng dụng KHÔNG tự thoát khi cửa sổ cuối đóng (setQuitOnLastWindowClosed(False)):
    # đăng xuất -> quay lại màn hình đăng nhập; đóng bằng nút X -> thoát hẳn.
    def _after_logout(self, message: str) -> None:
        self._logging_out = True
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self.show_login(message))

    def _on_window_destroyed(self, *_):
        self.window = None
        if not getattr(self, "_logging_out", False):
            self.store.close()
            self.app.quit()


def main() -> int:
    try:
        return run()
    except Exception:
        tb = traceback.format_exc()
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "crash.log", "a", encoding="utf-8") as f:
                f.write(tb + "\n" + "=" * 70 + "\n")
        except Exception:
            pass
        print(tb, file=sys.stderr)
        try:
            QMessageBox.critical(None, "Lỗi nghiêm trọng",
                                 tb[-1800:] + f"\n\nĐã ghi vào {LOG_DIR / 'crash.log'}")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
