# -*- coding: utf-8 -*-
"""
camera_scan.py — Dò tìm các camera đang cắm vào máy.
=====================================================
OpenCV không có API liệt kê thiết bị. Cách duy nhất khả dụng là THỬ MỞ từng chỉ số
0, 1, 2… và xem có đọc được khung hình không.

Việc này CHẬM (mỗi chỉ số hỏng mất 0.3-2 giây tuỳ backend) nên bắt buộc phải chạy ở
luồng nền — gọi thẳng trong luồng UI là giao diện đứng hình cả chục giây, người dùng
tưởng app treo.

Mẹo nhận dạng: đọc được độ phân giải thật cho phép đoán loại camera —
webcam laptop thường 640x480 hoặc 1280x720, webcam rời 2K cho 2560x1440.
"""
from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import List

import cv2
from PySide6.QtCore import QThread, Signal


@dataclass
class CameraInfo:
    index: int
    width: int
    height: int
    fps: float
    backend: str

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def guess(self) -> str:
        """Đoán tên thân thiện dựa trên độ phân giải tối đa mở được."""
        if self.width >= 2560:
            return "Webcam 2K/4K rời"
        if self.width >= 1920:
            return "Webcam Full HD"
        if self.width >= 1280:
            return "Webcam HD"
        return "Camera tích hợp"

    @property
    def display_name(self) -> str:
        return f"Camera {self.index} · {self.guess} · {self.resolution}"


def _backend_flag() -> tuple:
    system = platform.system()
    if system == "Windows":
        return (cv2.CAP_DSHOW, "DSHOW")
    if system == "Darwin":
        # MacBook: 0 = camera FaceTime tích hợp; iPhone (Continuity Camera) / webcam rời
        # thường là 1, 2. Thứ tự do macOS quyết định, có thể đổi sau khi cắm/rút.
        return (cv2.CAP_AVFOUNDATION, "AVFOUNDATION")
    return (cv2.CAP_ANY, "ANY")


def probe_camera(index: int, want_w: int = 4096, want_h: int = 2160) -> CameraInfo | None:
    """
    Thử mở một chỉ số camera. Yêu cầu độ phân giải rất lớn rồi đọc lại giá trị thật:
    driver sẽ tự kẹp xuống mức CAO NHẤT mà thiết bị hỗ trợ — đó chính là thứ ta cần biết.
    """
    flag, name = _backend_flag()
    cap = cv2.VideoCapture(index, flag)
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return CameraInfo(index=index, width=int(w), height=int(h), fps=fps, backend=name)
    except Exception:
        return None
    finally:
        cap.release()


class CameraScanner(QThread):
    """
    Signals
    -------
    found(object)   : CameraInfo, phát ngay khi tìm thấy (giao diện điền dần, không phải chờ hết)
    finished_scan(object) : list[CameraInfo]
    progress(int, int)    : (chỉ số đang thử, tổng số)
    """

    found = Signal(object)
    finished_scan = Signal(object)
    progress = Signal(int, int)

    def __init__(self, max_index: int = 6, parent=None):
        super().__init__(parent)
        self.max_index = max_index
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        results: List[CameraInfo] = []
        total = self.max_index + 1
        for i in range(total):
            if self._stop:
                break
            self.progress.emit(i, total)
            info = probe_camera(i)
            if info is not None:
                results.append(info)
                self.found.emit(info)
        self.finished_scan.emit(results)


# Các độ phân giải chào mời trên giao diện. Nếu camera không hỗ trợ, driver sẽ tự
# chọn mức gần nhất — OpenCV không báo lỗi, nên app luôn đọc lại giá trị THẬT sau khi mở.
COMMON_RESOLUTIONS = [
    (640, 480, "480p · nhanh nhất"),
    (1280, 720, "720p · cân bằng"),
    (1920, 1080, "1080p · nét"),
    (2560, 1440, "2K · webcam rời"),
    (3840, 2160, "4K · nếu hỗ trợ"),
]
