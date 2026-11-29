# -*- coding: utf-8 -*-
"""
video_view.py — Khu vực hiển thị video + biểu ngữ cảnh báo.
============================================================
Dùng `QLabel` + `setPixmap` chứ không dùng `QGraphicsView`: với luồng ảnh thuần tuý
(không cần zoom/pan/item tương tác) thì QLabel nhẹ hơn hẳn và đủ mượt ở 60 FPS.

BA CHI TIẾT KỸ THUẬT ĐÁNG CHÚ Ý:

1. `setScaledContents(False)` + tự co giãn pixmap. Để Qt tự co giãn sẽ làm MÉO tỉ lệ
   khung hình — mặt người bị kéo bè ra, nhìn rất tệ khi demo.

2. Giữ lại `_last_frame`. Khi người dùng đổi kích thước cửa sổ mà video đang dừng,
   không có khung mới nào tới, nếu không vẽ lại từ khung cuối thì màn hình sẽ trống.

3. Biểu ngữ cảnh báo là một QLabel CON được đặt tuyệt đối bằng `setGeometry` trong
   `resizeEvent`, không nằm trong layout. Nằm trong layout thì mỗi lần hiện/ẩn sẽ đẩy
   video co giãn lại — hình ảnh giật nảy đúng lúc đang cảnh báo.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from ...utils.drawing import placeholder_frame
from ...utils.qt_helpers import ndarray_to_qpixmap, scaled_pixmap


class VideoView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._last_frame: Optional[np.ndarray] = None
        self._alert = False

        self.canvas = QLabel(self)
        self.canvas.setObjectName("VideoCanvas")
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumSize(480, 320)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.banner = QLabel("", self)
        self.banner.setObjectName("AlertBanner")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.hide()
        self.banner.raise_()

        # Thông báo trung tính (không phải cảnh báo): dùng cho hiệu chỉnh mắt.
        # Tách riêng khỏi `banner` vì luồng suy luận gọi set_alert(False) mỗi 0.1 s —
        # dùng chung một nhãn thì thông báo sẽ bị xoá ngay lập tức.
        self.notice = QLabel("", self)
        self.notice.setObjectName("NoticeBanner")
        self.notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.notice.setWordWrap(True)
        self.notice.hide()

        # Cảnh báo GIẢ MẠO (liveness) — nhãn riêng thứ ba, vì nó tồn tại độc lập với cảnh
        # báo mệt mỏi (đỏ, nhấp nháy) và với thông báo hiệu chỉnh (xanh).
        self.spoof = QLabel("", self)
        self.spoof.setObjectName("SpoofBanner")
        self.spoof.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spoof.setWordWrap(True)
        self.spoof.hide()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

        self.show_placeholder()

    # ---------------- API ----------------
    def show_frame(self, frame_bgr: np.ndarray) -> None:
        self._last_frame = frame_bgr
        self._repaint()

    def show_placeholder(self, text: str = "Nhan BAT DAU de mo camera") -> None:
        self._last_frame = placeholder_frame(text=text)
        self._repaint()

    def set_alert(self, active: bool, message: str = "") -> None:
        """Bật/tắt viền đỏ và biểu ngữ. Gọi liên tục cũng không tốn gì nhờ kiểm tra thay đổi."""
        if active == self._alert and (not active or self.banner.text() == message):
            return
        self._alert = active
        self.canvas.setObjectName("VideoCanvasAlert" if active else "VideoCanvas")
        # Đổi objectName xong PHẢI ép Qt áp lại QSS, nếu không style cũ vẫn giữ nguyên.
        self.canvas.style().unpolish(self.canvas)
        self.canvas.style().polish(self.canvas)
        if active and message:
            self.banner.setText(message)
            self._place_banner()
            self.banner.show()
            self.banner.raise_()
        else:
            self.banner.hide()

    # ---------------- nội bộ ----------------
    def _repaint(self) -> None:
        if self._last_frame is None:
            return
        pix: QPixmap = ndarray_to_qpixmap(self._last_frame)
        area = self.canvas.size()
        self.canvas.setPixmap(scaled_pixmap(pix, area.width() - 6, area.height() - 6))

    def _place_banner(self) -> None:
        m = 18
        w = max(200, self.width() - 2 * m)
        self.banner.setFixedWidth(w)
        self.banner.adjustSize()
        self.banner.setFixedWidth(w)
        self.banner.move(m, m)

    def set_spoof(self, title: str = "", detail: str = "") -> None:
        """Bật/tắt biểu ngữ 'Không phải người thật'. Gọi mỗi khung — chỉ đổi khi cần."""
        text = f"{title}\n{detail}" if (title and detail) else title
        if not text:
            if self.spoof.isVisible():
                self.spoof.hide()
            return
        if self.spoof.text() != text or not self.spoof.isVisible():
            self.spoof.setText(text)
            self._place_spoof()
            self.spoof.show()
            self.spoof.raise_()

    def _place_spoof(self) -> None:
        m = 24
        w = max(260, self.width() - 2 * m)
        self.spoof.setFixedWidth(w)
        self.spoof.adjustSize()
        self.spoof.setFixedWidth(w)
        self.spoof.move(m, max(m, (self.height() - self.spoof.height()) // 2))

    def set_notice(self, text: str) -> None:
        if not text:
            self.notice.hide()
            return
        self.notice.setText(text)
        self._place_notice()
        self.notice.show()
        self.notice.raise_()

    def _place_notice(self) -> None:
        m = 24
        w = max(240, self.width() - 2 * m)
        self.notice.setFixedWidth(w)
        self.notice.adjustSize()
        self.notice.setFixedWidth(w)
        self.notice.move(m, max(m, self.height() - self.notice.height() - 40))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._repaint()
        if self.banner.isVisible():
            self._place_banner()
        if self.notice.isVisible():
            self._place_notice()
        if self.spoof.isVisible():
            self._place_spoof()
