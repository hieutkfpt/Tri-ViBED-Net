# -*- coding: utf-8 -*-
"""
gauge.py — Đồng hồ cung tròn (radial gauge) hiển thị mức độ mệt mỏi.
=====================================================================
Vẽ bằng `QPainter` thay vì dùng thư viện biểu đồ: chỉ cần hai cung tròn và mấy dòng
chữ, kéo cả `pyqtgraph` vào đây là thừa và khó chỉnh chính xác từng pixel.

VÌ SAO CHỌN CUNG 270° CHỨ KHÔNG PHẢI VÒNG TRÒN ĐẦY:
Vòng tròn đầy không có điểm bắt đầu/kết thúc rõ ràng — người xem không biết 0% ở đâu.
Cung hở 270° (từ 225° xuống -45°) cho hai đầu mút nhìn thấy được, đọc ra giá trị nhanh
hơn hẳn. Đây là quy ước của đồng hồ đo công nghiệp.

CHUYỂN MÀU MƯỢT THEO MỨC: màu được NỘI SUY giữa các mốc thay vì nhảy bậc, nhờ vậy
mắt bắt được xu hướng đang xấu đi trước cả khi đổi hẳn sang mức mới.

Qt đo góc theo đơn vị 1/16 độ — mọi giá trị góc đều nhân 16.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..theme import PALETTE

START_ANGLE = 225.0          # độ, 0° = hướng 3 giờ, ngược chiều kim đồng hồ
SPAN_ANGLE = -270.0          # âm = theo chiều kim đồng hồ

# Các mốc màu: (giá trị, màu)
COLOR_STOPS = [
    (0.00, QColor(PALETTE["ok"])),
    (0.35, QColor("#9FD46F")),
    (0.55, QColor(PALETTE["warn"])),
    (0.78, QColor("#F08A4B")),
    (1.00, QColor(PALETTE["danger"])),
]


def interpolate_color(v: float) -> QColor:
    v = max(0.0, min(1.0, v))
    for i in range(len(COLOR_STOPS) - 1):
        v0, c0 = COLOR_STOPS[i]
        v1, c1 = COLOR_STOPS[i + 1]
        if v0 <= v <= v1:
            t = 0.0 if v1 - v0 < 1e-9 else (v - v0) / (v1 - v0)
            return QColor(
                int(c0.red() + (c1.red() - c0.red()) * t),
                int(c0.green() + (c1.green() - c0.green()) * t),
                int(c0.blue() + (c1.blue() - c0.blue()) * t),
            )
    return COLOR_STOPS[-1][1]


class RadialGauge(QWidget):
    """
    `set_value()` đặt giá trị ĐÍCH; kim chạy tới đó bằng nội suy 60 Hz.

    Vì sao cần animation riêng dù điểm số đã làm mượt bằng EMA: EMA cập nhật ở 10 Hz,
    mắt người nhận ra được các bước nhảy đó. Nội suy thêm ở tầng hiển thị cho chuyển
    động liên tục mà không hề làm chậm phản ứng của con số thật.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._target = 0.0
        self._display = 0.0
        self._label = "—"
        self._sub = ""
        self._enabled = False

        self.setMinimumSize(210, 190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(200)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)                # ~60 FPS

    # ---------------- API ----------------
    def set_value(self, value: float, label: str = "", sub: str = "") -> None:
        self._target = max(0.0, min(1.0, float(value)))
        self._enabled = True
        if label:
            self._label = label
        self._sub = sub

    def reset(self) -> None:
        self._target = 0.0
        self._display = 0.0
        self._label = "—"
        self._sub = ""
        self._enabled = False
        self.update()

    # ---------------- animation ----------------
    def _tick(self) -> None:
        diff = self._target - self._display
        if abs(diff) < 0.0015:
            if self._display != self._target:
                self._display = self._target
                self.update()
            return
        self._display += diff * 0.18
        self.update()

    # ---------------- vẽ ----------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = self.width(), self.height()
        side = min(w, h + 28)
        thickness = max(12.0, side * 0.085)
        margin = thickness / 2.0 + 8.0
        rect = QRectF((w - side) / 2.0 + margin,
                      8.0 + margin,
                      side - 2 * margin,
                      side - 2 * margin)

        # --- cung nền ---
        pen = QPen(QColor(PALETTE["surface3"]))
        pen.setWidthF(thickness)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, int(START_ANGLE * 16), int(SPAN_ANGLE * 16))

        # --- vạch chia (0 / 25 / 50 / 75 / 100) ---
        p.save()
        p.setPen(QPen(QColor(PALETTE["border"]), 1.4))
        cx, cy = rect.center().x(), rect.center().y()
        r_out = rect.width() / 2.0 + thickness / 2.0 + 4.0
        r_in = rect.width() / 2.0 + thickness / 2.0 + 0.5
        for i in range(5):
            ang = math.radians(START_ANGLE + SPAN_ANGLE * (i / 4.0))
            p.drawLine(QPointF(cx + r_in * math.cos(ang), cy - r_in * math.sin(ang)),
                       QPointF(cx + r_out * math.cos(ang), cy - r_out * math.sin(ang)))
        p.restore()

        # --- cung giá trị ---
        if self._enabled and self._display > 0.001:
            col = interpolate_color(self._display)
            pen = QPen(col)
            pen.setWidthF(thickness)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(rect, int(START_ANGLE * 16),
                      int(SPAN_ANGLE * self._display * 16))

            # chấm đầu kim
            ang = math.radians(START_ANGLE + SPAN_ANGLE * self._display)
            r = rect.width() / 2.0
            px = rect.center().x() + r * math.cos(ang)
            py = rect.center().y() - r * math.sin(ang)
            p.setPen(QPen(QColor(PALETTE["bg"]), 2.0))
            p.setBrush(col)
            p.drawEllipse(QPointF(px, py), thickness * 0.30, thickness * 0.30)

        # --- chữ ở giữa ---
        cx, cy = rect.center().x(), rect.center().y()
        col = interpolate_color(self._display) if self._enabled else QColor(PALETTE["text_faint"])

        f = QFont(self.font())
        f.setPointSize(max(22, int(side * 0.115)))
        f.setBold(True)
        p.setFont(f)
        p.setPen(col)
        txt = f"{self._display * 100:.0f}" if self._enabled else "--"
        p.drawText(QRectF(cx - 90, cy - 34, 180, 48),
                   Qt.AlignmentFlag.AlignCenter, txt)

        f2 = QFont(self.font())
        f2.setPointSize(9)
        p.setFont(f2)
        p.setPen(QColor(PALETTE["text_faint"]))
        p.drawText(QRectF(cx - 90, cy - 52, 180, 18),
                   Qt.AlignmentFlag.AlignCenter, "% MỆT MỎI")

        f3 = QFont(self.font())
        f3.setPointSize(10)
        f3.setBold(True)
        p.setFont(f3)
        p.setPen(col)
        p.drawText(QRectF(cx - 100, cy + 14, 200, 20),
                   Qt.AlignmentFlag.AlignCenter, self._label)

        if self._sub:
            p.setFont(f2)
            p.setPen(QColor(PALETTE["text_faint"]))
            p.drawText(QRectF(cx - 100, cy + 33, 200, 16),
                       Qt.AlignmentFlag.AlignCenter, self._sub)
        p.end()
