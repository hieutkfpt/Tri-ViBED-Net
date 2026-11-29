# -*- coding: utf-8 -*-
"""
metric_card.py — Thẻ chỉ số nhỏ (EAR, MAR, PERCLOS, hướng nhìn…).
==================================================================
Mỗi thẻ gồm: nhãn viết hoa nhỏ, con số lớn, đơn vị, và MỘT THANH MỨC tuỳ chọn.

VÌ SAO CÓ THANH MỨC: con số như "EAR 0.213" chẳng nói lên điều gì với người xem demo.
Thanh mức đặt con số đó vào thang tham chiếu (đâu là bình thường, đâu là bất thường)
nên chỉ cần liếc mắt là hiểu, không cần nhớ ngưỡng.

Widget này KHÔNG tự quyết định màu theo ngưỡng — màu do nơi gọi truyền vào. Lý do:
ngưỡng nằm trong `FatigueConfig` và người dùng chỉnh được; nhúng ngưỡng vào widget
hiển thị sẽ tạo ra một nguồn sự thật thứ hai, sớm muộn cũng lệch nhau.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QSizePolicy, QVBoxLayout, QWidget)

from ..theme import PALETTE
from ...utils.qt_helpers import freeze_label, set_style_cached


class LevelBar(QWidget):
    """Thanh mức mỏng, có thể kèm một vạch ngưỡng."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0.0
        self._marker: Optional[float] = None
        self._color = QColor(PALETTE["accent"])
        self.setFixedHeight(5)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, v: float, color: Optional[str] = None) -> None:
        self._value = max(0.0, min(1.0, float(v)))
        if color:
            self._color = QColor(color)
        self.update()

    def set_marker(self, v: Optional[float]) -> None:
        self._marker = None if v is None else max(0.0, min(1.0, float(v)))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        r = h / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["surface3"]))
        p.drawRoundedRect(0, 0, w, h, r, r)
        fw = int(w * self._value)
        if fw > 1:
            p.setBrush(self._color)
            p.drawRoundedRect(0, 0, fw, h, r, r)
        if self._marker is not None:
            x = int(w * self._marker)
            p.setPen(QColor(PALETTE["text_faint"]))
            p.drawLine(x, -1, x, h + 1)
        p.end()


class MetricCard(QFrame):
    def __init__(self, title: str, unit: str = "", with_bar: bool = True,
                 tooltip: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)

        self._title = QLabel(title)
        self._title.setObjectName("CardTitle")

        self._value = QLabel("—")
        self._value.setObjectName("BigNum")
        self._value.setStyleSheet(f"font-size: 21px; color: {PALETTE['text']};")

        self._unit = QLabel(unit)
        self._unit.setObjectName("Unit")
        # Khoá kích thước: giá trị đổi ~30 lần/giây ("0.391" -> "Không thấy mặt") không
        # được làm thẻ / lưới co giãn theo độ dài chữ.
        freeze_label(self._value, 1, 21)
        freeze_label(self._unit, 1, 11)
        self._value.setMinimumWidth(40)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(self._value, 3)
        row.addWidget(self._unit, 2, Qt.AlignmentFlag.AlignBottom)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 9, 11, 10)
        lay.setSpacing(4)
        lay.addWidget(self._title)
        lay.addLayout(row)

        self.bar: Optional[LevelBar] = None
        if with_bar:
            self.bar = LevelBar()
            lay.addWidget(self.bar)

    def set(self, text: str, bar_value: Optional[float] = None,
            color: Optional[str] = None) -> None:
        if self._value.text() != text:
            self._value.setText(text)
        set_style_cached(self._value,
                         f"font-size: 21px; color: {color or PALETTE['text']};")
        if self.bar is not None and bar_value is not None:
            self.bar.set_value(bar_value, color or PALETTE["accent"])

    def set_marker(self, v: Optional[float]) -> None:
        if self.bar is not None:
            self.bar.set_marker(v)

    def set_unit(self, text: str, color: Optional[str] = None) -> None:
        """Đổi dòng chữ nhỏ cạnh con số (vd: 'đỉnh 0.62' cho MAR)."""
        self._unit.setText(text)
        set_style_cached(self._unit,
                         f"color: {color or PALETTE['text_faint']}; font-size: 11px;")

    def clear(self) -> None:
        self._value.setText("—")
        set_style_cached(self._value, f"font-size: 21px; color: {PALETTE['text_faint']};")
        if self.bar is not None:
            self.bar.set_value(0.0)


class MetricGrid(QWidget):
    """Lưới 2 cột các `MetricCard`, truy cập theo khoá."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(8)
        self._cards: dict[str, MetricCard] = {}
        self._n = 0

    def add(self, key: str, title: str, unit: str = "", with_bar: bool = True,
            tooltip: str = "") -> MetricCard:
        card = MetricCard(title, unit, with_bar, tooltip)
        self._grid.addWidget(card, self._n // 2, self._n % 2)
        self._cards[key] = card
        self._n += 1
        return card

    def __getitem__(self, key: str) -> MetricCard:
        return self._cards[key]

    def clear_all(self) -> None:
        for c in self._cards.values():
            c.clear()
