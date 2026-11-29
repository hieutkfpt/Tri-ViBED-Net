# -*- coding: utf-8 -*-
"""
timeline_chart.py — Biểu đồ biến thiên theo thời gian (pyqtgraph).
===================================================================
Dùng `pyqtgraph` chứ không phải matplotlib: matplotlib vẽ lại toàn bộ hình mỗi lần
cập nhật (hàng chục mili giây), còn pyqtgraph chạy trên `QGraphicsScene` và chỉ cập
nhật dữ liệu của đường — ở 10 Hz thì gần như không tốn gì.

BỐN ĐƯỜNG, CỐ Ý CHỌN NHƯ VẬY:
  • Mệt mỏi (đậm, có tô nền)    — con số chính.
  • PERCLOS                      — tín hiệu sinh lý dẫn dắt, thường TĂNG TRƯỚC điểm mệt mỏi;
                                   đặt cạnh nhau để thấy rõ quan hệ nhân quả đó.
  • Xác suất buồn ngủ của mô hình — cho thấy mô hình "nghĩ" gì, tách khỏi phần heuristic.
  • Điểm tập trung (xanh lá, /100) — thước đo song song, dựa trên tư thế đầu / hướng nhìn /
                                   hiện diện. Thường đi NGƯỢC chiều với đường mệt mỏi.

Trục Y cố định 0-1: trục tự co giãn sẽ khiến một dao động 0.02 trông như biến động
khổng lồ, gây hiểu nhầm nghiêm trọng khi trình bày.

Bộ đệm dùng `deque` có `maxlen` — độ dài cố định nên không bao giờ rò rỉ bộ nhớ dù
chạy liên tục 8 tiếng.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..theme import PALETTE

pg.setConfigOptions(antialias=True, useOpenGL=False)


def _legend_dot(color: str, text: str) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(5)
    dot = QLabel("●")
    dot.setStyleSheet(f"color: {color}; font-size: 12px;")
    lbl = QLabel(text)
    lbl.setObjectName("Faint")
    lay.addWidget(dot)
    lay.addWidget(lbl)
    return w


class TimelineChart(QFrame):
    def __init__(self, window_seconds: float = 180.0, sample_hz: float = 10.0,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.window_seconds = float(window_seconds)
        # Sức chứa dư 50% để đổi `sample_hz` khi đang chạy không làm cụt biểu đồ.
        cap = int(window_seconds * sample_hz * 1.5) + 60
        self._t: Deque[float] = deque(maxlen=cap)
        self._fatigue: Deque[float] = deque(maxlen=cap)
        self._perclos: Deque[float] = deque(maxlen=cap)
        self._drowsy: Deque[float] = deque(maxlen=cap)
        self._focus: Deque[float] = deque(maxlen=cap)
        self._t0: Optional[float] = None

        title = QLabel("BIẾN THIÊN THEO THỜI GIAN")
        title.setObjectName("CardTitle")

        legend = QHBoxLayout()
        legend.setContentsMargins(0, 0, 0, 0)
        legend.setSpacing(14)
        legend.addWidget(_legend_dot(PALETTE["danger"], "Mức mệt mỏi"))
        legend.addWidget(_legend_dot(PALETTE["accent"], "PERCLOS"))
        legend.addWidget(_legend_dot(PALETTE["purple"], "P(buồn ngủ) — mô hình"))
        legend.addWidget(_legend_dot(PALETTE["ok"], "Điểm tập trung"))
        legend.addStretch(1)
        self.threshold_label = QLabel("ngưỡng 75%")
        self.threshold_label.setObjectName("Faint")
        legend.addWidget(self.threshold_label)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(PALETTE["surface"])
        self.plot.showGrid(x=True, y=True, alpha=0.13)
        self.plot.setYRange(0.0, 1.0, padding=0.02)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setMinimumHeight(150)

        for ax_name in ("left", "bottom"):
            ax = self.plot.getAxis(ax_name)
            ax.setPen(pg.mkPen(PALETTE["border"]))
            ax.setTextPen(pg.mkPen(PALETTE["text_faint"]))
        self.plot.getAxis("left").setTicks(
            [[(0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"), (1.0, "100%")]])
        self.plot.setLabel("bottom", "giây trước", color=PALETTE["text_faint"], size="9pt")

        self._curve_fatigue = self.plot.plot(
            pen=pg.mkPen(PALETTE["danger"], width=2.2),
            fillLevel=0.0, brush=pg.mkBrush(239, 85, 85, 42))
        self._curve_perclos = self.plot.plot(
            pen=pg.mkPen(PALETTE["accent"], width=1.4))
        self._curve_drowsy = self.plot.plot(
            pen=pg.mkPen(PALETTE["purple"], width=1.4,
                         style=Qt.PenStyle.DashLine))

        self._curve_focus = self.plot.plot(
            pen=pg.mkPen(PALETTE["ok"], width=1.8))

        self._threshold_line = pg.InfiniteLine(
            pos=0.75, angle=0,
            pen=pg.mkPen(PALETTE["warn"], width=1.1, style=Qt.PenStyle.DotLine))
        self.plot.addItem(self._threshold_line)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        lay.addWidget(title)
        lay.addLayout(legend)
        lay.addWidget(self.plot)

    # ---------------- API ----------------
    def set_threshold(self, value: float) -> None:
        self._threshold_line.setPos(float(value))
        self.threshold_label.setText(f"ngưỡng {value * 100:.0f}%")

    def set_window(self, seconds: float) -> None:
        self.window_seconds = float(seconds)
        self._redraw()

    def append(self, t: float, fatigue: float, perclos: float,
               drowsy: Optional[float] = None, focus: Optional[float] = None) -> None:
        """`focus` theo thang 0–1 (điểm tập trung / 100); None = chưa có / không hợp lệ."""
        if self._t0 is None:
            self._t0 = t
        self._t.append(t - self._t0)
        self._fatigue.append(float(fatigue))
        self._perclos.append(float(perclos))
        self._drowsy.append(float(drowsy) if drowsy is not None else float("nan"))
        self._focus.append(float(focus) if focus is not None else float("nan"))
        self._redraw()

    def clear(self) -> None:
        self._t.clear()
        self._fatigue.clear()
        self._perclos.clear()
        self._drowsy.clear()
        self._focus.clear()
        self._t0 = None
        for c in (self._curve_fatigue, self._curve_perclos, self._curve_drowsy,
                  self._curve_focus):
            c.setData([], [])

    # ---------------- nội bộ ----------------
    def _redraw(self) -> None:
        if not self._t:
            return
        t = np.fromiter(self._t, dtype=np.float64)
        # Trục X là "bao nhiêu giây TRƯỚC hiện tại": hiện tại luôn ở 0 bên phải, quá khứ âm.
        x = t - t[-1]
        keep = x >= -self.window_seconds
        x = x[keep]

        f = np.fromiter(self._fatigue, dtype=np.float64)[keep]
        p = np.fromiter(self._perclos, dtype=np.float64)[keep]
        d = np.fromiter(self._drowsy, dtype=np.float64)[keep]

        self._curve_fatigue.setData(x, f)
        self._curve_perclos.setData(x, p)
        # NaN = chưa có dự đoán nào; lọc bỏ để đường không bị đứt đoạn vô nghĩa.
        m = ~np.isnan(d)
        if m.any():
            self._curve_drowsy.setData(x[m], d[m])
        else:
            self._curve_drowsy.setData([], [])
        fo = np.fromiter(self._focus, dtype=np.float64)[keep]
        # connect="finite": khoảng không hợp lệ (giả mạo) để trống, không nối thẳng qua.
        self._curve_focus.setData(x, fo, connect="finite")

        self.plot.setXRange(-self.window_seconds, 0.0, padding=0.01)
