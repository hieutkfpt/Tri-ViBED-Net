# -*- coding: utf-8 -*-
"""
common.py — Thành phần dùng chung của trang quản trị: ô KPI, bảng sắp xếp theo số,
thanh chọn khoảng ngày, biểu đồ đường / cột (pyqtgraph) và bản đồ nhiệt giờ × ngày.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QComboBox, QDateEdit, QFrame, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..theme import PALETTE

USAGE_NOTE = ("Chỉ báo XU HƯỚNG để cải thiện điều kiện làm việc — KHÔNG dùng để đánh giá "
              "hay kỷ luật cá nhân. Mô hình Buồn ngủ đúng ~58 % ở mức 1 phút (đánh giá theo người).")


def focus_color(v: Optional[float]) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return PALETTE["text_faint"]
    if v >= 80:
        return PALETTE["ok"]
    if v >= 65:
        return "#8FD17A"
    if v >= 50:
        return PALETTE["warn"]
    return PALETTE["danger"]


def fmt(v, spec: str = ".0f", none: str = "—") -> str:
    if v is None:
        return none
    try:
        if isinstance(v, float) and math.isnan(v):
            return none
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def hours(minutes) -> str:
    m = int(minutes or 0)
    return f"{m // 60}h{m % 60:02d}"


def ts_of(qd: QDate, end: bool = False) -> float:
    d = _dt.datetime(qd.year(), qd.month(), qd.day())
    if end:
        d += _dt.timedelta(days=1)
    return d.timestamp()


def section(title: str) -> QLabel:
    lbl = QLabel(title)
    lbl.setObjectName("CardTitle")
    return lbl


def card(*widgets, title: str = "", margins=(12, 10, 12, 12)) -> QFrame:
    f = QFrame()
    f.setObjectName("Card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(*margins)
    lay.setSpacing(8)
    if title:
        lay.addWidget(section(title))
    for w in widgets:
        if isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    return f


class NoteBanner(QLabel):
    """Dòng nhắc cố định về cách dùng số liệu (đạo đức / độ tin cậy)."""

    def __init__(self, text: str = USAGE_NOTE, parent=None):
        super().__init__("ⓘ  " + text, parent)
        self.setWordWrap(True)
        self.setStyleSheet(f"background: rgba(245,180,77,0.10); border: 1px solid "
                           f"{PALETTE['warn']}; border-radius: 6px; padding: 6px 10px; "
                           f"color: {PALETTE['warn']}; font-size: 12px;")


class KpiTile(QFrame):
    def __init__(self, title: str, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        if tooltip:
            self.setToolTip(tooltip)
        t = QLabel(title)
        t.setObjectName("CardTitle")
        self.value = QLabel("—")
        self.value.setStyleSheet(f"font-size: 26px; font-weight: 800; color: {PALETTE['text']};")
        self.sub = QLabel("")
        self.sub.setObjectName("Faint")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 10)
        lay.setSpacing(2)
        lay.addWidget(t)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, value: str, sub: str = "", color: Optional[str] = None) -> None:
        self.value.setText(value)
        self.value.setStyleSheet(f"font-size: 26px; font-weight: 800; "
                                 f"color: {color or PALETTE['text']};")
        self.sub.setText(sub)


class SortItem(QTableWidgetItem):
    """Ô bảng sắp xếp theo GIÁ TRỊ SỐ (không theo chữ hiển thị)."""

    def __init__(self, text: str, key=None, color: Optional[str] = None,
                 align_right: bool = False):
        super().__init__(text)
        self._key = key if key is not None else text
        if color:
            self.setForeground(QColor(color))
        if align_right:
            self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setFlags(self.flags() & ~Qt.ItemFlag.ItemIsEditable)

    def __lt__(self, other):
        a, b = self._key, getattr(other, "_key", other.text())
        if a is None:
            return True
        if b is None:
            return False
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


def make_table(headers: Sequence[str], stretch_col: int = 0) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(list(headers))
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSortingEnabled(True)
    h = t.horizontalHeader()
    # Mọi cột vừa nội dung (họ tên dài không bị cắt "…"); phần rộng còn dư dồn vào cột cuối.
    # `stretch_col` giữ lại cho tương thích chữ ký cũ.
    h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    h.setStretchLastSection(True)
    return t


def fill_table(t: QTableWidget, rows: List[List[SortItem]], user_ids: Optional[List] = None):
    t.setSortingEnabled(False)
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, it in enumerate(r):
            if user_ids is not None:
                it.setData(Qt.ItemDataRole.UserRole, user_ids[i])
            t.setItem(i, j, it)
    t.setSortingEnabled(True)


class RangeBar(QWidget):
    """Từ ngày – đến ngày + nút nhanh (Hôm nay / 7 ngày / 30 ngày). Phát `changed(t0, t1)`."""
    changed = Signal(float, float)

    def __init__(self, default_days: int = 7, parent=None):
        super().__init__(parent)
        today = QDate.currentDate()
        self.d0 = QDateEdit(today.addDays(-(default_days - 1)))
        self.d1 = QDateEdit(today)
        for d in (self.d0, self.d1):
            d.setCalendarPopup(True)
            d.setDisplayFormat("dd/MM/yyyy")
            d.dateChanged.connect(self._emit)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lbl = QLabel("Từ")
        lbl.setObjectName("Faint")
        lay.addWidget(lbl)
        lay.addWidget(self.d0)
        lbl2 = QLabel("đến")
        lbl2.setObjectName("Faint")
        lay.addWidget(lbl2)
        lay.addWidget(self.d1)
        for text, days in (("Hôm nay", 1), ("7 ngày", 7), ("30 ngày", 30)):
            b = QPushButton(text)
            b.setObjectName("GhostButton")
            b.clicked.connect(lambda _=False, n=days: self.set_days(n))
            lay.addWidget(b)

    def set_days(self, n: int) -> None:
        today = QDate.currentDate()
        self.d0.blockSignals(True)
        self.d0.setDate(today.addDays(-(n - 1)))
        self.d0.blockSignals(False)
        self.d1.setDate(today)
        self._emit()

    def range(self) -> Tuple[float, float]:
        a, b = self.d0.date(), self.d1.date()
        if a > b:
            a, b = b, a
        return ts_of(a), ts_of(b, end=True)

    def label(self) -> str:
        a, b = self.d0.date(), self.d1.date()
        return f"{a.toString('dd/MM/yyyy')} – {b.toString('dd/MM/yyyy')}"

    def _emit(self, *_):
        t0, t1 = self.range()
        self.changed.emit(t0, t1)


def dept_combo(store, with_all: bool = True) -> QComboBox:
    c = QComboBox()
    if with_all:
        c.addItem("Tất cả phòng ban", None)
    for d in store.departments():
        c.addItem(d["name"], int(d["id"]))
    return c


# ---------------------------------------------------------------- biểu đồ
def _style_plot(p: pg.PlotWidget, y_range=(0, 100), y_label: str = "") -> None:
    p.setBackground(PALETTE["surface"])
    p.showGrid(x=False, y=True, alpha=0.13)
    p.setMouseEnabled(x=False, y=False)
    p.setMenuEnabled(False)
    p.hideButtons()
    if y_range:
        p.setYRange(*y_range, padding=0.02)
    for ax_name in ("left", "bottom"):
        ax = p.getAxis(ax_name)
        ax.setPen(pg.mkPen(PALETTE["border"]))
        ax.setTextPen(pg.mkPen(PALETTE["text_faint"]))
    if y_label:
        p.setLabel("left", y_label, color=PALETTE["text_faint"], size="9pt")


SERIES_COLORS = [PALETTE["accent"], PALETTE["ok"], PALETTE["purple"], PALETTE["warn"],
                 "#E07AB0", "#7FD0C8", PALETTE["danger"]]


class LineChart(QFrame):
    """Nhiều đường theo các nhãn trục X dạng chữ (ngày)."""

    def __init__(self, title: str, y_range=(0, 100), y_label: str = "", height: int = 220,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.plot = pg.PlotWidget()
        _style_plot(self.plot, y_range, y_label)
        self.plot.setMinimumHeight(height)
        self.legend = QLabel("")
        self.legend.setObjectName("Faint")
        self.legend.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        lay.addWidget(section(title))
        lay.addWidget(self.legend)
        lay.addWidget(self.plot)

    def set_series(self, labels: List[str], series: Dict[str, List[Optional[float]]],
                   dashed: Sequence[str] = ()) -> None:
        self.plot.clear()
        n = len(labels)
        step = max(1, n // 10)
        self.plot.getAxis("bottom").setTicks(
            [[(i, labels[i]) for i in range(0, n, step)]])
        parts = []
        for k, (name, ys) in enumerate(series.items()):
            col = SERIES_COLORS[k % len(SERIES_COLORS)]
            y = np.array([np.nan if v is None else float(v) for v in ys], dtype=float)
            pen = pg.mkPen(col, width=2.0,
                           style=Qt.PenStyle.DashLine if name in dashed else Qt.PenStyle.SolidLine)
            self.plot.plot(np.arange(n, dtype=float), y, pen=pen, connect="finite",
                           symbol="o", symbolSize=5, symbolBrush=col, symbolPen=None)
            parts.append(f"<span style='color:{col}'>●</span> {name}")
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join(parts))
        if n:
            self.plot.setXRange(-0.5, n - 0.5, padding=0.02)


class BarChart(QFrame):
    def __init__(self, title: str, y_range=(0, 100), y_label: str = "", height: int = 200,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.plot = pg.PlotWidget()
        _style_plot(self.plot, y_range, y_label)
        self.plot.setMinimumHeight(height)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        lay.addWidget(section(title))
        lay.addWidget(self.plot)

    def set_bars(self, labels: List[str], values: List[Optional[float]],
                 color_fn: Callable[[Optional[float]], str] = focus_color) -> None:
        self.plot.clear()
        n = len(labels)
        self.plot.getAxis("bottom").setTicks([[(i, labels[i]) for i in range(n)]])
        for i, v in enumerate(values):
            if v is None:
                continue
            col = color_fn(v)
            self.plot.addItem(pg.BarGraphItem(x=[i], height=[float(v)], width=0.62,
                                              brush=pg.mkBrush(col), pen=pg.mkPen(None)))
        if n:
            self.plot.setXRange(-0.6, n - 0.4, padding=0.02)


class Heatmap(QWidget):
    """Bản đồ nhiệt: hàng = ngày, cột = giờ; màu theo điểm tập trung (đỏ thấp → xanh cao)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._days: List[str] = []
        self._hours: List[int] = list(range(7, 19))
        self._vals: Dict[Tuple[str, int], float] = {}
        self.setMinimumHeight(160)
        self.setMouseTracking(True)

    def set_data(self, rows) -> None:
        self._vals = {(r["day"], int(r["hour"])): float(r["focus_avg"])
                      for r in rows if r["focus_avg"] is not None}
        self._days = sorted({d for d, _ in self._vals})
        hs = sorted({h for _, h in self._vals})
        self._hours = list(range(min(hs + [7]), max(hs + [18]) + 1))
        self.setMinimumHeight(30 + 18 * max(3, len(self._days)))
        self.update()

    @staticmethod
    def _color(v: float) -> QColor:
        # 40 -> đỏ, 65 -> cam, 90 -> xanh lá
        t = max(0.0, min(1.0, (v - 40.0) / 50.0))
        stops = [(0.0, (239, 85, 85)), (0.5, (245, 180, 77)), (1.0, (94, 199, 126))]
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if t <= b:
                u = (t - a) / (b - a)
                return QColor(*[int(ca[i] + (cb[i] - ca[i]) * u) for i in range(3)])
        return QColor(*stops[-1][1])

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        left, top = 70, 20
        if not self._days:
            p.setPen(QColor(PALETTE["text_faint"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Chưa có dữ liệu")
            p.end()
            return
        cw = (w - left - 8) / max(1, len(self._hours))
        ch = min(22.0, (h - top - 4) / max(1, len(self._days)))
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.85))
        p.setFont(f)
        p.setPen(QColor(PALETTE["text_faint"]))
        for j, hr in enumerate(self._hours):
            p.drawText(QRectF(left + j * cw, 0, cw, top), Qt.AlignmentFlag.AlignCenter, f"{hr}h")
        for i, d in enumerate(self._days):
            y = top + i * ch
            try:
                dd = _dt.date.fromisoformat(d)
                lab = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"][dd.weekday()] + \
                    dd.strftime(" %d/%m")
            except ValueError:
                lab = d
            p.setPen(QColor(PALETTE["text_faint"]))
            p.drawText(QRectF(0, y, left - 6, ch), Qt.AlignmentFlag.AlignRight |
                       Qt.AlignmentFlag.AlignVCenter, lab)
            for j, hr in enumerate(self._hours):
                v = self._vals.get((d, hr))
                r = QRectF(left + j * cw + 1, y + 1, cw - 2, ch - 2)
                if v is None:
                    p.fillRect(r, QColor(PALETTE["surface3"]))
                    continue
                p.fillRect(r, self._color(v))
                if cw > 26:
                    p.setPen(QColor("#0D1117"))
                    p.drawText(r, Qt.AlignmentFlag.AlignCenter, f"{v:.0f}")
        p.end()


class HeatmapCard(QFrame):
    def __init__(self, title: str = "BẢN ĐỒ NHIỆT ĐIỂM TẬP TRUNG · GIỜ × NGÀY", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.map = Heatmap()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.addWidget(section(title))
        note = QLabel("Ô xám = không có dữ liệu. Màu: đỏ < 50 · cam ~65 · xanh lá ≥ 85.")
        note.setObjectName("Faint")
        lay.addWidget(note)
        lay.addWidget(self.map)
