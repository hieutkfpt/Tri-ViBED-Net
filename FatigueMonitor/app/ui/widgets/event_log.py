# -*- coding: utf-8 -*-
"""
event_log.py — Bộ đếm sự kiện + bảng nhật ký + nút xuất file.
==============================================================
Hai phần bổ sung cho nhau:
  • Hàng BỘ ĐẾM   — trả lời "phiên này thế nào" trong một cái liếc mắt.
  • Bảng NHẬT KÝ  — trả lời "chính xác lúc nào xảy ra chuyện gì".

GIỚI HẠN 400 DÒNG HIỂN THỊ: chớp mắt xảy ra ~15 lần/phút, một phiên 2 tiếng là gần
2000 dòng; `QTableWidget` bắt đầu ì khi vượt vài nghìn dòng. Bảng chỉ giữ 400 dòng
GẦN NHẤT, còn `SessionLogger` vẫn giữ ĐẦY ĐỦ để xuất file — không mất dữ liệu nào.
"""
from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from ...core.fatigue import (EVENT_ALERT, EVENT_BLINK, EVENT_DISTRACTED,
                             EVENT_MICROSLEEP, EVENT_NO_FACE, EVENT_SPOOF, EVENT_YAWN,
                             SessionEvent)
from ..theme import PALETTE

MAX_ROWS = 400

EVENT_COLORS = {
    EVENT_ALERT: PALETTE["danger"],
    EVENT_MICROSLEEP: PALETTE["danger"],
    EVENT_YAWN: PALETTE["warn"],
    EVENT_DISTRACTED: PALETTE["purple"],
    EVENT_BLINK: PALETTE["text_faint"],
    EVENT_NO_FACE: PALETTE["text_dim"],
    EVENT_SPOOF: PALETTE["warn"],
}


class CounterChip(QFrame):
    def __init__(self, label: str, color: str, parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        self._value = QLabel("0")
        self._value.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {color};")
        self._value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap = QLabel(label)
        cap.setObjectName("Faint")
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap.setWordWrap(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 7, 6, 7)
        lay.setSpacing(1)
        lay.addWidget(self._value)
        lay.addWidget(cap)

    def set_value(self, v: int) -> None:
        self._value.setText(str(int(v)))


class EventLogPanel(QFrame):
    export_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")

        title = QLabel("NHẬT KÝ PHIÊN LÀM VIỆC")
        title.setObjectName("CardTitle")
        self.export_btn = QPushButton("⭳  Xuất CSV")
        self.export_btn.setObjectName("GhostButton")
        self.export_btn.clicked.connect(self.export_requested.emit)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.export_btn)

        # --- bộ đếm ---
        self.chips = {
            "alert": CounterChip("Cảnh báo", PALETTE["danger"]),
            "micro": CounterChip("Vi ngủ", PALETTE["danger"]),
            "yawn": CounterChip("Ngáp", PALETTE["warn"]),
            "distract": CounterChip("Mất tập trung", PALETTE["purple"]),
            "blink": CounterChip("Chớp mắt", PALETTE["accent"]),
        }
        chips_row = QHBoxLayout()
        chips_row.setContentsMargins(0, 0, 0, 0)
        chips_row.setSpacing(6)
        for c in self.chips.values():
            chips_row.addWidget(c)

        # --- bảng ---
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Thời điểm", "Sự kiện", "Chi tiết"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(150)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        lay.addLayout(head)
        lay.addLayout(chips_row)
        lay.addWidget(self.table)

    # ---------------- API ----------------
    def add_events(self, events: List[SessionEvent]) -> None:
        for e in events:
            # "Khuôn mặt trở lại" là điểm kết thúc của một sự kiện đã ghi — bỏ qua
            # để bảng không bị nhân đôi.
            if e.kind == EVENT_NO_FACE and e.duration > 0:
                continue
            self._add_row(e)
        self._trim()

    def _add_row(self, e: SessionEvent) -> None:
        # Chèn lên ĐẦU: sự kiện mới nhất luôn nhìn thấy mà không cần tự cuộn.
        self.table.insertRow(0)
        color = QColor(EVENT_COLORS.get(e.kind, PALETTE["text"]))

        t = QTableWidgetItem(_fmt_time(e.t_start))
        t.setForeground(QBrush(QColor(PALETTE["text_faint"])))

        k = QTableWidgetItem(e.label)
        k.setForeground(QBrush(color))

        detail = e.detail
        if e.duration > 0 and "s" not in detail:
            detail = (detail + "  " if detail else "") + f"({e.duration:.1f}s)"
        d = QTableWidgetItem(detail)
        d.setForeground(QBrush(QColor(PALETTE["text_dim"])))

        for col, item in enumerate((t, k, d)):
            self.table.setItem(0, col, item)

    def _trim(self) -> None:
        while self.table.rowCount() > MAX_ROWS:
            self.table.removeRow(self.table.rowCount() - 1)

    def update_counters(self, counts) -> None:
        self.chips["alert"].set_value(counts.get(EVENT_ALERT, 0))
        self.chips["micro"].set_value(counts.get(EVENT_MICROSLEEP, 0))
        self.chips["yawn"].set_value(counts.get(EVENT_YAWN, 0))
        self.chips["distract"].set_value(counts.get(EVENT_DISTRACTED, 0))
        self.chips["blink"].set_value(counts.get(EVENT_BLINK, 0))

    def clear(self) -> None:
        self.table.setRowCount(0)
        for c in self.chips.values():
            c.set_value(0)


def _fmt_time(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"
