# -*- coding: utf-8 -*-
"""
state_panel.py — Hiển thị kết quả TỪNG ĐẦU MÔ HÌNH kèm phân bố xác suất.
=========================================================================
Vì sao không chỉ in ra lớp dự đoán: một đầu cho "Buồn ngủ" với xác suất 0.34 (trong
khi hai lớp kia là 0.33/0.33) về bản chất là ĐANG ĐOÁN MÒ. Hiển thị cả phân bố khiến
điều đó lộ ra ngay, và khi bảo vệ đề tài thì người hỏi sẽ thấy bạn trung thực với
độ không chắc chắn của mô hình thay vì che nó đi.

Bản 2026-10 — hai đầu:
  • BUỒN NGỦ: kết luận theo cửa sổ 1 phút (HGB, hiệu chỉnh theo người). Thẻ còn cho thấy
    giai đoạn đo mức nền (thanh tiến độ), đoạn 10 s mới nhất và dòng đối chiếu LSTM.
  • NGÁP: cửa sổ 4 s, như trước.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QSizePolicy, QVBoxLayout, QWidget)

from ..theme import PALETTE
from ...utils.qt_helpers import freeze_label, set_style_cached
from .metric_card import LevelBar


def _severity_color(key: str, index: int, n: int) -> str:
    """Chỉ số lớp càng cao = càng nghiêm trọng (Tỉnh táo < Hơi buồn ngủ < Buồn ngủ)."""
    if n <= 1:
        return PALETTE["accent"]
    ratio = index / (n - 1)
    if ratio < 0.34:
        return PALETTE["ok"]
    if ratio < 0.67:
        return PALETTE["warn"]
    return PALETTE["danger"]


def _argmax_text(class_names, probs) -> str:
    if probs is None:
        return "—"
    i = int(max(range(len(probs)), key=lambda k: probs[k]))
    return f"{class_names[i]} {probs[i] * 100:.0f}%"


class HeadCard(QFrame):
    def __init__(self, key: str, label: str, class_names: List[str],
                 note: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        self.key = key
        self.class_names = list(class_names)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if note:
            self.setToolTip(note)

        title = QLabel(label)
        title.setObjectName("CardTitle")
        self.window_tag = QLabel("")
        self.window_tag.setObjectName("Faint")
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.addWidget(title)
        title_row.addStretch(1)
        title_row.addWidget(self.window_tag)

        self.pred = QLabel("—")
        self.pred.setStyleSheet(
            f"font-size: 17px; font-weight: 700; color: {PALETTE['text_faint']};")
        self.conf = QLabel("")
        self.conf.setObjectName("Faint")
        self.conf.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        # Kích thước cố định: chữ đổi mỗi lần dự đoán không được làm thẻ co giãn.
        freeze_label(self.pred, 1, 17)
        freeze_label(self.conf, 1, 11)
        self.conf.setFixedWidth(150)
        self.window_tag.setFixedWidth(110)
        self.window_tag.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head_row = QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.addWidget(self.pred, 1)
        head_row.addWidget(self.conf, 0, Qt.AlignmentFlag.AlignBottom)

        # Thanh tiến độ đo mức nền (chỉ thẻ Buồn ngủ dùng)
        self.progress = LevelBar()

        self.bars: List[LevelBar] = []
        self.pcts: List[QLabel] = []
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        for i, cname in enumerate(self.class_names):
            name = QLabel(cname)
            name.setObjectName("Faint")
            name.setMinimumWidth(84)
            bar = LevelBar()
            pct = QLabel("0%")
            pct.setObjectName("Faint")
            pct.setMinimumWidth(34)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(name, i, 0)
            grid.addWidget(bar, i, 1)
            grid.addWidget(pct, i, 2)
            self.bars.append(bar)
            self.pcts.append(pct)

        self.sub = QLabel("")
        self.sub.setObjectName("Faint")
        freeze_label(self.sub, 3, 11)
        self.sub.setVisible(False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 9, 11, 11)
        lay.setSpacing(3)
        lay.addLayout(title_row)
        lay.addLayout(head_row)
        lay.addWidget(self.progress)
        lay.addLayout(grid)
        lay.addWidget(self.sub)

    # ---------------------------------------------------------------
    def _set_pred(self, text: str, color: Optional[str] = None) -> None:
        self.pred.setText(text)
        set_style_cached(self.pred, f"font-size: 17px; font-weight: 700; "
                                    f"color: {color or PALETTE['text_faint']};")

    def _set_bars(self, probs, faint: bool = False) -> None:
        n = len(self.class_names)
        for i in range(n):
            v = float(probs[i]) if probs is not None and i < len(probs) else 0.0
            c = PALETTE["text_faint"] if faint else _severity_color(self.key, i, n)
            self.bars[i].set_value(v, c)
            self.pcts[i].setText(f"{v * 100:.0f}%")

    def set_sub(self, text: str) -> None:
        if self.sub.text() != text:
            self.sub.setText(text)
            self.sub.setToolTip(text)
        # Thẻ Buồn ngủ luôn giữ chỗ cho dòng phụ -> chiều cao không đổi giữa các giai đoạn.
        self.sub.setVisible(bool(text) or self.key == "drowsy")

    def update_output(self, out) -> None:
        """out : HeadOutput"""
        n = len(self.class_names)
        self._set_pred(out.pred_name, _severity_color(self.key, out.pred_index, n))
        self.conf.setText(f"tin cậy {out.confidence * 100:.0f}%")
        self._set_bars(out.probs)

    def set_idle(self, text: str = "—") -> None:
        self._set_pred(text)
        self.conf.setText("")
        self.progress.set_value(0.0)
        self._set_bars(None)

    # ---------------- thẻ Buồn ngủ ----------------
    def update_drowsy(self, out, st, show_lstm: bool = True) -> None:
        """out: HeadOutput theo cửa sổ 1 phút (hoặc None); st: DrowsyState."""
        phase = getattr(st, "phase", "idle")
        if phase != "calibrating":
            self.progress.set_value(0.0)
        if phase == "unavailable":
            self.window_tag.setText("")
            self.set_idle("chưa có mô hình")
            self.set_sub("Chạy research_v2\\EXPORT_APP_MODELS.bat rồi mở lại app.")
            return
        if phase == "idle":
            self.window_tag.setText("")
            self.set_idle("chưa có mức nền")
            self.set_sub("Bấm “Đo lại mức nền” ở bảng điều khiển (ngồi tỉnh táo, nhìn màn hình).")
            return
        if phase == "calibrating":
            self.window_tag.setText("ĐO MỨC NỀN")
            self._set_pred(f"đang đo mức nền · {st.calib_progress * 100:.0f}%", PALETTE["accent"])
            self.conf.setText(f"{st.calib_valid_s:.0f}/{st.calib_target_s:.0f} s")
            self.progress.set_value(st.calib_progress, PALETTE["accent"])
            self._set_bars(None)
            self.set_sub("Ngồi tự nhiên, TỈNH TÁO, nhìn màn hình như bình thường. "
                         f"Đã lấy {st.calib_windows} cửa sổ 10 s. Chỉ tính lúc thấy mặt thật.")
            return
        # ready
        self.window_tag.setText("CỬA SỔ 1 PHÚT")
        parts = []
        if out is None:
            self._set_pred(f"đang tích luỹ · {st.minute_chunks}/3 đoạn")
            self.conf.setText("")
            self._set_bars(st.chunk_hgb, faint=True)
        else:
            self.update_output(out)
            self.conf.setText(f"tin cậy {out.confidence * 100:.0f}% · {st.minute_chunks} đoạn")
        if st.chunk_hgb is not None:
            parts.append(f"10 s gần nhất: {_argmax_text(self.class_names, st.chunk_hgb)}")
        if show_lstm and st.minute_lstm is not None:
            parts.append(f"LSTM đối chiếu (1 phút): {_argmax_text(self.class_names, st.minute_lstm)}")
        if st.session_hgb is not None and st.session_chunks >= 6:
            parts.append(f"cả phiên: {_argmax_text(self.class_names, st.session_hgb)}")
        if st.baseline_source:
            parts.append(f"mức nền: {st.baseline_source}")
        self.set_sub(" · ".join(parts))


class StatePanel(QWidget):
    """Chứa các `HeadCard`. Danh sách đầu chỉ biết được SAU KHI mô hình nạp xong."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(8)
        self.cards: Dict[str, HeadCard] = {}
        self.show_lstm = True

        self._empty = QLabel("Chưa nạp mô hình.")
        self._empty.setObjectName("Faint")
        self._empty.setWordWrap(True)
        self._lay.addWidget(self._empty)

    def build(self, heads_info: Dict[str, dict]) -> None:
        for c in self.cards.values():
            self._lay.removeWidget(c)
            c.deleteLater()
        self.cards.clear()
        self._empty.setVisible(not heads_info)
        if not heads_info:
            self._empty.setText("Chưa có mô hình trong thư mục models/ — chạy "
                                "research_v2\\EXPORT_APP_MODELS.bat trên máy có dữ liệu. "
                                "Các chỉ số sinh lý và điểm tập trung vẫn hoạt động.")
        for key, info in heads_info.items():
            card = HeadCard(key, info.get("label", key),
                            info.get("classes", []), info.get("note", ""))
            self._lay.addWidget(card)
            self.cards[key] = card
            if key == "yawn":
                card.window_tag.setText("CỬA SỔ 4 S")

    def update_heads(self, heads: Dict[str, object], drowsy_state=None) -> None:
        for key, card in self.cards.items():
            out = heads.get(key)
            if key == "drowsy" and drowsy_state is not None:
                card.update_drowsy(out, drowsy_state, self.show_lstm)
            elif out is None:
                card.set_idle("đang nạp bộ đệm")
            else:
                card.update_output(out)

    def set_all_idle(self) -> None:
        for c in self.cards.values():
            c.set_idle()
            c.set_sub("")
