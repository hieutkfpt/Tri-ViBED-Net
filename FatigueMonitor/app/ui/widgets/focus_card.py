# -*- coding: utf-8 -*-
"""
focus_card.py — Thẻ ĐIỂM TẬP TRUNG 0–100 + trạng thái người thật / giả mạo.
=============================================================================
Đặt ngay dưới đồng hồ mệt mỏi. Hai con số trả lời hai câu hỏi khác nhau:
  • Mệt mỏi   (0–100 %, 3 mô hình LSTM)        — "người này có đang kiệt sức không?"
  • Tập trung (0–100, luật trên cửa sổ trượt)  — "người này có đang chú ý vào màn hình không?"

Ba thanh nhỏ là ba thành phần của công thức (xem core/focus.py), để người xem tự kiểm
được VÌ SAO điểm thấp: vắng mặt, nhìn ra ngoài, hay buồn ngủ.

BỐ CỤC CỐ ĐỊNH (2026-10-25): số đo tư thế đầu nằm trong 5 ô cố định (nhãn trên, số dưới)
thay cho một dòng chữ dài; mọi nhãn đổi liên tục đều bị khoá kích thước (freeze_label)
-> số nhảy 30 lần/giây nhưng khung không xê dịch.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout

from ...core.focus import (STATE_ABSENT, STATE_EYES_CLOSED, STATE_FOCUSED,
                           STATE_HEAD_DROP, STATE_INVALID, STATE_LOOKING_AWAY,
                           STATE_WARMUP, FocusState)
from ...core.liveness import (NO_FACE, REAL_HUMAN, SPOOF_MANNEQUIN_DOLL,
                              SPOOF_PHOTO_SCREEN, VERIFYING, LivenessStatus)
from ...utils.qt_helpers import freeze_label, set_style_cached
from ..theme import PALETTE
from .metric_card import LevelBar

STATE_COLORS = {
    STATE_FOCUSED: PALETTE["ok"],
    STATE_LOOKING_AWAY: PALETTE["purple"],
    STATE_EYES_CLOSED: PALETTE["danger"],
    STATE_HEAD_DROP: PALETTE["danger"],
    STATE_ABSENT: PALETTE["text_faint"],
    STATE_INVALID: PALETTE["warn"],
    STATE_WARMUP: PALETTE["text_dim"],
}
LIVE_COLORS = {
    REAL_HUMAN: PALETTE["ok"],
    VERIFYING: PALETTE["text_dim"],
    NO_FACE: PALETTE["text_faint"],
    SPOOF_MANNEQUIN_DOLL: PALETTE["danger"],
    SPOOF_PHOTO_SCREEN: PALETTE["danger"],
}


def score_color(score: float) -> str:
    if score >= 80:
        return PALETTE["ok"]
    if score >= 60:
        return "#8FD17A"
    if score >= 40:
        return PALETTE["warn"]
    return PALETTE["danger"]


class _Cell(QFrame):
    """Ô số đo cố định: nhãn nhỏ phía trên, giá trị căn giữa phía dưới."""

    def __init__(self, title: str, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        if tooltip:
            self.setToolTip(tooltip)
        t = QLabel(title)
        t.setObjectName("Faint")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        freeze_label(t, 1, 11)
        self.value = QLabel("—")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value.setStyleSheet(f"color: {PALETTE['text']}; font-size: 15px; font-weight: 700;")
        freeze_label(self.value, 1, 15)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 5, 4, 5)
        lay.setSpacing(1)
        lay.addWidget(t)
        lay.addWidget(self.value)

    def set(self, text: str, color: str = "") -> None:
        if self.value.text() != text:
            self.value.setText(text)
        set_style_cached(self.value, f"color: {color or PALETTE['text']}; "
                                     "font-size: 15px; font-weight: 700;")


class _Part(QFrame):
    """Một thành phần: nhãn + phần trăm + thanh."""

    def __init__(self, title: str, tooltip: str, parent=None):
        super().__init__(parent)
        self.setToolTip(tooltip)
        self._title = QLabel(title)
        self._title.setObjectName("Faint")
        self._value = QLabel("—")
        self._value.setStyleSheet(f"color: {PALETTE['text']}; font-weight: 600;")
        self._value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._value.setFixedWidth(44)
        freeze_label(self._title, 1, 11)
        self.bar = LevelBar()
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self._title)
        top.addStretch(1)
        top.addWidget(self._value)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        lay.addLayout(top)
        lay.addWidget(self.bar)

    def set(self, v: float, color: str) -> None:
        self._value.setText(f"{v * 100:.0f}%")
        self.bar.set_value(max(0.0, min(1.0, v)), color)


class FocusCard(QFrame):
    def __init__(self, window_s: float = 60.0, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")

        self.title = QLabel("")
        self.title.setObjectName("CardTitle")
        self.set_window(window_s)

        self.score = QLabel("—")
        self.score.setStyleSheet(f"font-size: 34px; font-weight: 800; color: {PALETTE['text']};")
        self.unit = QLabel("/100")
        self.unit.setObjectName("Unit")
        self.level = QLabel("")
        self.level.setStyleSheet(f"color: {PALETTE['text_dim']}; font-weight: 600;")
        self.state = QLabel("")
        self.state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.state.setStyleSheet(f"color: {PALETTE['text_dim']}; font-weight: 700;")

        self.score.setFixedWidth(74)
        freeze_label(self.level, 1, 13)
        self.state.setFixedWidth(150)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(5)
        head.addWidget(self.score)
        head.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignBottom)
        head.addSpacing(6)
        head.addWidget(self.level, 1, Qt.AlignmentFlag.AlignBottom)
        head.addWidget(self.state)

        self.bar = LevelBar()

        self.p_att = _Part("Chú ý (50%)",
                           "Tỉ lệ thời gian có mặt mà đầu + mắt hướng vào màn hình.\n"
                           "Liếc ngắn dưới 1,5 giây không bị tính.")
        self.p_alert = _Part("Tỉnh táo (30%)",
                             "1 − mức buồn ngủ: PERCLOS trong cửa sổ, nhắm mắt ≥ 1 s,\n"
                             "gục đầu ≥ 3 s.")
        self.p_pres = _Part("Hiện diện (20%)",
                            "Tỉ lệ thời gian có NGƯỜI THẬT trước màn hình.\n"
                            "Khuôn mặt giả (ma-nơ-canh, ảnh) không được tính.")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.addWidget(self.p_att, 0, 0)
        grid.addWidget(self.p_alert, 0, 1)
        grid.addWidget(self.p_pres, 0, 2)
        for c in range(3):
            grid.setColumnStretch(c, 1)

        # --- tư thế đầu: 5 ô cố định ---
        self.c_yaw = _Cell("Quay (yaw)", "Quay trái/phải tuyệt đối, độ")
        self.c_pitch = _Cell("Ngẩng/cúi", "Pitch tuyệt đối, độ")
        self.c_roll = _Cell("Nghiêng", "Roll tuyệt đối, độ")
        self.c_look = _Cell("Lệch nhìn", "Hướng nhìn (đầu + mắt) so với TƯ THẾ CHUẨN, độ.\n"
                                         "Vượt ±25° quá 1,5 s = nhìn ra ngoài.")
        self.c_drop = _Cell("Cúi so chuẩn", "Pitch so với tư thế chuẩn, độ.\n"
                                            "Cúi > 30° liên tục 3 s = gục đầu.")
        pose_grid = QGridLayout()
        pose_grid.setContentsMargins(0, 2, 0, 0)
        pose_grid.setHorizontalSpacing(6)
        for i, c in enumerate((self.c_yaw, self.c_pitch, self.c_roll, self.c_look, self.c_drop)):
            pose_grid.addWidget(c, 0, i)
            pose_grid.setColumnStretch(i, 1)

        self.pose = QLabel("")          # trạng thái tư thế chuẩn (1 dòng cố định)
        self.pose.setObjectName("Faint")
        freeze_label(self.pose, 1, 11)
        self.live = QLabel("")
        self.live.setStyleSheet(f"color: {PALETTE['text_dim']}; font-size: 11px;")
        freeze_label(self.live, 2, 11)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(6)
        lay.addWidget(self.title)
        lay.addLayout(head)
        lay.addWidget(self.bar)
        lay.addLayout(grid)
        lay.addLayout(pose_grid)
        lay.addWidget(self.pose)
        lay.addWidget(self.live)
        self.reset()

    # ---------------- API ----------------
    def set_window(self, seconds: float) -> None:
        self.title.setText(f"ĐIỂM TẬP TRUNG · cửa sổ {seconds:.0f} s")
        self.title.setToolTip(
            "Điểm = 100 · Hiện diện · (0,5·Chú ý + 0,3·Tỉnh táo + 0,2)\n"
            "tính trên cửa sổ trượt theo thời gian — không phụ thuộc FPS.\n"
            "Song song và độc lập với điểm mệt mỏi của 3 mô hình.")

    def update_state(self, f: FocusState, live: LivenessStatus, pose) -> None:
        col = score_color(f.score)
        if f.ready:
            self.score.setText(f"{f.score:.0f}")
            self.level.setText(f.level)
        else:
            self.score.setText(f"{f.score:.0f}" if f.window_filled > 0 else "—")
            self.level.setText(f"đang tích luỹ {f.window_filled:.0f}/{f.window_s:.0f} s")
        set_style_cached(self.score, f"font-size: 34px; font-weight: 800; color: {col};")
        self.bar.set_value(f.score / 100.0, col)

        scol = STATE_COLORS.get(f.state, PALETTE["text_dim"])
        self.state.setText(f.state)
        set_style_cached(self.state, f"color: {scol}; font-weight: 700;")

        self.p_att.set(f.attention, PALETTE["accent"])
        self.p_alert.set(f.alertness, PALETTE["ok"])
        self.p_pres.set(f.presence, PALETTE["purple"])

        if pose is not None and getattr(pose, "valid", False):
            self.c_yaw.set(f"{pose.yaw:+.0f}°")
            self.c_pitch.set(f"{pose.pitch:+.0f}°")
            self.c_roll.set(f"{pose.roll:+.0f}°")
            cfg_y = 25.0
            look_col = PALETTE["purple"] if abs(f.eff_yaw) > cfg_y else ""
            drop_col = PALETTE["danger"] if f.d_pitch > 30.0 else ""
            self.c_look.set(f"{f.eff_yaw:+.0f}°" if f.baseline_ready else "…", look_col)
            self.c_drop.set(f"{f.d_pitch:+.0f}°" if f.baseline_ready else "…", drop_col)
            txt = ("Tư thế chuẩn: đã có" if f.baseline_ready
                   else "Tư thế chuẩn: đang lấy — nhìn thẳng màn hình")
        else:
            for c in (self.c_yaw, self.c_pitch, self.c_roll, self.c_look, self.c_drop):
                c.set("—", PALETTE["text_faint"])
            txt = "Tư thế đầu: không thấy mặt"
        if self.pose.text() != txt:
            self.pose.setText(txt)

        lcol = LIVE_COLORS.get(live.state, PALETTE["text_dim"])
        extra = []
        if live.texture_real is not None:
            extra.append(f"kết cấu {live.texture_real * 100:.0f}% thật")
        if live.planar_votes or live.depth_votes:
            extra.append(f"độ sâu {live.depth_votes}↑ / phẳng {live.planar_votes}↓")
        tail = f"  ({', '.join(extra)})" if extra else ""
        ltxt = (f"● {live.label} — {live.reason}{tail}" if live.reason
                else f"● {live.label}{tail}")
        if self.live.text() != ltxt:
            self.live.setText(ltxt)
            self.live.setToolTip(ltxt)
        set_style_cached(self.live, f"color: {lcol}; font-size: 11px;")

    def reset(self) -> None:
        self.score.setText("—")
        self.level.setText("")
        self.state.setText("")
        self.bar.set_value(0.0, PALETTE["text_faint"])
        for p in (self.p_att, self.p_alert, self.p_pres):
            p._value.setText("—")
            p.bar.set_value(0.0, PALETTE["text_faint"])
        for c in (self.c_yaw, self.c_pitch, self.c_roll, self.c_look, self.c_drop):
            c.set("—", PALETTE["text_faint"])
        self.pose.setText("Tư thế đầu: —")
        self.live.setText("")
