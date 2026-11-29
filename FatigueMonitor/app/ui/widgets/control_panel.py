# -*- coding: utf-8 -*-
"""
control_panel.py — Bảng điều khiển: camera, phiên, mức nền tỉnh táo, độ nhạy, lớp phủ.
=============================================================================
Widget này KHÔNG tự thực hiện hành động nào — nó chỉ PHÁT TÍN HIỆU. Mọi việc điều
phối luồng do `MainWindow` làm. Tách như vậy để bảng điều khiển không cần biết gì về
`CameraWorker` hay `InferenceWorker`, và có thể đem sang dự án khác gần như nguyên vẹn.

MỘT QUYẾT ĐỊNH GIAO DIỆN ĐÁNG GIẢI THÍCH — NÚT BẮT ĐẦU/DỪNG LÀ MỘT:
Hai nút riêng thì lúc nào cũng có một cái vô nghĩa đang sáng. Một nút đổi nhãn và
đổi màu theo trạng thái loại bỏ hẳn khả năng bấm nhầm.
"""
from __future__ import annotations

import os
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QVBoxLayout)

from ...core.video_source import VIDEO_EXTENSIONS
from ...utils.camera_scan import COMMON_RESOLUTIONS, CameraInfo
from ..theme import PALETTE


def _section(title: str) -> QLabel:
    lbl = QLabel(title)
    lbl.setObjectName("CardTitle")
    return lbl


class ControlPanel(QFrame):
    # -------- tín hiệu --------
    start_requested = Signal()
    stop_requested = Signal()
    pause_toggled = Signal(bool)
    reset_requested = Signal()
    calibrate_requested = Signal()

    scan_requested = Signal()
    camera_changed = Signal(int, int, int)      # index, width, height
    mirror_toggled = Signal(bool)
    file_requested = Signal(str)                # đường dẫn file video
    webcam_requested = Signal()                 # quay lại webcam
    loop_toggled = Signal(bool)

    focus_window_changed = Signal(float)        # giây
    focus_baseline_requested = Signal()

    baseline_calibrate_requested = Signal(float)   # giây
    baseline_load_requested = Signal()
    baseline_seconds_changed = Signal(float)
    alert_changed = Signal(float, float, bool)  # threshold, dwell, sound
    overlay_changed = Signal(dict)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.config = config
        self._cameras: List[CameraInfo] = []
        self._running = False
        self._building = True       # chặn tín hiệu trong lúc dựng widget

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 11, 12, 12)
        lay.setSpacing(9)

        lay.addWidget(_section("NGUỒN VIDEO"))
        lay.addLayout(self._build_camera_section())
        lay.addSpacing(2)
        lay.addWidget(self._hline())

        lay.addWidget(_section("PHIÊN GIÁM SÁT"))
        lay.addLayout(self._build_session_section())
        lay.addSpacing(2)
        lay.addWidget(self._hline())

        lay.addWidget(_section("ĐIỂM TẬP TRUNG"))
        lay.addLayout(self._build_focus_section())
        lay.addSpacing(2)
        lay.addWidget(self._hline())

        # Khối MỨC NỀN: mặc định ẨN — app tự dùng mức nền đã lưu của nguồn, chưa có thì tự
        # đo (đo lại: Ctrl+B). Bật lại bằng "show_baseline_controls": true trong config.json.
        self.baseline_box = QFrame()
        bl = QVBoxLayout(self.baseline_box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(9)
        bl.addWidget(_section("MỨC NỀN TỈNH TÁO (ĐẦU BUỒN NGỦ)"))
        bl.addLayout(self._build_baseline_section())
        bl.addSpacing(2)
        bl.addWidget(self._hline())
        self.baseline_box.setVisible(bool(getattr(self.config.drowsy,
                                                  "show_baseline_controls", False)))
        lay.addWidget(self.baseline_box)

        lay.addWidget(_section("HIỆU CHỈNH CÁ NHÂN"))
        self.calib_btn = QPushButton("◉  Hiệu chỉnh mắt (8 giây)")
        self.calib_btn.setObjectName("GhostButton")
        self.calib_btn.setToolTip(
            "Đo EAR của CHÍNH BẠN lúc mở mắt và lúc nhắm mắt, rồi tự đặt ngưỡng nhắm mắt.\n\n"
            "Cần làm khi: app không ghi nhận lúc bạn nhắm mắt, hoặc báo nhắm mắt khi bạn\n"
            "đang mở. Ngưỡng chung 0.19 không hợp với mọi người — nhất là khi đeo kính.\n\n"
            "Cách làm: nhìn thẳng camera. Nghe 1 tiếng bíp -> nhắm mắt.\n"
            "Nghe 2 tiếng bíp -> mở mắt. Kết quả kèm chẩn đoán sẽ hiện ra sau đó.")
        self.calib_btn.clicked.connect(self.calibrate_requested.emit)
        self.calib_note = QLabel(f"ngưỡng nhắm hiện tại: {self.config.fatigue.ear_closed:.3f}")
        self.calib_note.setObjectName("Faint")
        lay.addWidget(self.calib_btn)
        lay.addWidget(self.calib_note)
        lay.addSpacing(2)
        lay.addWidget(self._hline())

        lay.addWidget(_section("NGƯỠNG CẢNH BÁO"))
        lay.addLayout(self._build_alert_section())
        lay.addSpacing(2)
        lay.addWidget(self._hline())

        lay.addWidget(_section("LỚP PHỦ TRÊN VIDEO"))
        lay.addLayout(self._build_overlay_section())

        self._building = False
        self._sync_buttons()

    # ---------------- các khối ----------------
    @staticmethod
    def _hline() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {PALETTE['border_soft']}; border: none;")
        return line

    def _build_camera_section(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(6)

        self.camera_combo = QComboBox()
        self.camera_combo.setToolTip(
            "Danh sách camera dò được. Bấm nút làm mới bên cạnh nếu vừa cắm webcam rời.")
        self.camera_combo.addItem("Đang dò camera…", -1)
        self.camera_combo.currentIndexChanged.connect(self._emit_camera)

        self.scan_btn = QPushButton("⟳")
        self.scan_btn.setObjectName("GhostButton")
        self.scan_btn.setFixedWidth(38)
        self.scan_btn.setToolTip("Dò lại danh sách camera")
        self.scan_btn.clicked.connect(self.scan_requested.emit)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.camera_combo, 1)
        row.addWidget(self.scan_btn)
        v.addLayout(row)

        self.res_combo = QComboBox()
        for w, h, note in COMMON_RESOLUTIONS:
            self.res_combo.addItem(f"{w}×{h} — {note}", (w, h))
        self.res_combo.setCurrentIndex(1)
        self.res_combo.setToolTip(
            "Độ phân giải YÊU CẦU camera. Nếu thiết bị không hỗ trợ, driver sẽ tự chọn "
            "mức gần nhất — độ phân giải THỰC hiển thị ở thanh trạng thái.\n"
            "Lưu ý: ảnh đưa vào mô hình luôn được CẮT GIỮA về tỉ lệ 4:3 (giống video lúc\n"
            "huấn luyện) rồi đưa về 600×600. Hai dải tối hai bên video là phần mô hình\n"
            "không nhìn thấy — hãy ngồi trong vùng sáng ở giữa.")
        self.res_combo.currentIndexChanged.connect(self._emit_camera)
        v.addWidget(self.res_combo)

        self.mirror_chk = QCheckBox("Lật gương (nhìn tự nhiên hơn)")
        self.mirror_chk.setChecked(self.config.camera.mirror)
        self.mirror_chk.setToolTip("Chỉ áp dụng cho webcam. Video quay sẵn luôn giữ nguyên.")
        self.mirror_chk.toggled.connect(self.mirror_toggled.emit)
        v.addWidget(self.mirror_chk)

        # ---- nguồn file video quay sẵn ----
        self.file_btn = QPushButton("📂  Mở file video…")
        self.file_btn.setObjectName("GhostButton")
        self.file_btn.setToolTip(
            "Phân tích video quay sẵn (.mp4 / .avi / .mov), khuyến nghị 16:9 ngang.\n"
            "Video được phát đúng tốc độ gốc (FPS của file) — không đọc dồn — nên mọi\n"
            "phép đo theo thời gian (PERCLOS 30 s, cửa sổ 4 s / 10 s, điểm tập trung) giữ đúng.\n"
            "Khi máy không kịp xử lý, app bỏ bớt khung để bám thời gian thực.")
        self.file_btn.clicked.connect(self._pick_file)
        self.webcam_btn = QPushButton("↩  Webcam")
        self.webcam_btn.setObjectName("GhostButton")
        self.webcam_btn.setToolTip("Quay lại dùng webcam đang chọn ở trên.")
        self.webcam_btn.clicked.connect(self.webcam_requested.emit)
        self.webcam_btn.setEnabled(False)
        frow = QHBoxLayout()
        frow.setSpacing(6)
        frow.addWidget(self.file_btn, 1)
        frow.addWidget(self.webcam_btn)
        v.addLayout(frow)

        self.loop_chk = QCheckBox("Lặp lại khi hết video")
        self.loop_chk.setChecked(bool(self.config.camera.file_loop))
        self.loop_chk.setToolTip("Tắt: hết video thì phiên tự kết thúc và hiện tóm tắt.")
        self.loop_chk.toggled.connect(self.loop_toggled.emit)
        v.addWidget(self.loop_chk)

        self.source_label = QLabel("Nguồn: webcam")
        self.source_label.setObjectName("Faint")
        self.source_label.setWordWrap(True)
        v.addWidget(self.source_label)
        return v

    def _pick_file(self) -> None:
        start = os.path.dirname(self.config.camera.file_path or "") or os.path.expanduser("~")
        pattern = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file video", start, f"Video ({pattern});;Tất cả (*.*)")
        if path:
            self.file_requested.emit(path)

    def _build_focus_section(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("Cửa sổ trượt")
        lbl.setObjectName("Faint")
        self.focus_win_combo = QComboBox()
        for sec in (30, 60, 120):
            self.focus_win_combo.addItem(f"{sec} giây", float(sec))
        pos = self.focus_win_combo.findData(float(self.config.focus.window_s))
        self.focus_win_combo.setCurrentIndex(pos if pos >= 0 else 1)
        self.focus_win_combo.setToolTip(
            "Điểm tập trung tính trên bao nhiêu giây gần nhất.\n"
            "Ngắn = phản ứng nhanh nhưng dao động; dài = mượt nhưng chậm.")
        self.focus_win_combo.currentIndexChanged.connect(
            lambda _i: self.focus_window_changed.emit(float(self.focus_win_combo.currentData())))
        row.addWidget(lbl)
        row.addWidget(self.focus_win_combo, 1)
        v.addLayout(row)
        self.baseline_btn = QPushButton("⌖  Lấy lại tư thế chuẩn")
        self.baseline_btn.setObjectName("GhostButton")
        self.baseline_btn.setToolTip(
            "Ngồi đúng tư thế làm việc, NHÌN VÀO MÀN HÌNH rồi bấm. App lấy 10 giây tiếp\n"
            "theo làm chuẩn — độ lệch đầu/mắt được đo so với chuẩn này. Cần làm lại khi\n"
            "dời camera hoặc đổi chỗ ngồi.")
        self.baseline_btn.clicked.connect(self.focus_baseline_requested.emit)
        v.addWidget(self.baseline_btn)
        return v

    # ---------------- nguồn video: API từ MainWindow ----------------
    def set_source_file(self, name: Optional[str]) -> None:
        """name = None -> đang dùng webcam."""
        self.webcam_btn.setEnabled(name is not None)
        self.mirror_chk.setEnabled(name is None)
        self.source_label.setText(f"Đang phát: {name}" if name else "Nguồn: webcam")

    def set_progress(self, name: str, pos: float, dur: float, fps: float = 0.0) -> None:
        def mmss(x):
            x = max(0, int(x))
            return f"{x // 60:02d}:{x % 60:02d}"
        tail = f" / {mmss(dur)}" if dur > 0 else ""
        f = f" · {fps:.0f} FPS" if fps else ""
        self.source_label.setText(f"Đang phát: {name} · {mmss(pos)}{tail}{f}")

    def _build_session_section(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(6)

        self.start_btn = QPushButton("▶  BẮT ĐẦU")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setMinimumHeight(38)
        self.start_btn.clicked.connect(self._on_start_stop)
        v.addWidget(self.start_btn)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.pause_btn = QPushButton("⏸  Tạm dừng")
        self.pause_btn.setObjectName("GhostButton")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._on_pause)
        self.reset_btn = QPushButton("↺  Phiên mới")
        self.reset_btn.setObjectName("GhostButton")
        self.reset_btn.setToolTip(
            "Xoá bộ đệm, thống kê và biểu đồ để bắt đầu đo lại — camera vẫn chạy.")
        self.reset_btn.clicked.connect(self.reset_requested.emit)
        row.addWidget(self.pause_btn)
        row.addWidget(self.reset_btn)
        v.addLayout(row)
        return v

    def _build_baseline_section(self) -> QVBoxLayout:
        """
        Research_v2: mô hình Buồn ngủ chỉ tổng quát hoá sang người mới khi đặc trưng được
        chuẩn hoá theo MỨC NỀN của chính người đó (UTA: 0,40–0,45 -> 0,558 ở đoạn 10 s,
        0,580 ở cửa sổ 1 phút). Mức nền = vài phút đầu, lúc người dùng còn tỉnh táo.
        """
        v = QVBoxLayout()
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("Thời gian đo")
        lbl.setObjectName("Faint")
        self.base_spin = QDoubleSpinBox()
        self.base_spin.setRange(1.0, 5.0)
        self.base_spin.setSingleStep(0.5)
        self.base_spin.setDecimals(1)
        self.base_spin.setSuffix(" phút")
        self.base_spin.setValue(float(self.config.drowsy.calib_seconds) / 60.0)
        self.base_spin.setToolTip(
            "Thời gian HIỆN DIỆN HỢP LỆ (thấy mặt thật) dùng để đo mức nền.\n"
            "Nghiên cứu dùng 1/3 đầu video Tỉnh táo (~3 phút) mỗi người. Mặc định 2 phút\n"
            "cho demo; dài hơn = mức nền ổn định hơn.")
        self.base_spin.valueChanged.connect(self._on_base_seconds)
        row.addWidget(lbl)
        row.addWidget(self.base_spin, 1)
        v.addLayout(row)

        brow = QHBoxLayout()
        brow.setSpacing(6)
        self.base_btn = QPushButton("◎  Đo lại mức nền")
        self.base_btn.setObjectName("GhostButton")
        self.base_btn.setToolTip(
            "Ngồi tự nhiên, TỈNH TÁO, nhìn màn hình như lúc làm việc bình thường.\n"
            "Trong lúc đo, đầu Buồn ngủ chưa kết luận; các chỉ số khác vẫn chạy.")
        self.base_btn.clicked.connect(
            lambda: self.baseline_calibrate_requested.emit(self.base_spin.value() * 60.0))
        self.base_load_btn = QPushButton("⤓  Dùng mức nền đã lưu")
        self.base_load_btn.setObjectName("GhostButton")
        self.base_load_btn.setToolTip(
            "Nạp mức nền đã lưu của nguồn hiện tại (profiles/baselines/).\n"
            "Chỉ dùng khi CÙNG người, cùng chỗ ngồi và cùng camera.")
        self.base_load_btn.clicked.connect(self.baseline_load_requested.emit)
        brow.addWidget(self.base_btn, 1)
        brow.addWidget(self.base_load_btn, 1)
        v.addLayout(brow)


        self.base_note = QLabel("chưa có mức nền")
        self.base_note.setObjectName("Faint")
        self.base_note.setWordWrap(True)
        v.addWidget(self.base_note)
        return v

    def _on_base_seconds(self, minutes: float) -> None:
        if not self._building:
            self.baseline_seconds_changed.emit(float(minutes) * 60.0)

    def set_baseline_note(self, text: str) -> None:
        self.base_note.setText(text)

    def _build_alert_section(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(6)

        self.thr_value = QLabel(f"{self.config.alert.threshold * 100:.0f}%")
        self.thr_value.setStyleSheet(
            f"color: {PALETTE['warn']}; font-weight: 700; font-size: 15px;")
        thr_row = QHBoxLayout()
        lbl = QLabel("Ngưỡng nhạy")
        lbl.setObjectName("Faint")
        thr_row.addWidget(lbl)
        thr_row.addStretch(1)
        thr_row.addWidget(self.thr_value)
        v.addLayout(thr_row)

        self.thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.thr_slider.setRange(30, 95)
        self.thr_slider.setValue(int(self.config.alert.threshold * 100))
        self.thr_slider.setToolTip(
            "Điểm mệt mỏi phải vượt mức này mới tính là bất thường.\n"
            "Hạ thấp = nhạy hơn nhưng nhiều báo động giả.")
        self.thr_slider.valueChanged.connect(self._on_alert_change)
        v.addWidget(self.thr_slider)

        dwell_row = QHBoxLayout()
        dwell_row.setSpacing(6)
        d_lbl = QLabel("Giữ liên tục")
        d_lbl.setObjectName("Faint")
        self.dwell_spin = QDoubleSpinBox()
        self.dwell_spin.setRange(0.5, 30.0)
        self.dwell_spin.setSingleStep(0.5)
        self.dwell_spin.setDecimals(1)
        self.dwell_spin.setSuffix(" giây")
        self.dwell_spin.setValue(self.config.alert.dwell_seconds)
        self.dwell_spin.setToolTip(
            "Phải vượt ngưỡng LIÊN TỤC bấy nhiêu giây mới phát cảnh báo.\n"
            "Đây là bộ lọc chống báo động giả quan trọng nhất — một nhịp nhiễu\n"
            "ngắn sẽ không làm đồng hồ chạy đủ.")
        self.dwell_spin.valueChanged.connect(self._on_alert_change)
        dwell_row.addWidget(d_lbl)
        dwell_row.addWidget(self.dwell_spin, 1)
        v.addLayout(dwell_row)

        self.sound_chk = QCheckBox("Phát âm thanh khi cảnh báo")
        self.sound_chk.setChecked(self.config.alert.sound_enabled)
        self.sound_chk.toggled.connect(self._on_alert_change)
        v.addWidget(self.sound_chk)

        self.test_btn = QPushButton("Thử cảnh báo")
        self.test_btn.setObjectName("GhostButton")
        v.addWidget(self.test_btn)
        return v

    def _build_overlay_section(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(4)
        self.chk_bbox = QCheckBox("Khung khuôn mặt")
        self.chk_lmk = QCheckBox("Điểm mắt / miệng / mống mắt")
        self.chk_mesh = QCheckBox("Lưới 468 điểm (nặng CPU)")
        self.chk_hud = QCheckBox("Bảng chỉ số trên video")
        self.chk_bbox.setChecked(self.config.ui.show_bbox)
        self.chk_lmk.setChecked(self.config.ui.show_landmarks)
        self.chk_mesh.setChecked(self.config.ui.show_mesh)
        self.chk_hud.setChecked(self.config.ui.show_hud)
        for c in (self.chk_bbox, self.chk_lmk, self.chk_mesh, self.chk_hud):
            c.toggled.connect(self._emit_overlay)
            v.addWidget(c)
        return v

    # ---------------- xử lý ----------------
    def _on_start_stop(self) -> None:
        if self._running:
            self.stop_requested.emit()
        else:
            self.start_requested.emit()

    def _on_pause(self, checked: bool) -> None:
        self.pause_btn.setText("▶  Tiếp tục" if checked else "⏸  Tạm dừng")
        self.pause_toggled.emit(checked)

    def _on_alert_change(self, *_) -> None:
        thr = self.thr_slider.value() / 100.0
        self.thr_value.setText(f"{self.thr_slider.value()}%")
        if not self._building:
            self.alert_changed.emit(thr, self.dwell_spin.value(), self.sound_chk.isChecked())

    def _emit_overlay(self, *_) -> None:
        if self._building:
            return
        self.overlay_changed.emit({
            "show_bbox": self.chk_bbox.isChecked(),
            "show_landmarks": self.chk_lmk.isChecked(),
            "show_mesh": self.chk_mesh.isChecked(),
            "show_hud": self.chk_hud.isChecked(),
        })

    def _emit_camera(self, *_) -> None:
        if self._building:
            return
        idx = self.camera_combo.currentData()
        if idx is None or idx < 0:
            return
        res = self.res_combo.currentData() or (1280, 720)
        self.camera_changed.emit(int(idx), int(res[0]), int(res[1]))

    # ---------------- API từ MainWindow ----------------
    def set_cameras(self, cameras: List[CameraInfo], keep_index: Optional[int] = None) -> None:
        self._building = True
        self._cameras = cameras
        self.camera_combo.clear()
        if not cameras:
            self.camera_combo.addItem("Không tìm thấy camera nào", -1)
        else:
            for c in cameras:
                self.camera_combo.addItem(c.display_name, c.index)
            target = keep_index if keep_index is not None else cameras[0].index
            pos = self.camera_combo.findData(target)
            self.camera_combo.setCurrentIndex(max(0, pos))
        self._building = False

    def set_scanning(self, scanning: bool) -> None:
        self.scan_btn.setEnabled(not scanning)
        self.scan_btn.setText("…" if scanning else "⟳")

    def set_running(self, running: bool) -> None:
        self._running = running
        self._sync_buttons()

    def current_camera_index(self) -> int:
        data = self.camera_combo.currentData()
        return int(data) if data is not None and data >= 0 else 0

    def current_resolution(self) -> tuple:
        return self.res_combo.currentData() or (1280, 720)

    def _sync_buttons(self) -> None:
        if self._running:
            self.start_btn.setText("■  DỪNG")
            self.start_btn.setObjectName("DangerButton")
        else:
            self.start_btn.setText("▶  BẮT ĐẦU")
            self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)

        self.pause_btn.setEnabled(self._running)
        self.reset_btn.setEnabled(self._running)
        if hasattr(self, 'calib_btn'):
            self.calib_btn.setEnabled(self._running)
        if hasattr(self, 'base_btn'):
            self.base_btn.setEnabled(self._running)
            self.base_load_btn.setEnabled(self._running)
        if not self._running and self.pause_btn.isChecked():
            self.pause_btn.setChecked(False)
        self.camera_combo.setEnabled(True)
        self.res_combo.setEnabled(True)
