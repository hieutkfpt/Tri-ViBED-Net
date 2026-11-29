# -*- coding: utf-8 -*-
"""
main_window.py — Cửa sổ chính: dựng giao diện và nối TOÀN BỘ Signal/Slot.
==========================================================================
Đây là nơi duy nhất biết về CẢ HAI luồng nền. Camera, suy luận, nhật ký và các widget
đều không tham chiếu lẫn nhau — chúng chỉ nói chuyện qua file này. Nhờ đó có thể thay
`VideoView` hay đổi `InferenceWorker` mà không phải sửa chỗ nào khác.

SƠ ĐỒ LUỒNG TÍN HIỆU
--------------------
  CameraWorker.frame_ready ──> MainWindow._on_frame ──> VideoView      (≈30 Hz, chỉ vẽ)
  CameraWorker ──(LatestFrameSlot)──> InferenceWorker                  (mọi khung, MediaPipe + numpy)
  InferenceWorker.update ──> MainWindow._on_update ──┬─> RadialGauge
                                                     ├─> MetricGrid
                                                     ├─> StatePanel
                                                     ├─> TimelineChart
                                                     ├─> EventLogPanel + SessionLogger
                                                     └─> VideoView.set_alert

NGUỒN VIDEO: webcam HOẶC file quay sẵn (core/video_source.py). Đổi nguồn = gửi một
`SourceSpec` mới cho CameraWorker; phía suy luận không biết khung đến từ đâu.

CHỐNG GIẢ MẠO + ĐIỂM TẬP TRUNG: InferenceWorker gửi kèm `liveness` và `focus` trong mỗi
InferenceUpdate. Giao diện chỉ hiển thị: biểu ngữ "Không phải người thật", huy hiệu trạng
thái người thật trên thanh tiêu đề, thẻ Điểm tập trung, đường xanh lá trên biểu đồ.

XEM TRƯỚC (preview): ngay khi dò xong camera, app chỉ khởi động CameraWorker — video hiện
luôn, chưa có InferenceWorker. Bấm BẮT ĐẦU thì luồng suy luận gắn vào ĐÚNG camera đang
chạy (không đóng/mở lại thiết bị); bấm DỪNG thì chỉ dừng suy luận, camera quay về xem trước.

QUY TẮC AN TOÀN ĐÃ TUÂN THỦ: KHÔNG widget nào bị chạm từ luồng nền. Mọi thứ đi qua
Signal với kết nối xếp hàng (mặc định của Qt khi hai đầu ở hai luồng khác nhau), nên
mã cập nhật giao diện luôn chạy trong luồng chính.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea,
                               QSplitter, QStatusBar, QVBoxLayout, QWidget)

from ..config import LOG_DIR, AppConfig
from ..core.alerts import Beeper
from ..core.camera_worker import CameraWorker, LatestFrameSlot
from ..core.liveness import (NO_FACE, REAL_HUMAN, SPOOF_MESSAGE, VERIFYING,
                             STATE_LABELS as LIVE_LABELS)
from ..core.video_source import SOURCE_FILE, SOURCE_WEBCAM, SourceSpec
from ..core.feature_extractor import center_crop_rect
from ..core.inference_worker import InferenceUpdate, InferenceWorker
from ..core.minute_aggregator import MinuteAggregator
from ..core.session_log import SessionLogger
from ..utils.camera_scan import CameraInfo, CameraScanner
from ..utils.drawing import draw_overlay, draw_preview
from ..utils.qt_helpers import format_hms, freeze_label, set_style_cached

from .theme import PALETTE, QSS
from .widgets.control_panel import ControlPanel
from .widgets.event_log import EventLogPanel
from .widgets.focus_card import FocusCard
from .widgets.gauge import RadialGauge
from .widgets.metric_card import MetricGrid
from .widgets.state_panel import StatePanel
from .widgets.timeline_chart import TimelineChart
from .widgets.video_view import VideoView


# ---------------------------------------------------------------------------
# Thẻ đồng hồ đo + phân rã thành phần
# ---------------------------------------------------------------------------
class GaugeCard(QFrame):
    """
    Đồng hồ + PHÂN RÃ các thành phần tạo nên điểm số.

    Phần phân rã quan trọng hơn vẻ ngoài của nó: khi điểm nhảy lên 0.8, người xem hỏi
    ngay "vì sao?". Dòng phân rã trả lời trực tiếp — vì PERCLOS, vì mô hình UTA, hay
    vì vừa ngáp.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")

        title = QLabel("MỨC ĐỘ MỆT MỎI TỔNG HỢP")
        title.setObjectName("CardTitle")

        self.gauge = RadialGauge()

        self.breakdown = QLabel("—")
        self.breakdown.setObjectName("Faint")
        self.breakdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.breakdown.setWordWrap(True)
        self.breakdown.setToolTip(
            "Ba thành phần tạo nên điểm tổng hợp (trọng số tự chuẩn hoá theo thành phần có mặt):\n"
            "  buồn ngủ — mô hình Buồn ngủ, cửa sổ 1 phút (chỉ khi đã có mức nền tỉnh táo)\n"
            "  ngáp     — mô hình Ngáp, cửa sổ 4 s\n"
            "  tín hiệu — PERCLOS / vi ngủ / hướng nhìn (không qua mô hình). Khi có mô hình\n"
            "             Ngáp, tín hiệu KHÔNG đếm ngáp nữa — mỗi cơn ngáp chỉ cộng một lần.\n"
            "Sự tập trung đo riêng ở thẻ Điểm tập trung, không trộn vào điểm này.")

        self.buffer_label = QLabel("")
        self.buffer_label.setObjectName("Faint")
        self.buffer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Hai dòng này đổi chữ liên tục -> khoá kích thước để thẻ không nhảy.
        freeze_label(self.breakdown, 1, 11)
        freeze_label(self.buffer_label, 1, 11)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(6)
        lay.addWidget(title)
        lay.addWidget(self.gauge)
        lay.addWidget(self.breakdown)
        lay.addWidget(self.buffer_label)

    def update_state(self, state, buffer_fill: float) -> None:
        self.gauge.set_value(state.score, state.level)
        c = state.components
        parts = []
        if "drowsy" in c:
            parts.append(f"buồn ngủ {c['drowsy'] * 100:.0f}")
        if "yawn" in c:
            parts.append(f"ngáp {c['yawn'] * 100:.0f}")
        parts.append(f"tín hiệu {c.get('heuristic', 0) * 100:.0f}")
        self.breakdown.setText("  ·  ".join(parts))

        if buffer_fill < 0.999:
            self.buffer_label.setText(f"bộ đệm Ngáp đang nạp… {buffer_fill * 100:.0f}%")
            set_style_cached(self.buffer_label, f"color: {PALETTE['warn']}; font-size: 11px;")
        else:
            self.buffer_label.setText("bộ đệm Ngáp đầy · 60 mẫu = 4 s")
            set_style_cached(self.buffer_label,
                             f"color: {PALETTE['text_faint']}; font-size: 11px;")

    def reset(self) -> None:
        self.gauge.reset()
        self.breakdown.setText("—")
        self.buffer_label.setText("")


# ---------------------------------------------------------------------------
# Cửa sổ chính
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """
    Màn hình GIÁM SÁT của nhân viên. Khi có `user` + `store` (bản đăng nhập), cửa sổ còn:
      • mở/đóng một phiên trong CSDL và gộp số liệu MỖI PHÚT (core/minute_aggregator.py);
      • gửi nhịp "còn sống" mỗi 5 s để trang quản trị thấy trạng thái trực tiếp;
      • nút Nghỉ giải lao / Lịch sử của tôi / Đăng xuất trên thanh tiêu đề;
      • tự BẮT ĐẦU khi tìm thấy camera.
    Không lưu hình ảnh nào — chỉ số tổng hợp.
    """
    logout_requested = Signal()

    def __init__(self, config: AppConfig, user=None, store=None):
        super().__init__()
        self.config = config
        self.user = user
        self.store = store
        self._agg = None                       # MinuteAggregator khi đang có phiên
        self._session_id: Optional[int] = None
        self._on_break = False
        self._logging_out = False
        self._auto_start_done = user is None   # chỉ tự bắt đầu cho bản đăng nhập
        self._last_hb = 0.0
        self.setWindowTitle("ViBED-Net · Giám sát mệt mỏi & suy giảm tập trung"
                            + (f" — {user['full_name']}" if user is not None else ""))
        self.resize(config.ui.window_w, config.ui.window_h)
        self.setMinimumSize(1100, 680)
        self._fit_to_screen()
        self.setStyleSheet(QSS)

        # ---- trạng thái ----
        self.slot = LatestFrameSlot()
        self.camera: Optional[CameraWorker] = None
        self.inference: Optional[InferenceWorker] = None
        self.scanner: Optional[CameraScanner] = None
        self.logger = SessionLogger(sample_period=1.0)
        self.beeper = Beeper()

        self._running = False
        self._starting = False
        self._last_update: Optional[InferenceUpdate] = None
        self._cameras: List[CameraInfo] = []
        self._alert_phase = 0.0
        self._camera_fps = 0.0
        self._last_predict_ms = 0.0
        self._device_text = "—"
        self._eye_calib_active = False
        self._baseline_phase = ""
        self._last_heads_refresh = 0.0
        # Trạng thái thiết bị camera — tách khỏi trạng thái phiên vì camera có thể chạy
        # ở chế độ xem trước khi chưa có phiên nào.
        self._cam_req: Optional[SourceSpec] = None   # nguồn đã yêu cầu mở gần nhất
        self._cam_open = False                   # nguồn đang mở và trả khung
        self._cam_pending = False                # đã yêu cầu mở, chưa có kết quả
        self._file_spec: Optional[SourceSpec] = None # đang dùng file video (None = webcam)
        self._source_info: dict = {}
        self._roi_cache: tuple = ((0, 0), None)  # ((w, h), roi) — vùng 4:3 của khung

        self._build_ui()
        self._build_shortcuts()

        # Đồng hồ giao diện: nhấp nháy viền cảnh báo + cập nhật thời lượng phiên.
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(60)

        # Dò camera ngay khi mở app — người dùng không phải bấm gì thêm.
        QTimer.singleShot(120, self.scan_cameras)

    def _fit_to_screen(self) -> None:
        """
        MacBook Air 13" chỉ có ~1440×860 điểm dùng được (trừ thanh menu + Dock): cửa sổ
        mặc định 1480×900 sẽ tràn màn hình. Thu về 96 % vùng làm việc nếu cần.
        """
        try:
            from PySide6.QtGui import QGuiApplication
            scr = QGuiApplication.primaryScreen()
            if scr is None:
                return
            g = scr.availableGeometry()
            w = min(self.width(), int(g.width() * 0.96))
            h = min(self.height(), int(g.height() * 0.96))
            self.setMinimumSize(min(1100, w), min(680, h))
            self.resize(w, h)
        except Exception:
            pass

    # ==================== Dựng giao diện ====================
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralWidget")
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(3)

        splitter.addWidget(self._build_left_pane())
        splitter.addWidget(self._build_center_pane())
        splitter.addWidget(self._build_right_pane())
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([740, 420, 320])

        wrap = QWidget()
        wl = QHBoxLayout(wrap)
        wl.setContentsMargins(10, 10, 10, 8)
        wl.addWidget(splitter)
        root.addWidget(wrap, 1)

        self.setCentralWidget(central)
        self._build_statusbar()

    def _build_header(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        bar.setFixedHeight(58)

        title = QLabel("ViBED-Net Fatigue Monitor")
        title.setObjectName("AppTitle")
        sub = QLabel("Nhận diện mệt mỏi & suy giảm tập trung · luồng sinh lý 8D · "
                     "hiệu chỉnh theo người · Windows / macOS")
        sub.setObjectName("AppSubtitle")
        tbox = QVBoxLayout()
        tbox.setContentsMargins(0, 0, 0, 0)
        tbox.setSpacing(1)
        tbox.addWidget(title)
        tbox.addWidget(sub)

        self.badge_device = QLabel("thiết bị: —")
        self.badge_device.setObjectName("Badge")
        self.badge_mode = QLabel("mức nền: —")
        self.badge_mode.setObjectName("Badge")
        self.badge_mode.setToolTip(
            "Mức nền TỈNH TÁO của người dùng — đầu Buồn ngủ chỉ kết luận sau khi có nó\n"
            "(research_v2: hiệu chỉnh theo người nâng độ chính xác trên người mới).\n\n"
            "Tự động: nguồn này (webcam / thư mục video) đã có mức nền thì dùng lại,\n"
            "chưa có thì tự đo 2 phút. Đo lại: Ctrl+B (macOS: ⌘B).")
        self.badge_fps = QLabel("0 FPS")
        self.badge_fps.setObjectName("Badge")
        self.badge_timer = QLabel("00:00:00")
        self.badge_timer.setObjectName("Badge")
        self.badge_state = QLabel("DỪNG")
        self.badge_state.setObjectName("Badge")
        self.badge_live = QLabel("người thật: —")
        self.badge_live.setObjectName("Badge")
        self.badge_live.setToolTip(
            "Chống giả mạo khuôn mặt: chớp mắt + cử động cơ mặt + độ sâu 3D\n"
            "(+ mô hình MiniFASNet nếu có file trong thư mục models/).")

        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(8)
        lay.addLayout(tbox)
        lay.addStretch(1)
        for b in (self.badge_live, self.badge_device, self.badge_mode, self.badge_fps,
                  self.badge_timer, self.badge_state):
            lay.addWidget(b)
        if self.user is not None:
            lay.addSpacing(6)
            who = QLabel(f"👤 {self.user['full_name']}")
            who.setObjectName("Muted")
            who.setToolTip(f"Tài khoản: {self.user['username']}"
                           + (f" · {self.user['department']}" if self.user["department"] else ""))
            self.break_btn = QPushButton("☕  Nghỉ giải lao")
            self.break_btn.setObjectName("GhostButton")
            self.break_btn.setCheckable(True)
            self.break_btn.setToolTip("Tạm dừng giám sát. Thời gian nghỉ KHÔNG bị tính là vắng\n"
                                      "mặt hay mất tập trung. Bấm lần nữa để quay lại làm việc.")
            self.break_btn.toggled.connect(self._on_break_toggled)
            self.break_btn.setEnabled(False)
            mine = QPushButton("📊  Lịch sử của tôi")
            mine.setObjectName("GhostButton")
            mine.clicked.connect(self._show_my_stats)
            out = QPushButton("⎋  Đăng xuất")
            out.setObjectName("GhostButton")
            out.clicked.connect(self.logout)
            for w in (who, self.break_btn, mine, out):
                lay.addWidget(w)
        return bar

    def _build_left_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 5, 0)
        lay.setSpacing(8)

        self.video = VideoView()
        lay.addWidget(self.video, 1)

        self.chart = TimelineChart(
            window_seconds=self.config.fatigue.history_seconds,
            sample_hz=self.config.inference.yawn_sample_hz)
        self.chart.set_threshold(self.config.alert.threshold)
        self.chart.setFixedHeight(216)
        lay.addWidget(self.chart)
        return pane

    def _build_center_pane(self) -> QWidget:
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(9)

        self.gauge_card = GaugeCard()
        lay.addWidget(self.gauge_card)

        self.focus_card = FocusCard(self.config.focus.window_s)
        lay.addWidget(self.focus_card)

        # --- các đầu mô hình ---
        states_card = QFrame()
        states_card.setObjectName("Card")
        sc = QVBoxLayout(states_card)
        sc.setContentsMargins(12, 10, 12, 12)
        sc.setSpacing(8)
        st_title = QLabel("KẾT QUẢ TỪNG ĐẦU MÔ HÌNH")
        st_title.setObjectName("CardTitle")
        sc.addWidget(st_title)
        self.state_panel = StatePanel()
        sc.addWidget(self.state_panel)

        # --- chỉ số sinh lý ---
        metrics_card = QFrame()
        metrics_card.setObjectName("Card")
        mc = QVBoxLayout(metrics_card)
        mc.setContentsMargins(12, 10, 12, 12)
        mc.setSpacing(8)
        m_title = QLabel("CHỈ SỐ SINH LÝ HỌC THỜI GIAN THỰC")
        m_title.setObjectName("CardTitle")
        mc.addWidget(m_title)

        self.metrics = MetricGrid()
        self.metrics.add("ear", "EAR — độ mở mắt", "",
                         tooltip="Eye Aspect Ratio. Càng nhỏ, mắt càng khép.\n"
                                 "Vạch trên thanh là ngưỡng coi như đang nhắm.")
        self.metrics.add("mar", "MAR — độ mở miệng", "",
                         tooltip="Mouth Aspect Ratio. Vạch trên thanh là ngưỡng 0.50,\n"
                                 "đúng mức đã hiệu chỉnh thực nghiệm trên dữ liệu huấn luyện.\n"
                                 "Dòng nhỏ \"đỉnh\" là MAR cao nhất trong 3 giây —\n"
                                 "nhìn vào đó khi thử ngáp.")
        self.metrics.add("perclos", "PERCLOS (30 giây)", "%",
                         tooltip="Tỉ lệ THỜI GIAN mắt nhắm trong 30 giây gần nhất.\n"
                                 "Trên 15% là dấu hiệu buồn ngủ kinh điển.")
        self.metrics.add("blink", "Nhịp chớp mắt", "/phút",
                         tooltip="Người tỉnh táo thường 12-20 lần/phút. Tăng vọt hoặc\n"
                                 "giảm mạnh đều là dấu hiệu mệt.")
        self.metrics.add("gaze", "Hướng nhìn", "", with_bar=False,
                         tooltip="Tính từ vị trí mống mắt so với hai khoé mắt — độc lập\n"
                                 "với khoảng cách tới camera.")
        self.metrics.add("pitch", "Tư thế đầu", "", with_bar=False,
                         tooltip="Tỉ lệ mũi-cằm / trán-mũi. Tăng = ngẩng lên,\n"
                                 "giảm = gục xuống.")
        self.metrics["ear"].set_marker(self.config.fatigue.ear_closed / 0.4)
        self.metrics["mar"].set_marker(self.config.fatigue.mar_yawn / 1.0)
        mc.addWidget(self.metrics)
        # Thứ tự: kết quả các mô hình ở trên, chỉ số sinh lý ở dưới.
        lay.addWidget(states_card)
        lay.addWidget(metrics_card)

        self.event_log = EventLogPanel()
        self.event_log.export_requested.connect(self.export_session)
        lay.addWidget(self.event_log, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(340)
        return scroll

    def _build_right_pane(self) -> QWidget:
        self.controls = ControlPanel(self.config)
        self.controls.start_requested.connect(self.start_session)
        self.controls.stop_requested.connect(self.stop_session)
        self.controls.pause_toggled.connect(self._on_pause)
        self.controls.reset_requested.connect(self.reset_session)
        self.controls.scan_requested.connect(self.scan_cameras)
        self.controls.camera_changed.connect(self._on_camera_changed)
        self.controls.mirror_toggled.connect(self._on_mirror)
        self.controls.baseline_calibrate_requested.connect(self._on_baseline_calibrate)
        self.controls.baseline_load_requested.connect(self._on_baseline_load)
        self.controls.baseline_seconds_changed.connect(self._on_baseline_seconds)
        self.controls.alert_changed.connect(self._on_alert_changed)
        self.controls.overlay_changed.connect(self._on_overlay_changed)
        self.controls.test_btn.clicked.connect(self._test_alert)
        self.controls.calibrate_requested.connect(self._start_calibration)
        self.controls.file_requested.connect(self.open_video_file)
        self.controls.webcam_requested.connect(self.use_webcam)
        self.controls.loop_toggled.connect(self._on_loop_toggled)
        self.controls.focus_window_changed.connect(self._on_focus_window)
        self.controls.focus_baseline_requested.connect(self._on_focus_baseline)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.controls)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(380)
        return scroll

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.status_msg = QLabel("Sẵn sàng. Chọn camera rồi bấm BẮT ĐẦU.")
        self.status_msg.setObjectName("Muted")
        self.status_perf = QLabel("")
        self.status_perf.setObjectName("Faint")
        sb.addWidget(self.status_msg, 1)
        sb.addPermanentWidget(self.status_perf)
        self.setStatusBar(sb)

    def _build_shortcuts(self) -> None:
        act_start = QAction("Bắt đầu/Dừng", self)
        act_start.setShortcut(QKeySequence("Space"))
        act_start.triggered.connect(
            lambda: self.stop_session() if self._running else self.start_session())
        self.addAction(act_start)

        act_reset = QAction("Phiên mới", self)
        act_reset.setShortcut(QKeySequence("Ctrl+R"))
        act_reset.triggered.connect(self.reset_session)
        self.addAction(act_reset)

        act_base = QAction("Đo lại mức nền tỉnh táo", self)
        act_base.setShortcut(QKeySequence("Ctrl+B"))       # macOS: ⌘B
        act_base.triggered.connect(self._recalibrate_baseline)
        self.addAction(act_base)

        act_export = QAction("Xuất nhật ký", self)
        act_export.setShortcut(QKeySequence("Ctrl+S"))
        act_export.triggered.connect(self.export_session)
        self.addAction(act_export)

    # ==================== Camera ====================
    def scan_cameras(self) -> None:
        if self.scanner is not None and self.scanner.isRunning():
            return
        if self._running or self._starting:
            # Dò camera = thử MỞ từng thiết bị; làm vậy giữa phiên sẽ tranh thiết bị với
            # luồng camera đang chạy.
            self.status_msg.setText("Hãy DỪNG phiên trước khi dò lại camera.")
            return
        # Đang xem trước webcam thì phải nhả thiết bị ra, nếu không bước thử mở sẽ báo camera
        # "không tồn tại" (DirectShow không cho hai lần mở cùng lúc). File video thì không
        # chiếm thiết bị nào — cứ để phát tiếp.
        if self._file_spec is None:
            self._stop_camera()
            self.video.show_placeholder("Dang do camera...")
        self.controls.set_scanning(True)
        self.status_msg.setText("Đang dò camera…")
        self._cameras = []

        self.scanner = CameraScanner(self.config.camera.max_scan_index)
        self.scanner.progress.connect(
            lambda i, n: self.status_msg.setText(f"Đang dò camera {i}/{n - 1}…"))
        self.scanner.finished_scan.connect(self._on_scan_done)
        self.scanner.start()

    def _on_scan_done(self, cameras: List[CameraInfo]) -> None:
        self._cameras = cameras
        self.controls.set_scanning(False)
        self.controls.set_cameras(cameras, keep_index=self.config.camera.index)
        if cameras:
            self.status_msg.setText(
                f"Tìm thấy {len(cameras)} camera: "
                + ", ".join(f"#{c.index} ({c.resolution})" for c in cameras))
            if self._file_spec is not None:
                pass                                  # đang dùng file: giữ nguyên
            elif self.config.ui.auto_preview:
                self.start_preview()
            else:
                self.video.show_placeholder("Nhan BAT DAU de mo camera")
            if not self._auto_start_done and not self._running:
                # Bản đăng nhập: nhân viên vào là bắt đầu ca giám sát luôn.
                self._auto_start_done = True
                QTimer.singleShot(900, self.start_session)
        else:
            self.video.show_placeholder("Khong tim thay camera - bam nut lam moi de do lai")
            self.status_msg.setText(
                "Không tìm thấy camera nào. Kiểm tra kết nối và quyền truy cập camera "
                "trong Cài đặt Windows → Quyền riêng tư.")

    def _on_camera_changed(self, index: int, w: int, h: int) -> None:
        self.config.camera.index = index
        self.config.camera.width = w
        self.config.camera.height = h
        if self.scanner is not None and self.scanner.isRunning():
            return      # đang dò camera — mở thiết bị lúc này sẽ tranh với bước dò
        if self._file_spec is not None:
            # Đang phát file: chọn camera trong danh sách = muốn quay lại webcam.
            self.use_webcam()
            return
        if self.camera is not None or self.config.ui.auto_preview:
            # Đang xem trước hoặc đang chạy phiên: chuyển camera ngay, không cần bấm gì.
            self._ensure_camera(index, w, h)
            self.status_msg.setText(f"Đang chuyển sang camera #{index} ({w}×{h})…")

    def _on_mirror(self, on: bool) -> None:
        self.config.camera.mirror = on
        if self.camera is not None:
            self.camera.set_mirror(on)

    # ==================== Xem trước / thiết bị camera ====================
    def start_preview(self) -> None:
        """Mở nguồn đang chọn và hiện video — CHƯA nạp mô hình, gần như không tốn GPU."""
        if self._running or self._starting:
            return
        if self._file_spec is not None:
            self._ensure_source(self._file_spec)
        elif self._cameras:
            self._ensure_camera(self.controls.current_camera_index(),
                                *self.controls.current_resolution())
        else:
            return
        self._set_badge("XEM TRƯỚC", "Badge")

    def _webcam_spec(self, index: int, w: int, h: int) -> SourceSpec:
        c = self.config.camera
        return SourceSpec(kind=SOURCE_WEBCAM, index=int(index), width=int(w), height=int(h),
                          fps=int(c.fps), backend=c.backend)

    def _ensure_camera(self, index: int, w: int, h: int) -> None:
        self._ensure_source(self._webcam_spec(index, w, h))

    def _ensure_source(self, spec: SourceSpec, force: bool = False) -> None:
        """
        Bảo đảm luồng camera đang phát đúng `spec` (webcam hoặc file). Dùng chung cho xem
        trước và phiên giám sát: nguồn đã mở đúng như yêu cầu thì KHÔNG làm gì — bấm
        BẮT ĐẦU khi đang xem trước webcam sẽ không làm video chớp tắt.
        `force=True` mở lại dù trùng — dùng để phát file LẠI TỪ ĐẦU khi bắt đầu phiên.
        """
        if self.camera is None or not self.camera.isRunning():
            self.camera = CameraWorker(self.config, self.slot)
            self.camera.frame_ready.connect(self._on_frame)
            self.camera.opened.connect(self._on_camera_opened)
            self.camera.closed.connect(self._on_camera_closed)
            self.camera.failed.connect(self._on_camera_failed)
            self.camera.fps_updated.connect(self._on_camera_fps)
            self.camera.progress.connect(self._on_source_progress)
            self.camera.source_ended.connect(self._on_source_ended)
            self.camera.set_mirror(self.config.camera.mirror)
            self._cam_open = False
            self._cam_req = None
        elif (not force and spec == self._cam_req
              and (self._cam_open or self._cam_pending)):
            return
        self._cam_req = spec
        self._cam_pending = True
        # Đặt yêu cầu mở TRƯỚC khi start(): nếu start trước, run() có thể kịp mở camera
        # mặc định trong config rồi lại phải đóng để mở nguồn được chọn.
        self.camera.request_source(spec)
        if not self.camera.isRunning():
            self.camera.start()

    # ---- file video ----
    def _file_source_spec(self, path: str) -> SourceSpec:
        c = self.config.camera
        return SourceSpec(kind=SOURCE_FILE, path=path, loop=bool(c.file_loop),
                          speed=float(c.file_speed), max_width=int(c.file_max_width))

    def open_video_file(self, path: str) -> None:
        """Chuyển sang phân tích file video. Đang chạy phiên thì kết thúc phiên cũ trước."""
        if self._running or self._starting:
            self.stop_session()
        self.config.camera.file_path = path
        self._file_spec = self._file_source_spec(path)
        self.controls.set_source_file(self._file_spec.describe())
        self._last_update = None
        self.video.set_spoof("")
        self._ensure_source(self._file_spec, force=True)
        self._set_badge("XEM TRƯỚC", "Badge")
        self.status_msg.setText(f"Đang mở {self._file_spec.describe()}… "
                                "Bấm BẮT ĐẦU để phân tích từ đầu video.")

    def use_webcam(self) -> None:
        if self._file_spec is None:
            return
        if self._running or self._starting:
            self.stop_session()
        self._file_spec = None
        self.controls.set_source_file(None)
        self._last_update = None
        if self._cameras:
            self._ensure_camera(self.controls.current_camera_index(),
                                *self.controls.current_resolution())
            self._set_badge("XEM TRƯỚC", "Badge")
        else:
            self._stop_camera()
            self.video.show_placeholder("Khong tim thay camera - bam nut lam moi de do lai")

    def _on_loop_toggled(self, on: bool) -> None:
        self.config.camera.file_loop = bool(on)
        if self._file_spec is not None:
            self._file_spec = self._file_source_spec(self._file_spec.path)
            if self.camera is not None:
                self.camera.set_loop(bool(on))
            self._cam_req = self._file_spec    # cùng file: không tính là "nguồn mới"

    def _on_source_progress(self, pos: float, dur: float) -> None:
        if self._file_spec is not None:
            self.controls.set_progress(self._file_spec.describe(), pos, dur,
                                       float(self._source_info.get("fps") or 0.0))

    def _on_source_ended(self) -> None:
        if self._running or self._starting:
            self.stop_session()
            self.status_msg.setText("Đã phát hết video — phiên kết thúc. "
                                    + self.status_msg.text())
        else:
            self.status_msg.setText("Hết video. Bấm BẮT ĐẦU để phân tích từ đầu.")

    # ---- điểm tập trung ----
    def _on_focus_window(self, seconds: float) -> None:
        self.config.focus.window_s = float(seconds)
        self.focus_card.set_window(seconds)
        if self.inference is not None:
            self.inference.set_focus_window(seconds)

    def _on_focus_baseline(self) -> None:
        if self.inference is not None:
            self.inference.request_focus_baseline()
            self.status_msg.setText("Nhìn vào màn hình — đang lấy tư thế chuẩn trong 10 giây.")

    def _stop_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            if not self.camera.wait(3000):
                self.camera.terminate()
                self.camera.wait(600)
            self.camera = None
        self._cam_open = False
        self._cam_pending = False
        self._cam_req = None
        self.slot.clear()
        self.badge_fps.setText("0 FPS")

    def _set_badge(self, text: str, obj: str) -> None:
        self.badge_state.setText(text)
        self.badge_state.setObjectName(obj)
        self._restyle(self.badge_state)

    def _train_roi(self, w: int, h: int):
        """Vùng 4:3 mà mô hình sẽ nhìn — tính một lần cho mỗi kích thước khung."""
        if not getattr(self.config.inference, "crop_to_train_aspect", True):
            return None
        size, roi = self._roi_cache
        if size != (w, h):
            roi = center_crop_rect(w, h, float(self.config.pipeline.train_aspect))
            self._roi_cache = ((w, h), roi)
        return roi

    # ==================== Vòng đời phiên ====================
    def start_session(self) -> None:
        if self._running or self._starting:
            return
        if not self._cameras and self._file_spec is None:
            QMessageBox.warning(self, "Chưa có nguồn video",
                                "Không tìm thấy camera nào. Hãy bấm nút ⟳ để dò lại, "
                                "hoặc mở một file video.")
            return

        self._starting = True
        self.controls.set_running(True)
        self.badge_state.setText("ĐANG KHỞI ĐỘNG")
        self.badge_state.setObjectName("BadgeWarn")
        self._restyle(self.badge_state)
        self.status_msg.setText("Đang khởi động…")

        self.logger.start(time.perf_counter())
        self.chart.clear()
        self.event_log.clear()
        self.gauge_card.reset()
        self.focus_card.reset()
        self._last_update = None
        self._open_db_session()

        # --- luồng camera: dùng lại nguồn đang xem trước nếu đã mở đúng ---
        # File video: LUÔN mở lại từ đầu để phân tích trọn video.
        if self._file_spec is not None:
            self._ensure_source(self._file_spec, force=True)
        else:
            idx = self.controls.current_camera_index()
            w, h = self.controls.current_resolution()
            self._ensure_camera(idx, w, h)
        # Bỏ khung cũ nằm sẵn trong ô nhớ và xoá bộ đếm "bỏ khung" tích luỹ lúc xem trước
        # (khi xem trước không ai đọc ô nhớ nên khung nào cũng bị tính là bỏ).
        self.slot.clear()

        # --- luồng suy luận ---
        self.inference = InferenceWorker(self.config, self.slot,
                                         **self._baseline_source())
        self.inference.status.connect(self.status_msg.setText)
        self.inference.ready.connect(self._on_inference_ready)
        self.inference.update.connect(self._on_update)
        self.inference.failed.connect(self._on_inference_failed)
        self.inference.warning.connect(self._on_inference_warning)
        self.inference.calibration.connect(self._on_calibration)
        self.inference.baseline.connect(self._on_baseline_event)
        self.inference.start()

        self._running = True

    def stop_session(self) -> None:
        if not self._running and not self._starting:
            return
        self._running = False
        self._starting = False
        self.status_msg.setText("Đang dừng…")

        if self.inference is not None:
            self.inference.stop()
            if not self.inference.wait(4000):
                self.inference.terminate()
                self.inference.wait(800)
            self.inference = None

        # Giữ camera chạy để quay về xem trước; chỉ đóng hẳn khi tắt xem trước.
        keep_preview = self.config.ui.auto_preview and self.camera is not None
        if keep_preview:
            self.camera.set_paused(False)
        else:
            self._stop_camera()

        self.slot.clear()
        self._last_update = None          # khung xem trước không được vẽ landmark cũ
        self.logger.stop(time.perf_counter())
        self._close_db_session()

        self.controls.set_running(False)
        if keep_preview:
            self._set_badge("XEM TRƯỚC", "Badge")
        else:
            self._set_badge("DỪNG", "Badge")
            self.video.show_placeholder("Da dung. Nhan BAT DAU de chay lai")
        self.video.set_alert(False)
        self.video.set_notice("")
        self.video.set_spoof("")
        self._eye_calib_active = False
        self._baseline_phase = ""
        self.badge_mode.setText("mức nền: —")
        self.badge_mode.setObjectName("Badge")
        self._restyle(self.badge_mode)
        self.badge_live.setText("người thật: —")
        self.badge_live.setObjectName("Badge")
        self._restyle(self.badge_live)
        self.state_panel.set_all_idle()
        self.metrics.clear_all()
        self.gauge_card.reset()
        self.focus_card.reset()

        s = self.logger.summary()
        self.status_msg.setText(
            f"Phiên kết thúc · {s['thoi_luong']} · điểm TB {s['diem_trung_binh'] * 100:.0f}% "
            f"· {s['so_lan_canh_bao']} cảnh báo, {s['so_lan_ngap']} ngáp, "
            f"{s['so_lan_vi_ngu']} vi ngủ"
            + (f" · tập trung TB {s['diem_tap_trung_trung_binh']:.0f}/100"
               if s.get('diem_tap_trung_trung_binh') is not None else "")
            + (f" · {s['so_lan_khuon_mat_khong_hop_le']} lần khuôn mặt không hợp lệ"
               if s.get('so_lan_khuon_mat_khong_hop_le') else "")
            + ". Ctrl+S để xuất nhật ký.")

    def reset_session(self) -> None:
        if not self._running:
            return
        self.logger.start(time.perf_counter())
        self.chart.clear()
        self.event_log.clear()
        self.gauge_card.reset()
        self.focus_card.reset()
        if self.inference is not None:
            self.inference.request_reset()
        self.status_msg.setText("Đã bắt đầu phiên mới.")

    def _on_pause(self, paused: bool) -> None:
        if self.camera is not None:
            self.camera.set_paused(paused)
        if self.inference is not None:
            self.inference.set_paused(paused)
        if not self._running:
            return      # nút Tạm dừng tự bỏ chọn khi DỪNG phiên — không đổi nhãn trạng thái
        self.badge_state.setText("TẠM DỪNG" if paused else "ĐANG CHẠY")
        self.badge_state.setObjectName("BadgeWarn" if paused else "BadgeOk")
        self._restyle(self.badge_state)

    # ==================== Phiên trong CSDL (bản đăng nhập) ====================
    def _open_db_session(self) -> None:
        if self.store is None or self.user is None:
            return
        import platform as _pf
        try:
            self.store.close_stale_sessions(int(self.user["id"]))
            src = self._baseline_source().get("source_label", "")
            self._session_id = self.store.start_session(int(self.user["id"]), source=src,
                                                        host=_pf.node())
            self._agg = MinuteAggregator(int(self.user["id"]), self._session_id)
            self._last_hb = 0.0
        except Exception as exc:
            self._agg = None
            self.status_msg.setText(f"⚠ Không mở được phiên trong CSDL: {exc}")
        if hasattr(self, "break_btn"):
            self.break_btn.setEnabled(True)

    def _close_db_session(self, reason: str = "dừng giám sát") -> None:
        if hasattr(self, "break_btn"):
            self.break_btn.blockSignals(True)
            self.break_btn.setChecked(False)
            self.break_btn.blockSignals(False)
            self.break_btn.setEnabled(False)
        self._on_break = False
        if self._agg is None:
            return
        try:
            self._save(self._agg.flush(time.time()), [])
            self.store.end_session(self._session_id, reason)
        except Exception:
            pass
        self._agg = None
        self._session_id = None

    def _save(self, minutes, events) -> None:
        if not minutes and not events:
            return
        try:
            if minutes:
                self.store.add_minutes(minutes)
            if events:
                self.store.add_events(events)
        except Exception as exc:
            self.status_msg.setText(f"⚠ Không ghi được CSDL: {exc}")

    def _on_break_toggled(self, on: bool) -> None:
        if self._agg is None or not self._running:
            return
        self._on_break = bool(on)
        self._save(self._agg.set_break(on, time.time()), [])
        # Nghỉ = tạm dừng camera + suy luận (khoá nút Tạm dừng để không lẫn hai trạng thái).
        self.controls.pause_btn.setChecked(on)
        self.controls.pause_btn.setEnabled(not on)
        self.break_btn.setText("▶  Quay lại làm việc" if on else "☕  Nghỉ giải lao")
        if on:
            self._set_badge("NGHỈ GIẢI LAO", "BadgeWarn")
            self.video.set_notice("Đang nghỉ giải lao — không giám sát. "
                                  "Bấm “Quay lại làm việc” để tiếp tục.")
        else:
            self._set_badge("ĐANG CHẠY", "BadgeOk")
            self.video.set_notice("")
        try:
            self.store.heartbeat(self._session_id, self._agg.live_status(),
                                 self._agg.live_focus, self._agg.live_fatigue)
        except Exception:
            pass

    def _show_my_stats(self) -> None:
        from .admin.employee_detail import MyStatsDialog
        if self.store is None or self.user is None:
            return
        MyStatsDialog(self.store, self.user, self).exec()

    def logout(self) -> None:
        if QMessageBox.question(self, "Đăng xuất",
                                "Kết thúc ca giám sát và đăng xuất?") \
                != QMessageBox.StandardButton.Yes:
            return
        self._logging_out = True
        self.close()

    # ==================== Nhận tín hiệu từ luồng nền ====================
    def _on_camera_opened(self, info: dict) -> None:
        self._cam_open = True
        self._cam_pending = False
        self._source_info = dict(info)
        if info.get("kind") == SOURCE_FILE:
            dur = float(info.get("duration") or 0.0)
            ar = info["width"] / float(info["height"] or 1)
            note = "" if abs(ar - 16 / 9) < 0.03 else f" · tỉ lệ {ar:.2f} (không phải 16:9)"
            fps_note = "" if info.get("fps_reliable", True) else " (file không ghi FPS — giả định 30)"
            self.status_msg.setText(
                f"File {info.get('name')} · {info['width']}×{info['height']} @ "
                f"{info['fps']:.2f} FPS{fps_note} · "
                + (f"{int(dur // 60):02d}:{int(dur % 60):02d}" if dur else "không rõ thời lượng")
                + note + " · phát đúng tốc độ gốc")
            if self._file_spec is not None:
                self.controls.set_progress(self._file_spec.describe(), 0.0, dur, info["fps"])
            return
        self.status_msg.setText(
            f"Camera #{info['index']} · {info['width']}×{info['height']}"
            + (f" @ {info['fps']:.0f} FPS" if info.get("fps") else ""))
        req = info.get("requested")
        if req and (req[0] != info["width"] or req[1] != info["height"]):
            self.status_msg.setText(
                self.status_msg.text()
                + f"  (đã yêu cầu {req[0]}×{req[1]}, thiết bị không hỗ trợ)")

    def _on_camera_closed(self) -> None:
        self._cam_open = False

    def _on_camera_failed(self, msg: str) -> None:
        self._cam_pending = False
        self.status_msg.setText("⚠ " + msg)
        if self._running or self._starting:
            QMessageBox.warning(self, "Lỗi camera", msg)
        else:
            # Lúc xem trước (vd. camera đang bị Zoom/Teams chiếm) chỉ báo ở thanh trạng
            # thái — một hộp thoại bật lên ngay khi mở app thì rất khó chịu.
            self.video.show_placeholder("Khong mo duoc nguon video - xem thanh trang thai")

    def _on_camera_fps(self, fps: float) -> None:
        self._camera_fps = fps
        self.badge_fps.setText(f"{fps:.0f} FPS")

    def _on_inference_ready(self, info: dict) -> None:
        self._starting = False
        self._device_text = info.get("device", "—")
        self.badge_device.setText(self._device_text)
        self.badge_device.setToolTip(
            "Bản 2026-10 chạy hoàn toàn trên CPU bằng numpy (không cần torch / GPU):\n"
            "MediaPipe mọi khung + HGB / LSTM nhỏ — đủ nhanh cho MacBook Air.")
        self._model_manifest = info.get("manifest") or {}
        self.badge_state.setText("ĐANG CHẠY")
        self.badge_state.setObjectName("BadgeOk")
        self._restyle(self.badge_state)

        self.state_panel.build(info.get("heads", {}))

        errs = info.get("errors") or {}
        if errs:
            self._on_inference_warning(
                "Một số mô hình không nạp được:\n"
                + "\n".join(f"• {k}: {v}" for k, v in errs.items()))
        else:
            lv = info.get("liveness") or {}
            tex = ("MiniFASNet: bật" if lv.get("texture")
                   else f"MiniFASNet: tắt ({lv.get('texture_note') or 'không có'})")
            self.status_msg.setText(
                f"Đã nạp {len(info.get('heads', {}))} đầu mô hình trong "
                f"{info.get('load_seconds', 0)} giây · {self._device_text} · "
                f"chống giả mạo: {'bật' if lv.get('enabled', True) else 'tắt'} · {tex}")

    def _on_inference_failed(self, msg: str) -> None:
        self._starting = False
        QMessageBox.critical(self, "Lỗi suy luận", msg)
        self.stop_session()

    def _on_inference_warning(self, msg: str) -> None:
        self.status_msg.setText("⚠ " + msg.replace("\n", " "))

    def _on_frame(self, packet) -> None:
        """Chạy ở nhịp CAMERA (~30 Hz) — chỉ vẽ, tuyệt đối không tính toán nặng."""
        u = self._last_update
        if u is None:
            # Xem trước, hoặc phiên vừa bắt đầu và mô hình còn đang nạp.
            h, w = packet.frame.shape[:2]
            self.video.show_frame(draw_preview(packet.frame, self._train_roi(w, h)))
            return
        frame = draw_overlay(
            packet.frame,
            overlay=(u.overlay if u else None),
            metrics=(u.metrics if u else None),
            live=(u.live if u else None),
            show_bbox=self.config.ui.show_bbox,
            show_landmarks=self.config.ui.show_landmarks,
            show_mesh=self.config.ui.show_mesh,
            show_hud=self.config.ui.show_hud,
            fatigue_score=(u.fatigue.score if u else 0.0),
            alert_active=(u.alert.active if u else False),
            alert_phase=self._alert_phase,
        )
        self.video.show_frame(frame)

    def _on_update(self, u: InferenceUpdate) -> None:
        """
        Chạy ở nhịp KHUNG (~20–30 Hz) kể từ khi MediaPipe được tách khỏi EfficientNet.
        Việc rẻ (chữ, số) làm mọi khung; việc nặng hơn chỉ làm khi CÓ dữ liệu mới:
          • biểu đồ     — chỉ ở khung lấy mẫu (bộ đệm biểu đồ định cỡ theo sample_hz,
                          nạp 30 điểm/giây sẽ làm cụt cửa sổ 3 phút còn chưa tới 1 phút)
          • thẻ mô hình — chỉ khi vừa dự đoán (giữa hai lần dự đoán kết quả không đổi)
        """
        self._last_update = u
        now = time.perf_counter()
        if self._agg is not None:
            closed, evts = self._agg.feed(u)
            self._save(closed, evts)

        self.gauge_card.update_state(u.fatigue, u.buffer_fill)
        self._update_metrics(u)
        # Thẻ mô hình: khi vừa dự đoán, hoặc ~3 lần/giây trong lúc đo mức nền (thanh tiến độ).
        if u.predicted_this_tick or now - self._last_heads_refresh > 0.33:
            self.state_panel.update_heads(u.fatigue.heads, u.drowsy)
            self._last_heads_refresh = now
            if u.predicted_this_tick:
                self._last_predict_ms = u.predict_ms
        self._update_baseline_ui(u.drowsy)

        if u.sampled_this_tick:
            drowsy = u.fatigue.components.get("drowsy")
            focus = (u.focus.score / 100.0
                     if (u.focus.ready and not u.liveness.is_spoof) else None)
            self.chart.append(now, u.fatigue.score, u.live.perclos, drowsy, focus)

        # --- người thật / giả mạo + điểm tập trung ---
        self.focus_card.update_state(u.focus, u.liveness, u.pose)
        self._update_liveness_badge(u.liveness)
        if u.liveness.is_spoof:
            self.video.set_spoof("⚠ " + SPOOF_MESSAGE, u.liveness.reason)
        else:
            self.video.set_spoof("")

        if u.events:
            added = self.logger.add_events(u.events)
            self.event_log.add_events(added)
            self.event_log.update_counters(self.logger.counts)

        self.logger.add_sample(now, u.fatigue.score, u.live, u.fatigue.heads,
                               focus=u.focus, liveness=u.liveness, pose=u.pose,
                               media_time=u.media_time)

        self.video.set_alert(u.alert.active, u.alert.message)
        if u.alert.triggered_now:
            self.status_msg.setText(
                f"⚠ CẢNH BÁO lúc {format_hms(self.logger.elapsed(now))} — "
                f"điểm {u.fatigue.score * 100:.0f}%")

        self.status_perf.setText(
            f"khung {u.frame_hz:.0f} Hz · mẫu {u.sample_hz:.1f} Hz · "
            f"trích {u.extract_ms:.0f} ms · suy luận {self._last_predict_ms:.0f} ms · "
            f"bỏ khung {self.slot.dropped}")

    def _update_liveness_badge(self, st) -> None:
        obj = ("BadgeOk" if st.state == REAL_HUMAN else
               "Badge" if st.state in (VERIFYING, NO_FACE) else "BadgeDanger")
        text = LIVE_LABELS.get(st.state, st.state).upper()
        if self.badge_live.text() != text:
            self.badge_live.setText(text)
        if self.badge_live.objectName() != obj:
            self.badge_live.setObjectName(obj)
            self._restyle(self.badge_live)
        self.badge_live.setToolTip(st.reason or LIVE_LABELS.get(st.state, st.state))

    def _update_metrics(self, u: InferenceUpdate) -> None:
        live = u.live
        cfg = self.config.fatigue
        if u.liveness.is_spoof:
            self.metrics["ear"].set("—", 0.0, PALETTE["text_faint"])
            self.metrics["mar"].set("—", 0.0, PALETTE["text_faint"])
            self.metrics["gaze"].set("Không hợp lệ", color=PALETTE["warn"])
            self.metrics["pitch"].set("—", color=PALETTE["text_faint"])
        elif not live.face_found:
            self.metrics["ear"].set("—", 0.0, PALETTE["text_faint"])
            self.metrics["mar"].set("—", 0.0, PALETTE["text_faint"])
            self.metrics["gaze"].set("Không thấy mặt", color=PALETTE["warn"])
            self.metrics["pitch"].set("—", color=PALETTE["text_faint"])
        else:
            ear_col = PALETTE["danger"] if live.eye_closed else PALETTE["text"]
            self.metrics["ear"].set(f"{live.ear:.3f}",
                                    min(1.0, live.ear / 0.4), ear_col)
            mar_col = PALETTE["warn"] if live.mouth_open else PALETTE["text"]
            self.metrics["mar"].set(f"{live.mar:.3f}", min(1.0, live.mar), mar_col)
            # Đỉnh 3 giây: con số tức thời nhảy 10 lần/giây, không kịp đọc giữa cơn ngáp.
            # Đỉnh vượt vạch ngưỡng = cơn ngáp ĐÃ đủ rộng; nếu vẫn không đếm thì lỗi nằm
            # ở chỗ khác (thời gian giữ), không phải ở độ há miệng.
            peak_col = PALETTE["warn"] if live.mar_peak >= cfg.mar_yawn else None
            self.metrics["mar"].set_unit(f"đỉnh {live.mar_peak:.2f}", peak_col)

            gaze_col = (PALETTE["text"] if live.gaze_state == "Chính diện"
                        else PALETTE["purple"])
            self.metrics["gaze"].set(live.gaze_state, color=gaze_col)
            self.metrics["pitch"].set(f"{live.pitch:.2f}", color=PALETTE["text"])

        p_col = (PALETTE["danger"] if live.perclos > 0.30 else
                 PALETTE["warn"] if live.perclos > 0.15 else PALETTE["ok"])
        self.metrics["perclos"].set(f"{live.perclos * 100:.1f}",
                                    min(1.0, live.perclos / 0.5), p_col)
        b = live.blink_rate_per_min
        b_col = PALETTE["warn"] if (b > 28 or (b < 6 and b > 0)) else PALETTE["text"]
        self.metrics["blink"].set(f"{b:.0f}", min(1.0, b / 40.0), b_col)

    # ==================== Mức nền tỉnh táo (đầu Buồn ngủ) ====================
    def _update_baseline_ui(self, st) -> None:
        """Huy hiệu tiêu đề, chỉ đổi khi giai đoạn/tiến độ đổi (không vẽ gì lên video)."""
        phase = getattr(st, "phase", "")
        if phase == "calibrating":
            text = f"MỨC NỀN: ĐANG ĐO {st.calib_progress * 100:.0f}%"
            obj = "BadgeWarn"
            # Không chồng khung chữ lên video: tiến độ đã có ở huy hiệu tiêu đề và thẻ Buồn ngủ.
        elif phase == "ready":
            text = f"MỨC NỀN: {st.baseline_source.upper()}" if st.baseline_source else "MỨC NỀN: SẴN SÀNG"
            obj = "BadgeOk"
        elif phase == "unavailable":
            text, obj = "MỨC NỀN: KHÔNG CÓ MÔ HÌNH", "Badge"
        elif phase == "idle":
            text, obj = "MỨC NỀN: CHƯA CÓ", "BadgeWarn"
        else:
            return
        if phase != self._baseline_phase:
            self._baseline_phase = phase
        if self.badge_mode.text() != text:
            self.badge_mode.setText(text)
        if self.badge_mode.objectName() != obj:
            self.badge_mode.setObjectName(obj)
            self._restyle(self.badge_mode)

    def _baseline_source(self) -> dict:
        """
        Khoá nguồn để lưu / tìm mức nền: webcam theo chỉ số; file theo THƯ MỤC chứa nó
        (UTA: .../31/0.mp4 và .../31/10.mp4 cùng người -> cùng mức nền).
        """
        import os
        if self._file_spec is not None and self._file_spec.path:
            folder = os.path.dirname(os.path.abspath(self._file_spec.path))
            return {"source_key": "file:" + os.path.normcase(folder),
                    "source_label": f"thư mục {os.path.basename(folder) or folder}"}
        idx = self.controls.current_camera_index()
        return {"source_key": f"webcam:{idx}", "source_label": f"camera #{idx}"}

    def _recalibrate_baseline(self) -> None:
        """Ctrl+B / ⌘B — đo lại mức nền tỉnh táo cho nguồn hiện tại."""
        if self.inference is None or not self._running:
            self.status_msg.setText("Bấm BẮT ĐẦU trước, rồi Ctrl+B để đo lại mức nền.")
            return
        self.inference.request_baseline_calibration(self.config.drowsy.baseline_seconds)

    def _on_baseline_calibrate(self, seconds: float) -> None:
        self.config.drowsy.calib_seconds = float(seconds)
        if self.inference is not None and self._running:
            self.inference.request_baseline_calibration(seconds)

    def _on_baseline_load(self) -> None:
        if self.inference is not None and self._running:
            self.inference.request_load_baseline()

    def _on_baseline_seconds(self, seconds: float) -> None:
        self.config.drowsy.calib_seconds = float(seconds)

    def _on_baseline_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "started":
            self.controls.set_baseline_note(
                f"đang đo {ev.get('seconds', 0) / 60:.1f} phút hiện diện hợp lệ…")
            self.status_msg.setText("Đang đo mức nền tỉnh táo — ngồi tự nhiên, nhìn màn hình.")
        elif kind == "done":
            note = (f"đo xong phiên này · {ev.get('windows', 0)} cửa sổ 10 s"
                    + (" · đã lưu" if ev.get("saved") else ""))
            self.controls.set_baseline_note(note)
            self.status_msg.setText("Đã đo xong và lưu mức nền tỉnh táo cho nguồn này — đầu "
                                    "Buồn ngủ bắt đầu kết luận theo cửa sổ 1 phút.")
        elif kind == "loaded":
            self.controls.set_baseline_note(
                f"dùng mức nền đã lưu {ev.get('label', '')} · {ev.get('windows', 0)} cửa sổ")
            self.status_msg.setText(
                f"Dùng mức nền đã lưu ({ev.get('label', '')}) cho nguồn này. "
                "Người khác ngồi / muốn đo lại: Ctrl+B.")
        elif kind == "error":
            self.controls.set_baseline_note(ev.get("message", ""))
            self.status_msg.setText("⚠ Mức nền: " + ev.get("message", ""))

    def _on_alert_changed(self, threshold: float, dwell: float, sound: bool) -> None:
        self.config.alert.threshold = threshold
        self.config.alert.dwell_seconds = dwell
        self.config.alert.sound_enabled = sound
        self.chart.set_threshold(threshold)
        if self.inference is not None:
            self.inference.set_alert_params(threshold, dwell, sound)

    def _on_overlay_changed(self, flags: dict) -> None:
        self.config.ui.show_bbox = flags["show_bbox"]
        self.config.ui.show_landmarks = flags["show_landmarks"]
        self.config.ui.show_mesh = flags["show_mesh"]
        self.config.ui.show_hud = flags["show_hud"]
        if self.inference is not None:
            self.inference.set_show_mesh(flags["show_mesh"])

    # ==================== Hiệu chỉnh mắt ====================
    def _start_calibration(self) -> None:
        if self.inference is None or not self._running:
            return
        self.controls.calib_btn.setEnabled(False)
        self._eye_calib_active = True
        self.status_msg.setText("Đang hiệu chỉnh mắt — làm theo hướng dẫn trên video.")
        self.inference.request_calibration()

    def _on_calibration(self, payload: dict) -> None:
        if not payload.get("done"):
            self.video.set_notice(payload.get("message", ""))
            return

        self.video.set_notice("")
        self._eye_calib_active = False
        self.controls.calib_btn.setEnabled(self._running)
        res = payload.get("result")
        if res is None:
            return

        cfg = self.config.fatigue
        self.controls.calib_note.setText(f"ngưỡng nhắm hiện tại: {cfg.ear_closed:.3f}")
        # Vạch ngưỡng trên thanh EAR phải dời theo, nếu không người xem sẽ thấy
        # vạch ở chỗ cũ và hiểu sai trạng thái mắt.
        self.metrics["ear"].set_marker(cfg.ear_closed / 0.4)

        if res.ok:
            self.status_msg.setText(
                f"Hiệu chỉnh xong · EAR mở {res.open_ear:.3f} / nhắm {res.closed_ear:.3f} "
                f"· ngưỡng mới {res.threshold:.3f}")
            QMessageBox.information(self, "Hiệu chỉnh mắt — thành công", res.verdict)
        else:
            self.status_msg.setText("Hiệu chỉnh mắt không thành công — xem hộp thoại.")
            QMessageBox.warning(self, "Hiệu chỉnh mắt — cần chú ý", res.verdict)

    def _test_alert(self) -> None:
        if self.config.alert.sound_enabled:
            self.beeper.beep(self.config.alert.beep_freq,
                             self.config.alert.beep_ms,
                             self.config.alert.beep_repeat)
        self.video.set_alert(True, "⚠ THỬ CẢNH BÁO — đây chỉ là demo âm thanh và viền đỏ")
        QTimer.singleShot(2500, lambda: self.video.set_alert(
            bool(self._last_update and self._last_update.alert.active),
            self._last_update.alert.message if self._last_update else ""))

    # ==================== Xuất nhật ký ====================
    def export_session(self) -> None:
        if not self.logger.samples:
            QMessageBox.information(
                self, "Chưa có dữ liệu",
                "Chưa ghi được mẫu nào. Hãy chạy một phiên giám sát trước khi xuất.")
            return

        default_dir = str(LOG_DIR)
        Path(default_dir).mkdir(parents=True, exist_ok=True)
        folder = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục lưu nhật ký", default_dir)
        if not folder:
            return

        base = self.logger.default_basename()
        try:
            p_csv = self.logger.export_csv(Path(folder) / f"{base}_chuoi.csv")
            p_evt = self.logger.export_events_csv(Path(folder) / f"{base}_sukien.csv")
            p_json = self.logger.export_json(
                Path(folder) / f"{base}_tomtat.json",
                extra={"thiet_bi": self._device_text,
                       "mo_hinh": {"export_id": (getattr(self, "_model_manifest", {}) or {}).get("export_id"),
                                   "buon_ngu": "HGB stats-80 hiệu chỉnh theo người, cửa sổ 1 phút",
                                   "ngap": "YawDD F (LSTM sinh lý + stats), cửa sổ 4 s"},
                       "muc_nen": {"giay": self.config.drowsy.baseline_seconds,
                                   **self._baseline_source()},
                       "nhip_mau_ngap_hz": self.config.inference.yawn_sample_hz,
                       "nguong_canh_bao": self.config.alert.threshold,
                       "nguon_video": ({"loai": "file", "duong_dan": self._file_spec.path,
                                        "fps": self._source_info.get("fps"),
                                        "thoi_luong_giay": self._source_info.get("duration")}
                                       if self._file_spec is not None else
                                       {"loai": "webcam",
                                        "camera": self.config.camera.index}),
                       "diem_tap_trung": {"cua_so_giay": self.config.focus.window_s,
                                          "trong_so": [self.config.focus.w_attention,
                                                       self.config.focus.w_alertness,
                                                       self.config.focus.w_presence]}})
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi khi xuất", str(exc))
            return

        s = self.logger.summary()
        QMessageBox.information(
            self, "Đã xuất nhật ký",
            f"Đã lưu 3 file vào:\n{folder}\n\n"
            f"• {p_csv.name} — chuỗi chỉ số theo thời gian ({len(self.logger.samples)} dòng)\n"
            f"• {p_evt.name} — danh sách sự kiện ({len(self.logger.events)} sự kiện)\n"
            f"• {p_json.name} — tóm tắt phiên\n\n"
            f"Thời lượng {s['thoi_luong']} · điểm TB {s['diem_trung_binh'] * 100:.0f}% "
            f"· đỉnh {s['diem_cao_nhat'] * 100:.0f}%")

    # ==================== Đồng hồ giao diện ====================
    def _on_ui_tick(self) -> None:
        self._alert_phase = (self._alert_phase + 0.06) % 1.0
        if self.logger.running:
            self.badge_timer.setText(format_hms(self.logger.elapsed()))
        if self._agg is not None:
            wall = time.time()
            self._save(self._agg.tick(wall), [])
            if wall - self._last_hb >= 5.0:
                self._last_hb = wall
                try:
                    self.store.heartbeat(self._session_id, self._agg.live_status(),
                                         self._agg.live_focus, self._agg.live_fatigue)
                except Exception as exc:
                    self.status_msg.setText(f"⚠ Không ghi được CSDL: {exc}")

    @staticmethod
    def _restyle(widget: QWidget) -> None:
        """Ép Qt áp lại QSS sau khi đổi objectName."""
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ==================== Đóng app ====================
    def closeEvent(self, event) -> None:
        """
        Dừng mọi luồng TRƯỚC khi cửa sổ bị huỷ. Không làm việc này, luồng nền sẽ phát
        tín hiệu tới widget đã xoá -> crash lúc thoát, kiểu lỗi rất hay gặp khi demo.
        """
        try:
            if self.scanner is not None and self.scanner.isRunning():
                self.scanner.stop()
                self.scanner.wait(1500)
            self.stop_session()
            self._close_db_session("đóng ứng dụng" if not self._logging_out else "đăng xuất")
            self._stop_camera()
            self.beeper.close()
            self.config.save()
        except Exception:
            pass
        super().closeEvent(event)
        if self._logging_out:
            self.logout_requested.emit()
