# -*- coding: utf-8 -*-
"""
inference_worker.py — Luồng suy luận: MediaPipe mọi khung + hai đầu mô hình numpy.
===================================================================================
Đây là luồng thứ hai trong mô hình ba luồng:

    CameraThread ──(LatestFrameSlot, ghi đè)──> InferenceWorker ──(Signal)──> MainUIThread

Trạng thái nặng (MediaPipe) được KHỞI TẠO BÊN TRONG `run()`, không phải trong `__init__`:
`__init__` chạy ở luồng UI, mà MediaPipe không thread-safe.

── BẢN 2026-10: CHỈ LUỒNG SINH LÝ, KHÔNG TORCH, CHẠY ĐƯỢC TRÊN MACBOOK AIR ───────────
  Bỏ EfficientNetV2-L / Haar / chế độ FULL-LITE / đầu DAiSEE theo kết quả research_v2.
  Hai đầu, mỗi đầu đúng nhịp lúc huấn luyện:

  Ngáp (YawDD F)  — bộ đệm 60 mẫu lấy ở 15 Hz = 4 s; cứ 5 mẫu (~0,33 s) chạy lại LSTM.
  Buồn ngủ (UTA)  — DrowsinessEstimator nhận MỌI khung, tự dựng đoạn 10 s / 60 khung,
                    hiệu chỉnh theo mức nền tỉnh táo của chính người dùng, kết luận
                    theo cửa sổ 1 phút (core/drowsiness.py).

── BA NHỊP ──────────────────────────────────────────────────────────────────────────
  Nhịp camera / MediaPipe  ~30 Hz — chớp mắt, PERCLOS, chống giả mạo, điểm tập trung.
  Nhịp mẫu Ngáp            15 Hz  — KHOÁ theo YawDD.
  Nhịp đoạn Buồn ngủ       0,2 Hz — một đoạn 10 s mới mỗi 5 s.
"""
from __future__ import annotations

import time
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Deque, Dict, List, Optional

import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QThread, Signal

from ..config import BASELINE_PATH, MODELS_DIR, AppConfig, baseline_path_for, platform_label
from .alerts import AlertManager, AlertStatus, Beeper
from .calibration import EV_DONE, EV_START_CLOSE, EyeCalibrator
from .camera_worker import LatestFrameSlot
from .drowsiness import DrowsinessEstimator, DrowsyState
from .fatigue import (EVENT_ALERT, EVENT_NO_FACE, EVENT_SPOOF, FatigueAggregator,
                      FatigueState, LiveSignals, SessionEvent, SignalTracker)
from .feature_extractor import FeatureExtractor, FrameMetrics, OverlayData
from .focus import FocusScorer, FocusState
from .head_pose import HeadPose, HeadPoseEstimator
from .liveness import LivenessDetector, LivenessStatus, TextureAntiSpoof
from .model_zoo import YAWN_CLASSES, load_app_models, make_output, temporal_stats


# ---------------------------------------------------------------------------
# Gói dữ liệu gửi lên giao diện
# ---------------------------------------------------------------------------
@dataclass
class InferenceUpdate:
    frame_index: int = 0
    metrics: FrameMetrics = field(default_factory=FrameMetrics)
    overlay: OverlayData = field(default_factory=OverlayData)
    live: LiveSignals = field(default_factory=LiveSignals)
    fatigue: FatigueState = field(default_factory=FatigueState)
    alert: AlertStatus = field(default_factory=AlertStatus)
    events: List[SessionEvent] = field(default_factory=list)
    buffer_fill: float = 0.0           # 0..1 — bộ đệm 4 s của đầu Ngáp
    predicted_this_tick: bool = False
    sampled_this_tick: bool = False    # khung này có được nạp vào bộ đệm Ngáp không
    frame_hz: float = 0.0              # nhịp MediaPipe (mọi khung)
    sample_hz: float = 0.0             # nhịp lấy mẫu Ngáp thực tế
    extract_ms: float = 0.0
    predict_ms: float = 0.0
    timestamp: float = 0.0
    media_time: float = 0.0            # vị trí trong file video (giây); webcam: 0
    pose: HeadPose = field(default_factory=HeadPose)
    liveness: LivenessStatus = field(default_factory=LivenessStatus)
    focus: FocusState = field(default_factory=FocusState)
    drowsy: DrowsyState = field(default_factory=DrowsyState)


# ---------------------------------------------------------------------------
# Luồng suy luận
# ---------------------------------------------------------------------------
class InferenceWorker(QThread):
    """
    Signals
    -------
    status(str)      : thông báo tiến trình khởi tạo ("Đang nạp …")
    ready(object)    : dict mô tả trạng thái sau khi nạp xong (nền tảng, đầu, lỗi)
    update(object)   : InferenceUpdate — phát MỖI khung đã xử lý
    failed(str)      : lỗi nghiêm trọng, luồng dừng
    warning(str)     : cảnh báo không chết người
    calibration(obj) : hiệu chỉnh MẮT — {'message'} rồi {'done', 'result'}
    baseline(obj)    : mức nền TỈNH TÁO — {'event': 'started'|'done'|'loaded'|'error', ...}
    """

    status = Signal(str)
    ready = Signal(object)
    update = Signal(object)
    failed = Signal(str)
    warning = Signal(str)
    calibration = Signal(object)
    baseline = Signal(object)

    def __init__(self, config: AppConfig, slot: LatestFrameSlot, parent=None,
                 source_key: str = "webcam:0", source_label: str = "webcam"):
        super().__init__(parent)
        self.config = config
        self.slot = slot
        # Nguồn video của phiên — mức nền được lưu / tìm lại theo khoá này.
        self.source_key = source_key
        self.source_label = source_label
        self._baseline_file = baseline_path_for(source_key)

        self._mutex = QMutex()
        self._running = False
        self._paused = False
        self._reset_requested = False
        self._calib_requested = False
        self._calib: Optional[EyeCalibrator] = None
        self._want_mesh = bool(config.ui.show_mesh)

        # Cấu hình có thể chỉnh nóng từ giao diện
        self._alert_threshold = config.alert.threshold
        self._alert_dwell = config.alert.dwell_seconds
        self._sound_enabled = config.alert.sound_enabled
        self._weights_dirty = False
        self._baseline_request: Optional[str] = None     # "calibrate" | "load"
        self._baseline_seconds = float(config.drowsy.calib_seconds)

        # Khởi tạo trong run()
        self._extractor: Optional[FeatureExtractor] = None
        self._tracker: Optional[SignalTracker] = None
        self._aggregator: Optional[FatigueAggregator] = None
        self._alerts: Optional[AlertManager] = None
        self._drowsy: Optional[DrowsinessEstimator] = None
        self._models = None

        T = config.pipeline.num_frames
        self._buf_eye: Deque[np.ndarray] = deque(maxlen=T)
        self._last_heads: Dict[str, object] = {}
        self._samples_since_predict = 0

        # Chống giả mạo + điểm tập trung (khởi tạo trong run()).
        self._pose_est: Optional[HeadPoseEstimator] = None
        self._liveness: Optional[LivenessDetector] = None
        self._focus: Optional[FocusScorer] = None
        self._focus_window = float(config.focus.window_s)
        self._baseline_reset = False

    # ================= API gọi từ luồng UI =================
    def stop(self) -> None:
        with QMutexLocker(self._mutex):
            self._running = False

    def set_paused(self, paused: bool) -> None:
        with QMutexLocker(self._mutex):
            self._paused = bool(paused)

    def request_reset(self) -> None:
        """Xoá bộ đệm + thống kê (bắt đầu phiên mới) — GIỮ mức nền tỉnh táo."""
        with QMutexLocker(self._mutex):
            self._reset_requested = True

    def request_calibration(self) -> None:
        """Bắt đầu hiệu chỉnh ngưỡng nhắm mắt (xem core/calibration.py)."""
        with QMutexLocker(self._mutex):
            self._calib_requested = True

    def request_baseline_calibration(self, seconds: float) -> None:
        """Đo lại mức nền tỉnh táo cho đầu Buồn ngủ (core/drowsiness.py)."""
        with QMutexLocker(self._mutex):
            self._baseline_request = "calibrate"
            self._baseline_seconds = float(seconds)

    def request_load_baseline(self) -> None:
        """Dùng mức nền đã lưu của nguồn hiện tại (profiles/baselines/…)."""
        with QMutexLocker(self._mutex):
            self._baseline_request = "load"

    def set_alert_params(self, threshold: float, dwell: float, sound: bool) -> None:
        with QMutexLocker(self._mutex):
            self._alert_threshold = float(threshold)
            self._alert_dwell = float(dwell)
            self._sound_enabled = bool(sound)

    def set_focus_window(self, seconds: float) -> None:
        with QMutexLocker(self._mutex):
            self._focus_window = float(seconds)

    def request_focus_baseline(self) -> None:
        """Lấy lại tư thế chuẩn (nhìn màn hình) cho điểm tập trung."""
        with QMutexLocker(self._mutex):
            self._baseline_reset = True

    def set_show_mesh(self, on: bool) -> None:
        with QMutexLocker(self._mutex):
            self._want_mesh = bool(on)

    def notify_weights_changed(self) -> None:
        """Gọi sau khi sửa trọng số tổ hợp trong `config.fatigue`."""
        with QMutexLocker(self._mutex):
            self._weights_dirty = True

    # ================= Bên trong luồng =================
    def _clear_buffers(self) -> None:
        self._buf_eye.clear()
        self._last_heads = {}
        self._samples_since_predict = 0

    def _window(self) -> np.ndarray:
        """
        Ring buffer -> (60, 8). Thiếu mẫu thì ĐỆM Ở ĐẦU bằng mẫu sớm nhất, để phần dữ liệu
        THẬT luôn nằm ở CUỐI cửa sổ — đúng chỗ mà `hn[-1]` của LSTM chịu ảnh hưởng mạnh nhất.
        """
        T = self.config.pipeline.num_frames
        arr = np.stack(self._buf_eye).astype(np.float32, copy=False)
        n = len(arr)
        if n < T:
            arr = np.concatenate([np.repeat(arr[:1], T - n, axis=0), arr], axis=0)
        return arr

    def _handle_baseline_request(self, req: str, seconds: float) -> None:
        d = self._drowsy
        if d is None or not d.available:
            self.baseline.emit({"event": "error",
                                "message": "Chưa có mô hình Buồn ngủ — chạy EXPORT_APP_MODELS.bat"})
            return
        if req == "calibrate":
            d.start_calibration(seconds)
            self._last_heads.pop("drowsy", None)
            self.baseline.emit({"event": "started", "seconds": d.calib_seconds})
        elif req == "load":
            b, err = d.load_baseline_file(self._baseline_file)
            if b is None:
                self.baseline.emit({"event": "error", "message": err})
                return
            d.apply_baseline(b, f"đã lưu {b.label()}")
            self._last_heads.pop("drowsy", None)
            self.baseline.emit({"event": "loaded", "label": b.label(),
                                "windows": b.n_windows, "seconds": b.seconds})

    # -------------------------------------------------------------------
    def run(self) -> None:
        with QMutexLocker(self._mutex):
            self._running = True

        try:
            # ---------- Khởi tạo ----------
            self.status.emit("Đang nạp mô hình (numpy)…")
            t_load = time.perf_counter()
            self._models = load_app_models(MODELS_DIR)
            am = self._models
            heads_info = am.summary()
            if not heads_info:
                self.warning.emit(
                    "Chưa có mô hình nào trong thư mục models/ — app chỉ chạy các chỉ số "
                    "sinh lý (PERCLOS, chớp mắt, ngáp theo luật) và điểm tập trung.\n"
                    "Chạy research_v2\\EXPORT_APP_MODELS.bat trên máy Windows có dữ liệu.")

            self.status.emit("Đang khởi tạo MediaPipe…")
            self._extractor = FeatureExtractor(
                self.config.pipeline,
                crop_to_aspect=getattr(self.config.inference, "crop_to_train_aspect", True))

            t_now = time.perf_counter()
            self._tracker = SignalTracker(self.config.fatigue, t_now)
            self._aggregator = FatigueAggregator(self.config.fatigue)
            self._alerts = AlertManager(self.config.alert, Beeper())
            self._drowsy = DrowsinessEstimator(am, self.config.drowsy.calib_seconds)

            lc = self.config.liveness
            texture = TextureAntiSpoof(
                str(MODELS_DIR / lc.texture_model) if lc.texture_model else "",
                scale=lc.texture_scale, size=lc.texture_input_size,
                real_index=lc.texture_real_index, input_scale=lc.texture_input_scale)
            self._pose_est = HeadPoseEstimator()
            self._liveness = LivenessDetector(lc, texture)
            self._focus = FocusScorer(self.config.focus)

            # Mức nền lúc bắt đầu — TỰ ĐỘNG: nguồn này đã có mức nền đã lưu (và khớp bộ mô hình)
            # thì dùng luôn; chưa có / không dùng được thì tự đo.
            dc = self.config.drowsy
            if self._drowsy.available:
                b, _err = self._drowsy.load_baseline_file(self._baseline_file)
                if b is not None:
                    self._handle_baseline_request("load", dc.calib_seconds)
                else:
                    self._handle_baseline_request("calibrate", dc.calib_seconds)

            self.ready.emit({
                "device": platform_label() + " · CPU (numpy)",
                "device_type": "cpu",
                "heads": heads_info,
                "errors": dict(am.errors),
                "manifest": am.manifest,
                "load_seconds": round(time.perf_counter() - t_load, 2),
                "liveness": {"enabled": bool(lc.enabled),
                             "texture": texture.available,
                             "texture_note": texture.error},
            })

            # ---------- Vòng lặp chính ----------
            T = self.config.pipeline.num_frames
            predict_every = max(1, int(self.config.inference.predict_every))
            min_fill = max(1, int(self.config.inference.min_fill))
            yawn_hz = float(self.config.inference.yawn_sample_hz)
            pre_w = (self.config.inference.pre_downscale_width
                     if self.config.inference.pre_downscale else 0)

            next_sample_t = 0.0
            hz_t0 = time.perf_counter()
            hz_frames, hz_samples = 0, 0
            frame_hz_measured, sample_hz_measured = 0.0, 0.0
            extract_ms = 0.0

            while True:
                # --- đọc yêu cầu từ UI ---
                with QMutexLocker(self._mutex):
                    if not self._running:
                        break
                    paused = self._paused
                    want_mesh = self._want_mesh
                    do_reset = self._reset_requested
                    self._reset_requested = False
                    do_calib = self._calib_requested
                    self._calib_requested = False
                    thr, dwell, snd = (self._alert_threshold, self._alert_dwell,
                                       self._sound_enabled)
                    weights_dirty = self._weights_dirty
                    self._weights_dirty = False
                    focus_window = self._focus_window
                    baseline_reset = self._baseline_reset
                    self._baseline_reset = False
                    b_req, b_sec = self._baseline_request, self._baseline_seconds
                    self._baseline_request = None

                if abs(focus_window - self._focus.cfg.window_s) > 1e-6:
                    self._focus.set_window(focus_window)
                if baseline_reset:
                    self._focus.reset_baseline()
                if b_req:
                    self._handle_baseline_request(b_req, b_sec)

                self._alerts.cfg.threshold = thr
                self._alerts.cfg.dwell_seconds = dwell
                self._alerts.cfg.sound_enabled = snd
                if weights_dirty:
                    self._aggregator.cfg = self.config.fatigue
                    self._tracker.cfg = self.config.fatigue

                if do_reset:
                    now = time.perf_counter()
                    self._clear_buffers()
                    self._tracker = SignalTracker(self.config.fatigue, now)
                    self._aggregator.reset()
                    self._alerts.reset()
                    self._liveness.reset()
                    self._focus.reset()
                    self._pose_est.reset()
                    self._drowsy.reset_session()

                if do_calib and self._calib is None:
                    self._calib = EyeCalibrator(time.perf_counter())

                if paused:
                    self.msleep(60)
                    continue

                # --- lấy khung mới nhất ---
                packet = self.slot.get(timeout=0.15)
                if packet is None:
                    continue

                interval = 1.0 / max(1.0, yawn_hz)
                sample_due = packet.timestamp >= next_sample_t
                if sample_due:
                    # Bám theo LƯỚI thời gian (không trôi theo độ trễ từng khung) để 60 mẫu
                    # luôn trải đúng 4 s; tụt hậu quá một chu kỳ thì đặt lại lưới.
                    next_sample_t = (next_sample_t + interval
                                     if packet.timestamp - next_sample_t < interval
                                     else packet.timestamp + interval)

                # --- trích đặc trưng (MediaPipe) ---
                t_ex0 = time.perf_counter()
                try:
                    feats = self._extractor.process(packet.frame, packet.timestamp,
                                                    want_mesh=want_mesh,
                                                    pre_downscale_width=pre_w)
                except Exception:
                    self.failed.emit("Lỗi khi trích đặc trưng:\n" + traceback.format_exc())
                    return
                extract_ms = (time.perf_counter() - t_ex0) * 1000.0

                # --- tư thế đầu + chống giả mạo (MỌI khung, ~1 ms) ---
                lm = feats.landmarks_px
                if lm is not None:
                    rx, ry, rw, rh = feats.roi
                    pose = self._pose_est.estimate(lm, rw, rh, origin=(rx, ry))
                else:
                    self._pose_est.reset()
                    pose = HeadPose()
                live_st = self._liveness.update(packet.timestamp, lm, packet.frame,
                                                feats.overlay.face_bbox, pose)
                spoof = live_st.is_spoof

                # --- bộ đệm Ngáp (khung lấy mẫu, KHÔNG giả mạo) ---
                if sample_due and not spoof:
                    self._buf_eye.append(feats.physio)
                    self._samples_since_predict += 1

                # --- máy trạng thái tín hiệu (MỌI khung) ---
                # Khuôn mặt giả được coi như KHÔNG có mặt: không cộng PERCLOS, không đếm
                # chớp mắt / ngáp của ma-nơ-canh.
                m_track = (FrameMetrics(face_found=False, timestamp=packet.timestamp)
                           if spoof else feats.metrics)
                events = self._tracker.update(m_track, packet.timestamp)
                live = self._tracker.live
                if spoof:
                    events = [e for e in events if e.kind != EVENT_NO_FACE]
                if live_st.changed and spoof:
                    events = list(events) + [SessionEvent(
                        EVENT_SPOOF, packet.timestamp - self._tracker.t0,
                        detail=live_st.reason)]

                # --- hiệu chỉnh mắt (nếu đang chạy) ---
                calibrating = self._calib is not None
                if calibrating:
                    m = feats.metrics
                    ev = self._calib.feed(packet.timestamp, m.face_found, m.ear)
                    # Âm thanh LUÔN phát: người dùng đang nhắm mắt, đây là kênh duy nhất.
                    if ev == EV_START_CLOSE:
                        self._alerts.beeper.beep(660, 250, 1)
                    elif ev == EV_DONE:
                        self._alerts.beeper.beep(990, 180, 2)
                        res = self._calib.result
                        self._calib = None
                        if res is not None and res.ok:
                            self.config.fatigue.ear_closed = res.threshold
                            self.config.fatigue.ear_hysteresis = res.hysteresis
                        # 3 giây nhắm mắt CỐ Ý không được tính vào PERCLOS / vi ngủ.
                        self._tracker = SignalTracker(self.config.fatigue, packet.timestamp)
                        self._alerts.reset()
                        self.calibration.emit({"done": True, "result": res})
                    else:
                        self.calibration.emit(
                            {"message": self._calib.message(packet.timestamp)})
                    events = []

                # --- đầu Buồn ngủ: MỌI khung vào lịch sử ---
                # Khung "hợp lệ" = thấy mặt thật, không phải lúc cố ý nhắm mắt để hiệu chỉnh.
                d_valid = feats.metrics.face_found and not spoof and not calibrating
                dstate = self._drowsy.push(packet.timestamp, feats.physio, d_valid)
                if dstate.calib_done_now:
                    self._alerts.beeper.beep(990, 120, 1)
                    saved = False
                    try:
                        src = {"source_key": self.source_key, "source": self.source_label}
                        saved = self._drowsy.save_baseline(self._baseline_file, src)
                        self._drowsy.save_baseline(BASELINE_PATH, src)   # bản gần nhất
                    except Exception:
                        pass
                    self.baseline.emit({"event": "done", "windows": dstate.calib_windows,
                                        "seconds": dstate.calib_valid_s, "saved": saved})
                h_drowsy = self._drowsy.head_output()
                if h_drowsy is not None:
                    self._last_heads["drowsy"] = h_drowsy
                else:
                    self._last_heads.pop("drowsy", None)
                predict_ms = dstate.predict_ms if dstate.new_chunk else 0.0
                did_predict = bool(dstate.new_chunk)

                # --- đầu Ngáp (thưa hơn) ---
                if (am.yawn is not None and sample_due and not spoof
                        and len(self._buf_eye) >= min_fill
                        and self._samples_since_predict >= predict_every):
                    self._samples_since_predict = 0
                    win = self._window()
                    t_p0 = time.perf_counter()
                    try:
                        p = am.yawn.predict_proba([win[None].astype(np.float64),
                                                   temporal_stats(win)[None].astype(np.float64)])[0]
                        self._last_heads["yawn"] = make_output("yawn", "Ngáp", YAWN_CLASSES, p)
                        did_predict = True
                    except Exception:
                        self.failed.emit("Lỗi khi suy luận đầu Ngáp:\n" + traceback.format_exc())
                        return
                    predict_ms += (time.perf_counter() - t_p0) * 1000.0

                # --- tổ hợp điểm mệt mỏi ---
                if spoof:
                    prev = self._aggregator.state
                    state = FatigueState(score=prev.score, raw_score=prev.raw_score,
                                         level="Không hợp lệ",
                                         components=dict(prev.components),
                                         heads=dict(prev.heads))
                else:
                    state = self._aggregator.update(
                        self._last_heads, live.heuristic_score,
                        have_model=bool(self._last_heads),
                        heuristic_no_yawn=live.heuristic_no_yawn)

                # --- điểm tập trung 0–100 (cửa sổ trượt) ---
                focus_st = self._focus.update(
                    packet.timestamp,
                    valid=not spoof and not calibrating,
                    present=feats.metrics.face_found,
                    pose=pose, gaze_x=feats.metrics.gaze_x,
                    eye_closed=live.eye_closed)

                if calibrating or spoof:
                    alert_status = AlertStatus()
                else:
                    alert_status = self._alerts.update(
                        state.score, packet.timestamp, state.level)
                if alert_status.triggered_now:
                    events = list(events) + [SessionEvent(
                        EVENT_ALERT, packet.timestamp - self._tracker.t0,
                        detail=f"điểm {state.score * 100:.0f}%")]

                # --- đo nhịp thực tế ---
                hz_frames += 1
                hz_samples += int(sample_due)
                now = time.perf_counter()
                if now - hz_t0 >= 1.0:
                    frame_hz_measured = hz_frames / (now - hz_t0)
                    sample_hz_measured = hz_samples / (now - hz_t0)
                    hz_t0, hz_frames, hz_samples = now, 0, 0

                self.update.emit(InferenceUpdate(
                    frame_index=packet.index,
                    metrics=feats.metrics,
                    overlay=feats.overlay,
                    live=live,
                    fatigue=state,
                    alert=alert_status,
                    events=events,
                    buffer_fill=min(1.0, len(self._buf_eye) / float(T)),
                    predicted_this_tick=did_predict,
                    sampled_this_tick=sample_due,
                    frame_hz=frame_hz_measured,
                    sample_hz=sample_hz_measured,
                    extract_ms=extract_ms,
                    predict_ms=predict_ms,
                    timestamp=packet.timestamp,
                    media_time=getattr(packet, "media_time", 0.0),
                    pose=pose,
                    liveness=live_st,
                    focus=replace(focus_st),
                    drowsy=self._drowsy.snapshot(),
                ))

        except Exception:
            self.failed.emit("Luồng suy luận dừng bất thường:\n" + traceback.format_exc())
        finally:
            self._teardown()

    def _teardown(self) -> None:
        try:
            if self._extractor is not None:
                self._extractor.close()
        except Exception:
            pass
        self._extractor = None
        try:
            if self._alerts is not None:
                self._alerts.close()
        except Exception:
            pass
