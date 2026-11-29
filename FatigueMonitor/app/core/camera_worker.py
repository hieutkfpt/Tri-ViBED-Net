# -*- coding: utf-8 -*-
"""
camera_worker.py — Luồng đọc webcam, tách hoàn toàn khỏi luồng giao diện.
==========================================================================
`cv2.VideoCapture.read()` là lời gọi CHẶN: với webcam 2K nó có thể mất 30-60 ms.
Gọi nó trong luồng UI = giao diện đứng hình đúng bấy nhiêu mili giây, mỗi khung.
Vì vậy toàn bộ việc đọc camera nằm trong `QThread` này.

NGUỒN VIDEO: luồng này không mở camera trực tiếp mà đi qua `VideoSourceManager`
(core/video_source.py). Cùng một vòng lặp phục vụ cả webcam lẫn file quay sẵn; nguồn
file TỰ giữ nhịp theo FPS gốc nên phía sau không cần biết khung đến từ đâu.

HAI ĐƯỜNG RA CHO MỖI KHUNG — CỐ Ý KHÁC NHAU:
  1. `frame_ready` (signal Qt)  -> luồng UI hiển thị. Hàng đợi Qt đảm bảo không mất khung.
  2. `LatestFrameSlot`          -> luồng suy luận đọc. Ô nhớ MỘT PHẦN TỬ, khung mới GHI ĐÈ
                                   khung cũ chưa kịp xử lý.

Vì sao đường 2 phải ghi đè chứ không xếp hàng: suy luận chậm hơn camera (10 Hz so với
30 Hz). Nếu dùng hàng đợi, độ trễ sẽ TĂNG DẦN KHÔNG GIỚI HẠN và sau 1 phút app báo
trạng thái của 40 giây trước. Ghi đè giữ độ trễ luôn bằng đúng thời gian xử lý một khung.

CHỐNG RÒ RỈ BỘ NHỚ: OpenCV tái sử dụng buffer nội bộ cho `read()`. Nếu đẩy thẳng mảng đó
qua signal, khung tiếp theo sẽ GHI ĐÈ dữ liệu mà UI đang vẽ (ảnh rách/nhấp nháy).
Mọi khung đi ra ngoài luồng này đều được `.copy()`.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QThread, Signal

from .video_source import (SOURCE_FILE, SOURCE_WEBCAM, SourceError, SourceSpec,
                           VideoSourceManager)


# ---------------------------------------------------------------------------
# Ô nhớ một phần tử, an toàn đa luồng
# ---------------------------------------------------------------------------
@dataclass
class FramePacket:
    frame: np.ndarray       # BGR, đã copy
    timestamp: float        # time.perf_counter() — với file: thời điểm đến hạn theo PTS
    index: int              # số thứ tự khung kể từ lúc mở nguồn
    media_time: float = 0.0 # giây kể từ đầu file (webcam: 0)
    is_live: bool = True    # False = khung từ file quay sẵn


class LatestFrameSlot:
    """
    Ô nhớ giữ ĐÚNG khung mới nhất. Người đọc `get()` sẽ chờ cho tới khi có khung MỚI
    (chưa từng được lấy), hoặc hết `timeout`.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._item: Optional[FramePacket] = None
        self._dropped = 0

    def put(self, packet: FramePacket) -> None:
        with self._lock:
            if self._item is not None:
                self._dropped += 1       # khung cũ chưa ai lấy -> bị bỏ, đếm để báo cáo
            self._item = packet
        self._event.set()

    def get(self, timeout: float = 0.2) -> Optional[FramePacket]:
        if not self._event.wait(timeout):
            return None
        with self._lock:
            item = self._item
            self._item = None
            self._event.clear()
        return item

    def clear(self) -> None:
        with self._lock:
            self._item = None
            self._dropped = 0
        self._event.clear()

    @property
    def dropped(self) -> int:
        return self._dropped


# ---------------------------------------------------------------------------
# Luồng camera / nguồn video
# ---------------------------------------------------------------------------
class CameraWorker(QThread):
    """
    Signals
    -------
    frame_ready(object)     : FramePacket cho luồng UI
    opened(object)          : dict thông tin nguồn thực tế mở được
    closed()                : đã đóng nguồn
    failed(str)             : lỗi (không mở được / mất tín hiệu)
    fps_updated(float)      : FPS đo thực tế, phát mỗi ~1 giây
    source_ended()          : file video đã phát hết (chế độ không lặp)
    progress(float, float)  : (vị trí, thời lượng) giây của file — ~2 lần/giây
    """

    frame_ready = Signal(object)
    opened = Signal(object)
    closed = Signal()
    failed = Signal(str)
    fps_updated = Signal(float)
    source_ended = Signal()
    progress = Signal(float, float)

    def __init__(self, config, slot: LatestFrameSlot, parent=None):
        super().__init__(parent)
        self.config = config
        self.slot = slot

        self._mutex = QMutex()
        self._running = False
        self._pending: Optional[SourceSpec] = None    # yêu cầu đổi nguồn
        self._paused = False
        self._mirror = bool(config.camera.mirror)
        self._loop_req: Optional[bool] = None

        self._manager = VideoSourceManager()
        self._frame_index = 0

    # ---------------- API gọi từ luồng UI ----------------
    def request_source(self, spec: SourceSpec) -> None:
        """Đổi nguồn NGAY CẢ KHI đang chạy — luồng tự đóng nguồn cũ ở vòng lặp kế tiếp."""
        with QMutexLocker(self._mutex):
            self._pending = spec

    def request_open(self, index: int, width: int, height: int,
                     fps: int = 30, backend: str = "auto") -> None:
        """Giữ tương thích: mở webcam."""
        self.request_source(SourceSpec(kind=SOURCE_WEBCAM, index=int(index),
                                       width=int(width), height=int(height),
                                       fps=int(fps), backend=backend))

    def set_mirror(self, on: bool) -> None:
        with QMutexLocker(self._mutex):
            self._mirror = bool(on)

    def set_paused(self, paused: bool) -> None:
        with QMutexLocker(self._mutex):
            self._paused = bool(paused)

    def set_loop(self, on: bool) -> None:
        """Bật/tắt lặp lại cho file ĐANG phát mà không phải mở lại (không tua về đầu)."""
        with QMutexLocker(self._mutex):
            self._loop_req = bool(on)

    def stop(self) -> None:
        with QMutexLocker(self._mutex):
            self._running = False

    # ---------------- Bên trong luồng ----------------
    def _open(self, spec: SourceSpec) -> bool:
        had = self._manager.is_open
        try:
            info = self._manager.switch(spec)      # đóng nguồn cũ trước, rồi mới mở
        except SourceError as exc:
            if had:
                self.slot.clear()
                self.closed.emit()
            self.failed.emit(str(exc))
            return False
        except Exception as exc:                   # lỗi lạ từ OpenCV: không để chết luồng
            if had:
                self.slot.clear()
                self.closed.emit()
            self.failed.emit(f"Không mở được nguồn video: {exc}")
            return False
        self._frame_index = 0
        self.slot.clear()
        self.opened.emit({
            "kind": info.kind, "name": info.name,
            "index": spec.index if spec.kind == SOURCE_WEBCAM else -1,
            "path": spec.path,
            "width": info.width, "height": info.height, "fps": info.fps,
            "fps_reliable": info.fps_reliable,
            "frame_count": info.frame_count, "duration": info.duration,
            "requested": info.requested, "is_live": info.is_live,
        })
        return True

    def _close(self) -> None:
        if self._manager.is_open:
            self._manager.close()
            self.slot.clear()
            self.closed.emit()

    def run(self) -> None:
        with QMutexLocker(self._mutex):
            self._running = True
            if self._pending is None:
                c = self.config.camera
                self._pending = SourceSpec(kind=SOURCE_WEBCAM, index=c.index,
                                           width=c.width, height=c.height,
                                           fps=c.fps, backend=c.backend)

        fail_streak = 0
        fps_t0 = time.perf_counter()
        fps_count = 0
        last_progress = 0.0
        was_paused = False

        try:
            while True:
                with QMutexLocker(self._mutex):
                    if not self._running:
                        break
                    req = self._pending
                    self._pending = None
                    paused = self._paused
                    mirror = self._mirror
                    loop_req = self._loop_req
                    self._loop_req = None

                if loop_req is not None and self._manager.source is not None:
                    src = self._manager.source
                    if src.spec.kind == SOURCE_FILE:
                        src.spec = replace(src.spec, loop=loop_req)
                        self._manager.spec = src.spec

                if req is not None:
                    if not self._open(req):
                        # Mở thất bại: ngủ ngắn rồi quay lại vòng lặp (người dùng có thể
                        # chọn nguồn khác) thay vì kết thúc luồng.
                        self.msleep(400)
                        continue
                    fail_streak = 0
                    fps_t0, fps_count = time.perf_counter(), 0
                    was_paused = False

                if not self._manager.is_open:
                    self.msleep(50)
                    continue

                # File: dừng/chạy lại đồng hồ phát khớp với nút Tạm dừng.
                if paused != was_paused:
                    self._manager.set_paused(paused)
                    was_paused = paused
                if paused:
                    self.msleep(40)
                    continue

                res = self._manager.read()
                if res.eof:
                    self._close()
                    self.source_ended.emit()
                    continue
                if not res.ok or res.frame is None:
                    fail_streak += 1
                    if fail_streak >= 30:
                        self.failed.emit("Mất tín hiệu camera (30 khung liên tiếp lỗi). "
                                         "Có thể thiết bị đã bị rút ra.")
                        self._close()
                        fail_streak = 0
                    self.msleep(15)
                    continue
                fail_streak = 0

                info = self._manager.info
                live = bool(info.is_live) if info is not None else True
                frame = res.frame
                if mirror and live:            # chỉ lật gương webcam, không lật video quay sẵn
                    frame = cv2.flip(frame, 1)

                # copy() — bắt buộc, xem ghi chú đầu file.
                frame = np.ascontiguousarray(frame.copy())
                self._frame_index += 1
                packet = FramePacket(frame=frame, timestamp=res.timestamp,
                                     index=self._frame_index,
                                     media_time=res.media_time, is_live=live)

                self.slot.put(packet)          # cho luồng suy luận (ghi đè)
                self.frame_ready.emit(packet)  # cho luồng UI (hàng đợi)

                fps_count += 1
                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    self.fps_updated.emit(fps_count / (now - fps_t0))
                    fps_t0, fps_count = now, 0
                if not live and now - last_progress >= 0.5:
                    last_progress = now
                    self.progress.emit(float(res.media_time),
                                       float(info.duration if info else 0.0))

                # Nhường CPU. File đã tự ngủ tới hạn khung trong read(); webcam bị chặn
                # trong read() của driver — 1 ms ở đây chỉ để không quay vòng 100% một lõi.
                self.msleep(1)
        finally:
            self._close()
