# -*- coding: utf-8 -*-
"""
video_source.py — Nguồn video có thể hoán đổi: webcam trực tiếp hoặc file quay sẵn.
====================================================================================
Thiết kế theo STRATEGY + FACTORY:

    SourceSpec ──create_source()──> VideoSource (giao diện chung)
                                      ├── WebcamStream     (thiết bị tự giữ nhịp)
                                      └── FileVideoStream  (TỰ giữ nhịp theo FPS gốc)
    VideoSourceManager: giữ đúng MỘT nguồn đang mở, đổi nguồn = đóng cũ, mở mới.

Phần còn lại của app (CameraWorker → LatestFrameSlot → InferenceWorker) không biết
khung hình đến từ đâu: mọi nguồn đều trả cùng một kiểu `FrameResult` với `timestamp`
cùng hệ đồng hồ `time.perf_counter()`. Module này KHÔNG phụ thuộc Qt, nên kiểm thử được
độc lập.

── VÌ SAO FILE VIDEO PHẢI TỰ GIỮ NHỊP ─────────────────────────────────────────────
Webcam tự điều nhịp: `read()` chặn cho tới khi cảm biến chụp xong khung kế tiếp (~33 ms).
File thì không: `read()` trả ngay khung kế tiếp sau vài mili giây giải mã. Đọc thô một
file 5 phút sẽ "phát" hết trong ~20 giây, và hàng đợi tín hiệu Qt tới giao diện phình
ra hàng nghìn khung chưa vẽ (tràn bộ đệm). Hơn nữa mọi phép đo theo thời gian — PERCLOS
30 s, vi ngủ ≥ 0,8 s, cửa sổ 60 mẫu ở 8 Hz — sẽ sai hoàn toàn.

Cách giữ nhịp ở đây: mỗi khung có thời điểm trình chiếu (PTS) đọc từ container. Khung
có PTS = p được "đến hạn" lúc  t0 + (p − p0) / tốc_độ  theo đồng hồ máy.
  • Khung tới SỚM  → ngủ tới đúng hạn rồi mới trả (không bao giờ nhanh hơn thời gian thực).
  • Khung tới TRỄ quá 1,5 khung (máy giải mã không kịp, ví dụ file 4K 60 FPS) → BỎ QUA
    bằng `grab()` (không chuyển đổi màu, không copy) để đuổi kịp — tối đa `max_skip` khung
    mỗi lần gọi để không bao giờ đứng hình lâu.
Dùng PTS thay vì `chỉ_số_khung / fps` vì video quay bằng điện thoại thường có tốc độ
khung THAY ĐỔI (VFR); chia đều theo FPS danh nghĩa sẽ trôi lệch dần.

`timestamp` của khung file = thời điểm đến hạn của nó (cùng hệ perf_counter), tức là
khoảng cách giữa hai timestamp ĐÚNG BẰNG khoảng cách thời gian trong video — kể cả khi
có khung bị bỏ. Nhờ vậy SignalTracker, bộ đệm 60 mẫu và điểm tập trung đo đúng thời gian
của VIDEO chứ không phải thời gian máy xử lý.
"""
from __future__ import annotations

import os
import platform
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
SOURCE_WEBCAM = "webcam"
SOURCE_FILE = "file"


# ---------------------------------------------------------------------------
# Mô tả nguồn + kết quả đọc
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceSpec:
    """Yêu cầu mở nguồn. `frozen` để so sánh bằng `==` (đã mở đúng nguồn này chưa?)."""
    kind: str = SOURCE_WEBCAM
    # webcam
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"
    # file
    path: str = ""
    loop: bool = False
    speed: float = 1.0           # 1.0 = thời gian thực; 0.5 = chậm một nửa
    max_width: int = 1920        # file 4K được thu nhỏ về chiều rộng này ngay khi đọc

    @property
    def is_file(self) -> bool:
        return self.kind == SOURCE_FILE

    def describe(self) -> str:
        if self.is_file:
            return os.path.basename(self.path) or "(file)"
        return f"Camera #{self.index}"


@dataclass
class SourceInfo:
    kind: str
    name: str
    width: int
    height: int
    fps: float
    is_live: bool
    frame_count: int = 0          # 0 = không biết (webcam, hoặc container không ghi)
    duration: float = 0.0         # giây; 0 = không biết
    fps_reliable: bool = True
    requested: Optional[tuple] = None   # (w, h) đã yêu cầu — chỉ webcam

    @property
    def aspect(self) -> float:
        return self.width / float(self.height) if self.height else 0.0


@dataclass
class FrameResult:
    ok: bool
    frame: Optional[np.ndarray] = None   # BGR
    timestamp: float = 0.0               # hệ time.perf_counter()
    media_time: float = 0.0              # giây kể từ đầu file (webcam: 0)
    eof: bool = False                    # file đã hết (và không lặp)
    looped: bool = False                 # khung này là khung đầu sau khi tua về đầu
    skipped: int = 0                     # số khung đã bỏ để đuổi kịp thời gian thực


class SourceError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Giao diện chung
# ---------------------------------------------------------------------------
class VideoSource(ABC):
    is_live: bool = True

    def __init__(self, spec: SourceSpec):
        self.spec = spec
        self.info: Optional[SourceInfo] = None

    @abstractmethod
    def open(self) -> SourceInfo:
        """Mở nguồn, đọc thử một khung. Ném `SourceError` (thông điệp tiếng Việt) nếu lỗi."""

    @abstractmethod
    def read(self) -> FrameResult:
        """Trả khung kế tiếp. Nguồn file tự chặn tới đúng hạn của khung."""

    def set_paused(self, paused: bool) -> None:
        """Webcam không cần làm gì; file phải dừng đồng hồ phát."""

    @abstractmethod
    def release(self) -> None:
        ...


def _backend_flag(name: str) -> int:
    """
    Windows: DSHOW mở webcam gần như tức thì, MSMF mất 2–5 giây và hay lỗi với USB.
    macOS  : AVFoundation — backend camera duy nhất của OpenCV trên Mac. Lần đầu mở, macOS
             hỏi quyền Camera cho ứng dụng chạy Python (Terminal/iTerm); chưa cấp quyền thì
             isOpened() = False -> cấp trong Cài đặt > Quyền riêng tư > Camera rồi mở lại app.
    """
    name = (name or "auto").lower()
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    if name == "avfoundation":
        return cv2.CAP_AVFOUNDATION
    if name == "any":
        return cv2.CAP_ANY
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------
class WebcamStream(VideoSource):
    """Nhịp do thiết bị quyết định: `read()` chặn tới khi cảm biến có khung mới."""
    is_live = True

    def __init__(self, spec: SourceSpec):
        super().__init__(spec)
        self._cap: Optional[cv2.VideoCapture] = None
        self._first: Optional[np.ndarray] = None

    def open(self) -> SourceInfo:
        s = self.spec
        cap = cv2.VideoCapture(s.index, _backend_flag(s.backend))
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(s.index, cv2.CAP_ANY)    # thử lại với backend mặc định
        if not cap.isOpened():
            cap.release()
            hint = ("Trên macOS: Cài đặt hệ thống > Quyền riêng tư & Bảo mật > Camera — bật "
                    "cho Terminal (hoặc ứng dụng đang chạy app), rồi mở lại app."
                    if platform.system() == "Darwin" else
                    "Kiểm tra camera có đang bị ứng dụng khác chiếm dụng không.")
            raise SourceError(f"Không mở được camera #{s.index}. {hint}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.height)
        if s.fps:
            cap.set(cv2.CAP_PROP_FPS, s.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # đệm 1 khung: giảm độ trễ
        except Exception:
            pass
        ok, probe = cap.read()
        if not ok or probe is None:
            cap.release()
            raise SourceError(f"Camera #{s.index} mở được nhưng không đọc được khung hình.")
        self._cap = cap
        self._first = probe
        h, w = probe.shape[:2]
        self.info = SourceInfo(kind=SOURCE_WEBCAM, name=s.describe(), width=w, height=h,
                               fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0), is_live=True,
                               requested=(s.width, s.height))
        return self.info

    def read(self) -> FrameResult:
        if self._cap is None:
            return FrameResult(ok=False)
        if self._first is not None:
            frame, self._first = self._first, None
            return FrameResult(ok=True, frame=frame, timestamp=time.perf_counter())
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return FrameResult(ok=False)
        return FrameResult(ok=True, frame=frame, timestamp=time.perf_counter())

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None
        self._first = None


# ---------------------------------------------------------------------------
# File video
# ---------------------------------------------------------------------------
class FileVideoStream(VideoSource):
    """
    Phát file theo đúng FPS gốc (xem đầu file). `clock` và `sleep` tiêm được để kiểm thử
    mà không phải chờ thời gian thật.
    """
    is_live = False

    LATE_TOLERANCE_FRAMES = 1.5     # trễ quá chừng này khung thì bắt đầu bỏ khung
    MAX_SKIP = 30                   # bỏ tối đa chừng này khung mỗi lần read()
    MAX_SLEEP = 0.25                # không bao giờ ngủ một mạch quá lâu (để dừng kịp)

    def __init__(self, spec: SourceSpec, clock=time.perf_counter, sleep=time.sleep,
                 capture_factory=None):
        super().__init__(spec)
        self._clock = clock
        self._sleep = sleep
        self._capture_factory = capture_factory or (lambda p: cv2.VideoCapture(p))
        self._cap = None
        self._pending: Optional[tuple] = None   # (frame, pts) đọc thử lúc open()
        self._fps = 30.0
        self._interval = 1.0 / 30.0
        self._t0: Optional[float] = None        # đồng hồ máy ứng với pts0
        self._pts0 = 0.0
        self._last_pts = -1.0
        self._paused_at: Optional[float] = None
        self._looped_flag = False
        self.skipped_total = 0

    # ---- mở ----
    def open(self) -> SourceInfo:
        path = self.spec.path
        if not path or not os.path.isfile(path):
            raise SourceError(f"Không tìm thấy file video:\n{path}")
        if not path.lower().endswith(VIDEO_EXTENSIONS):
            raise SourceError("Định dạng không hỗ trợ. Chọn file "
                              + ", ".join(VIDEO_EXTENSIONS) + ".")
        cap = self._capture_factory(path)
        if cap is None or not cap.isOpened():
            raise SourceError("OpenCV không mở được file này. Thường do thiếu codec — thử "
                              "chuyển sang H.264 .mp4 (ví dụ bằng HandBrake hoặc ffmpeg).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        reliable = 1.0 <= fps <= 240.0
        if not reliable:
            fps = 30.0
        self._fps = fps
        self._interval = 1.0 / fps
        self._cap = cap

        ok, frame = cap.read()
        if not ok or frame is None:
            self.release()
            raise SourceError("File mở được nhưng không đọc được khung hình nào "
                              "(file hỏng hoặc codec không được hỗ trợ).")
        frame = self._fit(frame)
        pts = self._pts_after_grab(first=True)
        self._pending = (frame, pts)

        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n = n if n > 0 else 0
        h, w = frame.shape[:2]
        self.info = SourceInfo(kind=SOURCE_FILE, name=self.spec.describe(), width=w,
                               height=h, fps=fps, is_live=False, frame_count=n,
                               duration=(n / fps if n else 0.0), fps_reliable=reliable)
        return self.info

    # ---- nội bộ ----
    def _fit(self, frame: np.ndarray) -> np.ndarray:
        """Thu nhỏ file quá lớn (4K) ngay từ đầu: mọi bước sau đều rẻ hơn."""
        mw = int(self.spec.max_width or 0)
        h, w = frame.shape[:2]
        if mw and w > mw:
            frame = cv2.resize(frame, (mw, max(1, int(round(h * mw / float(w))))),
                               interpolation=cv2.INTER_AREA)
        return frame

    def _pts_after_grab(self, first: bool = False) -> float:
        """
        PTS (giây) của khung VỪA grab. Backend FFmpeg trả đúng PTS qua CAP_PROP_POS_MSEC;
        nếu container không có PTS (trả 0 hoặc không tăng) thì suy ra từ FPS danh nghĩa.
        """
        pos = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        if first:
            self._last_pts = pos if pos >= 0 else 0.0
            return self._last_pts
        if pos <= self._last_pts or pos <= 0.0:
            pos = self._last_pts + self._interval
        self._last_pts = pos
        return pos

    def _due(self, pts: float) -> float:
        speed = max(0.05, float(self.spec.speed or 1.0))
        return self._t0 + (pts - self._pts0) / speed

    def _rewind(self) -> bool:
        """Tua về đầu. Một số container tua bằng POS_FRAMES không chuẩn -> mở lại file."""
        try:
            if self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                ok = self._cap.grab()
                if ok:
                    return True
        except Exception:
            pass
        try:
            self._cap.release()
        except Exception:
            pass
        self._cap = self._capture_factory(self.spec.path)
        return bool(self._cap is not None and self._cap.isOpened() and self._cap.grab())

    # ---- API ----
    def read(self) -> FrameResult:
        if self._cap is None:
            return FrameResult(ok=False, eof=True)

        skipped = 0
        looped = False
        if self._pending is not None:
            frame, pts = self._pending
            self._pending = None
        else:
            while True:
                if not self._cap.grab():
                    if not self.spec.loop:
                        return FrameResult(ok=False, eof=True, skipped=skipped)
                    if not self._rewind():
                        return FrameResult(ok=False, eof=True, skipped=skipped)
                    # Khung đầu của vòng mới: đặt lại đồng hồ để nó đến hạn NGAY.
                    pts = self._pts_after_grab(first=True)
                    self._t0 = None
                    looped = True
                    break
                pts = self._pts_after_grab()
                if self._t0 is None:
                    break
                late = self._clock() - self._due(pts)
                if late > self.LATE_TOLERANCE_FRAMES * self._interval and skipped < self.MAX_SKIP:
                    skipped += 1          # grab() xong bỏ luôn: không retrieve, không đổi màu
                    continue
                break
            ok, frame = self._cap.retrieve()
            if not ok or frame is None:
                return FrameResult(ok=False, eof=not self.spec.loop, skipped=skipped)
            frame = self._fit(frame)

        if self._t0 is None:                # khung đầu tiên (hoặc đầu vòng lặp)
            self._t0 = self._clock()
            self._pts0 = pts
        due = self._due(pts)
        # Chờ tới hạn — chia nhỏ để luồng gọi vẫn dừng được nhanh.
        while True:
            wait = due - self._clock()
            if wait <= 0:
                break
            self._sleep(min(wait, self.MAX_SLEEP))
        self.skipped_total += skipped
        return FrameResult(ok=True, frame=frame, timestamp=due,
                           media_time=max(0.0, pts), looped=looped, skipped=skipped)

    def set_paused(self, paused: bool) -> None:
        """Dừng đồng hồ phát: lúc tiếp tục, dời t0 đúng bằng thời gian đã dừng."""
        now = self._clock()
        if paused and self._paused_at is None:
            self._paused_at = now
        elif not paused and self._paused_at is not None:
            if self._t0 is not None:
                self._t0 += now - self._paused_at
            self._paused_at = None

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None
        self._pending = None


# ---------------------------------------------------------------------------
# Factory + Manager
# ---------------------------------------------------------------------------
def create_source(spec: SourceSpec) -> VideoSource:
    if spec.kind == SOURCE_FILE:
        return FileVideoStream(spec)
    if spec.kind == SOURCE_WEBCAM:
        return WebcamStream(spec)
    raise SourceError(f"Loại nguồn không hỗ trợ: {spec.kind}")


class VideoSourceManager:
    """
    Giữ đúng một nguồn đang mở. `switch()` đóng nguồn cũ TRƯỚC khi mở nguồn mới — với
    webcam trên Windows, mở hai lần cùng một thiết bị sẽ thất bại.
    """

    def __init__(self, factory=create_source):
        self._factory = factory
        self.source: Optional[VideoSource] = None
        self.spec: Optional[SourceSpec] = None

    @property
    def info(self) -> Optional[SourceInfo]:
        return self.source.info if self.source is not None else None

    @property
    def is_open(self) -> bool:
        return self.source is not None

    def switch(self, spec: SourceSpec) -> SourceInfo:
        self.close()
        src = self._factory(spec)
        info = src.open()           # ném SourceError nếu thất bại -> manager vẫn ở trạng thái đóng
        self.source, self.spec = src, spec
        return info

    def read(self) -> FrameResult:
        if self.source is None:
            return FrameResult(ok=False)
        return self.source.read()

    def set_paused(self, paused: bool) -> None:
        if self.source is not None:
            self.source.set_paused(paused)

    def close(self) -> None:
        if self.source is not None:
            self.source.release()
        self.source = None
        self.spec = None
