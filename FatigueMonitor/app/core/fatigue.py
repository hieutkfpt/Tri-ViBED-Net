# -*- coding: utf-8 -*-
"""
fatigue.py — Từ tín hiệu thô + xác suất mô hình ra MỘT con số "mức độ mệt mỏi".
================================================================================
Hai lớp, hai trách nhiệm tách bạch:

  `SignalTracker`      — máy trạng thái chạy MỖI KHUNG trên các chỉ số sinh lý học.
                         Phát hiện chớp mắt, vi ngủ, ngáp, mất tập trung; tính PERCLOS.
                         Hoàn toàn không dính tới mô hình học sâu.

  `FatigueAggregator`  — tổ hợp xác suất từ các đầu mô hình VỚI điểm heuristic của
                         `SignalTracker` thành `fatigue_score` ∈ [0, 1].

VÌ SAO CẦN CẢ HEURISTIC BÊN CẠNH MÔ HÌNH:
  1. Đầu Buồn ngủ kết luận theo cửa sổ 1 phút (cập nhật mỗi 5 s), đầu Ngáp theo cửa sổ
     4 s. Một lần nhắm mắt 2 giây sẽ bị pha loãng trong cả hai.
  2. PERCLOS là chỉ số buồn ngủ được kiểm chứng lâu đời nhất trong y văn về lái xe,
     đọc được trực tiếp từ EAR nên phản ứng tức thì.
  3. Trong 2 phút đo mức nền (đầu Buồn ngủ chưa chạy) vẫn còn một đường tín hiệu hoạt động.

PERCLOS = tỉ lệ phần trăm THỜI GIAN mắt nhắm trong một cửa sổ trượt (mặc định 30 s).
Ở đây tính theo trọng số THỜI GIAN giữa các mẫu chứ không phải đếm khung, vì nhịp
khung không đều — đếm khung sẽ cho PERCLOS sai khi FPS dao động.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Sự kiện phiên làm việc
# ---------------------------------------------------------------------------
EVENT_BLINK = "blink"
EVENT_MICROSLEEP = "microsleep"
EVENT_YAWN = "yawn"
EVENT_DISTRACTED = "distracted"
EVENT_NO_FACE = "no_face"
EVENT_ALERT = "alert"
EVENT_SPOOF = "spoof"

EVENT_LABELS = {
    EVENT_BLINK: "Chớp mắt",
    EVENT_MICROSLEEP: "Vi ngủ (nhắm mắt lâu)",
    EVENT_YAWN: "Ngáp",
    EVENT_DISTRACTED: "Mất tập trung",
    EVENT_NO_FACE: "Mất khuôn mặt",
    EVENT_ALERT: "CẢNH BÁO MỆT MỎI",
    EVENT_SPOOF: "Khuôn mặt không hợp lệ",
}


@dataclass
class SessionEvent:
    kind: str
    t_start: float            # giây kể từ lúc bắt đầu phiên
    duration: float = 0.0
    detail: str = ""

    @property
    def label(self) -> str:
        return EVENT_LABELS.get(self.kind, self.kind)


# ---------------------------------------------------------------------------
# Trạng thái tức thời để hiển thị
# ---------------------------------------------------------------------------
@dataclass
class LiveSignals:
    face_found: bool = False
    ear: float = 0.0
    mar: float = 0.0
    pitch: float = 1.0
    yaw: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    eye_closed: bool = False
    mouth_open: bool = False
    mar_peak: float = 0.0           # MAR cao nhất trong 3 giây gần nhất
    perclos: float = 0.0            # 0..1
    blink_rate_per_min: float = 0.0
    yawn_rate_per_min: float = 0.0
    gaze_state: str = "—"           # "Chính diện" | "Lệch trái" | ...
    face_lost_seconds: float = 0.0
    heuristic_score: float = 0.0    # 0..1
    # Cùng điểm heuristic nhưng BỎ số hạng ngáp — dùng khi đầu Ngáp (YawDD) đang chạy, để
    # một cơn ngáp chỉ được cộng MỘT lần vào điểm mệt mỏi (yêu cầu của kế hoạch sửa nghiên cứu).
    heuristic_no_yawn: float = 0.0


class SignalTracker:
    """
    Máy trạng thái trên chuỗi chỉ số. Gọi `update()` mỗi khi có mẫu mới (nhịp `sample_hz`).
    `update()` trả về danh sách sự kiện VỪA KẾT THÚC trong lần gọi này.
    """

    def __init__(self, cfg, session_t0: float):
        self.cfg = cfg                       # FatigueConfig
        self.t0 = session_t0

        # (thời điểm, đang_nhắm 0/1) cho PERCLOS
        self._closed_hist: Deque[Tuple[float, float]] = deque()
        self._blink_ts: Deque[float] = deque()
        self._yawn_ts: Deque[float] = deque()

        # trạng thái nhắm mắt (có trễ Schmitt để không đếm nhiễu thành chớp mắt)
        self._eye_closed = False
        self._closed_start: Optional[float] = None
        self._microsleep_reported = False

        # trạng thái miệng
        self._mouth_open = False
        self._mouth_start: Optional[float] = None
        self._yawn_reported = False
        self._yawn_peak = 0.0
        # MAR 3 giây gần nhất — để hiển thị "đỉnh", vì con số tức thời nhảy 10 lần/giây,
        # mắt người không kịp đọc được cơn ngáp đã há tới đâu.
        self._mar_hist: Deque[Tuple[float, float]] = deque()

        # trạng thái nhìn lệch
        self._distracted = False
        self._distract_start: Optional[float] = None

        # trạng thái mất mặt
        self._face_lost_start: Optional[float] = None
        self._no_face_reported = False

        self.live = LiveSignals()
        self._last_t: Optional[float] = None

    # -------------------- tiện ích --------------------
    def _rel(self, t: float) -> float:
        return t - self.t0

    def _trim(self, dq: Deque, t: float, window: float) -> None:
        while dq and (t - (dq[0][0] if isinstance(dq[0], tuple) else dq[0])) > window:
            dq.popleft()

    # -------------------- cập nhật --------------------
    def update(self, m, t: float) -> List[SessionEvent]:
        """
        m : FrameMetrics
        t : time.perf_counter() của khung
        """
        cfg = self.cfg
        events: List[SessionEvent] = []
        dt = 0.0 if self._last_t is None else max(0.0, min(1.0, t - self._last_t))
        self._last_t = t

        # ---------- mất khuôn mặt ----------
        if not m.face_found:
            if self._face_lost_start is None:
                self._face_lost_start = t
            lost = t - self._face_lost_start
            if lost >= 2.0 and not self._no_face_reported:
                self._no_face_reported = True
                events.append(SessionEvent(EVENT_NO_FACE, self._rel(self._face_lost_start),
                                           detail="Không phát hiện khuôn mặt"))
            self.live.face_found = False
            self.live.face_lost_seconds = lost
            # Mất mặt thì KHÔNG cập nhật PERCLOS — nếu cộng như "mắt nhắm" thì chỉ cần
            # người dùng rời khỏi khung hình là app báo buồn ngủ, một lỗi kinh điển.
            self._recompute_rates(t)
            return events

        if self._face_lost_start is not None:
            if self._no_face_reported:
                events.append(SessionEvent(EVENT_NO_FACE,
                                           self._rel(self._face_lost_start),
                                           duration=t - self._face_lost_start,
                                           detail="Khuôn mặt trở lại"))
            self._face_lost_start = None
            self._no_face_reported = False
        self.live.face_lost_seconds = 0.0

        # ---------- nhắm/mở mắt (trễ Schmitt) ----------
        ear = float(m.ear)
        close_thr = cfg.ear_closed
        open_thr = cfg.ear_closed + cfg.ear_hysteresis
        if self._eye_closed:
            if ear > open_thr:
                # Mắt vừa mở lại -> kết thúc một lần nhắm
                dur = t - (self._closed_start or t)
                self._eye_closed = False
                if dur >= cfg.microsleep_seconds:
                    if not self._microsleep_reported:
                        events.append(SessionEvent(EVENT_MICROSLEEP,
                                                   self._rel(self._closed_start or t),
                                                   duration=dur,
                                                   detail=f"nhắm {dur:.1f}s"))
                elif dur >= 0.06:
                    # dưới 60 ms là nhiễu landmark, không phải chớp mắt sinh lý
                    self._blink_ts.append(t)
                    events.append(SessionEvent(EVENT_BLINK, self._rel(self._closed_start or t),
                                               duration=dur))
                self._closed_start = None
                self._microsleep_reported = False
        else:
            if ear < close_thr:
                self._eye_closed = True
                self._closed_start = t
                self._microsleep_reported = False

        # Vi ngủ ĐANG DIỄN RA (báo ngay, không chờ mở mắt — chờ thì muộn mất rồi)
        if self._eye_closed and self._closed_start is not None:
            dur = t - self._closed_start
            if dur >= cfg.microsleep_seconds and not self._microsleep_reported:
                self._microsleep_reported = True
                events.append(SessionEvent(EVENT_MICROSLEEP, self._rel(self._closed_start),
                                           duration=dur, detail="đang nhắm mắt kéo dài"))

        self._closed_hist.append((t, 1.0 if self._eye_closed else 0.0))

        # ---------- ngáp (trễ Schmitt, giống mắt) ----------
        # LỖI ĐÃ SỬA: bản cũ đặt lại đồng hồ ngay khi MAR tụt dưới 0.50 dù chỉ MỘT mẫu.
        # Landmark môi rung ±0.05 giữa các khung là chuyện thường, nên cơn ngáp có MAR
        # dao động quanh 0.45–0.60 bị cắt vụn thành nhiều đoạn < 0.8 s và không bao giờ
        # được đếm. Giờ: vào ở mar_yawn, chỉ ra khi xuống dưới (mar_yawn - mar_hysteresis).
        mar = float(m.mar)
        self._mar_hist.append((t, mar))
        while self._mar_hist and (t - self._mar_hist[0][0]) > 3.0:
            self._mar_hist.popleft()

        mar_exit = cfg.mar_yawn - getattr(cfg, "mar_hysteresis", 0.15)
        if self._mouth_open:
            if mar < mar_exit:
                self._mouth_open = False
                self._mouth_start = None
                self._yawn_reported = False
                self._yawn_peak = 0.0
            else:
                self._yawn_peak = max(self._yawn_peak, mar)
                if (not self._yawn_reported and self._mouth_start is not None
                        and (t - self._mouth_start) >= cfg.yawn_min_seconds):
                    self._yawn_reported = True
                    self._yawn_ts.append(t)
                    events.append(SessionEvent(EVENT_YAWN, self._rel(self._mouth_start),
                                               duration=t - self._mouth_start,
                                               detail=f"MAR đỉnh {self._yawn_peak:.2f}"))
        elif mar >= cfg.mar_yawn:
            self._mouth_open = True
            self._mouth_start = t
            self._yawn_reported = False
            self._yawn_peak = mar

        # ---------- hướng nhìn ----------
        off_center = (abs(m.gaze_x) > cfg.gaze_center_tol
                      or abs(m.yaw) > 0.35
                      or abs(m.gaze_y) > cfg.gaze_center_tol * 1.6)
        if off_center:
            if self._distract_start is None:
                self._distract_start = t
            elif not self._distracted and (t - self._distract_start) >= 1.5:
                self._distracted = True
                events.append(SessionEvent(EVENT_DISTRACTED, self._rel(self._distract_start),
                                           detail="hướng nhìn rời màn hình"))
        else:
            if self._distracted and self._distract_start is not None:
                self._distracted = False
            self._distract_start = None

        # ---------- cập nhật trạng thái hiển thị ----------
        self.live.face_found = True
        self.live.ear = ear
        self.live.mar = mar
        self.live.pitch = float(m.pitch)
        self.live.yaw = float(m.yaw)
        self.live.gaze_x = float(m.gaze_x)
        self.live.gaze_y = float(m.gaze_y)
        self.live.eye_closed = self._eye_closed
        self.live.mouth_open = self._mouth_open
        self.live.mar_peak = max((v for _, v in self._mar_hist), default=mar)
        self.live.gaze_state = self._gaze_label(m)
        self._recompute_rates(t)
        return events

    # -------------------- phái sinh --------------------
    def _gaze_label(self, m) -> str:
        tol = self.cfg.gaze_center_tol
        if abs(m.yaw) > 0.35:
            return "Quay đầu " + ("phải" if m.yaw > 0 else "trái")
        if m.gaze_x > tol:
            return "Nhìn phải"
        if m.gaze_x < -tol:
            return "Nhìn trái"
        if m.gaze_y > tol * 1.6:
            return "Nhìn xuống"
        if m.gaze_y < -tol * 1.6:
            return "Nhìn lên"
        return "Chính diện"

    def _recompute_rates(self, t: float) -> None:
        cfg = self.cfg
        w = cfg.perclos_window_s

        while self._closed_hist and (t - self._closed_hist[0][0]) > w:
            self._closed_hist.popleft()
        while self._blink_ts and (t - self._blink_ts[0]) > 60.0:
            self._blink_ts.popleft()
        while self._yawn_ts and (t - self._yawn_ts[0]) > 120.0:
            self._yawn_ts.popleft()

        # PERCLOS có TRỌNG SỐ THỜI GIAN: mỗi mẫu đại diện cho khoảng cách tới mẫu kế tiếp.
        if len(self._closed_hist) >= 2:
            ts = np.fromiter((x[0] for x in self._closed_hist), dtype=np.float64)
            cl = np.fromiter((x[1] for x in self._closed_hist), dtype=np.float64)
            dts = np.diff(ts)
            dts = np.clip(dts, 0.0, 1.0)
            total = dts.sum()
            self.live.perclos = float((cl[:-1] * dts).sum() / total) if total > 1e-6 else 0.0
        else:
            self.live.perclos = 0.0

        # LỖI ĐÃ SỬA: bản cũ chia cho "thời gian kể từ lần chớp ĐẦU TIÊN trong cửa sổ".
        # Hệ quả: vừa chớp lần đầu -> chia cho ~0 -> hiện 60.000.000/phút; và GIỮA HAI
        # LẦN CHỚP con số tụt liên tục (40 -> 30 -> 20…) dù người dùng vẫn chớp đều.
        # Đúng ra phải chia cho ĐỘ DÀI CỬA SỔ ĐO — cố định 60 s, hoặc thời gian đã theo
        # dõi nếu chưa đủ 60 s. Sàn 10 s để vài giây đầu không nhảy vọt vì mẫu số quá nhỏ.
        elapsed = max(0.0, t - self.t0)
        self.live.blink_rate_per_min = (
            len(self._blink_ts) * 60.0 / min(60.0, max(elapsed, 10.0)))
        self.live.yawn_rate_per_min = (
            len(self._yawn_ts) * 60.0 / min(120.0, max(elapsed, 10.0)))

        self.live.heuristic_score = self._heuristic(True)
        self.live.heuristic_no_yawn = self._heuristic(False)

    def _heuristic(self, include_yawn: bool = True) -> float:
        """
        Điểm mệt mỏi thuần tín hiệu ∈ [0,1]. Bốn thành phần, đã ghi rõ thang quy đổi:

          PERCLOS  : 0% -> 0 ; 30% trở lên -> 1     (mốc 15% là ngưỡng buồn ngủ thường dùng)
          vi ngủ   : đang nhắm mắt kéo dài -> 1
          ngáp     : 0 lần/2 phút -> 0 ; 3 lần -> 1
          nhìn lệch: đang nhìn ra ngoài -> 0.6
        include_yawn=False: bỏ số hạng ngáp và chuẩn hoá lại (0.45+0.25+0.10 = 0.80).
        """
        s = self.live
        perclos_term = float(np.clip(s.perclos / 0.30, 0.0, 1.0))
        micro_term = 1.0 if (s.eye_closed and self._closed_start is not None
                             and (self._last_t or 0) - self._closed_start
                             >= self.cfg.microsleep_seconds) else 0.0
        yawn_term = float(np.clip(len(self._yawn_ts) / 3.0, 0.0, 1.0))
        gaze_term = 0.6 if self._distracted else 0.0

        if include_yawn:
            score = (0.45 * perclos_term + 0.25 * micro_term
                     + 0.20 * yawn_term + 0.10 * gaze_term)
        else:
            score = (0.45 * perclos_term + 0.25 * micro_term + 0.10 * gaze_term) / 0.80
        # Vi ngủ là tín hiệu quá mạnh để bị pha loãng bởi trung bình có trọng số.
        if micro_term > 0:
            score = max(score, 0.85)
        return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Tổ hợp điểm mệt mỏi
# ---------------------------------------------------------------------------
@dataclass
class FatigueState:
    score: float = 0.0                  # đã làm mượt EMA, 0..1
    raw_score: float = 0.0              # chưa làm mượt
    level: str = "Chưa có dữ liệu"
    components: Dict[str, float] = field(default_factory=dict)
    heads: Dict[str, object] = field(default_factory=dict)   # key -> HeadOutput


LEVELS = [
    (0.25, "Tỉnh táo"),
    (0.50, "Hơi mệt"),
    (0.75, "Mệt mỏi"),
    (1.01, "Nguy hiểm"),
]


def level_of(score: float) -> str:
    for thr, name in LEVELS:
        if score < thr:
            return name
    return LEVELS[-1][1]


class FatigueAggregator:
    """
    Gộp xác suất các đầu mô hình + điểm heuristic thành một điểm duy nhất.

    Trọng số được CHUẨN HOÁ LẠI theo các thành phần thực sự có mặt. Nhờ vậy khi đầu Buồn ngủ
    chưa có mức nền (đang hiệu chỉnh) hay thiếu tệp mô hình, điểm số vẫn nằm trên thang
    0-1 chứ không tụt xuống vì thiếu số hạng — một lỗi rất dễ mắc khi cộng trọng số cứng.

    Bản 2026-10: BỎ đầu Mức tập trung (DAiSEE) — research_v2 cho thấy nó không hơn đoán
    lớp đa số trên người mới (0,538 so với 0,488; macro-F1 0,29). Sự tập trung giờ do
    FocusScorer (điểm 0–100, dựa trên luật) đo riêng, không trộn vào điểm mệt mỏi.
    """

    def __init__(self, cfg):
        self.cfg = cfg                  # FatigueConfig
        self._ema: Optional[float] = None
        self.state = FatigueState()

    def reset(self) -> None:
        self._ema = None
        self.state = FatigueState()

    # ---- ánh xạ xác suất -> mức độ đóng góp vào mệt mỏi ----
    @staticmethod
    def _drowsy_component(probs: np.ndarray) -> float:
        """UTA: [Tỉnh táo, Lơ đãng, Buồn ngủ] -> 0*p0 + 0.5*p1 + 1.0*p2."""
        if probs.size < 3:
            return float(probs[-1])
        return float(0.5 * probs[1] + 1.0 * probs[2])

    @staticmethod
    def _yawn_component(probs: np.ndarray) -> float:
        """
        YawDD: [Bình thường, Nói chuyện, Ngáp] -> chỉ lấy p(Ngáp).
        "Nói chuyện" KHÔNG được tính là mệt mỏi — chính sự nhập nhằng giữa nói và ngáp
        là lý do lớp Talking tồn tại trong bộ dữ liệu.
        """
        if probs.size < 3:
            return float(probs[-1])
        return float(probs[2])

    def update(self, heads: Dict[str, object], heuristic: float,
               have_model: bool = True,
               heuristic_no_yawn: Optional[float] = None) -> FatigueState:
        cfg = self.cfg
        parts: List[Tuple[float, float]] = []      # (trọng số, giá trị)
        comps: Dict[str, float] = {}

        if have_model:
            h = heads.get("drowsy")
            if h is not None:
                v = self._drowsy_component(h.probs)
                comps["drowsy"] = v
                parts.append((cfg.w_drowsy, v))
            h = heads.get("yawn")
            if h is not None:
                v = self._yawn_component(h.probs)
                comps["yawn"] = v
                parts.append((cfg.w_yawn, v))
            # Ngáp chỉ cộng MỘT lần: có đầu Ngáp thì heuristic bỏ số hạng đếm ngáp.
            if h is not None and heuristic_no_yawn is not None:
                heuristic = heuristic_no_yawn

        comps["heuristic"] = float(heuristic)
        parts.append((cfg.w_heuristic, float(heuristic)))

        wsum = sum(w for w, _ in parts)
        raw = sum(w * v for w, v in parts) / wsum if wsum > 1e-9 else 0.0
        raw = float(np.clip(raw, 0.0, 1.0))

        a = float(np.clip(cfg.ema_alpha, 0.01, 1.0))
        self._ema = raw if self._ema is None else a * raw + (1.0 - a) * self._ema

        self.state = FatigueState(
            score=float(np.clip(self._ema, 0.0, 1.0)),
            raw_score=raw,
            level=level_of(self._ema),
            components=comps,
            heads=dict(heads),
        )
        return self.state
