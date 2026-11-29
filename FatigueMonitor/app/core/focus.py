# -*- coding: utf-8 -*-
"""
focus.py — Điểm tập trung 0–100 trên cửa sổ trượt (rolling window) theo thời gian.
====================================================================================
Song song với điểm MỆT MỎI (3 mô hình LSTM), điểm TẬP TRUNG là một thước đo hoàn toàn
dựa trên luật, đọc được và giải thích được, từ ba nhóm tín hiệu:

  1. HƯỚNG CHÚ Ý  — tư thế đầu (pitch / yaw, solvePnP) + hướng nhìn (mống mắt trong hốc mắt)
  2. TỈNH TÁO     — tỉ lệ thời gian nhắm mắt (PERCLOS cửa sổ), nhắm mắt lâu, gục đầu
  3. HIỆN DIỆN    — có người thật trước màn hình hay không

── MỖI KHUNG ĐƯỢC GẮN CỜ ─────────────────────────────────────────────────────────────
  present    : thấy khuôn mặt người thật (liveness REAL / VERIFYING)
  attentive  : present ∧ KHÔNG "nhìn ra ngoài" quá `glance_grace_s` giây liên tục
               nhìn ra ngoài ⇔ |Δyaw + gaze_gain·gaze_x| > yaw_tol
                              ∨ Δpitch > pitch_down_tol ∨ Δpitch < −pitch_up_tol
               (Δ = so với TƯ THẾ CHUẨN của chính người đó, xem dưới)
  closed     : present ∧ mắt đang nhắm (EAR dưới ngưỡng đã hiệu chỉnh)
  drowsy_ev  : present ∧ (nhắm liên tục ≥ long_closure_s ∨ cúi > head_drop_deg liên tục ≥ head_drop_s)

── CỬA SỔ TRƯỢT (mặc định 60 s) — TÍNH THEO THỜI GIAN, KHÔNG THEO SỐ KHUNG ─────────
Mỗi khung đóng góp đúng khoảng thời gian dt nó đại diện (giới hạn 0,5 s để một lần giật
không chiếm cả cửa sổ). Nhờ vậy điểm không phụ thuộc FPS: webcam 30 FPS, máy chậm 15 FPS
hay video quay sẵn đều cho cùng kết quả. Trên cửa sổ đó:

  P  = T_present   / T_window                         (hiện diện)
  A  = T_attentive / T_present                        (chú ý, khi có mặt)
  Dz = ½·min(1, PERCLOS_w / perclos_ref) + ½·min(1, T_drowsy_ev / T_present / drowsy_event_ref)
  L  = 1 − Dz                                         (tỉnh táo, khi có mặt)

  ĐIỂM = 100 · P · ( w_att·A + w_alert·L + w_pres )        w = 0,50 · 0,30 · 0,20

  Vắng mặt cả cửa sổ → 0. Có mặt, nhìn màn hình, tỉnh táo → 100.
  Có mặt nhưng nhìn ra ngoài suốt → 50. Có mặt nhưng ngủ gục (mắt nhắm, gục đầu) → 20.
  Cửa sổ trượt 60 s tự nó là bộ làm mượt: liếc 3 s (1,5 s sau thời gian ân hạn) chỉ
  kéo điểm xuống khoảng 1 điểm; rời bàn 30 s kéo xuống một nửa.

── TƯ THẾ CHUẨN (baseline) ─────────────────────────────────────────────────────────
Webcam thường đặt trên màn hình nên khi nhìn màn hình người dùng hơi CÚI so với camera.
`baseline_s` giây hiện diện đầu tiên (mắt mở) được lấy trung vị làm tư thế chuẩn; nút
"Lấy lại tư thế chuẩn" gọi `reset_baseline()`. Trước khi có chuẩn, dùng 0°.

── KHUNG KHÔNG HỢP LỆ ──────────────────────────────────────────────────────────────
Khi liveness báo giả mạo (hoặc đang hiệu chỉnh mắt), `update(..., valid=False)`: khung bị
BỎ QUA hoàn toàn — không cộng thời gian, điểm đứng yên ở giá trị trước đó, trạng thái hiển
thị "Không hợp lệ".
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np

STATE_FOCUSED = "Đang tập trung"
STATE_LOOKING_AWAY = "Nhìn ra ngoài"
STATE_EYES_CLOSED = "Nhắm mắt lâu"
STATE_HEAD_DROP = "Gục đầu"
STATE_ABSENT = "Vắng mặt"
STATE_INVALID = "Không hợp lệ"
STATE_WARMUP = "Đang tích luỹ"

FOCUS_LEVELS = [(40.0, "Thấp"), (60.0, "Trung bình"), (80.0, "Khá"), (101.0, "Cao")]


def focus_level(score: float) -> str:
    for thr, name in FOCUS_LEVELS:
        if score < thr:
            return name
    return FOCUS_LEVELS[-1][1]


@dataclass
class FocusState:
    score: float = 0.0              # 0..100
    level: str = "—"
    state: str = STATE_WARMUP       # trạng thái TỨC THỜI của khung hiện tại
    presence: float = 0.0           # P   0..1
    attention: float = 0.0          # A   0..1
    alertness: float = 1.0          # L   0..1
    perclos: float = 0.0            # PERCLOS trong cửa sổ, 0..1
    window_filled: float = 0.0      # giây dữ liệu hợp lệ đang có trong cửa sổ
    window_s: float = 60.0
    ready: bool = False             # đã đủ `min_window_s` dữ liệu
    baseline_ready: bool = False
    baseline_yaw: float = 0.0
    baseline_pitch: float = 0.0
    eff_yaw: float = 0.0            # độ lệch hướng nhìn hiệu dụng (độ)
    d_pitch: float = 0.0            # độ cúi so với chuẩn (độ)


@dataclass
class _Sample:
    t: float
    dt: float
    present: bool
    attentive: bool
    closed: bool
    drowsy_ev: bool


class FocusScorer:
    MAX_DT = 0.5

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    # ---------- vòng đời ----------
    def reset(self) -> None:
        self._win: Deque[_Sample] = deque()
        self._sums = np.zeros(5)          # dt, present, attentive, closed, drowsy_ev
        self._pushes = 0
        self._t_prev: Optional[float] = None
        self._off_since: Optional[float] = None
        self._closed_since: Optional[float] = None
        self._drop_since: Optional[float] = None
        self.state = FocusState(window_s=self.cfg.window_s)
        self.reset_baseline()

    def reset_baseline(self) -> None:
        self._base_samples: list = []
        self._base_time = 0.0
        self._base: Optional[tuple] = None

    def set_window(self, seconds: float) -> None:
        self.cfg.window_s = float(seconds)
        self.state.window_s = float(seconds)

    # ---------- nội bộ ----------
    def _push(self, s: _Sample) -> None:
        self._win.append(s)
        self._sums += (s.dt, s.dt * s.present, s.dt * s.attentive,
                       s.dt * s.closed, s.dt * s.drowsy_ev)
        W = float(self.cfg.window_s)
        while self._win and s.t - self._win[0].t > W:
            o = self._win.popleft()
            self._sums -= (o.dt, o.dt * o.present, o.dt * o.attentive,
                           o.dt * o.closed, o.dt * o.drowsy_ev)
        # Chống trôi số học sau hàng giờ cộng/trừ liên tục: định kỳ cộng lại từ đầu.
        self._pushes += 1
        if self._pushes % 5000 == 0:
            self._sums = np.zeros(5)
            for o in self._win:
                self._sums += (o.dt, o.dt * o.present, o.dt * o.attentive,
                               o.dt * o.closed, o.dt * o.drowsy_ev)
        np.maximum(self._sums, 0.0, out=self._sums)

    def _update_baseline(self, dt: float, yaw: float, pitch: float) -> None:
        if self._base is not None:
            return
        self._base_samples.append((yaw, pitch))
        self._base_time += dt
        if self._base_time >= self.cfg.baseline_s and len(self._base_samples) >= 10:
            arr = np.array(self._base_samples)
            self._base = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
            self._base_samples = []

    # ---------- API ----------
    def update(self, t: float, valid: bool, present: bool, pose=None,
               gaze_x: float = 0.0, eye_closed: bool = False) -> FocusState:
        """
        valid      : False khi liveness báo giả mạo / đang hiệu chỉnh -> bỏ qua khung.
        present    : thấy khuôn mặt người thật.
        pose       : HeadPose (pitch/yaw độ) — None hoặc không hợp lệ thì chỉ dùng hướng nhìn.
        gaze_x     : vị trí mống mắt trong hốc mắt, −1..1 (feature_extractor._gaze_normalized).
        eye_closed : trạng thái nhắm mắt (SignalTracker, có trễ Schmitt + ngưỡng hiệu chỉnh).
        """
        c = self.cfg
        dt = 0.0 if self._t_prev is None else min(max(t - self._t_prev, 0.0), self.MAX_DT)
        self._t_prev = t
        st = self.state
        st.window_s = float(c.window_s)

        if not valid:
            # Bỏ qua hoàn toàn: không cộng thời gian, reset các bộ đếm liên tục.
            self._off_since = self._closed_since = self._drop_since = None
            st.state = STATE_INVALID
            return st

        attentive = closed = drowsy_ev = False
        inst = STATE_ABSENT
        eff_yaw = d_pitch = 0.0
        if present:
            has_pose = pose is not None and getattr(pose, "valid", False)
            yaw = float(pose.yaw) if has_pose else 0.0
            pitch = float(pose.pitch) if has_pose else 0.0
            if has_pose and not eye_closed:
                self._update_baseline(dt, yaw, pitch)
            by, bp = self._base if self._base is not None else (0.0, 0.0)
            d_yaw, d_pitch = yaw - by, pitch - bp
            # Mắt nhắm thì mống mắt bị che -> gaze_x vô nghĩa, chỉ dùng tư thế đầu.
            eff_yaw = d_yaw + (0.0 if eye_closed else c.gaze_gain_deg * float(gaze_x))

            off_raw = (abs(eff_yaw) > c.yaw_tol_deg or d_pitch > c.pitch_down_tol_deg
                       or d_pitch < -c.pitch_up_tol_deg)
            if off_raw:
                if self._off_since is None:
                    self._off_since = t
            else:
                self._off_since = None
            looking_away = self._off_since is not None and t - self._off_since >= c.glance_grace_s

            closed = bool(eye_closed)
            if closed:
                if self._closed_since is None:
                    self._closed_since = t
            else:
                self._closed_since = None
            long_closure = self._closed_since is not None and t - self._closed_since >= c.long_closure_s

            if d_pitch > c.head_drop_deg:
                if self._drop_since is None:
                    self._drop_since = t
            else:
                self._drop_since = None
            head_drop = self._drop_since is not None and t - self._drop_since >= c.head_drop_s

            drowsy_ev = long_closure or head_drop
            attentive = not looking_away and not long_closure and not head_drop
            inst = (STATE_HEAD_DROP if head_drop else STATE_EYES_CLOSED if long_closure
                    else STATE_LOOKING_AWAY if looking_away else STATE_FOCUSED)
        else:
            self._off_since = self._closed_since = self._drop_since = None

        self._push(_Sample(t, dt, present, attentive, closed, drowsy_ev))

        T, Tp, Ta, Tc, Td = (float(v) for v in self._sums)
        P = Tp / T if T > 1e-6 else 0.0
        A = Ta / Tp if Tp > 1e-6 else 0.0
        perclos = Tc / Tp if Tp > 1e-6 else 0.0
        ev = Td / Tp if Tp > 1e-6 else 0.0
        Dz = 0.5 * min(1.0, perclos / max(c.perclos_ref, 1e-6)) \
            + 0.5 * min(1.0, ev / max(c.drowsy_event_ref, 1e-6))
        L = 1.0 - Dz
        wsum = c.w_attention + c.w_alertness + c.w_presence
        score = 100.0 * P * (c.w_attention * A + c.w_alertness * L + c.w_presence) / max(wsum, 1e-6)

        st.score = float(np.clip(score, 0.0, 100.0))
        st.level = focus_level(st.score)
        st.presence, st.attention, st.alertness, st.perclos = P, A, L, perclos
        st.window_filled = T
        st.ready = T >= c.min_window_s
        st.state = inst if st.ready else STATE_WARMUP if present else STATE_ABSENT
        st.baseline_ready = self._base is not None
        st.baseline_yaw, st.baseline_pitch = (self._base or (0.0, 0.0))
        st.eff_yaw, st.d_pitch = eff_yaw, d_pitch
        return st
