# -*- coding: utf-8 -*-
"""
liveness.py — Phân biệt NGƯỜI THẬT với khuôn mặt giả (ma-nơ-canh, búp bê, ảnh in, màn hình).
==============================================================================================
Ba trạng thái theo yêu cầu (+ một trạng thái chuyển tiếp):

    REAL_HUMAN            người thật — đưa vào tính điểm tập trung / mệt mỏi
    SPOOF_MANNEQUIN_DOLL  khuôn mặt BẤT ĐỘNG: không chớp mắt, không cử động cơ mặt
    SPOOF_PHOTO_SCREEN    khuôn mặt PHẲNG (ảnh in / màn hình) hoặc mô hình kết cấu báo giả
    NO_FACE               không có khuôn mặt — rời vị trí
    VERIFYING             vừa thấy một khuôn mặt mới, đang thu bằng chứng (tối đa 30 s)

── VÌ SAO KHÔNG CHỈ DÙNG MỘT MÔ HÌNH ANTI-SPOOFING ────────────────────────────────
Các mô hình gọn như MiniFASNet (Silent-Face-Anti-Spoofing) được huấn luyện cho TẤN CÔNG
ẢNH IN và PHÁT LẠI TRÊN MÀN HÌNH. Chúng không được huấn luyện với ma-nơ-canh hay búp bê —
một vật thể 3D có kết cấu "thật" — nên không thể trông cậy vào chúng cho trường hợp đó.
Thứ phân biệt người với ma-nơ-canh một cách chắc chắn là SINH LÝ: người thật chớp mắt và
cơ mặt luôn cử động; vật thể thì không. Vì vậy module kết hợp 4 loại bằng chứng:

  ① CHỚP MẮT — EAR của CẢ HAI mắt cùng tụt ≥ 30 % (và ≥ 4σ nhiễu) so với mức mở mắt của
     chính khuôn mặt đó, rồi cùng hồi lại trong 50–600 ms. Ngưỡng thích nghi, không phụ
     thuộc ngưỡng nhắm mắt đã hiệu chỉnh.
  ② CỬ ĐỘNG CƠ MẶT (non-rigid) — 4 tỉ số hình học:
        độ há miệng / dài sống mũi,   bề ngang miệng / khoảng cách hai mắt,
        độ cao chân mày / dài sống mũi (trái, phải)
     Phần biến thiên giải thích được bằng góc quay đầu (hồi quy theo yaw, pitch) bị loại
     bỏ trước, nên ma-nơ-canh bị xoay không tạo ra "cử động". Đo bằng tỉ số tín hiệu/nhiễu
     để không phụ thuộc độ rung landmark của từng camera (xem `_update_activity`).
  ③ ĐỘ PHẲNG (thị sai 3D) — khi khuôn mặt lệch ≥ 18° so với một khung trong 8 giây gần
     đây, khớp một phép biến đổi đồng phẳng (homography) giữa hai tập 14 điểm cứng. Ảnh/màn hình là mặt phẳng
     nên khớp gần như tuyệt đối; mặt thật 3D (mũi nhô, má lùi) để lại sai số lớn.
  ④ KẾT CẤU (tuỳ chọn) — MiniFASNet ONNX nếu đặt file vào `models/`. Chỉ có quyền PHỦ QUYẾT
     (báo giả), không tự mình xác nhận "thật" — vì nó không biết gì về ma-nơ-canh.

Quy tắc quyết định (có trễ, tránh nhấp nháy trạng thái):
  • Khuôn mặt mới xuất hiện / nhảy chỗ đột ngột → VERIFYING.
  • VERIFYING → REAL_HUMAN ngay khi có ①, hoặc ② (và ④ không phủ quyết).
  • VERIFYING quá `verify_timeout_s` mà không có ① lẫn ② → SPOOF_MANNEQUIN_DOLL.
  • REAL_HUMAN quá `revalidate_s` không có dấu hiệu sống nào → SPOOF_MANNEQUIN_DOLL.
  • ③ đủ phiếu "phẳng" hoặc ④ báo giả liên tục → SPOOF_PHOTO_SCREEN (ưu tiên cao nhất).
  • SPOOF_MANNEQUIN_DOLL → REAL_HUMAN khi thấy lại ① hoặc ② (người thật bị nhầm sẽ tự hồi
    phục ở lần chớp mắt kế tiếp).

GIỚI HẠN CẦN BIẾT: video phát lại trên màn hình có người THẬT trong đó vẫn có chớp mắt và
cử động. Chỉ ③ (khi màn hình bị nghiêng) hoặc ④ bắt được trường hợp này.

Các ngưỡng mặc định được đặt bằng mô phỏng hình học (khuôn mặt 3D tổng hợp + nhiễu
landmark ±0,6 px, xem tools/simulate_liveness.py) — hãy kiểm chứng lại bằng video thật
của chính hệ thống camera đang dùng và chỉnh trong `config.json` › `liveness`.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

REAL_HUMAN = "REAL_HUMAN"
SPOOF_MANNEQUIN_DOLL = "SPOOF_MANNEQUIN_DOLL"
SPOOF_PHOTO_SCREEN = "SPOOF_PHOTO_SCREEN"
NO_FACE = "NO_FACE"
VERIFYING = "VERIFYING"

STATE_LABELS = {
    REAL_HUMAN: "Người thật",
    SPOOF_MANNEQUIN_DOLL: "Không phải người thật",
    SPOOF_PHOTO_SCREEN: "Ảnh / màn hình",
    NO_FACE: "Vắng mặt",
    VERIFYING: "Đang xác minh",
}
SPOOF_MESSAGE = "Phát hiện khuôn mặt không hợp lệ / Không phải người thật"

# ---- chỉ số landmark (theo phía ẢNH, xem head_pose.py) ----
EYE_L_OUT, EYE_L_IN = 33, 133            # mắt bên trái ảnh
EYE_R_IN, EYE_R_OUT = 362, 263           # mắt bên phải ảnh
EAR_L = [33, 160, 158, 133, 153, 144]
EAR_R = [362, 385, 387, 263, 373, 380]
BROW_L = [70, 63, 105, 66, 107]
BROW_R = [336, 296, 334, 293, 300]
LIP_TOP, LIP_BOT, MOUTH_L, MOUTH_R = 13, 14, 61, 291
NOSE_ROOT, NOSE_BASE = 168, 2
# Điểm "cứng" (ít bị biểu cảm làm dịch) cho phép thử độ phẳng. KHÔNG dùng cằm / hàm:
# chúng dịch theo miệng khi nói, làm video phát lại trên màn hình trông như có chiều sâu.
RIGID = [33, 133, 362, 263, 1, 168, 2, 234, 454, 127, 356, 10, 9, 151]


# ---------------------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------------------
@dataclass
class LivenessStatus:
    state: str = NO_FACE
    reason: str = ""
    seconds_in_state: float = 0.0
    last_blink_age: float = float("inf")     # giây kể từ lần chớp mắt gần nhất
    activity: float = 0.0                    # SNR lớn nhất của cử động cơ mặt (≥ 5 = có cử động)
    planar_votes: int = 0
    depth_votes: int = 0
    texture_real: Optional[float] = None     # xác suất thật của MiniFASNet (None = tắt)
    changed: bool = False                    # trạng thái vừa đổi ở khung này

    @property
    def label(self) -> str:
        return STATE_LABELS.get(self.state, self.state)

    @property
    def is_spoof(self) -> bool:
        return self.state in (SPOOF_MANNEQUIN_DOLL, SPOOF_PHOTO_SCREEN)

    @property
    def scoring_allowed(self) -> bool:
        """Có được đưa khung này vào tính điểm không (VERIFYING: tạm tin)."""
        return self.state in (REAL_HUMAN, VERIFYING)


# ---------------------------------------------------------------------------
# ④ Mô hình kết cấu (tuỳ chọn)
# ---------------------------------------------------------------------------
class TextureAntiSpoof:
    """
    Bọc MiniFASNet (Silent-Face-Anti-Spoofing) dạng ONNX. Tiền xử lý theo đúng repo gốc:
      • mở rộng khung mặt ×`scale` (2.7 cho mô hình "2.7_80x80"), dời vào trong ảnh nếu tràn
      • resize 80×80, giữ BGR, KHÔNG chia 255 (to_tensor của repo đã bỏ phép chia)
      • softmax 3 lớp, lớp `real_index` (=1) là "thật"
    Không có onnxruntime hoặc không có file → `available = False`, module chạy bằng ①②③.
    """

    def __init__(self, model_path: str, scale: float = 2.7, size: int = 80,
                 real_index: int = 1, input_scale: float = 1.0):
        self.model_path = model_path
        self.scale = float(scale)
        self.size = int(size)
        self.real_index = int(real_index)
        self.input_scale = float(input_scale)
        self.session = None
        self.error = ""
        if not model_path or not os.path.isfile(model_path):
            self.error = "chưa có file mô hình"
            return
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(model_path,
                                                providers=["CPUExecutionProvider"])
            self._input = self.session.get_inputs()[0].name
        except ImportError:
            self.error = "chưa cài onnxruntime"
        except Exception as exc:                       # file hỏng, sai opset…
            self.error = f"không nạp được: {exc}"

    @property
    def available(self) -> bool:
        return self.session is not None

    @staticmethod
    def expand_box(src_w: int, src_h: int, box, scale: float) -> Tuple[int, int, int, int]:
        """Sao chép CropImage._get_new_box của repo gốc. box = (x, y, w, h)."""
        x, y, bw, bh = (float(v) for v in box)
        scale = min((src_h - 1) / bh, min((src_w - 1) / bw, scale))
        nw, nh = bw * scale, bh * scale
        cx, cy = bw / 2 + x, bh / 2 + y
        x0, y0 = cx - nw / 2, cy - nh / 2
        x1, y1 = cx + nw / 2, cy + nh / 2
        if x0 < 0:
            x1 -= x0
            x0 = 0
        if y0 < 0:
            y1 -= y0
            y0 = 0
        if x1 > src_w - 1:
            x0 -= x1 - src_w + 1
            x1 = src_w - 1
        if y1 > src_h - 1:
            y0 -= y1 - src_h + 1
            y1 = src_h - 1
        return int(x0), int(y0), int(x1), int(y1)

    def preprocess(self, frame_bgr: np.ndarray, box) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = self.expand_box(w, h, box, self.scale)
        crop = frame_bgr[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
        crop = cv2.resize(crop, (self.size, self.size))
        t = crop.astype(np.float32).transpose(2, 0, 1)[None] * self.input_scale
        return np.ascontiguousarray(t)

    def predict(self, frame_bgr: np.ndarray, box) -> Optional[float]:
        if self.session is None or box is None or box[2] < 8 or box[3] < 8:
            return None
        logits = self.session.run(None, {self._input: self.preprocess(frame_bgr, box)})[0]
        z = np.asarray(logits, dtype=np.float64).reshape(-1)
        p = np.exp(z - z.max())
        p /= p.sum()
        return float(p[self.real_index]) if self.real_index < len(p) else None


# ---------------------------------------------------------------------------
# Hình học khuôn mặt
# ---------------------------------------------------------------------------
def _d(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _ear_one(lm: np.ndarray, idx) -> float:
    p = lm[idx, :2]
    h = _d(p[0], p[3])
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2 * h) if h > 1e-6 else 0.0


def eye_aspect_ratio(lm: np.ndarray) -> float:
    return 0.5 * (_ear_one(lm, EAR_L) + _ear_one(lm, EAR_R))


def inter_ocular(lm: np.ndarray) -> float:
    cl = (lm[EYE_L_OUT, :2] + lm[EYE_L_IN, :2]) / 2
    cr = (lm[EYE_R_IN, :2] + lm[EYE_R_OUT, :2]) / 2
    return _d(cl, cr)


def expression_features(lm: np.ndarray) -> Optional[np.ndarray]:
    """4 tỉ số bất biến (gần đúng) với chuyển động đầu cứng — xem ② ở đầu file."""
    iod = inter_ocular(lm)
    nose = _d(lm[NOSE_ROOT, :2], lm[NOSE_BASE, :2])
    if iod < 1e-3 or nose < 1e-3:
        return None
    cl = (lm[EYE_L_OUT, :2] + lm[EYE_L_IN, :2]) / 2
    cr = (lm[EYE_R_IN, :2] + lm[EYE_R_OUT, :2]) / 2
    bl = lm[BROW_L, :2].mean(axis=0)
    br = lm[BROW_R, :2].mean(axis=0)
    return np.array([
        _d(lm[LIP_TOP, :2], lm[LIP_BOT, :2]) / nose,     # há miệng
        _d(lm[MOUTH_L, :2], lm[MOUTH_R, :2]) / iod,      # cười / mím
        _d(bl, cl) / nose,                                # chân mày trái
        _d(br, cr) / nose,                                # chân mày phải
    ], dtype=np.float64)


def foreshortening_deg(ref: np.ndarray, cur: np.ndarray) -> float:
    """
    Góc nghiêng ngoài mặt phẳng ước lượng THUẦN 2D: khớp affine giữa hai tập điểm cứng,
    độ co không đều (σ2/σ1) của phép affine ≈ cos(góc). Dịch, phóng to, xoay trong mặt
    phẳng ảnh đều không làm co không đều -> 0°.

    Cần cái này vì HeadPoseEstimator KHÔNG đo được góc nghiêng của một tấm ảnh: PnP giả
    định khuôn mặt 3D (mũi nhô), nên với ảnh phẳng bị nghiêng 20° nó chỉ báo vài độ.
    """
    a = ref[RIGID, :2].astype(np.float64)
    b = cur[RIGID, :2].astype(np.float64)
    X = np.hstack([a, np.ones((len(a), 1))])
    sol, *_ = np.linalg.lstsq(X, b, rcond=None)
    sv = np.linalg.svd(sol[:2].T, compute_uv=False)
    if sv[0] <= 1e-9:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(sv[1] / sv[0], 0.0, 1.0))))


def planarity_residual(ref: np.ndarray, cur: np.ndarray) -> Optional[float]:
    """Sai số (RMS, đơn vị = khoảng cách hai mắt) khi khớp homography giữa 2 tập điểm cứng."""
    a = ref[RIGID, :2].astype(np.float64)
    b = cur[RIGID, :2].astype(np.float64)
    H, _ = cv2.findHomography(a, b, 0)
    if H is None:
        return None
    proj = cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(-1, 2)
    iod = inter_ocular(cur)
    if iod < 1e-3:
        return None
    return float(np.sqrt(np.mean(np.sum((proj - b) ** 2, axis=1))) / iod)


# ---------------------------------------------------------------------------
# Bộ phát hiện
# ---------------------------------------------------------------------------
class LivenessDetector:
    def __init__(self, cfg, texture: Optional[TextureAntiSpoof] = None):
        self.cfg = cfg
        self.texture = texture
        self.reset()

    # ---------- trạng thái ----------
    def reset(self) -> None:
        self.state = NO_FACE
        self._state_since: Optional[float] = None
        self._absent_since: Optional[float] = None
        self._verify_start: Optional[float] = None
        self._last_vital: Optional[float] = None
        self._last_blink: Optional[float] = None
        self._reason = ""
        self._prev_center: Optional[np.ndarray] = None
        self._clear_evidence()

    def _clear_evidence(self) -> None:
        self._ear_times: Deque[float] = deque()
        self._ear_l: Deque[float] = deque()
        self._ear_r: Deque[float] = deque()
        self._blink_start: Optional[float] = None
        self._feat_hist: Deque[tuple] = deque()             # (t, đặc trưng, (yaw, pitch))
        self._activity = 0.0
        self._activity_hit = False
        self._last_act_t = -1e9
        self._plan_refs: Deque[tuple] = deque()            # (t, landmark, (yaw, pitch))
        self._lm_smooth: Deque[np.ndarray] = deque(maxlen=6)
        self._votes: Deque[Tuple[float, bool]] = deque()   # (t, phẳng?)
        self._last_plan_t = -1e9
        self._tex_ema: Optional[float] = None
        self._tex_low_since: Optional[float] = None
        self._last_tex_t = -1e9

    def _set(self, state: str, t: float, reason: str = "") -> bool:
        if state == self.state:
            if reason:
                self._reason = reason
            return False
        self.state = state
        self._state_since = t
        self._reason = reason
        return True

    # ---------- ① chớp mắt ----------
    def _eye_closed(self, hist: Deque[float]) -> Optional[Tuple[bool, bool]]:
        """
        (đang nhắm?, đã mở lại?) cho MỘT mắt. EAR được lọc trung vị 3 khung; "nhắm" phải
        tụt dưới mức mở mắt (phân vị 75 trong 3 s) một khoảng vượt CẢ hai ngưỡng:
          • tương đối: (1 − blink_drop_ratio) × mức mở   (mặc định 30 %)
          • thống kê : blink_noise_k × σ nhiễu EAR        (σ từ sai phân, ước lượng MAD)
        """
        c = self.cfg
        if len(hist) < 10:
            return None
        vals = np.fromiter(hist, dtype=np.float64, count=len(hist))
        e_s = float(np.median(vals[-3:]))
        open_ear = float(np.percentile(vals, 75))
        if open_ear < c.blink_min_open_ear:
            return None
        opened = vals[vals > c.blink_reopen_ratio * open_ear]
        sigma = (1.4826 * float(np.median(np.abs(np.diff(opened)))) / np.sqrt(2.0)
                 if len(opened) >= 6 else 0.0)
        depth = max((1.0 - c.blink_drop_ratio) * open_ear, c.blink_noise_k * sigma)
        return e_s < open_ear - depth, e_s > open_ear - 0.5 * depth

    def _update_blink(self, t: float, lm: np.ndarray) -> bool:
        """
        Chớp mắt = CẢ HAI mắt cùng tụt sâu rồi cùng mở lại trong 50–600 ms.
        Yêu cầu hai mắt đồng thời là thứ chặn ma-nơ-canh / ảnh: rung landmark ở hai mắt độc
        lập nhau, nên xác suất cả hai cùng "giả nhắm" trong cùng khung là rất nhỏ; còn
        chớp mắt thật thì luôn đồng thời hai bên.
        """
        c = self.cfg
        self._ear_times.append(t)
        self._ear_l.append(_ear_one(lm, EAR_L))
        self._ear_r.append(_ear_one(lm, EAR_R))
        while self._ear_times and t - self._ear_times[0] > c.blink_baseline_s:
            self._ear_times.popleft()
            self._ear_l.popleft()
            self._ear_r.popleft()
        a = self._eye_closed(self._ear_l)
        b = self._eye_closed(self._ear_r)
        if a is None or b is None:
            self._blink_start = None
            return False
        closed = a[0] and b[0]
        reopened = a[1] and b[1]
        if closed and self._blink_start is None:
            self._blink_start = t
        elif self._blink_start is not None and reopened:
            dur = t - self._blink_start
            self._blink_start = None
            if c.blink_min_s <= dur <= c.blink_max_s:
                self._last_blink = t
                return True
        elif self._blink_start is not None and t - self._blink_start > c.blink_max_s:
            self._blink_start = None       # nhắm quá lâu: không tính là chớp
        return False

    # ---------- ② cử động cơ mặt ----------
    def _update_activity(self, t: float, lm: np.ndarray, pose) -> bool:
        """
        Biên độ cử động KHÔNG GIẢI THÍCH ĐƯỢC bằng chuyển động đầu cứng, tính bằng tỉ số
        tín hiệu / nhiễu để không phụ thuộc độ rung landmark của từng camera:

          1. Trong 4 s gần nhất, hồi quy từng đặc trưng theo (yaw, pitch, yaw², pitch²) rồi
             lấy PHẦN DƯ. Ma-nơ-canh bị xoay: đặc trưng chỉ là hàm của góc nhìn -> phần dư
             ≈ nhiễu. Người nói / cười: phần dư mang biểu cảm.
          2. Lọc trung vị 7 khung (~0,3 s) -> tín hiệu; phần còn lại -> ước lượng nhiễu σ (MAD).
          3. Có cử động ⇔ ∃ đặc trưng: biên độ (p95 − p5) ≥ activity_threshold
                                         VÀ biên độ / σ ≥ activity_snr.
        Mô phỏng: nhiễu 2 px, ma-nơ-canh xoay ±25° -> SNR ≤ 4; người nói chuyện -> SNR 6–9.
        """
        c = self.cfg
        f = expression_features(lm)
        if f is None:
            return False
        ok_pose = pose is not None and getattr(pose, "valid", False)
        yp = (float(pose.yaw), float(pose.pitch)) if ok_pose else (np.nan, np.nan)
        hist = self._feat_hist
        hist.append((t, f, yp))
        while hist and t - hist[0][0] > c.activity_window_s:
            hist.popleft()
        if t - self._last_act_t < c.activity_interval_s:
            return self._activity_hit
        self._last_act_t = t
        self._activity_hit = False
        if len(hist) < 20:
            self._activity = 0.0
            return False

        X = np.stack([h[1] for h in hist])
        Q = np.array([h[2] for h in hist], dtype=np.float64)
        good = ~np.isnan(Q).any(axis=1)
        if good.mean() >= 0.6:
            X, Q = X[good], Q[good]
            A = np.column_stack([np.ones(len(Q)), Q, Q ** 2])
            coef, *_ = np.linalg.lstsq(A, X, rcond=None)
            X = X - A @ coef
        k = 7
        if len(X) < 3 * k:
            return False
        pad = np.pad(X, ((k // 2, k // 2), (0, 0)), mode="edge")
        S = np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=0), axis=-1)
        sigma = 1.4826 * np.median(np.abs(X - S), axis=0) + 1e-6
        spread = np.percentile(S, 95, axis=0) - np.percentile(S, 5, axis=0)
        snr = spread / sigma
        hit = (spread >= c.activity_threshold) & (snr >= c.activity_snr)
        self._activity = float(snr.max())
        self._activity_hit = bool(hit.any())
        return self._activity_hit

    # ---------- ③ độ phẳng ----------
    def _update_planarity(self, t: float, lm: np.ndarray, pose) -> None:
        """
        Mỗi `planar_interval_s`: so khung hiện tại với các khung trong `planar_ref_max_age_s`
        giây gần đây, chọn khung LỆCH GÓC NHIỀU NHẤT. Góc lệch lấy max của (a) thay đổi tư
        thế PnP và (b) độ co phối cảnh 2D — (b) là thứ duy nhất "thấy" được ảnh phẳng bị
        nghiêng. Đủ góc thì khớp homography: sai số nhỏ = phẳng, lớn = có chiều sâu.
        """
        c = self.cfg
        while self._votes and t - self._votes[0][0] > c.planar_memory_s:
            self._votes.popleft()
        # Trung bình 6 khung gần nhất: rung landmark (±0,7 px) tự nó đã tạo ra "độ co"
        # giả ~8°, lấy max trên nhiều khung tham chiếu còn khuếch đại thêm. Làm mượt giảm
        # nhiễu đó xuống dưới ngưỡng 18°.
        self._lm_smooth.append(lm[:, :2])
        if len(self._lm_smooth) < self._lm_smooth.maxlen:
            return
        if t - self._last_plan_t < c.planar_interval_s:
            return
        lm = np.mean(np.stack(self._lm_smooth), axis=0)
        self._last_plan_t = t
        yp = None
        if pose is not None and getattr(pose, "valid", False):
            yp = (float(pose.yaw), float(pose.pitch))
        refs = self._plan_refs
        while refs and t - refs[0][0] > c.planar_ref_max_age_s:
            refs.popleft()

        best_rot, best_lm = 0.0, None
        for _, rlm, ryp in refs:
            rot = foreshortening_deg(rlm, lm)
            if yp is not None and ryp is not None:
                rot = max(rot, float(np.hypot(yp[0] - ryp[0], yp[1] - ryp[1])))
            if rot > best_rot:
                best_rot, best_lm = rot, rlm
        refs.append((t, lm.copy(), yp))

        if best_lm is None or best_rot < c.planar_min_rotation_deg:
            return
        r = planarity_residual(best_lm, lm)
        if r is None:
            return
        # Mặt phẳng: sai số chỉ là nhiễu landmark (đã làm mượt), không tăng theo góc xoay.
        # Mặt 3D: thị sai (mũi nhô, má lùi) tăng theo góc — ở ≥18° đã vượt xa ngưỡng.
        self._votes.append((t, r < c.planar_flat_threshold))

    def _planar_verdict(self) -> Tuple[int, int, bool]:
        flat = sum(1 for _, v in self._votes if v)
        deep = len(self._votes) - flat
        is_flat = flat >= self.cfg.planar_votes_needed and flat >= 3 * deep
        return flat, deep, is_flat

    # ---------- ④ kết cấu ----------
    def _update_texture(self, t: float, frame, box) -> bool:
        """Trả True nếu mô hình kết cấu đang PHỦ QUYẾT (báo giả đủ lâu)."""
        c = self.cfg
        if self.texture is None or not self.texture.available or frame is None:
            return False
        if t - self._last_tex_t >= c.texture_interval_s:
            self._last_tex_t = t
            try:
                p = self.texture.predict(frame, box)
            except Exception:
                p = None
            if p is not None:
                self._tex_ema = p if self._tex_ema is None else 0.3 * p + 0.7 * self._tex_ema
        if self._tex_ema is None:
            return False
        if self._tex_ema < c.texture_spoof_threshold:
            if self._tex_low_since is None:
                self._tex_low_since = t
            return t - self._tex_low_since >= c.texture_spoof_hold_s
        self._tex_low_since = None
        return False

    # ---------- API ----------
    def update(self, t: float, landmarks_px: Optional[np.ndarray], frame_bgr=None,
               face_box=None, pose=None) -> LivenessStatus:
        """
        landmarks_px : (478, 3) toạ độ pixel trên khung hiển thị, hoặc None nếu không thấy mặt.
        face_box     : (x, y, w, h) trên khung hiển thị — cho mô hình kết cấu.
        pose         : HeadPose (cho phép thử độ phẳng).
        """
        c = self.cfg
        if self._state_since is None:
            self._state_since = t
        changed = False

        if not c.enabled:
            st = REAL_HUMAN if landmarks_px is not None else NO_FACE
            changed = self._set(st, t)
            return LivenessStatus(state=self.state, changed=changed,
                                  seconds_in_state=t - self._state_since)

        # ---- không thấy mặt ----
        if landmarks_px is None:
            if self._absent_since is None:
                self._absent_since = t
            if t - self._absent_since >= c.absent_grace_s:
                changed = self._set(NO_FACE, t, "Không có khuôn mặt trong khung hình")
                self._clear_evidence()
                self._prev_center = None
            return self._status(t, changed)

        lm = landmarks_px
        iod = inter_ocular(lm)
        center = lm[RIGID, :2].mean(axis=0)
        # Khuôn mặt "mới": vừa xuất hiện lại, hoặc nhảy chỗ quá xa trong một khung
        # (đổi người / đưa vật khác vào) -> xác minh lại từ đầu.
        jumped = (self._prev_center is not None and iod > 1e-3
                  and _d(center, self._prev_center) > c.jump_iod * iod)
        self._prev_center = center
        self._absent_since = None
        if self.state == NO_FACE or jumped:
            self._clear_evidence()
            self._verify_start = t
            self._last_vital = None
            changed = self._set(VERIFYING, t, "Đang thu thập dấu hiệu sinh học") or changed

        # ---- thu bằng chứng ----
        if self._update_blink(t, lm):
            self._last_vital = t
        if self._update_activity(t, lm, pose):
            self._last_vital = t
        self._update_planarity(t, lm, pose)
        tex_veto = self._update_texture(t, frame_bgr, face_box)
        _, _, is_flat = self._planar_verdict()

        # ---- quyết định ----
        vital_recent = (self._last_vital is not None
                        and t - self._last_vital <= c.revalidate_s)
        if is_flat:
            changed = self._set(SPOOF_PHOTO_SCREEN, t,
                                "Khuôn mặt phẳng: không có thị sai 3D khi xoay "
                                "(ảnh in / màn hình)") or changed
        elif tex_veto:
            changed = self._set(SPOOF_PHOTO_SCREEN, t,
                                f"Mô hình chống giả mạo: kết cấu ảnh in / màn hình "
                                f"(xác suất thật {self._tex_ema * 100:.0f}%)") or changed
        elif self.state == VERIFYING:
            if self._last_vital is not None:
                changed = self._set(REAL_HUMAN, t, self._vital_reason(t)) or changed
            elif self._verify_start is not None and t - self._verify_start >= c.verify_timeout_s:
                changed = self._set(SPOOF_MANNEQUIN_DOLL, t, self._static_reason(c.verify_timeout_s)) or changed
        elif self.state == REAL_HUMAN:
            if not vital_recent:
                changed = self._set(SPOOF_MANNEQUIN_DOLL, t, self._static_reason(c.revalidate_s)) or changed
            else:
                self._reason = self._vital_reason(t)
        elif self.state == SPOOF_MANNEQUIN_DOLL:
            if self._last_vital is not None and t - self._last_vital < 1.0:
                changed = self._set(REAL_HUMAN, t, self._vital_reason(t)) or changed
        elif self.state == SPOOF_PHOTO_SCREEN:
            # "Dính": ảnh giữ yên thì phiếu phẳng hết hạn nhưng nó vẫn là ảnh. Chỉ xác minh
            # lại khi có bằng chứng NGƯỢC rõ ràng (đủ phiếu "có chiều sâu" và kết cấu ổn),
            # hoặc khi khuôn mặt rời khung / nhảy chỗ (xử lý ở trên).
            flat, deep, _ = self._planar_verdict()
            tex_ok = self._tex_ema is None or self._tex_ema >= c.texture_real_threshold
            if deep >= c.planar_votes_needed and deep > flat and tex_ok:
                self._verify_start = t
                self._last_vital = None
                changed = self._set(VERIFYING, t, "Đang xác minh lại") or changed
        return self._status(t, changed)

    def _vital_reason(self, t: float) -> str:
        if self._last_blink is not None and t - self._last_blink < 60:
            return f"Chớp mắt {t - self._last_blink:.0f} s trước"
        return "Cơ mặt có cử động tự nhiên"

    @staticmethod
    def _static_reason(seconds: float) -> str:
        return (f"Khuôn mặt bất động {seconds:.0f} s: không chớp mắt, không cử động cơ mặt "
                f"(ma-nơ-canh / búp bê / ảnh)")

    def _status(self, t: float, changed: bool) -> LivenessStatus:
        flat, deep, _ = self._planar_verdict()
        return LivenessStatus(
            state=self.state, reason=self._reason,
            seconds_in_state=t - (self._state_since or t),
            last_blink_age=(t - self._last_blink) if self._last_blink is not None else float("inf"),
            activity=self._activity, planar_votes=flat, depth_votes=deep,
            texture_real=self._tex_ema, changed=changed)
