# -*- coding: utf-8 -*-
"""
drowsiness.py — Đầu "Buồn ngủ" theo đúng giao thức research_v2 (hiệu chỉnh theo người).
=========================================================================================
KẾT QUẢ NGHIÊN CỨU QUYẾT ĐỊNH THIẾT KẾ NÀY (UTA-RLDD, 5-fold theo người, nhãn gốc L0):
  • Không hiệu chỉnh, mọi mô hình chỉ ~0,40–0,45 trên người mới: mức mở mắt, dáng ngồi,
    vị trí camera của mỗi người khác nhau nhiều hơn khác biệt giữa tỉnh và buồn ngủ.
  • Hiệu chỉnh theo người — lấy vài phút đầu, lúc người đó còn tỉnh táo, làm MỨC NỀN rồi
    z-score mọi đặc trưng theo mức nền ấy — đưa HGB stats-80 lên 0,558 (đoạn 10 s),
    0,580 (cửa sổ 1 phút), 0,643 (cả video).  LSTM sinh lý + stats: 0,552 / 0,571 / 0,597.
  • Cửa sổ dài ổn định hơn đoạn 10 s -> app hiển thị KẾT LUẬN theo cửa sổ 1 phút.

QUY TRÌNH TRONG APP (mô phỏng đúng thí nghiệm):
  1. HIỆU CHỈNH (mặc định 120 s hiện diện hợp lệ, chỉnh 1–5 phút): người dùng ngồi tự nhiên,
     TỈNH TÁO, nhìn màn hình. Cứ 5 s lấy một cửa sổ 10 s -> stats-80 thô + chuỗi 60×8 thô.
     Research dùng 1/3 đầu video Tỉnh táo (~3 phút); 2 phút là điểm dung hoà cho demo.
  2. MỨC NỀN: trung bình / độ lệch chuẩn từng chiều của các cửa sổ hiệu chỉnh. Độ lệch chuẩn
     chặn dưới bằng 10 % độ lệch chuẩn CHUNG của tập huấn luyện (y hệt subject_zscore()
     và calibrate_sequences()), nên một chiều gần như hằng số không làm z-score bùng nổ.
  3. CHẠY: cứ 5 s một cửa sổ 10 s -> z-score theo mức nền -> HGB (chính) và LSTM (đối chiếu)
     -> xác suất đoạn 10 s. Kết luận = trung bình xác suất các đoạn trong 60 s gần nhất.

CỬA SỔ 10 s = 60 KHUNG, ĐÚNG CÁCH TRÍCH LÚC TRAIN:
  uta_build lấy 60 khung CÁCH ĐỀU bằng np.linspace trên đoạn 10 s (≈ 6 khung/giây). Ở đây
  giữ lịch sử MỌI khung kèm thời điểm, rồi lấy 60 khung gần nhất với 60 mốc linspace trong
  10 s vừa qua — cùng phép lấy mẫu, chỉ khác là trên dữ liệu trực tiếp.
  Khung không thấy mặt -> vector 0 (đúng như eye.npy). Khung bị đánh dấu giả mạo hoặc đang
  hiệu chỉnh mắt cũng được coi là "không thấy mặt". Cửa sổ có < 60 % khung hợp lệ bị bỏ
  (lúc hiệu chỉnh: < 80 %).
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np

from .model_zoo import DROWSY_CLASSES, AppModels, make_output, temporal_stats

WIN_S = 10.0             # độ dài đoạn UTA
WIN_FRAMES = 60          # số khung mỗi đoạn
HOP_S = 5.0              # cứ 5 s tính một đoạn mới (chồng 50 %)
MINUTE_S = 60.0          # cửa sổ kết luận
MIN_MINUTE_CHUNKS = 3    # cần ≥ 3 đoạn (~20 s) mới đưa ra kết luận
VALID_RUN = 0.60
VALID_CALIB = 0.80
CLIP_SEQ = 10.0
BASELINE_VERSION = 1

PHASE_UNAVAILABLE = "unavailable"   # chưa có mô hình xuất từ research_v2
PHASE_IDLE = "idle"                 # chưa có mức nền, chưa hiệu chỉnh
PHASE_CALIB = "calibrating"
PHASE_READY = "ready"


@dataclass
class DrowsyState:
    phase: str = PHASE_IDLE
    calib_progress: float = 0.0       # 0..1
    calib_valid_s: float = 0.0
    calib_target_s: float = 120.0
    calib_windows: int = 0
    message: str = ""
    baseline_source: str = ""         # "phiên này" | "đã lưu dd/mm hh:mm"
    chunk_hgb: Optional[np.ndarray] = None
    chunk_lstm: Optional[np.ndarray] = None
    minute_hgb: Optional[np.ndarray] = None
    minute_lstm: Optional[np.ndarray] = None
    minute_chunks: int = 0
    session_hgb: Optional[np.ndarray] = None
    session_chunks: int = 0
    window_valid: float = 0.0
    new_chunk: bool = False
    predict_ms: float = 0.0
    calib_done_now: bool = False      # đúng một lần, khi vừa hiệu chỉnh xong


@dataclass
class Baseline:
    mu_stats: np.ndarray
    sd_stats: np.ndarray            # ĐÃ chặn dưới
    mu_eye: np.ndarray
    sd_eye: np.ndarray              # ĐÃ chặn dưới
    n_windows: int
    seconds: float
    created: float = field(default_factory=time.time)
    model_id: str = ""

    def to_json(self) -> dict:
        return {"version": BASELINE_VERSION, "model_id": self.model_id,
                "created": self.created, "n_windows": int(self.n_windows),
                "seconds": float(self.seconds),
                "mu_stats": self.mu_stats.tolist(), "sd_stats": self.sd_stats.tolist(),
                "mu_eye": self.mu_eye.tolist(), "sd_eye": self.sd_eye.tolist()}

    @staticmethod
    def from_json(d: dict) -> "Baseline":
        if int(d.get("version", 0)) != BASELINE_VERSION:
            raise ValueError("phiên bản tệp mức nền không khớp")
        b = Baseline(np.asarray(d["mu_stats"], np.float64), np.asarray(d["sd_stats"], np.float64),
                     np.asarray(d["mu_eye"], np.float64), np.asarray(d["sd_eye"], np.float64),
                     int(d["n_windows"]), float(d["seconds"]), float(d.get("created", 0.0)),
                     str(d.get("model_id", "")))
        if b.mu_stats.shape != (80,) or b.mu_eye.shape != (8,):
            raise ValueError("kích thước mức nền sai")
        if not (np.all(np.isfinite(b.sd_stats)) and np.all(b.sd_stats > 0)
                and np.all(np.isfinite(b.sd_eye)) and np.all(b.sd_eye > 0)):
            raise ValueError("mức nền chứa giá trị không hợp lệ")
        return b

    def label(self) -> str:
        return time.strftime("%d/%m %H:%M", time.localtime(self.created))


def compute_baseline(rows: np.ndarray, seqs: np.ndarray, models: AppModels,
                     seconds: float) -> Baseline:
    """
    rows: (n, 80) stats-80 thô của các cửa sổ hiệu chỉnh; seqs: (n, 60, 8) chuỗi thô.
    Sao chép subject_zscore() (eps 1e-6) và calibrate_sequences() (eps 1e-4) của uta_calib.py.
    """
    g_mu_s, g_sd_s = models.g_mu_stats.astype(np.float64), models.g_sd_stats.astype(np.float64)
    g_mu_e, g_sd_e = models.g_mu_eye.astype(np.float64), models.g_sd_eye.astype(np.float64)
    floor_s = 0.1 * np.where(np.isfinite(g_sd_s), g_sd_s, 0) + 1e-6
    floor_e = 0.1 * g_sd_e + 1e-4
    if len(rows) >= 2:
        mu = np.nanmean(rows, axis=0)
        sd = np.nanstd(rows, axis=0)
        mu = np.where(np.isfinite(mu), mu, g_mu_s)
        sd = np.where(np.isfinite(sd), sd, g_sd_s)
        f = seqs.reshape(-1, 8).astype(np.float64)
        mu_e, sd_e = f.mean(0), f.std(0)
    else:                      # giống research: không đủ mẫu -> thống kê chung
        mu, sd, mu_e, sd_e = g_mu_s, g_sd_s, g_mu_e, g_sd_e
    return Baseline(mu, np.maximum(sd, floor_s), mu_e, np.maximum(sd_e, floor_e),
                    int(len(rows)), float(seconds),
                    model_id=str((models.manifest or {}).get("export_id", "")))


class DrowsinessEstimator:
    """Không phụ thuộc Qt — chạy trong luồng suy luận, kiểm thử được bằng dữ liệu giả."""

    def __init__(self, models: AppModels, calib_seconds: float = 120.0):
        self.models = models
        self.calib_seconds = float(calib_seconds)
        self.baseline: Optional[Baseline] = None
        self.baseline_source = ""
        self._hist: Deque[Tuple[float, np.ndarray, bool]] = deque()
        self._phase = PHASE_IDLE if models.has_drowsy else PHASE_UNAVAILABLE
        self._next_hop = 0.0
        self._calib_rows: List[np.ndarray] = []
        self._calib_seqs: List[np.ndarray] = []
        self._calib_valid_s = 0.0
        self._last_t: Optional[float] = None
        self._chunks: Deque[Tuple[float, np.ndarray, Optional[np.ndarray]]] = deque()
        self._sess_sum = np.zeros(3)
        self._sess_n = 0
        self._last = DrowsyState(phase=self._phase)
        self._calib_done_flag = False

    # ---------------- điều khiển ----------------
    @property
    def phase(self) -> str:
        return self._phase

    @property
    def available(self) -> bool:
        return self._phase != PHASE_UNAVAILABLE

    def start_calibration(self, seconds: Optional[float] = None) -> None:
        if not self.available:
            return
        if seconds is not None:
            self.calib_seconds = float(np.clip(seconds, 30.0, 600.0))
        self._phase = PHASE_CALIB
        self._calib_rows, self._calib_seqs = [], []
        self._calib_valid_s = 0.0
        self._next_hop = 0.0
        self._reset_predictions()

    def apply_baseline(self, b: Baseline, source: str) -> None:
        if not self.available:
            return
        self.baseline = b
        self.baseline_source = source
        self._phase = PHASE_READY
        self._next_hop = 0.0
        self._reset_predictions()

    def reset_session(self) -> None:
        """Phiên mới: xoá lịch sử + dự đoán, GIỮ mức nền (cùng người, cùng chỗ ngồi)."""
        self._hist.clear()
        self._last_t = None
        self._next_hop = 0.0
        self._reset_predictions()
        if self._phase == PHASE_CALIB:
            self.start_calibration()

    def _reset_predictions(self) -> None:
        self._chunks.clear()
        self._sess_sum[:] = 0
        self._sess_n = 0

    # ---------------- lưu / nạp mức nền ----------------
    def save_baseline(self, path: Path, extra: Optional[dict] = None) -> bool:
        if self.baseline is None:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        d = self.baseline.to_json()
        d.update(extra or {})          # vd: nguồn video — chỉ để người đọc tệp biết
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return True

    def load_baseline_file(self, path: Path) -> Tuple[Optional[Baseline], str]:
        path = Path(path)
        if not path.exists():
            return None, "chưa có mức nền đã lưu"
        try:
            b = Baseline.from_json(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:
            return None, f"tệp mức nền hỏng: {exc}"
        mid = str((self.models.manifest or {}).get("export_id", ""))
        if b.model_id and mid and b.model_id != mid:
            return None, "mức nền đo với bộ mô hình khác — cần hiệu chỉnh lại"
        return b, ""

    # ---------------- lấy cửa sổ ----------------
    def _window(self, t_end: float) -> Optional[Tuple[np.ndarray, float]]:
        """60 khung gần nhất với linspace(t_end-10, t_end, 60). None nếu lịch sử < 9,5 s."""
        if not self._hist or self._hist[0][0] > t_end - (WIN_S - 0.5):
            return None
        ts = np.fromiter((h[0] for h in self._hist), float, len(self._hist))
        targets = np.linspace(t_end - WIN_S, t_end, WIN_FRAMES)
        j = np.clip(np.searchsorted(ts, targets), 1, len(ts) - 1)
        left = ts[j - 1]
        right = ts[j]
        j = np.where(np.abs(targets - left) <= np.abs(right - targets), j - 1, j)
        seq = np.zeros((WIN_FRAMES, 8), np.float32)
        valid = np.zeros(WIN_FRAMES, bool)
        for k, idx in enumerate(j):
            _, ph, ok = self._hist[idx]
            if ok:
                seq[k] = ph
                valid[k] = True
        return seq, float(valid.mean())

    # ---------------- vòng chính ----------------
    def push(self, t: float, physio: np.ndarray, valid: bool) -> DrowsyState:
        """Gọi MỖI khung. Trả trạng thái (đoạn mới chỉ tính khi tới mốc 5 s)."""
        st = self._last
        st.new_chunk = False
        st.calib_done_now = False
        if not self.available:
            st.phase = PHASE_UNAVAILABLE
            return st
        valid = bool(valid) and physio is not None
        self._hist.append((float(t), np.asarray(physio, np.float32) if valid
                           else np.zeros(8, np.float32), valid))
        while self._hist and self._hist[0][0] < t - (WIN_S + 2.0):
            self._hist.popleft()
        dt = 0.0 if self._last_t is None else float(np.clip(t - self._last_t, 0.0, 0.5))
        self._last_t = t

        if self._phase == PHASE_CALIB and valid:
            self._calib_valid_s += dt

        if self._phase in (PHASE_CALIB, PHASE_READY) and t >= self._next_hop:
            win = self._window(t)
            if win is not None:
                self._next_hop = t + HOP_S
                seq, vr = win
                st.window_valid = vr
                if self._phase == PHASE_CALIB:
                    if vr >= VALID_CALIB:
                        self._calib_rows.append(temporal_stats(seq))
                        self._calib_seqs.append(seq)
                else:
                    if vr >= VALID_RUN:
                        self._predict(t, seq, st)

        if self._phase == PHASE_CALIB and self._calib_valid_s >= self.calib_seconds \
                and len(self._calib_rows) >= 2:
            rows = np.stack(self._calib_rows).astype(np.float64)
            seqs = np.stack(self._calib_seqs)
            self.baseline = compute_baseline(rows, seqs, self.models, self._calib_valid_s)
            self.baseline_source = "đo phiên này"
            self._phase = PHASE_READY
            self._reset_predictions()
            st.calib_done_now = True

        st.phase = self._phase
        st.calib_target_s = self.calib_seconds
        st.calib_valid_s = self._calib_valid_s
        st.calib_windows = len(self._calib_rows)
        st.calib_progress = (min(1.0, self._calib_valid_s / max(1.0, self.calib_seconds))
                             if self._phase == PHASE_CALIB else
                             (1.0 if self._phase == PHASE_READY else 0.0))
        st.baseline_source = (self.baseline_source if self._phase == PHASE_READY else "")
        st.message = self._message(st)
        return st

    def _message(self, st: DrowsyState) -> str:
        if self._phase == PHASE_UNAVAILABLE:
            return "Chưa có mô hình — chạy EXPORT_APP_MODELS.bat"
        if self._phase == PHASE_IDLE:
            return "Chưa có mức nền tỉnh táo"
        if self._phase == PHASE_CALIB:
            left = max(0.0, self.calib_seconds - self._calib_valid_s)
            return (f"Đo mức nền tỉnh táo… còn {left:.0f} s — ngồi tự nhiên, nhìn màn hình")
        if st.minute_chunks < MIN_MINUTE_CHUNKS:
            return f"Đang tích luỹ cửa sổ 1 phút ({st.minute_chunks}/{MIN_MINUTE_CHUNKS} đoạn)"
        return f"Cửa sổ 1 phút · {st.minute_chunks} đoạn 10 s"

    def _predict(self, t: float, seq: np.ndarray, st: DrowsyState) -> None:
        b = self.baseline
        t0 = time.perf_counter()
        stats = temporal_stats(seq).astype(np.float64)
        z_stats = (stats - b.mu_stats) / b.sd_stats
        p_hgb = self.models.drowsy_hgb.predict_proba(z_stats[None, :])[0]
        p_lstm = None
        if self.models.drowsy_lstm is not None:
            z_eye = np.clip((seq.astype(np.float64) - b.mu_eye) / b.sd_eye, -CLIP_SEQ, CLIP_SEQ)
            p_lstm = self.models.drowsy_lstm.predict_proba(
                [z_eye[None].astype(np.float32).astype(np.float64), z_stats[None]])[0]
        st.predict_ms = (time.perf_counter() - t0) * 1000.0
        self._chunks.append((t, p_hgb, p_lstm))
        while self._chunks and self._chunks[0][0] < t - MINUTE_S + 1e-6:
            self._chunks.popleft()
        self._sess_sum += p_hgb
        self._sess_n += 1
        st.new_chunk = True
        st.chunk_hgb, st.chunk_lstm = p_hgb, p_lstm
        st.minute_chunks = len(self._chunks)
        st.minute_hgb = np.mean([c[1] for c in self._chunks], axis=0)
        ls = [c[2] for c in self._chunks if c[2] is not None]
        st.minute_lstm = np.mean(ls, axis=0) if ls else None
        st.session_hgb = self._sess_sum / self._sess_n
        st.session_chunks = self._sess_n

    # ---------------- cho bộ tổ hợp ----------------
    def head_output(self):
        """HeadOutput theo cửa sổ 1 phút (HGB) — None nếu chưa đủ để kết luận."""
        st = self._last
        if self._phase != PHASE_READY or st.minute_hgb is None \
                or st.minute_chunks < MIN_MINUTE_CHUNKS:
            return None
        return make_output("drowsy", "Buồn ngủ", DROWSY_CLASSES, st.minute_hgb, extra={
            "chunk_hgb": st.chunk_hgb, "chunk_lstm": st.chunk_lstm,
            "minute_lstm": st.minute_lstm, "minute_chunks": st.minute_chunks})

    def snapshot(self) -> DrowsyState:
        from dataclasses import replace
        return replace(self._last)
