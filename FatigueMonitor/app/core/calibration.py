# -*- coding: utf-8 -*-
"""
calibration.py — Hiệu chỉnh ngưỡng nhắm mắt theo TỪNG NGƯỜI.
=============================================================
VÌ SAO NGƯỠNG CỐ ĐỊNH 0.19 KHÔNG ĐỦ
-----------------------------------
EAR khi mở mắt khác nhau rất nhiều giữa người với người (mắt một mí/hai mí, kính,
góc camera). Tệ hơn, MediaPipe FaceMesh có thiên lệch đã biết: khi mắt nhắm hẳn, điểm
mí mắt thường KHÔNG khép hoàn toàn, nhất là khi đeo kính gọng dày — EAR lúc nhắm có thể
chỉ tụt xuống 0.15–0.22 thay vì gần 0. Với ngưỡng cố định, người đó nhắm mắt mà app
không bao giờ thấy.

CÁCH LÀM (kỹ thuật chuẩn trong các hệ thống cảnh báo buồn ngủ)
-------------------------------------------------------------
  1. CHUẨN BỊ 2 s  — đọc hướng dẫn trên màn hình.
  2. MỞ MẮT   3 s  — nhìn thẳng, mở mắt tự nhiên.       -> EAR_mở   = trung vị
     (bíp 1 tiếng)
  3. NHẮM MẮT 3 s  — nhắm hẳn.                         -> EAR_nhắm = trung vị
     (bíp 2 tiếng — mở mắt ra)
  4. Ngưỡng = EAR_nhắm + 40% * (EAR_mở - EAR_nhắm)

Tín hiệu ÂM THANH là bắt buộc: người dùng đang nhắm mắt thì không đọc được màn hình —
đây chính là lý do không tự kiểm tra được bằng cách nhìn con số EAR.

BỎ QUA THỜI GIAN PHẢN XẠ: 0.6 s đầu mỗi pha bị loại, vì từ lúc nghe tiếng bíp tới lúc
thật sự nhắm mắt mất khoảng 0.3–0.5 s. Tính cả đoạn đó sẽ kéo EAR_nhắm lên sai.

KẾT QUẢ CŨNG LÀ MỘT CHẨN ĐOÁN — trả lời thẳng câu "do thư viện hay do app":
  • "ok"            : tách biệt rõ -> đã đặt ngưỡng riêng, vấn đề là ngưỡng chung.
  • "no_separation" : EAR mở và nhắm gần bằng nhau -> MediaPipe KHÔNG thấy mí mắt khép.
                      Đây là giới hạn của thư viện; không ngưỡng nào sửa được.
  • "face_lost"     : nhắm mắt là MediaPipe mất luôn khuôn mặt -> cũng là giới hạn thư
                      viện, và app đang coi đó là "không thấy mặt" chứ không phải "nhắm".
  • "no_face_open"  : mở mắt cũng không thấy mặt -> chỉnh lại vị trí ngồi / ánh sáng.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

PHASE_PREPARE = "prepare"
PHASE_OPEN = "open"
PHASE_CLOSE = "close"
PHASE_DONE = "done"

PHASE_MESSAGES = {
    PHASE_PREPARE: "HIỆU CHỈNH MẮT — nhìn thẳng vào camera. Khi nghe 1 tiếng bíp: NHẮM MẮT. "
                   "Nghe 2 tiếng bíp: mở mắt ra.",
    PHASE_OPEN: "Mở mắt tự nhiên, nhìn thẳng…",
    PHASE_CLOSE: "NHẮM MẮT LẠI — giữ nguyên cho tới khi nghe 2 tiếng bíp",
    PHASE_DONE: "",
}

# Sự kiện trả về từ feed() để luồng suy luận phát âm thanh đúng lúc
EV_START_OPEN = "start_open"
EV_START_CLOSE = "start_close"
EV_DONE = "done"


@dataclass
class CalibrationResult:
    cause: str                      # "ok" | "no_separation" | "face_lost" | "no_face_open" | "too_few"
    open_ear: float = float("nan")
    closed_ear: float = float("nan")
    threshold: Optional[float] = None
    hysteresis: Optional[float] = None
    n_open: int = 0
    n_closed: int = 0
    face_lost_open: float = 0.0     # tỉ lệ mẫu không thấy mặt, pha mở
    face_lost_closed: float = 0.0   # tỉ lệ mẫu không thấy mặt, pha nhắm
    verdict: str = ""

    @property
    def ok(self) -> bool:
        return self.cause == "ok"


@dataclass
class _Sample:
    t: float
    face: bool
    ear: float


class EyeCalibrator:
    # Tách biệt tối thiểu giữa EAR mở và nhắm để coi là "thấy được mí mắt khép".
    # Dưới mức này, dao động nhiễu landmark (±0.02) đủ lớn để làm ngưỡng vô nghĩa.
    MIN_SEPARATION = 0.04
    THRESHOLD_FRACTION = 0.40       # ngưỡng nằm ở 40% quãng từ nhắm tới mở
    HYSTERESIS_FRACTION = 0.15
    REACTION_SKIP = 0.6             # giây bỏ qua đầu mỗi pha (thời gian phản xạ)
    MIN_SAMPLES = 5

    def __init__(self, t0: float, prepare_s: float = 2.5,
                 open_s: float = 3.0, close_s: float = 3.0):
        self.t0 = t0
        self.t_open = t0 + prepare_s
        self.t_close = self.t_open + open_s
        self.t_end = self.t_close + close_s
        self._open: List[_Sample] = []
        self._closed: List[_Sample] = []
        self._phase = PHASE_PREPARE
        self._result: Optional[CalibrationResult] = None

    # ---------------- trạng thái ----------------
    def phase_at(self, t: float) -> str:
        if t < self.t_open:
            return PHASE_PREPARE
        if t < self.t_close:
            return PHASE_OPEN
        if t < self.t_end:
            return PHASE_CLOSE
        return PHASE_DONE

    def remaining(self, t: float) -> float:
        ph = self.phase_at(t)
        end = {PHASE_PREPARE: self.t_open, PHASE_OPEN: self.t_close,
               PHASE_CLOSE: self.t_end}.get(ph, t)
        return max(0.0, end - t)

    def message(self, t: float) -> str:
        ph = self.phase_at(t)
        base = PHASE_MESSAGES.get(ph, "")
        if ph in (PHASE_OPEN, PHASE_CLOSE):
            return f"{base}  {self.remaining(t):.0f}"
        return base

    @property
    def result(self) -> Optional[CalibrationResult]:
        return self._result

    # ---------------- nạp mẫu ----------------
    def feed(self, t: float, face_found: bool, ear: float) -> Optional[str]:
        """
        Nạp một mẫu. Trả về sự kiện chuyển pha (để phát bíp) hoặc None.
        Sau EV_DONE, `result` có giá trị.
        """
        ph = self.phase_at(t)
        event = None
        if ph != self._phase:
            if ph == PHASE_OPEN:
                event = EV_START_OPEN
            elif ph == PHASE_CLOSE:
                event = EV_START_CLOSE
            elif ph == PHASE_DONE:
                event = EV_DONE
            self._phase = ph

        s = _Sample(t, bool(face_found), float(ear))
        if ph == PHASE_OPEN and t >= self.t_open + self.REACTION_SKIP:
            self._open.append(s)
        elif ph == PHASE_CLOSE and t >= self.t_close + self.REACTION_SKIP:
            self._closed.append(s)

        if event == EV_DONE and self._result is None:
            self._result = self._compute()
        return event

    # ---------------- chẩn đoán ngưỡng chung ----------------
    # Biên độ rung của landmark mí mắt giữa các khung hình, đo thực tế khoảng ±0.02.
    # Ngưỡng nằm gần EAR-lúc-nhắm hơn mức này thì lần nhắm mắt lúc lọt lúc không.
    NOISE_MARGIN = 0.04
    DEFAULT_THRESHOLD = 0.19

    @classmethod
    def _diagnose_default(cls, closed_ear: float) -> str:
        d = cls.DEFAULT_THRESHOLD
        if closed_ear >= d:
            return ("CHẨN ĐOÁN: KHÔNG phải do thư viện. MediaPipe đo đúng, nhưng EAR lúc "
                    f"nhắm của bạn ({closed_ear:.3f}) CAO HƠN ngưỡng chung {d:.3f} — nên "
                    "trước đây app không bao giờ thấy bạn nhắm mắt. Ngưỡng riêng đã khắc phục.")
        margin = d - closed_ear
        if margin < cls.NOISE_MARGIN:
            return ("CHẨN ĐOÁN: KHÔNG phải do thư viện. Ngưỡng chung "
                    f"{d:.3f} chỉ cách EAR lúc nhắm của bạn {margin:.3f} — sát mức rung "
                    "nhiễu của landmark (khoảng ±0.02). Vì vậy một lần nhắm mắt lúc lọt "
                    "xuống dưới ngưỡng, lúc không, và có thể bị bỏ sót. Ngưỡng riêng nằm "
                    "cách xa hơn nên ổn định.")
        return (f"Ngưỡng chung {d:.3f} vốn đã dùng được với bạn; ngưỡng riêng chỉ "
                "tinh chỉnh thêm.")

    # ---------------- tính kết quả ----------------
    def _compute(self) -> CalibrationResult:
        def lost_ratio(xs):
            return float(np.mean([not s.face for s in xs])) if xs else 1.0

        op = [s.ear for s in self._open if s.face]
        cl = [s.ear for s in self._closed if s.face]
        r = CalibrationResult(
            cause="too_few", n_open=len(op), n_closed=len(cl),
            face_lost_open=lost_ratio(self._open),
            face_lost_closed=lost_ratio(self._closed),
        )
        if op:
            r.open_ear = float(np.median(op))
        if cl:
            r.closed_ear = float(np.median(cl))

        if len(op) < self.MIN_SAMPLES:
            r.cause = "no_face_open"
            r.verdict = (
                "Không nhận được khuôn mặt ngay cả khi MỞ mắt "
                f"({r.face_lost_open * 100:.0f}% số mẫu mất mặt).\n\n"
                "Hãy ngồi vào giữa vùng sáng của khung hình, bật đèn chiếu từ phía trước, "
                "rồi thử lại.")
            return r

        if r.face_lost_closed > 0.5:
            r.cause = "face_lost"
            r.verdict = (
                f"CHẨN ĐOÁN: DO THƯ VIỆN (MediaPipe).\n\n"
                f"Khi bạn nhắm mắt, MediaPipe MẤT LUÔN khuôn mặt ở "
                f"{r.face_lost_closed * 100:.0f}% số khung hình. Nó chỉ nhận ra mặt khi mắt mở.\n\n"
                "Hệ quả: ứng dụng coi lúc đó là 'không thấy mặt' chứ không phải 'đang nhắm', "
                "nên lần nhắm mắt không được đếm.\n\n"
                "Thường do kính gọng dày che mí mắt, hoặc đầu cúi xuống khi nhắm. "
                "Thử bỏ kính, hoặc giữ đầu thẳng khi nhắm mắt.\n\n"
                "Ngưỡng hiện tại được GIỮ NGUYÊN.")
            return r

        if len(cl) < self.MIN_SAMPLES:
            r.cause = "too_few"
            r.verdict = ("Không đủ mẫu ở pha nhắm mắt để kết luận. Hãy thử lại và "
                         "giữ mắt nhắm cho tới khi nghe 2 tiếng bíp.")
            return r

        sep = r.open_ear - r.closed_ear
        if sep < self.MIN_SEPARATION:
            r.cause = "no_separation"
            r.verdict = (
                f"CHẨN ĐOÁN: DO THƯ VIỆN (MediaPipe).\n\n"
                f"EAR khi mở mắt  : {r.open_ear:.3f}\n"
                f"EAR khi nhắm mắt: {r.closed_ear:.3f}\n"
                f"Chênh lệch      : {sep:.3f}  (cần ít nhất {self.MIN_SEPARATION:.2f})\n\n"
                "MediaPipe gần như KHÔNG thấy mí mắt bạn khép lại — điểm landmark mí mắt "
                "giữ nguyên vị trí dù mắt đã nhắm. Không ngưỡng nào sửa được điều này, vì "
                "hai trạng thái cho ra cùng một con số.\n\n"
                "Thường do kính gọng dày hoặc phản chiếu trên tròng kính. Thử bỏ kính "
                "rồi hiệu chỉnh lại.\n\nNgưỡng hiện tại được GIỮ NGUYÊN.")
            return r

        thr = r.closed_ear + self.THRESHOLD_FRACTION * sep
        hyst = max(0.01, self.HYSTERESIS_FRACTION * sep)
        # Ngưỡng mở lại (thr + hyst) phải nằm dưới EAR mở, nếu không mắt mở bình thường
        # cũng không bao giờ "mở lại" được và app kẹt ở trạng thái nhắm.
        hyst = min(hyst, 0.8 * (r.open_ear - thr))
        r.threshold = float(thr)
        r.hysteresis = float(hyst)
        r.cause = "ok"
        r.verdict = (
            f"EAR khi mở mắt  : {r.open_ear:.3f}\n"
            f"EAR khi nhắm mắt: {r.closed_ear:.3f}\n"
            f"Chênh lệch      : {sep:.3f}  ✓ MediaPipe thấy được mí mắt khép\n\n"
            f"Ngưỡng nhắm mới : {thr:.3f}   (mặc định cũ: 0.190)\n"
            f"Mở lại khi EAR > {thr + hyst:.3f}\n\n"
            + self._diagnose_default(r.closed_ear)
            + "\n\nLưu ý: chớp mắt rất ngắn (100–300 ms) vẫn có thể lọt ở chế độ FULL vì "
              "chỉ lấy khoảng 8 mẫu/giây. Nhắm mắt lâu thì không bị ảnh hưởng."
            + "\n\nĐã áp dụng ngay, và sẽ được lưu khi đóng ứng dụng.")
        return r
