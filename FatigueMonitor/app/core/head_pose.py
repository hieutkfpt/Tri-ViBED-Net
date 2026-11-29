# -*- coding: utf-8 -*-
"""
head_pose.py — Ước lượng tư thế đầu (pitch / yaw / roll, đơn vị độ) từ landmark MediaPipe.
===========================================================================================
Giải bài toán PnP: tìm phép quay + tịnh tiến đưa 6 điểm của một khuôn mặt 3D CHUẨN
(mũi, cằm, 2 khoé mắt ngoài, 2 khoé miệng) khớp với 6 landmark tương ứng trên ảnh.

HAI CHI TIẾT HAY SAI:
1. Toạ độ ảnh phải ở đúng TỈ LỆ THẬT. FeatureExtractor đưa vùng 4:3 về 600×600 trước khi
   chạy MediaPipe (ép ngang). Landmark chuẩn hoá [0,1] phải nhân với (rộng, cao) THẬT của
   vùng cắt — `landmarks_px` đã làm việc đó. Dùng toạ độ trong ảnh 600×600 thì yaw bị
   méo theo hệ số 0,75.
2. Không đọc góc Euler từ `cv2.RQDecomp3x3`: với mô hình có trục y hướng lên, kết quả hay
   nhảy quanh ±180°. Ở đây mô hình 3D dùng ĐÚNG hệ trục camera (x phải, y xuống, z ra xa
   camera), nên mặt nhìn thẳng ⇔ ma trận quay ≈ I, và góc được tính trực tiếp từ hướng
   pháp tuyến khuôn mặt:
       pitch > 0 : cúi xuống        yaw > 0 : quay sang PHẢI ẢNH        roll > 0 : nghiêng
                                                                         theo chiều kim đồng hồ

Chỉ số landmark theo phía ẢNH (không theo phía cơ thể): MediaPipe khớp lưới vào ảnh, nên
điểm 33 luôn là khoé mắt ngoài nằm bên TRÁI ẢNH — kể cả khi ảnh đã lật gương.

Tiêu cự chưa hiệu chỉnh: lấy f = chiều rộng ảnh (tương đương FOV ngang ~53°, gần với
webcam văn phòng). Sai số tiêu cự làm góc lệch vài độ theo tỉ lệ — chấp nhận được vì
FocusScorer so sánh với TƯ THẾ CHUẨN của chính người dùng chứ không với 0° tuyệt đối.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Mô hình khuôn mặt 3D chuẩn (đơn vị tuỳ ý, ~0,2 mm) — hệ trục camera: x phải, y xuống, z xa.
# Chuyển từ mô hình 6 điểm phổ biến (mũi gốc toạ độ) sang hệ trục này.
PNP_INDICES = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # 1   chóp mũi
    (0.0, 330.0, 65.0),       # 152 cằm
    (-225.0, -170.0, 135.0),  # 33  khoé mắt ngoài bên trái ảnh
    (225.0, -170.0, 135.0),   # 263 khoé mắt ngoài bên phải ảnh
    (-150.0, 150.0, 125.0),   # 61  khoé miệng trái ảnh
    (150.0, 150.0, 125.0),    # 291 khoé miệng phải ảnh
], dtype=np.float64)


@dataclass
class HeadPose:
    pitch: float = 0.0      # độ, > 0 cúi xuống
    yaw: float = 0.0        # độ, > 0 quay sang phải ảnh
    roll: float = 0.0       # độ, > 0 nghiêng theo chiều kim đồng hồ
    valid: bool = False
    reproj_err: float = 0.0  # sai số chiếu lại (px) — lớn = landmark kém tin cậy


def euler_from_rotation(R: np.ndarray) -> tuple:
    """(pitch, yaw, roll) độ, từ ma trận quay theo quy ước ở đầu file."""
    n = R @ np.array([0.0, 0.0, -1.0])      # pháp tuyến mặt, hướng VỀ camera khi nhìn thẳng
    xa = R @ np.array([1.0, 0.0, 0.0])      # trục ngang của khuôn mặt
    yaw = np.degrees(np.arctan2(n[0], -n[2]))
    pitch = np.degrees(np.arctan2(n[1], -n[2]))
    roll = np.degrees(np.arctan2(xa[1], xa[0]))
    return float(pitch), float(yaw), float(roll)


class HeadPoseEstimator:
    def __init__(self, smoothing: float = 0.4):
        self.alpha = float(smoothing)            # EMA: 1 = không làm mượt
        self._smooth: Optional[np.ndarray] = None
        self._flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)

    def reset(self) -> None:
        self._smooth = None

    def estimate(self, landmarks_px: Optional[np.ndarray], frame_w: int, frame_h: int,
                 origin=(0.0, 0.0)) -> HeadPose:
        """
        landmarks_px : (N, ≥2) toạ độ pixel. `origin` = góc trên-trái của vùng ảnh mà
        landmark thuộc về (vùng cắt 4:3); tâm quang học đặt ở giữa vùng đó.
        """
        if landmarks_px is None or len(landmarks_px) <= max(PNP_INDICES):
            self.reset()
            return HeadPose(valid=False)
        img = landmarks_px[PNP_INDICES, :2].astype(np.float64)
        img = img - np.asarray(origin, dtype=np.float64)[None, :]
        f = float(frame_w)
        cam = np.array([[f, 0, frame_w / 2.0], [0, f, frame_h / 2.0], [0, 0, 1]],
                       dtype=np.float64)
        dist = np.zeros((4, 1))
        try:
            # SQPnP: nghiệm tối ưu toàn cục, không cần đoán trước, ~0,25 ms cho 6 điểm.
            # (ITERATIVE với dự đoán từ khung trước chậm gấp 4–20 lần khi landmark nhiễu.)
            ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, img, cam, dist, flags=self._flag)
        except cv2.error:
            ok = False
        if not ok:
            self.reset()
            return HeadPose(valid=False)
        R, _ = cv2.Rodrigues(rvec)
        # Lời giải "mặt quay lưng về camera" là nghiệm ảo của PnP -> bỏ.
        if (R @ np.array([0.0, 0.0, -1.0]))[2] > 0 or float(np.ravel(tvec)[2]) <= 0:
            self.reset()
            return HeadPose(valid=False)
        proj, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, cam, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))

        ang = np.array(euler_from_rotation(R))
        if self._smooth is None:
            self._smooth = ang
        else:
            self._smooth = self.alpha * ang + (1.0 - self.alpha) * self._smooth
        p, y, r = (float(v) for v in self._smooth)
        return HeadPose(pitch=p, yaw=y, roll=r, valid=True, reproj_err=err)
