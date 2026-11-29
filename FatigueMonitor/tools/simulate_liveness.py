# -*- coding: utf-8 -*-
"""
simulate_liveness.py — Kiểm thử LivenessDetector + HeadPoseEstimator bằng khuôn mặt 3D tổng hợp.
==================================================================================================
Không cần camera, không cần MediaPipe: dựng một khuôn mặt 3D gồm đúng các landmark mà
module dùng, chiếu qua camera phối cảnh, cộng nhiễu landmark, rồi phát các kịch bản:

  người thật hoạt bát · người thật ngồi yên đọc màn hình (chớp 4 lần/phút)
  ma-nơ-canh đứng yên · ma-nơ-canh bị xoay bằng tay · búp bê lắc lư
  ảnh in cầm tay nghiêng qua lại · ảnh dựng yên · màn hình phát lại video người thật

Chạy:  python tools/simulate_liveness.py            (từ thư mục FatigueMonitor)
Kết quả là bảng thời điểm chuyển trạng thái — dùng để chỉnh ngưỡng trong config.json.
Đây là mô phỏng HÌNH HỌC: nó kiểm tra logic và độ nhạy, không thay được việc thử với
camera và vật thể thật.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.config import LivenessConfig                      # noqa: E402
from app.core.head_pose import HeadPoseEstimator           # noqa: E402
from app.core.liveness import (LivenessDetector, REAL_HUMAN, SPOOF_MANNEQUIN_DOLL,  # noqa: E402
                               SPOOF_PHOTO_SCREEN, VERIFYING)

W, H, F = 960, 720, 900.0
FPS = 23.0

# ---- khuôn mặt 3D (mm) — hệ trục camera: x phải, y xuống, z xa camera; chóp mũi = gốc ----
BASE = {
    1: (0, 0, 0), 2: (0, 12, 12), 168: (0, -38, 18), 9: (0, -52, 24), 151: (0, -68, 27),
    10: (0, -84, 30), 152: (0, 66, 22),
    33: (-45, -33, 40), 133: (-15, -34, 28), 362: (15, -34, 28), 263: (45, -33, 40),
    160: (-37, -37.5, 36), 158: (-23, -37.5, 31), 153: (-23, -30.5, 31), 144: (-37, -30.5, 36),
    385: (23, -37.5, 31), 387: (37, -37.5, 36), 373: (37, -30.5, 36), 380: (23, -30.5, 31),
    70: (-50, -48, 38), 63: (-42, -51, 33), 105: (-33, -53, 29), 66: (-24, -52, 26), 107: (-14, -49, 24),
    336: (14, -49, 24), 296: (24, -52, 26), 334: (33, -53, 29), 293: (42, -51, 33), 300: (50, -48, 38),
    13: (0, 27, 14), 14: (0, 29, 14), 61: (-25, 31, 22), 291: (25, 31, 22),
    234: (-70, -8, 72), 454: (70, -8, 72), 127: (-68, -36, 76), 356: (68, -36, 76),
    172: (-55, 46, 62), 397: (55, 46, 62),
}
UPPER = [160, 158, 385, 387]
LOWER = [153, 144, 373, 380]
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]


def rot(pitch, yaw, roll):
    p, y, r = np.radians([pitch, yaw, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def face_points(blink=0.0, mouth=0.0, smile=0.0, brow=0.0, flat=False):
    pts = {k: np.array(v, dtype=np.float64) for k, v in BASE.items()}
    for k in UPPER:
        pts[k][1] += 6.0 * blink                 # mí trên khép xuống
    for k in BROWS:
        pts[k][1] -= 6.0 * brow
    pts[14][1] += 14.0 * mouth
    pts[13][1] -= 2.0 * mouth
    for k, s in ((61, -1), (291, 1)):
        pts[k][0] += s * 4.5 * smile
        pts[k][1] -= 3.0 * smile
    if flat:                                      # ảnh in: mọi điểm trên một mặt phẳng
        for k in pts:
            pts[k][2] = 30.0
    return pts


def project(pts, R, t, noise_px, rng):
    lm = np.zeros((478, 3))
    for k, p in pts.items():
        q = R @ p + t
        lm[k, 0] = F * q[0] / q[2] + W / 2
        lm[k, 1] = F * q[1] / q[2] + H / 2
    lm[:, :2] += rng.normal(0, noise_px, (478, 2))
    return lm


def run(name, seconds, gen, cfg=None, seed=0):
    rng = np.random.default_rng(seed)
    cfg = cfg or LivenessConfig()
    det = LivenessDetector(cfg)
    pose_est = HeadPoseEstimator(smoothing=0.5)
    n = int(seconds * FPS)
    timeline, counts = [], {}
    prev = None
    for i in range(n):
        t = i / FPS
        R, tv, pts, noise = gen(t, rng)
        lm = project(pts, R, tv, noise, rng)
        pose = pose_est.estimate(lm, W, H)
        st = det.update(t, lm, pose=pose)
        counts[st.state] = counts.get(st.state, 0) + 1
        if st.state != prev:
            timeline.append(f"{t:5.1f}s→{st.state}")
            prev = st.state
    share = {k: v / n for k, v in counts.items()}
    return timeline, share, det


# ---------------- kịch bản ----------------
def blinks(rate_per_min, seconds, rng):
    ts, t = [], 0.0
    while True:
        t += rng.exponential(60.0 / rate_per_min)
        if t > seconds:
            return ts
        ts.append((t, rng.uniform(0.12, 0.30)))


def blink_level(t, bl):
    for s, d in bl:
        if s <= t <= s + d:
            x = (t - s) / d
            return float(np.sin(np.pi * x))
    return 0.0


def make_real(active: bool, rate: float, seconds: float, seed: int, flat=False, tilt=0.0,
              noise=0.7):
    rng = np.random.default_rng(seed + 100)
    bl = blinks(rate, seconds, rng)
    talk = [(rng.uniform(0, seconds), rng.uniform(2, 6)) for _ in range(int(seconds / 25))] if active else []

    def gen(t, r):
        yaw = (8 * np.sin(2 * np.pi * t / 17) + 3 * np.sin(2 * np.pi * t / 5.3)) if active else 1.5 * np.sin(2 * np.pi * t / 23)
        pitch = (5 * np.sin(2 * np.pi * t / 11)) if active else 1.0 * np.sin(2 * np.pi * t / 31)
        mouth = 0.0
        for s, d in talk:
            if s <= t <= s + d:
                mouth = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
        smile = 0.6 if active and (t % 40) < 4 else 0.0
        brow = 0.7 if active and (t % 33) < 1.5 else 0.0
        pts = face_points(blink=blink_level(t, bl), mouth=mouth, smile=smile, brow=brow, flat=flat)
        R = rot(pitch + (tilt * np.sin(2 * np.pi * t / 6) if flat else 0), yaw, 0)
        return R, np.array([0, 0, 600.0]), pts, noise
    return gen


def make_rigid(amp_yaw, amp_pitch, period, flat=False, noise=0.7):
    def gen(t, r):
        R = rot(amp_pitch * np.sin(2 * np.pi * t / period), amp_yaw * np.sin(2 * np.pi * t / (period * 1.3)), 0)
        return R, np.array([0, 0, 600.0]), face_points(flat=flat), noise
    return gen


if __name__ == "__main__":
    S = 120.0
    for nz in (0.7, 1.5):
        cases = [
            ("Người thật hoạt bát (chớp 15/phút)", make_real(True, 15, S, 1, noise=nz), REAL_HUMAN),
            ("Người thật ngồi yên đọc (chớp 4/phút)", make_real(False, 4, S, 2, noise=nz), REAL_HUMAN),
            ("Ma-nơ-canh đứng yên", make_rigid(0, 0, 10, noise=nz), SPOOF_MANNEQUIN_DOLL),
            ("Ma-nơ-canh bị xoay ±25°", make_rigid(25, 12, 8, noise=nz), SPOOF_MANNEQUIN_DOLL),
            ("Búp bê lắc lư ±10°", make_rigid(10, 6, 3, noise=nz), SPOOF_MANNEQUIN_DOLL),
            ("Ảnh in cầm tay nghiêng ±20°", make_rigid(20, 12, 6, flat=True, noise=nz), SPOOF_PHOTO_SCREEN),
            ("Ảnh in dựng yên", make_rigid(0, 0, 10, flat=True, noise=nz), SPOOF_MANNEQUIN_DOLL),
            ("Màn hình phát video người thật, để yên", make_real(True, 15, S, 3, flat=True, noise=nz), REAL_HUMAN),
            ("Màn hình phát video người thật, nghiêng ±15°",
             make_real(True, 15, S, 4, flat=True, tilt=15, noise=nz), SPOOF_PHOTO_SCREEN),
        ]
        print(f"\n=== Nhiễu landmark ±{nz} px ===")
        print(f"{'Kịch bản':46s} {'kỳ vọng':21s} {'đúng':>5s}   diễn biến")
        for name, gen, expect in cases:
            tl, share, _ = run(name, S, gen)
            ok = share.get(expect, 0.0)
            print(f"{name:46s} {expect:21s} {ok * 100:4.0f}%   {' '.join(tl[:4])}")
    print("\nGhi chú: 'đúng' tính cả 30 s đầu VERIFYING, nên tối đa của ca giả mạo bất động ≈ 75 %.")
    print("Màn hình phát video người thật để yên -> REAL là GIỚI HẠN ĐÃ BIẾT (cần MiniFASNet).")
