# -*- coding: utf-8 -*-
"""
drawing.py — Vẽ overlay lên khung hình bằng OpenCV.
====================================================
Vì sao vẽ bằng OpenCV chứ không bằng QPainter: overlay phải bám theo TOẠ ĐỘ ẢNH.
Nếu vẽ bằng QPainter lên widget, mỗi lần người dùng đổi kích thước cửa sổ lại phải
quy đổi toạ độ — dễ lệch. Vẽ thẳng lên ndarray rồi mới co giãn cả ảnh là luôn khớp.

Ảnh đầu vào được `.copy()` trước khi vẽ: mảng gốc còn đang nằm trong ring buffer của
luồng suy luận, vẽ đè lên đó sẽ làm hỏng chính dữ liệu đưa vào mô hình.

LƯU Ý VỀ TIẾNG VIỆT: `cv2.putText` dùng font Hershey, KHÔNG có dấu tiếng Việt — chữ sẽ
thành "M?t m?i". Vì vậy mọi nhãn vẽ trên video đều viết KHÔNG DẤU hoặc dùng ký hiệu.
Phần chữ có dấu nằm ở các widget Qt phía ngoài, nơi font hệ thống lo việc đó.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# Bảng màu BGR (OpenCV dùng BGR, không phải RGB)
C_ACCENT = (222, 180, 74)      # xanh dương nhạt
C_OK = (129, 199, 94)          # xanh lá
C_WARN = (77, 180, 245)        # cam
C_DANGER = (86, 85, 239)       # đỏ
C_TEXT = (235, 235, 235)
C_DIM = (140, 140, 140)
C_MESH = (90, 90, 90)


def level_color(score: float) -> Tuple[int, int, int]:
    if score < 0.25:
        return C_OK
    if score < 0.50:
        return (120, 200, 200)
    if score < 0.75:
        return C_WARN
    return C_DANGER


def draw_overlay(frame_bgr: np.ndarray, overlay, metrics=None, live=None,
                 show_bbox: bool = True, show_landmarks: bool = True,
                 show_mesh: bool = False, show_hud: bool = True,
                 fatigue_score: float = 0.0, alert_active: bool = False,
                 alert_phase: float = 0.0) -> np.ndarray:
    """
    Trả về ẢNH MỚI đã vẽ. `alert_phase` ∈ [0,1] điều khiển độ dày viền nhấp nháy.
    """
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # ---- làm tối phần KHÔNG đưa vào mô hình ----
    # Khung 16:9 được cắt giữa về 4:3 cho khớp lúc train; hai dải hai bên bị bỏ qua.
    # Làm tối chúng để người xem thấy ngay mô hình đang "nhìn" vùng nào — và tự biết
    # ngồi lệch ra mép thì mô hình không thấy mình.
    if overlay is not None and getattr(overlay, "roi", None) is not None:
        rx, ry, rw, rh = overlay.roi
        for (x0, y0, x1, y1) in ((0, 0, rx, h), (rx + rw, 0, w, h),
                                 (rx, 0, rx + rw, ry), (rx, ry + rh, rx + rw, h)):
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
        cv2.rectangle(img, (rx, ry), (rx + rw - 1, ry + rh - 1), C_DIM, 1, cv2.LINE_AA)

    # ---- mesh (tuỳ chọn, tốn CPU nhất) ----
    if show_mesh and overlay is not None and len(overlay.mesh):
        for (x, y) in overlay.mesh[::2]:          # vẽ 1 điểm / 2 để đỡ nặng
            cv2.circle(img, (int(x), int(y)), 1, C_MESH, -1, lineType=cv2.LINE_AA)

    # ---- landmark chính ----
    if show_landmarks and overlay is not None:
        eye_col = C_DANGER if (live is not None and live.eye_closed) else C_ACCENT
        for pts in (overlay.left_eye, overlay.right_eye):
            if len(pts) >= 3:
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, eye_col, 1, cv2.LINE_AA)
        if len(overlay.lips) >= 3:
            lip_col = C_WARN if (live is not None and live.mouth_open) else C_ACCENT
            cv2.polylines(img, [overlay.lips.reshape(-1, 1, 2)], True, lip_col, 1, cv2.LINE_AA)
        for (x, y) in overlay.iris:
            cv2.circle(img, (int(x), int(y)), 3, C_OK, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 6, C_OK, 1, lineType=cv2.LINE_AA)

    # ---- khung mặt kiểu "góc" ----
    if show_bbox and overlay is not None and overlay.face_bbox is not None:
        x, y, bw, bh = overlay.face_bbox
        col = level_color(fatigue_score)
        _draw_corner_box(img, x, y, bw, bh, col, thickness=2, corner=max(12, bw // 8))

    # ---- HUD ----
    if show_hud and live is not None:
        _draw_hud(img, live, fatigue_score)

    # ---- viền cảnh báo nhấp nháy ----
    if alert_active:
        t = 4 + int(10 * abs(np.sin(alert_phase * np.pi)))
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), C_DANGER, t)
        _draw_banner(img, "CANH BAO: MUC MET MOI CAO - HAY NGHI NGOI")

    return img


def _draw_corner_box(img, x, y, w, h, color, thickness=2, corner=20) -> None:
    """Khung chỉ vẽ 4 góc — gọn mắt hơn hình chữ nhật kín, không che mặt."""
    x2, y2 = x + w, y + h
    c = int(min(corner, w // 2, h // 2))
    for (px, py, dx, dy) in ((x, y, 1, 1), (x2, y, -1, 1), (x, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * c, py), color, thickness, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * c), color, thickness, cv2.LINE_AA)


def _draw_hud(img, live, fatigue_score: float) -> None:
    h, w = img.shape[:2]
    pad = 10
    lines = [
        ("EAR", f"{live.ear:.3f}", C_DANGER if live.eye_closed else C_TEXT),
        ("MAR", f"{live.mar:.3f}", C_WARN if live.mouth_open else C_TEXT),
        ("PERCLOS", f"{live.perclos * 100:5.1f}%",
         C_DANGER if live.perclos > 0.15 else C_TEXT),
        ("BLINK/min", f"{live.blink_rate_per_min:4.1f}", C_TEXT),
    ]
    box_w, line_h = 210, 22
    box_h = line_h * len(lines) + 14

    # Nền bán trong suốt để chữ đọc được trên mọi phông nền.
    roi = img[pad:pad + box_h, pad:pad + box_w]
    if roi.size:
        dark = np.full(roi.shape, 18, dtype=np.uint8)
        img[pad:pad + box_h, pad:pad + box_w] = cv2.addWeighted(roi, 0.35, dark, 0.65, 0)

    y = pad + 20
    for name, val, col in lines:
        cv2.putText(img, name, (pad + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    C_DIM, 1, cv2.LINE_AA)
        cv2.putText(img, val, (pad + 118, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    col, 1, cv2.LINE_AA)
        y += line_h

    # Thanh mệt mỏi ở đáy khung
    bar_h, margin = 8, 16
    bw = w - 2 * margin
    y0 = h - margin - bar_h
    cv2.rectangle(img, (margin, y0), (margin + bw, y0 + bar_h), (55, 55, 55), -1)
    fw = int(bw * float(np.clip(fatigue_score, 0, 1)))
    if fw > 0:
        cv2.rectangle(img, (margin, y0), (margin + fw, y0 + bar_h),
                      level_color(fatigue_score), -1)
    cv2.putText(img, f"FATIGUE {fatigue_score * 100:.0f}%",
                (margin, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                level_color(fatigue_score), 1, cv2.LINE_AA)

    if not live.face_found:
        txt = "KHONG THAY KHUON MAT"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(img, txt, ((w - tw) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, C_WARN, 2, cv2.LINE_AA)


def _draw_banner(img, text: str) -> None:
    h, w = img.shape[:2]
    bh = 44
    roi = img[0:bh, 0:w]
    red = np.zeros(roi.shape, dtype=np.uint8)
    red[:, :] = C_DANGER
    img[0:bh, 0:w] = cv2.addWeighted(roi, 0.25, red, 0.75, 0)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(img, text, (max(8, (w - tw) // 2), 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def placeholder_frame(width: int = 960, height: int = 540,
                      text: str = "Nhan BAT DAU de mo camera") -> np.ndarray:
    """Ảnh nền khi chưa chạy — tránh để một ô đen trống trông như app bị lỗi."""
    img = np.full((height, width, 3), 22, dtype=np.uint8)
    for y in range(0, height, 28):
        cv2.line(img, (0, y), (width, y), (28, 28, 28), 1)
    for x in range(0, width, 28):
        cv2.line(img, (x, 0), (x, height), (28, 28, 28), 1)
    cv2.circle(img, (width // 2, height // 2 - 26), 34, (70, 70, 70), 2, cv2.LINE_AA)
    cv2.circle(img, (width // 2, height // 2 - 26), 13, (70, 70, 70), 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
    cv2.putText(img, text, ((width - tw) // 2, height // 2 + 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (150, 150, 150), 1, cv2.LINE_AA)
    return img


def draw_preview(frame_bgr: np.ndarray, roi=None) -> np.ndarray:
    """
    Khung XEM TRƯỚC (chưa chạy mô hình): chỉ làm tối phần nằm ngoài vùng 4:3 mà mô hình
    sẽ nhìn — để người dùng chỉnh chỗ ngồi cho mặt nằm trong vùng sáng TRƯỚC khi bấm
    BẮT ĐẦU. Không vẽ landmark/HUD vì lúc này chưa có MediaPipe.
    """
    if roi is None:
        return frame_bgr
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    rx, ry, rw, rh = roi
    if rx == 0 and ry == 0 and rw >= w and rh >= h:
        return img
    for (x0, y0, x1, y1) in ((0, 0, rx, h), (rx + rw, 0, w, h),
                             (rx, 0, rx + rw, ry), (rx, ry + rh, rx + rw, h)):
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.rectangle(img, (rx, ry), (rx + rw - 1, ry + rh - 1), C_DIM, 1, cv2.LINE_AA)
    return img
