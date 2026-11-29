# -*- coding: utf-8 -*-
"""
check_liveness_model.py — Kiểm tra nhanh mô hình kết cấu MiniFASNet trên webcam / ảnh / video.
================================================================================================
Mục đích: xác nhận tiền xử lý đúng TRƯỚC khi tin vào nó trong app.
  • Mặt thật trước webcam          -> xác suất thật nên > 0,8 phần lớn thời gian
  • Ảnh in / ảnh trên điện thoại   -> nên < 0,3
Nếu mặt thật cũng ra thấp: sai thứ tự kênh / thang pixel — thử --input-scale 0.0039215686
(chia 255) hoặc kiểm tra lại file ONNX.

Cách dùng (từ thư mục FatigueMonitor):
  python tools/check_liveness_model.py                 # webcam 0
  python tools/check_liveness_model.py --source 1      # webcam 1
  python tools/check_liveness_model.py --source anh.jpg
  python tools/check_liveness_model.py --source video.mp4
Nhấn Q để thoát.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.config import MODELS_DIR, AppConfig            # noqa: E402
from app.core.liveness import TextureAntiSpoof          # noqa: E402


def face_box(face_mesh, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    h, w = frame.shape[:2]
    pts = np.array([(p.x * w, p.y * h) for p in res.multi_face_landmarks[0].landmark])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def main() -> int:
    cfg = AppConfig.load().liveness
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--model", default=str(MODELS_DIR / cfg.texture_model))
    ap.add_argument("--input-scale", type=float, default=cfg.texture_input_scale)
    args = ap.parse_args()

    tex = TextureAntiSpoof(args.model, scale=cfg.texture_scale, size=cfg.texture_input_size,
                           real_index=cfg.texture_real_index, input_scale=args.input_scale)
    if not tex.available:
        print(f"✗ Mô hình chưa dùng được: {tex.error}\n  ({args.model})\n"
              f"  Xem tools/export_minifasnet_onnx.py để tạo file ONNX.")
        return 1
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

    src = args.source
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    elif src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        img = cv2.imread(src)
        box = face_box(fm, img)
        p = tex.predict(img, box) if box else None
        print("Không thấy mặt" if p is None else f"Xác suất THẬT = {p:.3f}")
        return 0
    else:
        cap = cv2.VideoCapture(src)

    ema = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box = face_box(fm, frame)
        if box:
            p = tex.predict(frame, box)
            ema = p if ema is None else 0.3 * p + 0.7 * ema
            x, y, w, h = box
            col = (80, 200, 120) if ema >= 0.5 else (60, 60, 230)
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
            cv2.putText(frame, f"that: {p:.2f} (tb {ema:.2f})", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.imshow("MiniFASNet - Q de thoat", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
