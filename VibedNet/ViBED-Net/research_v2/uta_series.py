# -*- coding: utf-8 -*-
"""
uta_series.py — trích CHUỖI tín hiệu mắt/miệng/đầu ở ĐỦ KHUNG HÌNH (fps gốc) cho mọi đoạn UTA.

Vì sao: chuỗi 60 khung (≈ 6 khung/giây) dùng cho mô hình bỏ lỡ phần lớn cái chớp mắt
(100–400 ms). Bộ dữ liệu gốc đạt kết quả theo người nhờ đặc trưng CHỚP MẮT (thời lượng, biên độ,
vận tốc mở mắt, tần suất) tính ở tốc độ khung đầy đủ [Ghoddoosian 2019].

Mỗi đoạn -> uta_v2/series/<sample_id>.npy, mảng (T, 6) float32:
    [EAR trái, EAR phải, MAR, chỉ số cúi đầu, có mặt (0/1), thời điểm (giây)]
cùng uta_v2/series_meta.csv (sample_id, fps, n_frames, face_ratio).
Công thức EAR/MAR/cúi đầu giống clean_uta_labels.py (toạ độ pixel ở độ phân giải gốc).
Resume được: đoạn nào đã có tệp .npy thì bỏ qua.

    python uta_series.py --workers 6
    python uta_series.py --smoke
"""
import os
import csv
import time
import argparse

import numpy as np

from rv2_common import Run, REPO

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MAR_TOP, MAR_BOTTOM, MAR_LEFT, MAR_RIGHT = 13, 14, 78, 308
NOSE_TIP, CHIN, FOREHEAD_TOP = 1, 152, 10


def _ear(pts):
    v1 = np.hypot(*(pts[1] - pts[5]))
    v2 = np.hypot(*(pts[2] - pts[4]))
    h = np.hypot(*(pts[0] - pts[3]))
    return 0.0 if h == 0 else (v1 + v2) / (2.0 * h)


def frame_signals(lm, w, h):
    P = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    ear_l = _ear(np.array([P(i) for i in LEFT_EYE]))
    ear_r = _ear(np.array([P(i) for i in RIGHT_EYE]))
    hor = np.hypot(*(P(MAR_RIGHT) - P(MAR_LEFT)))
    mar = 0.0 if hor == 0 else np.hypot(*(P(MAR_BOTTOM) - P(MAR_TOP))) / hor
    fn = np.hypot(*(P(NOSE_TIP) - P(FOREHEAD_TOP)))
    pitch = 1.0 if fn == 0 else np.hypot(*(P(CHIN) - P(NOSE_TIP))) / fn
    return ear_l, ear_r, mar, pitch


def _worker(args):
    sid, path, out_path = args
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"sample_id": sid, "fps": 0, "n_frames": 0, "face_ratio": 0}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                         refine_landmarks=True, min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5) as fm:
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = fm.process(rgb)
            if res.multi_face_landmarks:
                el, er, m, p = frame_signals(res.multi_face_landmarks[0].landmark, w, h)
                rows.append((el, er, m, p, 1.0, k / fps))
            else:
                rows.append((np.nan, np.nan, np.nan, np.nan, 0.0, k / fps))
            k += 1
    cap.release()
    arr = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    tmp = out_path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, out_path)
    return {"sample_id": sid, "fps": round(float(fps), 3), "n_frames": int(len(arr)),
            "face_ratio": float(arr[:, 4].mean()) if len(arr) else 0.0}


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    od = os.path.join(REPO, "uta_v2")
    sd = os.path.join(od, "series_smoke" if args.smoke else "series")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(od, "index.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.smoke:
        rows = rows[:4]
    meta_p = os.path.join(od, "series_smoke_meta.csv" if args.smoke else "series_meta.csv")
    done = set()
    if os.path.exists(meta_p):
        with open(meta_p, encoding="utf-8") as f:
            done = {int(r["sample_id"]) for r in csv.DictReader(f)}
    todo = [(int(r["sample_id"]), os.path.join(REPO, r["rel_path"]),
             os.path.join(sd, f"{int(r['sample_id'])}.npy"))
            for r in rows if int(r["sample_id"]) not in done]
    with Run("uta_series" + ("_SMOKE" if args.smoke else ""), vars(args), __file__) as run:
        print(f"series: {len(done)} đã có, còn {len(todo)} đoạn, {args.workers} tiến trình", flush=True)
        new = not os.path.exists(meta_p)
        t0 = time.time()
        with open(meta_p, "a", newline="", encoding="utf-8") as f, mp.Pool(args.workers) as pool:
            w = csv.DictWriter(f, fieldnames=["sample_id", "fps", "n_frames", "face_ratio"])
            if new:
                w.writeheader()
            for k, res in enumerate(pool.imap_unordered(_worker, todo, chunksize=2)):
                w.writerow(res)
                if (k + 1) % 100 == 0:
                    f.flush()
                    el = time.time() - t0
                    print(f"  series {k + 1}/{len(todo)}  {el / 60:.1f} phút, còn ~"
                          f"{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} phút", flush=True)
        with open(meta_p, encoding="utf-8") as f:
            meta = list(csv.DictReader(f))
        fr = np.array([float(r["face_ratio"]) for r in meta])
        fps = np.array([float(r["fps"]) for r in meta])
        res = {"n": len(meta), "face_ratio_mean": float(fr.mean()) if len(fr) else None,
               "fps_values": sorted(set(np.round(fps, 1).tolist()))[:20]}
        print(res)
        run.finish(res)


if __name__ == "__main__":
    main()
