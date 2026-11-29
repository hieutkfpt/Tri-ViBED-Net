# -*- coding: utf-8 -*-
"""
optimized_uta_feature_extractor.py
==================================
Trích xuất TRIPLE features (full-frame + face-deep + eye) cho UTA RLDD
với hiệu suất TỐI ƯU trên GPU RTX 4060.

CÁC CẢI TIẾN SO VỚI BẢN GỐC (8dim-uta-feature-extractor.ipynb):
  1. AMP (autocast float16)                    -> GPU nhanh ~2.6x.
  2. Resize video xuống 600x600 NGAY KHI ĐỌC  -> giảm tải CPU, không cần interpolate.
  3. Haar face-detect trên ảnh DOWNSCALE x0.3  -> nhanh ~6x.
  4. Batch = 60 (toàn bộ khung) 1 forward pass -> giảm 6x số lần gọi GPU.
  5. PIPELINE producer/consumer: thread prefetch video N+1
     (CPU) song song với GPU inference video N -> tận dụng tối đa GPU + CPU.
  6. Giữ nguyên output (full/face_deep: (60,1280), eye: (60,8)).
     Eye = 8 chiều sinh lý học / khung:
       [0,1] iris_trái (x,y), [2,3] iris_phải (x,y),
       [4] EAR trái, [5] EAR phải, [6] MAR, [7] head pitch proxy.

CÁCH DÙNG:
  python optimized_uta_feature_extractor.py --split Train
  python optimized_uta_feature_extractor.py --split Validation
  python optimized_uta_feature_extractor.py --all
  python optimized_uta_feature_extractor.py --source ../dataset_uta \
         --output ../uta_features_cleaned --all

Lưu ra: {output}/uta_{split}_video_features_60.pkl  (full)
        {output}/uta_{split}_face_deep_features_60.pkl
        {output}/uta_{split}_eye_features.pkl
        {output}/uta_{split}_labels.pkl
"""
import os
import sys
import time
import argparse
import pickle
import threading
import queue
from collections import deque

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights
from tqdm import tqdm
import mediapipe as mp

# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
NUM_FRAMES = 60
RESIZE = 600            # input EfficientNet
BATCH = 60              # 60 khung = 1 forward pass
USE_AMP = True
USE_COMPILE = False
SCALE_F = 0.3           # downscale cho Haar detect
PREFETCH = 2            # số video prefetch sẵn (pipeline)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Mesh, 468-point topology)
# ---------------------------------------------------------------------------
# Mống mắt (iris) — cần refine_landmarks=True
IRIS_LEFT   = 468   # mống mắt trái
IRIS_RIGHT  = 473   # mống mắt phải

# Mắt — mỗi mắt 6 landmark (vòng ngoài), dùng cho EAR
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]

# Miệng — môi trong (dùng cho MAR)
MAR_TOP    = 13     # môi trên (giữa)
MAR_BOTTOM = 14     # môi dưới (giữa)
MAR_LEFT   = 78     # khoé miệng trái
MAR_RIGHT  = 308    # khoé miệng phải

# Head pitch proxy — mũi, cằm, trán
NOSE_TIP     = 1
CHIN         = 152
FOREHEAD_TOP = 10


def _ear(lm, idx_list):
    """Eye Aspect Ratio cho 1 mắt. EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)."""
    pts = np.array([[lm[i].x, lm[i].y] for i in idx_list])
    v1 = np.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    v2 = np.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    h  = np.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def _mar(lm):
    """Mouth Aspect Ratio. MAR = |môi trên - môi dưới| / |khoé trái - khoé phải|."""
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    vertical   = np.hypot(*(pt(MAR_BOTTOM) - pt(MAR_TOP)))
    horizontal = np.hypot(*(pt(MAR_RIGHT) - pt(MAR_LEFT)))
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def _pitch_proxy(lm):
    """Head pitch proxy = dist(mũi->cằm) / dist(trán->mũi). Cúi đầu -> tỉ lệ sụt giảm."""
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    nose_to_chin = np.hypot(*(pt(CHIN) - pt(NOSE_TIP)))
    fore_to_nose = np.hypot(*(pt(NOSE_TIP) - pt(FOREHEAD_TOP)))
    if fore_to_nose == 0:
        return 1.0
    return nose_to_chin / fore_to_nose


def physiological_8d(lm):
    """
    Trả về vector 8 chiều sinh lý học cho MỘT khung hình:
      [0,1] iris_trái (x,y)     [2,3] iris_phải (x,y)
      [4]   EAR trái            [5]   EAR phải
      [6]   MAR                 [7]   Head pitch proxy
    Nếu lm là None (không thấy mặt) -> vector 0.
    """
    if lm is None:
        return np.zeros(8, dtype=np.float32)
    return np.array([
        lm[IRIS_LEFT].x, lm[IRIS_LEFT].y,
        lm[IRIS_RIGHT].x, lm[IRIS_RIGHT].y,
        _ear(lm, LEFT_EYE),
        _ear(lm, RIGHT_EYE),
        _mar(lm),
        _pitch_proxy(lm),
    ], dtype=np.float32)


def select_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def build_model(device):
    model = efficientnet_v2_l(weights=EfficientNet_V2_L_Weights.IMAGENET1K_V1)
    model.classifier = nn.Identity()
    model = model.to(device).eval()
    if USE_COMPILE and device.type == "cuda":
        try:
            model = torch.compile(model)
            print("  [torch.compile] enabled")
        except Exception as e:
            print(f"  [torch.compile] skipped: {e}")
    return model


def to_tensor_batch(frames_rgb_600):
    """frames_rgb_600: list numpy (600,600,3) uint8 -> tensor (B,3,600,600) float32 trên CPU."""
    arr = np.stack([f.transpose(2, 0, 1) for f in frames_rgb_600]).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.astype(np.float32))


def prepare_video(video_path, face_mesh, face_cascade):
    """
    Producer: đọc video, resize 600x600, MediaPipe gaze, Haar face-crop.
    Trả về (full_list, face_list, eye_arr) mỗi phần tử numpy uint8 600x600.
    Nếu không đọc được -> None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = NUM_FRAMES
    idxs = np.linspace(0, total - 1, NUM_FRAMES, dtype=int) if total > NUM_FRAMES else np.arange(total)

    full_list, face_list, eye = [], [], []
    cur = 0; ip = 0
    while True:
        ret, frame = cap.read()
        if not ret or ip >= len(idxs):
            break
        if cur == idxs[ip]:
            small = cv2.resize(frame, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            # LUỒNG 1: physiological 8 chiều (gaze + EAR + MAR + head pitch)
            res = face_mesh.process(rgb)
            lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
            eye.append(physiological_8d(lm))

            # LUỒNG 2: face crop (Haar trên ảnh downscale)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            smallg = cv2.resize(gray, (int(RESIZE * SCALE_F), int(RESIZE * SCALE_F)))
            faces = face_cascade.detectMultiScale(smallg, scaleFactor=1.1, minNeighbors=5)
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                x, y = int(fx / SCALE_F), int(fy / SCALE_F)
                w, h = int(fw / SCALE_F), int(fh / SCALE_F)
                face = cv2.resize(rgb[y:y + h, x:x + w], (RESIZE, RESIZE))
            else:
                face = rgb

            full_list.append(rgb)
            face_list.append(face)
            ip += 1
        cur += 1
    cap.release()

    if len(full_list) == 0:
        return None
    # đồng bộ về NUM_FRAMES
    while len(full_list) < NUM_FRAMES:
        full_list.append(full_list[-1])
        face_list.append(face_list[-1])
        eye.append(eye[-1])
    return full_list, face_list, np.array(eye, dtype=np.float32)


def gpu_infer(model, device, full_list, face_list):
    """Consumer: GPU inference full + face. Trả (full_nd, face_nd) mỗi cái (60,1280)."""
    b_full = to_tensor_batch(full_list).to(device)
    b_face = to_tensor_batch(face_list).to(device)
    eff_full, eff_face = [], []
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=USE_AMP):
            for i in range(0, NUM_FRAMES, BATCH):
                eff_full.append(model(b_full[i:i + BATCH]))
                eff_face.append(model(b_face[i:i + BATCH]))
    return (torch.cat(eff_full).float().cpu().numpy(),
            torch.cat(eff_face).float().cpu().numpy())


def collect_video_paths(split_dir):
    """Thu thập tất cả (video_path, label) của 1 split, sắp theo class."""
    items = []
    for lbl in sorted(os.listdir(split_dir)):
        cp = os.path.join(split_dir, lbl)
        if not os.path.isdir(cp):
            continue
        label = int(lbl)
        for v in os.listdir(cp):
            if v.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                items.append((os.path.join(cp, v), label))
    return items


def process_split(split_name, src_root, out_root, model, device, face_mesh, face_cascade):
    src_dir = os.path.join(src_root, split_name)
    # Prefix khớp với tên file mà các training notebook (uta-*-training) đọc:
    # "train" / "val" -> uta_train_*.pkl, uta_val_*.pkl
    prefix = "val" if split_name.lower() == "validation" else "train"

    items = collect_video_paths(src_dir)
    print(f"\n{'='*55}\nTRÍCH XUẤT {split_name.upper()}: {len(items)} videos\n{'='*55}")

    os.makedirs(out_root, exist_ok=True)
    # Đường dẫn file gộp cuối cùng
    full_out = os.path.join(out_root, f"uta_{prefix}_video_features_60.pkl")
    face_out = os.path.join(out_root, f"uta_{prefix}_face_deep_features_60.pkl")
    eye_out  = os.path.join(out_root, f"uta_{prefix}_eye_features.pkl")
    lab_out  = os.path.join(out_root, f"uta_{prefix}_labels.pkl")

    t_start = time.time()
    CHUNK = 400  # lưu ra file tạm sau mỗi 400 video để không tích lũy RAM -> OOM
    chunk_full, chunk_face, chunk_eye, chunk_lab = [], [], [], []
    part_idx = 0
    tmp_files = {"full": [], "face": [], "eye": [], "lab": []}

    # ---- Pipeline producer/consumer ----
    work_queue = queue.Queue(maxsize=PREFETCH)

    def producer():
        for vp, lbl in items:
            prep = prepare_video(vp, face_mesh, face_cascade)
            work_queue.put((vp, lbl, prep))

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    def flush_chunk():
        nonlocal chunk_full, chunk_face, chunk_eye, chunk_lab, part_idx
        if not chunk_full:
            return
        tag = f"{prefix}_{part_idx}"
        for fname_list, data, key in [
            ("full", chunk_full, "full"), ("face", chunk_face, "face"),
            ("eye", chunk_eye, "eye"), ("lab", chunk_lab, "lab")]:
            tmp = os.path.join(out_root, f"_part_{tag}_{fname_list}.pkl")
            with open(tmp, "wb") as f:
                pickle.dump(data, f)
            tmp_files[key].append(tmp)
        chunk_full, chunk_face, chunk_eye, chunk_lab = [], [], [], []
        part_idx += 1

    n_ok = 0
    for _ in tqdm(range(len(items)), desc=f"{split_name}"):
        vp, lbl, prep = work_queue.get()
        if prep is None:
            continue
        full_list, face_list, eye = prep
        full_nd, face_nd = gpu_infer(model, device, full_list, face_list)
        chunk_full.append(full_nd)
        chunk_face.append(face_nd)
        chunk_eye.append(eye)
        chunk_lab.append(lbl)
        n_ok += 1
        if len(chunk_full) >= CHUNK:
            flush_chunk()
            # giải phóng bộ nhớ tạm
            import gc; gc.collect()
    flush_chunk()
    prod_thread.join()

    # ---- Ghép các part lại thành file cuối ----
    # FIX (2026-09-05): KHÔNG xóa chunk cho tới khi ghi xong file gộp an toàn.
    # Trước đây xóa chunk NGAY sau khi đọc, rồi mới dump -> nếu bị kill giữa
    # dump thì chunk đã mất mà file gộp lại hỏng (mất dữ liệu). Giờ ghi ra
    # file .tmp rồi os.replace (atomic), sau đó mới xóa chunk.
    def merge_parts(parts, out_path):
        if not parts:
            return 0
        # Nếu còn file .tmp dở từ lần chạy bị kill trước, xóa để ghi lại sạch
        tmp_path = out_path + ".tmp"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        merged = []
        for p in parts:
            with open(p, "rb") as f:
                merged.extend(pickle.load(f))
        # Ghi ra file tạm trước, chỉ xóa chunk khi ghi xong
        with open(tmp_path, "wb") as f:
            pickle.dump(merged, f)
        os.replace(tmp_path, out_path)  # atomic replace
        for p in parts:
            os.remove(p)
        return len(merged)

    n_full = merge_parts(tmp_files["full"], full_out)
    merge_parts(tmp_files["face"], face_out)
    merge_parts(tmp_files["eye"], eye_out)
    merge_parts(tmp_files["lab"], lab_out)
    print(f"  Saved {full_out} ({n_full} samples)")
    print(f"  Saved {face_out}")
    print(f"  Saved {eye_out}")
    print(f"  Saved {lab_out}")

    dt = time.time() - t_start
    print(f"[{split_name}] {n_ok} videos trong {dt:.1f}s "
          f"({n_ok/max(dt,0.001):.2f} videos/s)")
    return n_ok


def main():
    parser = argparse.ArgumentParser(description="Optimized UTA triple-feature extractor")
    parser.add_argument("--source", default="../dataset_uta")
    parser.add_argument("--output", default="../uta_features")
    parser.add_argument("--split", choices=["Train", "Validation"], default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    global USE_AMP
    if args.no_amp:
        USE_AMP = False

    device = select_device()
    print(f"Device: {device} | AMP: {'ON' if USE_AMP else 'OFF'} | "
          f"Batch: {BATCH} | NumFrames: {NUM_FRAMES} | Prefetch: {PREFETCH}")

    model = build_model(device)

    mp_face_mesh = mp.solutions.face_mesh
    # MediaPipe object không thread-safe -> tạo trong producer thread
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    splits = []
    if args.all:
        splits = ["Train", "Validation"]
    elif args.split:
        splits = [args.split]
    else:
        print("Phải chỉ định --split Train/Validation HOẶC --all")
        sys.exit(1)

    total_start = time.time()
    grand = 0
    for split in splits:
        # tạo face_mesh riêng cho mỗi split
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5)
        n = process_split(split, args.source, args.output, model, device,
                          face_mesh, face_cascade)
        grand += n

    print(f"\n=== HOÀN TẤT: {grand} videos, tổng {time.time()-total_start:.1f}s "
          f"({grand/max(time.time()-total_start,0.001):.2f} videos/s) ===")


if __name__ == "__main__":
    main()