# -*- coding: utf-8 -*-
"""
daisee_feature_extractor.py
============================
Trích xuất TRIPLE features (full-frame + face-deep + eye) cho DAiSEE
(4 lớp Engagement) với hiệu suất TỐI ƯU trên GPU RTX 4060.

KẾ THỪA pipeline tối ưu của UTA (optimized_uta_feature_extractor.py):
  - AMP float16, resize 600x600, Haar face-detect downscale x0.3,
    batch=60 khung, pipeline producer/consumer prefetch.
  - Eye = 8 chiều sinh lý học / khung (gaze 4 + EAR trái/phải + MAR + head pitch).

KHÁC BIỆT SO VỚI UTA:
  - Cấu trúc video DAiSEE: DataSet/{split}/{Subject}/{Video}/{Clip}.avi (3 cấp).
  - Nhãn Engagement (0-3) lấy từ CSV Labels/{split}Labels.csv theo ClipID.
  - BỎ các clip .avi không có nhãn trong CSV.
  - AUGMENT INLINE class 0/1 (video-level, vidaug) để tăng gấp đôi mẫu hiếm
    (cls0: 33->66, cls1: 201->402). Augment trên danh sách khung hình rồi
    trích lại feature qua cùng hàm -> 3 luồng aligned chắc chắn.
  - Output prefix "daisee_" vào --output (mặc định ../daisee_features_cleaned).

CÁCH DÙNG:
  python daisee_feature_extractor.py --all
  python daisee_feature_extractor.py --split Train
  python daisee_feature_extractor.py --source ../DaiSEE/archive/DAiSEE \
         --output ../daisee_features_cleaned --all

Lưu ra (mỗi split): daisee_{split}_video_features_60.pkl (60,1280)
                    daisee_{split}_face_deep_features_60.pkl (60,1280)
                    daisee_{split}_eye_features.pkl (60,8)
                    daisee_{split}_labels.pkl
                    daisee_{split}_clip_ids.pkl   (ClipID từng mẫu, augment có hậu tố _aug1)
"""
import os
import sys
import time
import argparse
import csv
import pickle
import threading
import queue
import gc

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights
from tqdm import tqdm
import mediapipe as mp

# vidaug augmentation (class hiếm). cần np.float alias (numpy 2.0)
if not hasattr(np, "float"):
    np.float = float
from vidaug import augmentors as va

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
CHUNK = 400             # số video/part để tránh OOM

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Mesh, 468-point topology)
# ---------------------------------------------------------------------------
IRIS_LEFT   = 468   # mống mắt trái
IRIS_RIGHT  = 473   # mống mắt phải
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
MAR_TOP    = 13
MAR_BOTTOM = 14
MAR_LEFT   = 78
MAR_RIGHT  = 308
NOSE_TIP     = 1
CHIN         = 152
FOREHEAD_TOP = 10


def _ear(lm, idx_list):
    pts = np.array([[lm[i].x, lm[i].y] for i in idx_list])
    v1 = np.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    v2 = np.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    h  = np.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def _mar(lm):
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    vertical   = np.hypot(*(pt(MAR_BOTTOM) - pt(MAR_TOP)))
    horizontal = np.hypot(*(pt(MAR_RIGHT) - pt(MAR_LEFT)))
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def _pitch_proxy(lm):
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    nose_to_chin = np.hypot(*(pt(CHIN) - pt(NOSE_TIP)))
    fore_to_nose = np.hypot(*(pt(NOSE_TIP) - pt(FOREHEAD_TOP)))
    if fore_to_nose == 0:
        return 1.0
    return nose_to_chin / fore_to_nose


def physiological_8d(lm):
    """
    Vector 8 chiều sinh lý học cho MỘT khung hình:
      [0,1] iris_trái (x,y)   [2,3] iris_phải (x,y)
      [4] EAR trái            [5] EAR phải
      [6] MAR                 [7] head pitch proxy
    lm=None -> vector 0.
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
    """frames_rgb_600: list numpy (600,600,3) uint8 -> tensor (B,3,600,600) float32."""
    arr = np.stack([f.transpose(2, 0, 1) for f in frames_rgb_600]).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.astype(np.float32))


def extract_from_frames(frames_bgr, face_mesh, face_cascade):
    """
    Trích (full_list, face_list, eye_arr) từ danh sách khung hình BGR.
    frames_bgr: list numpy (H,W,3) uint8 (đã đọc full clip).
    Rút NUM_FRAMES khung đều, resize 600x600, MediaPipe 8-dim, Haar face-crop.
    Trả None nếu danh sách rỗng.
    """
    total = len(frames_bgr)
    if total == 0:
        return None
    idxs = np.linspace(0, total - 1, NUM_FRAMES, dtype=int) if total > NUM_FRAMES else np.arange(total)

    full_list, face_list, eye = [], [], []
    for i in idxs:
        frame = frames_bgr[int(i)]
        small = cv2.resize(frame, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # LUỒNG 1: physiological 8 chiều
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

    if len(full_list) == 0:
        return None
    while len(full_list) < NUM_FRAMES:
        full_list.append(full_list[-1])
        face_list.append(face_list[-1])
        eye.append(eye[-1])
    return full_list, face_list, np.array(eye, dtype=np.float32)


def read_all_frames(video_path):
    """Đọc toàn bộ khung hình BGR của video. Trả list numpy (H,W,3) hoặc None."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if len(frames) == 0:
        return None
    return frames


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


# ---------------------------------------------------------------------------
# Thu thập video + nhãn DAiSEE
# ---------------------------------------------------------------------------
def load_labels(label_csv):
    """
    Đọc {split}Labels.csv -> dict {ClipID: Engagement(int)}.
    ClipID trong CSV có hậu tố '.avi' (vd '5000441001.avi') -> strip để khớp
    với tên file khi quét thư mục (splitext bỏ .avi).
    """
    labs = {}
    with open(label_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = (row.get("ClipID") or "").strip()
            eng = row.get("Engagement")
            if cid and eng is not None and eng.strip() != "":
                cid = cid.replace(".avi", "")
                labs[cid] = int(eng.strip())
    return labs


def collect_items(src_split_dir, label_csv):
    """
    Quét DataSet/{split}/{Subject}/{Video}/*.avi, ghép ClipID -> Engagement.
    BỎ clip không có nhãn trong CSV. Trả list (clip_id, video_path, label).
    """
    labs = load_labels(label_csv)
    items = []
    for subject in sorted(os.listdir(src_split_dir)):
        subj_dir = os.path.join(src_split_dir, subject)
        if not os.path.isdir(subj_dir):
            continue
        for vid in sorted(os.listdir(subj_dir)):
            vid_dir = os.path.join(subj_dir, vid)
            if not os.path.isdir(vid_dir):
                continue
            for fname in os.listdir(vid_dir):
                if not fname.lower().endswith(".avi"):
                    continue
                clip_id = os.path.splitext(fname)[0]
                if clip_id not in labs:
                    continue  # clip không nhãn -> bỏ
                items.append((clip_id, os.path.join(vid_dir, fname), labs[clip_id]))
    return items


# vidaug sequence cho augment (giống daisee-augmentation.ipynb)
def build_aug_sequence():
    sometimes = lambda aug: va.Sometimes(0.5, aug)
    return va.Sequential([
        sometimes(va.Salt()),
        sometimes(va.Pepper()),
        sometimes(va.RandomTranslate(3, 3)),
        sometimes(va.Add(20)),
        sometimes(va.Add(-20)),
        sometimes(va.Multiply(1.2)),
        sometimes(va.GaussianBlur(0.5)),
        sometimes(va.HorizontalFlip()),
        sometimes(va.ElasticTransformation(alpha=5, sigma=1)),
    ])


# ---------------------------------------------------------------------------
# Process một split
# ---------------------------------------------------------------------------
def process_split(split_name, src_root, out_root, model, device, face_mesh, face_cascade):
    # DAiSEE tên split trong DataSet: Train/Validation/Test
    src_split_dir = os.path.join(src_root, "DataSet", split_name)
    label_csv = os.path.join(src_root, "Labels", f"{split_name}Labels.csv")

    items = collect_items(src_split_dir, label_csv)

    # Map tên split gốc -> prefix output "daisee_"
    prefix_map = {"Train": "train", "Validation": "val", "Test": "test"}
    prefix = prefix_map.get(split_name, split_name.lower())

    print(f"\n{'='*60}\nTRÍCH XUẤT {split_name.upper()}: {len(items)} clips có nhãn\n{'='*60}")

    os.makedirs(out_root, exist_ok=True)
    full_out = os.path.join(out_root, f"daisee_{prefix}_video_features_60.pkl")
    face_out = os.path.join(out_root, f"daisee_{prefix}_face_deep_features_60.pkl")
    eye_out  = os.path.join(out_root, f"daisee_{prefix}_eye_features.pkl")
    lab_out  = os.path.join(out_root, f"daisee_{prefix}_labels.pkl")
    id_out   = os.path.join(out_root, f"daisee_{prefix}_clip_ids.pkl")

    aug_seq = build_aug_sequence()

    t_start = time.time()
    chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids = [], [], [], [], []
    part_idx = 0
    tmp_files = {"full": [], "face": [], "eye": [], "lab": [], "ids": []}

    # ---- Pipeline producer/consumer ----
    work_queue = queue.Queue(maxsize=PREFETCH)

    def producer():
        # MediaPipe không thread-safe -> tạo face_mesh riêng trong producer thread
        local_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5)
        for clip_id, vp, lbl in items:
            try:
                frames = read_all_frames(vp)
            except Exception as exc:
                print(f"  ! lỗi đọc {clip_id}: {exc}", file=sys.stderr)
                frames = None
            if frames is None:
                work_queue.put((clip_id, lbl, None, None))
                continue
            prep = extract_from_frames(frames, local_mesh, face_cascade)
            if prep is None:
                work_queue.put((clip_id, lbl, None, None))
                continue
            work_queue.put((clip_id, lbl, prep, False))

            # AUGMENT class 0/1: tạo 1 bản vidaug trên khung hình rồi trích lại
            if lbl in (0, 1):
                try:
                    # vidaug cần list RGB numpy (N,H,W,3)
                    rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
                    aug_rgb = aug_seq(rgb_frames)
                    # chuyển về BGR list cho extract
                    aug_bgr = [cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8),
                                            cv2.COLOR_RGB2BGR) for f in aug_rgb]
                    prep_aug = extract_from_frames(aug_bgr, local_mesh, face_cascade)
                    if prep_aug is not None:
                        work_queue.put((f"{clip_id}_aug1", lbl, prep_aug, True))
                except Exception as exc:
                    print(f"  ! lỗi augment {clip_id}: {exc}", file=sys.stderr)

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    def flush_chunk():
        nonlocal chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids, part_idx
        if not chunk_full:
            return
        tag = f"{prefix}_{part_idx}"
        for fname_list, data, key in [
            ("full", chunk_full, "full"), ("face", chunk_face, "face"),
            ("eye", chunk_eye, "eye"), ("lab", chunk_lab, "lab"),
            ("ids", chunk_ids, "ids")]:
            tmp = os.path.join(out_root, f"_part_{tag}_{fname_list}.pkl")
            with open(tmp, "wb") as f:
                pickle.dump(data, f)
            tmp_files[key].append(tmp)
        chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids = [], [], [], [], []
        part_idx += 1

    n_ok = 0
    n_aug = 0
    # work_queue có thể có nhiều mục hơn len(items) (do augment). Dùng vòng
    # lặp cho tới khi producer xong và queue cạn.
    while True:
        try:
            clip_id, lbl, prep, is_aug = work_queue.get(timeout=2)
        except queue.Empty:
            if not prod_thread.is_alive() and work_queue.empty():
                break
            continue
        if prep is None:
            continue
        full_list, face_list, eye = prep
        full_nd, face_nd = gpu_infer(model, device, full_list, face_list)
        chunk_full.append(full_nd)
        chunk_face.append(face_nd)
        chunk_eye.append(eye)
        chunk_lab.append(lbl)
        chunk_ids.append(clip_id)
        n_ok += 1
        if is_aug:
            n_aug += 1
        if len(chunk_full) >= CHUNK:
            flush_chunk()
            gc.collect()
    flush_chunk()
    prod_thread.join()

    # ---- Ghép các part thành file cuối (atomic, không xóa chunk khi chưa ghi xong) ----
    def merge_parts(parts, out_path):
        if not parts:
            return 0
        tmp_path = out_path + ".tmp"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        merged = []
        for p in parts:
            with open(p, "rb") as f:
                merged.extend(pickle.load(f))
        with open(tmp_path, "wb") as f:
            pickle.dump(merged, f)
        os.replace(tmp_path, out_path)  # atomic
        for p in parts:
            os.remove(p)
        return len(merged)

    n_full = merge_parts(tmp_files["full"], full_out)
    merge_parts(tmp_files["face"], face_out)
    merge_parts(tmp_files["eye"], eye_out)
    merge_parts(tmp_files["lab"], lab_out)
    merge_parts(tmp_files["ids"], id_out)
    print(f"  Saved {full_out} ({n_full} samples, {n_aug} augmented)")
    print(f"  Saved {face_out}")
    print(f"  Saved {eye_out}")
    print(f"  Saved {lab_out}")
    print(f"  Saved {id_out}")

    dt = time.time() - t_start
    print(f"[{split_name}] {n_ok} samples trong {dt:.1f}s "
          f"({n_ok/max(dt,0.001):.2f} videos/s, {n_aug} augment)")
    return n_ok


def main():
    parser = argparse.ArgumentParser(description="DAiSEE triple-feature extractor (4 lớp)")
    parser.add_argument("--source", default="../DaiSEE/archive/DAiSEE")
    parser.add_argument("--output", default="../daisee_features_cleaned")
    parser.add_argument("--split", choices=["Train", "Validation", "Test"], default=None)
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
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    splits = []
    if args.all:
        splits = ["Train", "Validation", "Test"]
    elif args.split:
        splits = [args.split]
    else:
        print("Phải chỉ định --split Train/Validation/Test HOẶC --all")
        sys.exit(1)

    total_start = time.time()
    grand = 0
    for split in splits:
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5)
        n = process_split(split, args.source, args.output, model, device,
                          face_mesh, face_cascade)
        grand += n

    print(f"\n=== HOÀN TẤT: {grand} samples, tổng {time.time()-total_start:.1f}s "
          f"({grand/max(time.time()-total_start,0.001):.2f} videos/s) ===")


if __name__ == "__main__":
    main()