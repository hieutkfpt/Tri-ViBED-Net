# -*- coding: utf-8 -*-
"""
yawndd_feature_extractor.py
============================
Trích xuất TRIPLE features (full-frame + face-deep + eye 8 chiều) cho YawDD
(3 lớp: Normal / Talking / Yawning) trên GPU RTX 4060.

KẾ THỪA nguyên vẹn pipeline đã chạy ổn định của UTA/DAiSEE:
  - AMP float16, resize 600x600, Haar face-detect downscale x0.3,
    batch=60 khung, chunked saving + merge atomic.
  - Eye = 8 chiều sinh lý học / khung (gaze 4 + EAR trái/phải + MAR + head pitch).
  - physiological_8d / extract_from_frames / gpu_infer / merge_parts giữ VERBATIM.

KHÁC BIỆT SO VỚI UTA & DAiSEE:
  1. Nguồn: YawDD Mirror — archive/Mirror/Mirror/{Female_mirror, Male_mirror Avi Videos}/
     Nhãn nằm TRONG TÊN FILE: {id}-{Female|Male}{NoGlasses|Glasses|SunGlasses}-{Normal|Talking|Yawning}.avi
     (Dash KHÔNG dùng: mỗi video chứa cả 3 trạng thái nối tiếp, không có mốc thời gian.)

  2. CHUNKING ẢO TRONG BỘ NHỚ (không ghi file video chunk ra đĩa):
     cửa sổ trượt WINDOW=120 khung (4s @30fps), STRIDE=60 khung (2s).
     4s x 30fps = 120 khung -> lấy đều 60 khung = đúng 1 lấy 2, KHÔNG cần padding.
     Đọc theo rolling buffer -> RAM ~110MB/video thay vì nạp cả video (~1GB).

  3. LỌC CHUNK YAWNING BẰNG MAR (tái đánh nhãn dạng hạn chế):
     - Video Normal/Talking: điều kiện đồng nhất suốt video -> chunk KẾ THỪA nhãn, giữ hết.
     - Video Yawning: tài xế chỉ ngáp 1-2 lần -> chunk không chứa ngáp là NHÃN SAI.
       Giữ chunk khi max MAR >= MAR_YAWN_MIN, ngược lại BỎ (không gán sang lớp khác).
       MAR lấy từ eye[:, 6] do physiological_8d trả về -> không tính lại.
     -> Lớp LUÔN đến từ ground-truth tên file; MAR chỉ đóng vai trò ĐỊNH VỊ THỜI GIAN.

  4. Lọc chunk mất mặt: tỉ lệ khung có landmark < MIN_FACE_RATIO -> bỏ
     (subset SunGlasses dễ mất landmark).

  5. KHÔNG augment (3 lớp đã cân bằng: Normal 105 / Talking 113 / Yawning 101 video).

CÁCH DÙNG:
  python yawndd_feature_extractor.py --dry-run          # chỉ parse tên + đếm cửa sổ
  python yawndd_feature_extractor.py --limit 20         # chạy thử 20 video
  python yawndd_feature_extractor.py                    # chạy full

Lưu ra (một khối duy nhất, YawDD không có split gốc):
  yawndd_all_video_features_60.pkl      (N, 60, 1280)
  yawndd_all_face_deep_features_60.pkl  (N, 60, 1280)
  yawndd_all_eye_features.pkl           (N, 60, 8)
  yawndd_all_labels.pkl                 (N,)
  yawndd_all_chunk_ids.pkl              ['{video_id}#w{k}', ...]
  yawndd_all_groups.pkl                 [(video_id, subject_id), ...]  # để split theo nhóm
"""
import os
import re
import sys
import time
import argparse
import pickle
import threading
import queue
import gc
from collections import Counter, deque

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights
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
PREFETCH = 2            # số cửa sổ prefetch sẵn (pipeline)
CHUNK = 400             # số mẫu/part để tránh OOM

WINDOW = 120            # 4 giây @ 30fps
STRIDE = 60             # 2 giây @ 30fps

# Ngưỡng MAR để xác nhận chunk CÓ ngáp.
# ĐO THỰC NGHIỆM trên 30 video YawDD (10/lớp, 305 cửa sổ) thay vì mượn 0.60 của UTA:
#   max-MAR của video Yawning phân bố LƯỠNG CỰC -> p25=0.101 (cửa sổ không ngáp)
#   vs median=0.708 (cửa sổ có ngáp). Thung lũng nằm ở ~0.35-0.50.
#   Tỉ lệ giữ chunk Yawning phẳng 63-65% trong vùng này, tụt còn 55% ở 0.60
#   và 44% ở 0.80 -> trên 0.50 là cắt nhầm ngáp thật.
#   Chọn 0.50: giữ 63.7% chunk Yawning, và vẫn còn 10.4% cửa sổ Talking vượt ngưỡng
#   -> MAR một mình KHÔNG đủ phân lớp, hạn chế rò rỉ nhãn qua eye[:,6].
MAR_YAWN_MIN = 0.50
# Tỉ lệ khung tối thiểu phát hiện được landmark, dưới ngưỡng -> bỏ chunk
MIN_FACE_RATIO = 0.50

LABEL_MAP = {"normal": 0, "talking": 1, "yawning": 2}
CLASS_NAMES = ["Normal", "Talking", "Yawning"]

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Mesh, 468-point topology) — giữ verbatim
# ---------------------------------------------------------------------------
IRIS_LEFT   = 468
IRIS_RIGHT  = 473
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
MAR_TOP    = 13
MAR_BOTTOM = 14
MAR_LEFT   = 78
MAR_RIGHT  = 308
NOSE_TIP     = 1
CHIN         = 152
FOREHEAD_TOP = 10

MAR_IDX = 6   # vị trí MAR trong vector 8 chiều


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
    Rút NUM_FRAMES khung đều, resize 600x600, MediaPipe 8-dim, Haar face-crop.
    Với WINDOW=120 và NUM_FRAMES=60 -> lấy đúng 1 khung/2 khung, KHÔNG padding.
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
# Thu thập video + nhãn YawDD Mirror
# ---------------------------------------------------------------------------
# Tên file: {id}-{Female|Male}{mô tả ngoại hình}-{Normal|Talking|Yawning}.avi
# Phần "mô tả ngoại hình" biến thiên: NoGlasses / Glasses / SunGlasses /
# Glassesmoustache / GlassesBeard ... -> dùng .*? để nuốt hết.
FNAME_RE = re.compile(
    r"^(?P<sid>\d+)\s*-\s*(?P<gender>Female|Male)(?P<look>.*?)-(?P<label>Normal|Talking|Yawning)\s*$",
    re.IGNORECASE,
)

MIRROR_DIRS = [
    os.path.join("Mirror", "Mirror", "Female_mirror"),
    os.path.join("Mirror", "Mirror", "Male_mirror Avi Videos"),
]


def parse_yawndd_filename(fname):
    """
    '12-MaleGlassesBeard-Yawning.avi' -> ('M12', 'GlassesBeard', 2)
    Trả None nếu không khớp HOẶC nhãn kép (vd '23-...-TalkingYawning.avi').
    Lưu ý: subject id phải kèm giới tính vì Female '1' và Male '1' là 2 người khác nhau.
    """
    stem = fname
    # một số file có đuôi kép '.avi.avi'
    while stem.lower().endswith(".avi"):
        stem = stem[:-4]
    stem = stem.strip()

    m = FNAME_RE.match(stem)
    if not m:
        return None
    label_txt = m.group("label").lower()
    if label_txt not in LABEL_MAP:
        return None
    gender = m.group("gender")[0].upper()          # F / M
    subject_id = f"{gender}{int(m.group('sid'))}"
    look = m.group("look").strip() or "Unknown"
    return subject_id, look, LABEL_MAP[label_txt]


def collect_items(mirror_root, limit=None):
    """
    Quét 2 thư mục Mirror -> list (video_id, path, label, subject_id, look).
    In báo cáo các file bị bỏ (tên lệch chuẩn / nhãn kép).
    """
    items, skipped = [], []
    for sub in MIRROR_DIRS:
        d = os.path.join(mirror_root, sub)
        if not os.path.isdir(d):
            print(f"  ! không thấy thư mục: {d}", file=sys.stderr)
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".avi"):
                continue
            parsed = parse_yawndd_filename(fname)
            if parsed is None:
                skipped.append(fname)
                continue
            subject_id, look, label = parsed
            video_id = os.path.splitext(fname)[0].replace(" ", "")
            items.append((video_id, os.path.join(d, fname), label, subject_id, look))

    print(f"\nQuét Mirror: {len(items)} video hợp lệ, {len(skipped)} bị bỏ")
    if skipped:
        print("  Video bị bỏ (tên lệch chuẩn hoặc nhãn kép):")
        for s in skipped:
            print(f"    - {s}")
    dist = Counter(lbl for _, _, lbl, _, _ in items)
    print("  Phân bố nhãn video: " +
          ", ".join(f"{CLASS_NAMES[k]}={dist.get(k,0)}" for k in range(3)))
    print(f"  Số subject: {len(set(s for _, _, _, s, _ in items))}")

    if limit:
        items = items[:limit]
        print(f"  [--limit] chỉ xử lý {len(items)} video đầu")
    return items


def iter_windows(video_path, window=WINDOW, stride=STRIDE):
    """
    Generator cửa sổ trượt ĐỌC STREAMING (rolling buffer) -> RAM ~110MB thay vì cả video.
    Chỉ trả cửa sổ ĐẦY ĐỦ `window` khung (không padding) -> mọi chunk đúng 4 giây.
    Yield: (window_index, list[np.ndarray BGR] dài `window`)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    buf = deque(maxlen=window)
    w_idx = 0
    total = 0
    next_emit = window          # phát cửa sổ khi đã đọc đủ `window` khung
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            buf.append(frame)
            total += 1
            if total >= next_emit:
                # buf giữ đúng `window` khung gần nhất: [total-window, total)
                yield w_idx, list(buf)
                w_idx += 1
                next_emit += stride
    finally:
        cap.release()


def keep_chunk(label, eye):
    """
    Quyết định giữ/bỏ một chunk.
    Trả (keep: bool, reason: str).
      - Mất mặt quá nhiều  -> bỏ (mọi lớp).
      - Video Yawning mà max MAR < ngưỡng -> bỏ (chunk không chứa ngáp = nhãn sai).
      - Normal/Talking     -> giữ (điều kiện đồng nhất suốt video).
    """
    face_ratio = float((np.abs(eye).sum(axis=1) > 0).mean())
    if face_ratio < MIN_FACE_RATIO:
        return False, "no_face"
    if label == LABEL_MAP["yawning"]:
        if float(eye[:, MAR_IDX].max()) < MAR_YAWN_MIN:
            return False, "yawn_low_mar"
    return True, "ok"


# ---------------------------------------------------------------------------
# Dry-run: chỉ parse tên + đếm cửa sổ (không GPU, không MediaPipe)
# ---------------------------------------------------------------------------
def dry_run(items):
    print(f"\n{'='*64}\nDRY-RUN: đếm cửa sổ {WINDOW} khung / stride {STRIDE}\n{'='*64}")
    total_win = 0
    per_class = Counter()
    win_counts = []
    t0 = time.time()
    for video_id, path, label, subject_id, look in items:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        k = 0 if n < WINDOW else 1 + (n - WINDOW) // STRIDE
        total_win += k
        per_class[label] += k
        win_counts.append(k)
        if k == 0:
            print(f"  ! {video_id}: chỉ {n} khung (< {WINDOW}) -> 0 cửa sổ")
    print(f"\nTổng cửa sổ (trước lọc MAR): {total_win}")
    for c in range(3):
        print(f"  {CLASS_NAMES[c]:8s}: {per_class.get(c,0)}")
    if win_counts:
        print(f"  cửa sổ/video: min={min(win_counts)} max={max(win_counts)} "
              f"trung bình={np.mean(win_counts):.1f}")
    print(f"\nƯớc tính sau lọc MAR (giả định giữ ~30% chunk Yawning): "
          f"~{per_class.get(0,0)+per_class.get(1,0)+int(per_class.get(2,0)*0.3)}")
    print(f"Dry-run xong trong {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# Xử lý chính
# ---------------------------------------------------------------------------
def process_all(items, out_root, model, device, face_cascade):
    os.makedirs(out_root, exist_ok=True)
    full_out  = os.path.join(out_root, "yawndd_all_video_features_60.pkl")
    face_out  = os.path.join(out_root, "yawndd_all_face_deep_features_60.pkl")
    eye_out   = os.path.join(out_root, "yawndd_all_eye_features.pkl")
    lab_out   = os.path.join(out_root, "yawndd_all_labels.pkl")
    id_out    = os.path.join(out_root, "yawndd_all_chunk_ids.pkl")
    grp_out   = os.path.join(out_root, "yawndd_all_groups.pkl")

    t_start = time.time()
    chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids, chunk_grp = [], [], [], [], [], []
    part_idx = 0
    tmp_files = {k: [] for k in ("full", "face", "eye", "lab", "ids", "grp")}

    stats = Counter()
    work_queue = queue.Queue(maxsize=PREFETCH)

    def producer():
        # MediaPipe không thread-safe -> instance riêng trong producer thread
        local_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5)
        for v_i, (video_id, path, label, subject_id, look) in enumerate(items):
            n_kept_this = 0
            try:
                for w_idx, frames in iter_windows(path):
                    prep = extract_from_frames(frames, local_mesh, face_cascade)
                    if prep is None:
                        stats["prep_none"] += 1
                        continue
                    full_list, face_list, eye = prep
                    keep, reason = keep_chunk(label, eye)
                    if not keep:
                        stats[f"drop_{reason}"] += 1
                        stats[f"drop_{reason}_cls{label}"] += 1
                        continue
                    chunk_id = f"{video_id}#w{w_idx}"
                    work_queue.put((chunk_id, label, video_id, subject_id, prep))
                    n_kept_this += 1
            except Exception as exc:
                print(f"  ! lỗi đọc {video_id}: {exc}", file=sys.stderr)
                stats["video_error"] += 1
            if n_kept_this == 0:
                stats["video_no_chunk"] += 1
            if (v_i + 1) % 10 == 0:
                el = time.time() - t_start
                print(f"  [producer] {v_i+1}/{len(items)} video, "
                      f"{el/60:.1f} phút, {stats['kept']} chunk giữ", flush=True)
        work_queue.put(None)   # sentinel báo hết

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    def flush_chunk():
        nonlocal chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids, chunk_grp, part_idx
        if not chunk_full:
            return
        tag = f"all_{part_idx}"
        for key, data in [("full", chunk_full), ("face", chunk_face), ("eye", chunk_eye),
                          ("lab", chunk_lab), ("ids", chunk_ids), ("grp", chunk_grp)]:
            tmp = os.path.join(out_root, f"_part_{tag}_{key}.pkl")
            with open(tmp, "wb") as f:
                pickle.dump(data, f)
            tmp_files[key].append(tmp)
        chunk_full, chunk_face, chunk_eye, chunk_lab, chunk_ids, chunk_grp = [], [], [], [], [], []
        part_idx += 1
        print(f"  [flush] đã lưu part {part_idx-1} ({stats['kept']} chunk tổng)", flush=True)

    while True:
        item = work_queue.get()
        if item is None:
            break
        chunk_id, label, video_id, subject_id, prep = item
        full_list, face_list, eye = prep
        full_nd, face_nd = gpu_infer(model, device, full_list, face_list)
        chunk_full.append(full_nd)
        chunk_face.append(face_nd)
        chunk_eye.append(eye.astype(np.float32))
        chunk_lab.append(label)
        chunk_ids.append(chunk_id)
        chunk_grp.append((video_id, subject_id))
        stats["kept"] += 1
        stats[f"kept_cls{label}"] += 1
        if len(chunk_full) >= CHUNK:
            flush_chunk()
            gc.collect()
    flush_chunk()
    prod_thread.join()

    # ---- Ghép part thành file cuối (atomic: ghi .tmp -> os.replace -> mới xóa part) ----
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
        os.replace(tmp_path, out_path)   # atomic
        for p in parts:
            os.remove(p)
        return len(merged)

    n_full = merge_parts(tmp_files["full"], full_out)
    merge_parts(tmp_files["face"], face_out)
    merge_parts(tmp_files["eye"], eye_out)
    merge_parts(tmp_files["lab"], lab_out)
    merge_parts(tmp_files["ids"], id_out)
    merge_parts(tmp_files["grp"], grp_out)

    # ---- Báo cáo ----
    dt = time.time() - t_start
    print(f"\n{'='*64}\nBÁO CÁO TRÍCH XUẤT YawDD\n{'='*64}")
    print(f"Tổng chunk GIỮ LẠI: {n_full}")
    for c in range(3):
        print(f"  {CLASS_NAMES[c]:8s}: {stats.get(f'kept_cls{c}', 0)}")
    print(f"\nChunk bị loại:")
    print(f"  Yawning không đạt MAR >= {MAR_YAWN_MIN}: {stats.get('drop_yawn_low_mar', 0)}")
    print(f"  Mất mặt (face ratio < {MIN_FACE_RATIO}): {stats.get('drop_no_face', 0)}")
    for c in range(3):
        nf = stats.get(f'drop_no_face_cls{c}', 0)
        if nf:
            print(f"      trong đó {CLASS_NAMES[c]}: {nf}")
    n_yawn_total = stats.get('kept_cls2', 0) + stats.get('drop_yawn_low_mar', 0)
    if n_yawn_total:
        print(f"  -> tỉ lệ chunk Yawning bị loại: "
              f"{stats.get('drop_yawn_low_mar',0)/n_yawn_total*100:.1f}%")
    print(f"  Video lỗi đọc: {stats.get('video_error', 0)}")
    print(f"  Video không sinh được chunk nào: {stats.get('video_no_chunk', 0)}")
    print(f"\nThời gian: {dt/60:.1f} phút ({n_full/max(dt,0.001):.2f} chunk/s)")
    print(f"Đã lưu vào: {out_root}")
    return n_full


def main():
    parser = argparse.ArgumentParser(description="YawDD triple-feature extractor (3 lớp)")
    parser.add_argument("--source", default="../dataset_yawndd/archive",
                        help="thư mục archive của YawDD (chứa Mirror/ và Dash/)")
    parser.add_argument("--output", default="../yawndd_features")
    parser.add_argument("--limit", type=int, default=None, help="chỉ xử lý N video đầu")
    parser.add_argument("--dry-run", action="store_true",
                        help="chỉ parse tên file + đếm cửa sổ, không chạy GPU")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    global USE_AMP
    if args.no_amp:
        USE_AMP = False

    items = collect_items(args.source, limit=args.limit)
    if not items:
        print("Không tìm thấy video nào. Kiểm tra --source.", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        dry_run(items)
        return

    device = select_device()
    print(f"\nDevice: {device} | AMP: {'ON' if USE_AMP else 'OFF'} | "
          f"Window: {WINDOW} khung ({WINDOW/30:.0f}s) | Stride: {STRIDE} khung "
          f"({STRIDE/30:.0f}s) | NumFrames: {NUM_FRAMES}")
    print(f"Lọc: MAR_YAWN_MIN={MAR_YAWN_MIN}, MIN_FACE_RATIO={MIN_FACE_RATIO}")

    model = build_model(device)
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    process_all(items, args.output, model, device, face_cascade)


if __name__ == "__main__":
    main()
