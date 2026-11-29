# -*- coding: utf-8 -*-
"""
daisee_extract_frames.py
=========================
Tiền giải mã KHUNG HÌNH THÔ của DAiSEE để **fine-tune backbone end-to-end**.

VÌ SAO CẦN BƯỚC NÀY (chẩn đoán 2026-09-13, split gốc subject-disjoint, baseline 0.4927):
  eye stats-80 ................ 0.5311   <- tốt nhất
  eye stats + face deep ....... 0.4173   <- gộp luồng deep làm HỎNG
  face-crop deep (đóng băng) .. 0.3622
  full-frame deep (đóng băng) . 0.3076
  High(2) vs Very High(3), 90.1% tập test: không đặc trưng nào vượt baseline quá 2 điểm.

=> Đặc trưng EfficientNetV2-L **đóng băng, pretrain ImageNet** không mã hoá được mức độ
   chăm chú. Cách duy nhất còn lại để vượt 0.60 là HUẤN LUYỆN BACKBONE trên chính DAiSEE,
   nên phải có khung hình thô thay vì vector 1280 chiều đã trích sẵn.

THIẾT KẾ:
  - Chỉ 7919 clip GỐC (bỏ các dòng `_aug1`): augment sẽ làm ON-THE-FLY lúc train,
    linh hoạt hơn và không tốn đĩa.
  - Mỗi clip: 16 khung đều (thay vì 60) — đủ cho engagement và vừa VRAM 3.5GB.
  - Face-crop Haar rồi resize 224x224, lưu uint8.
  - Ghi vào np.memmap (7919, 16, 224, 224, 3) ~19.1 GB → DataLoader đọc theo index,
    KHÔNG nạp hết vào RAM.
  - Ghi thẳng vào memmap theo index nên **không cần chunked saving**; có file
    `_progress.json` để chạy tiếp nếu bị ngắt.

CHẠY (từ daisee_workspace/):
  python daisee_extract_frames.py --limit 20      # chạy thử
  python daisee_extract_frames.py                 # chạy full (~60 phút)

OUTPUT (vào --output, mặc định ../daisee_frames):
  frames.dat        memmap uint8 (N, 16, 224, 224, 3)
  meta.pkl          {'clip_ids', 'labels', 'subjects', 'shape', 'n_frames', 'size'}
  _progress.json    số clip đã ghi (để resume)
"""
import os
import sys
import csv
import json
import time
import pickle
import argparse

import numpy as np
import cv2

N_FRAMES = 16
SIZE = 224
SCALE_F = 0.3      # downscale cho Haar detect (giống các extractor trước)
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

SPLITS = ["Train", "Validation", "Test"]


def load_labels(label_csv):
    """{split}Labels.csv -> {ClipID(không .avi): Engagement}. Giống daisee_feature_extractor."""
    labs = {}
    with open(label_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = (row.get("ClipID") or "").strip()
            eng = row.get("Engagement")
            if cid and eng is not None and eng.strip() != "":
                labs[cid.replace(".avi", "")] = int(eng.strip())
    return labs


def collect_all(src_root):
    """
    Quét cả 3 split gốc -> list (clip_id, path, label, subject).
    Subject = 6 ký tự đầu ClipID (đã xác minh: 5000441001 -> 500044).
    Gộp hết vì sẽ chia lại subject-disjoint ở bước sau.
    """
    items = []
    for split in SPLITS:
        split_dir = os.path.join(src_root, "DataSet", split)
        label_csv = os.path.join(src_root, "Labels", f"{split}Labels.csv")
        if not os.path.isdir(split_dir) or not os.path.isfile(label_csv):
            print(f"  ! bỏ qua {split}: thiếu thư mục hoặc CSV", file=sys.stderr)
            continue
        labs = load_labels(label_csv)
        for subject in sorted(os.listdir(split_dir)):
            subj_dir = os.path.join(split_dir, subject)
            if not os.path.isdir(subj_dir):
                continue
            for vid in sorted(os.listdir(subj_dir)):
                vid_dir = os.path.join(subj_dir, vid)
                if not os.path.isdir(vid_dir):
                    continue
                for fname in sorted(os.listdir(vid_dir)):
                    if not fname.lower().endswith(".avi"):
                        continue
                    cid = os.path.splitext(fname)[0]
                    if cid not in labs:
                        continue
                    items.append((cid, os.path.join(vid_dir, fname),
                                  labs[cid], cid[:6]))
    return items


def read_clip_frames(path, face_cascade):
    """
    Đọc video -> (N_FRAMES, SIZE, SIZE, 3) uint8 RGB, face-crop Haar.
    Trả (arr, n_crop_ok) hoặc (None, 0) nếu không đọc được.
    Rút khung đều theo thời gian; nếu video ngắn hơn thì lặp khung cuối.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # một số .avi không báo đúng frame count -> đọc tuần tự
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if not frames:
            return None, 0
        idxs = np.linspace(0, len(frames) - 1, N_FRAMES, dtype=int)
        picked = [frames[i] for i in idxs]
    else:
        idxs = np.linspace(0, total - 1, N_FRAMES, dtype=int)
        picked = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if not ok:
                if picked:
                    fr = picked[-1]
                else:
                    cap.release()
                    return None, 0
            picked.append(fr)
        cap.release()

    out = np.zeros((N_FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
    n_ok = 0
    for k, frame in enumerate(picked):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        small = cv2.resize(gray, (max(int(w * SCALE_F), 1), max(int(h * SCALE_F), 1)))
        faces = face_cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5)
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            x, y = int(fx / SCALE_F), int(fy / SCALE_F)
            ww, hh = int(fw / SCALE_F), int(fh / SCALE_F)
            # nới biên 15% để không cắt mất trán/cằm (biểu cảm nằm ở đó)
            pad_w, pad_h = int(ww * 0.15), int(hh * 0.15)
            x0, y0 = max(x - pad_w, 0), max(y - pad_h, 0)
            x1, y1 = min(x + ww + pad_w, rgb.shape[1]), min(y + hh + pad_h, rgb.shape[0])
            crop = rgb[y0:y1, x0:x1]
            if crop.size > 0:
                n_ok += 1
            else:
                crop = rgb
        else:
            crop = rgb   # không thấy mặt -> dùng cả khung
        out[k] = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return out, n_ok


def main():
    ap = argparse.ArgumentParser(description="Tiền giải mã khung hình DAiSEE cho fine-tune")
    ap.add_argument("--source", default="../../DaiSEE/archive/DAiSEE",
                    help="⚠️ DaiSEE nằm SONG SONG ViBED-Net, không phải con")
    ap.add_argument("--output", default="../daisee_frames")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="chạy tiếp từ _progress.json")
    args = ap.parse_args()

    items = collect_all(args.source)
    print(f"Tìm thấy {len(items)} clip có nhãn")
    dist = np.bincount([l for _, _, l, _ in items], minlength=4)
    print(f"  phân bố nhãn: {dist.tolist()}")
    print(f"  số subject: {len(set(s for _, _, _, s in items))}")
    if args.limit:
        items = items[:args.limit]
        print(f"  [--limit] chỉ xử lý {len(items)} clip")

    os.makedirs(args.output, exist_ok=True)
    N = len(items)
    shape = (N, N_FRAMES, SIZE, SIZE, 3)
    dat_path = os.path.join(args.output, "frames.dat")
    prog_path = os.path.join(args.output, "_progress.json")

    start_at = 0
    if args.resume and os.path.exists(prog_path) and os.path.exists(dat_path):
        with open(prog_path) as f:
            start_at = int(json.load(f).get("done", 0))
        print(f"  [resume] tiếp tục từ clip {start_at}")

    gb = np.prod(shape) / 1e9
    print(f"\nMemmap: {shape} uint8 = {gb:.1f} GB -> {dat_path}")
    mm = np.memmap(dat_path, dtype=np.uint8, mode=("r+" if start_at else "w+"), shape=shape)

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    clip_ids, labels, subjects = [], [], []
    n_fail, n_crop_total = 0, 0
    t0 = time.time()
    for i, (cid, path, lbl, subj) in enumerate(items):
        clip_ids.append(cid)
        labels.append(lbl)
        subjects.append(subj)
        if i < start_at:
            continue
        arr, n_ok = read_clip_frames(path, face_cascade)
        if arr is None:
            n_fail += 1
            arr = np.zeros((N_FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
        n_crop_total += n_ok
        mm[i] = arr
        if (i + 1) % 200 == 0:
            mm.flush()
            with open(prog_path, "w") as f:
                json.dump({"done": i + 1}, f)
            el = time.time() - t0
            rate = (i + 1 - start_at) / max(el, 1e-6)
            eta = (N - i - 1) / max(rate, 1e-6) / 60
            print(f"  {i+1}/{N} clip | {el/60:.1f} phút | {rate:.2f} clip/s | "
                  f"còn ~{eta:.0f} phút | lỗi {n_fail}", flush=True)

    mm.flush()
    del mm

    meta = {"clip_ids": clip_ids, "labels": np.asarray(labels, dtype=np.int64),
            "subjects": subjects, "shape": shape,
            "n_frames": N_FRAMES, "size": SIZE}
    tmp = os.path.join(args.output, "meta.pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(meta, f)
    os.replace(tmp, os.path.join(args.output, "meta.pkl"))   # atomic
    with open(prog_path, "w") as f:
        json.dump({"done": N}, f)

    dt = time.time() - t0
    print(f"\n{'='*60}\nHOÀN TẤT\n{'='*60}")
    print(f"  {N} clip trong {dt/60:.1f} phút ({N/max(dt,1e-6):.2f} clip/s)")
    print(f"  clip lỗi đọc: {n_fail}")
    print(f"  tỉ lệ khung crop được mặt: {n_crop_total/max(N*N_FRAMES,1)*100:.1f}%")
    print(f"  memmap: {dat_path} ({gb:.1f} GB)")


if __name__ == "__main__":
    main()
