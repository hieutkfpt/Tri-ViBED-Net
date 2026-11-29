# -*- coding: utf-8 -*-
"""
uta_build.py — DỰNG LẠI dữ liệu UTA-RLDD từ dataset_uta GỐC.

Không chép file nào. Mỗi đoạn gốc là MỘT dòng manifest có mã người, nhãn gốc L0
(nhãn video) và nhãn sau luật L1. Đặc trưng trích MỘT lần, lưu theo sample_id.

Các bước (chạy tuần tự; rules và features có thể chạy SONG SONG ở 2 cửa sổ):
    python uta_build.py manifest            # liệt kê đoạn gốc -> uta_v2/manifest.csv
    python uta_build.py rules --workers 6   # luật làm sạch (CPU, MediaPipe toàn bộ khung)
    python uta_build.py features            # EfficientNetV2-L + 8 chiều (GPU), resume được
    python uta_build.py merge               # ghép -> uta_v2/index.csv (L0, L1, mã người...)
    python uta_build.py verify              # kiểm tra căn chỉnh + báo cáo lỗi ghi đè cũ
Thêm --smoke để chạy trên 6 đoạn đầu vào thư mục uta_v2_smoke/.

Định nghĩa đặc trưng và luật giữ NGUYÊN: dùng chính các hàm prepare_video / gpu_infer /
build_model (uta_workspace/optimized_uta_feature_extractor.py) và analyze_chunk / decide_label
(clean_uta_labels.py). Khác biệt duy nhất: mỗi video dùng một FaceMesh mới (trước đây dùng
chung cho cả split, nên trạng thái tracking bị mang từ video trước sang) -> tất định, resume được.
"""
import os
import re
import sys
import csv
import json
import time
import queue
import argparse
import threading
import importlib.util

import numpy as np

from rv2_common import Run, REPO, set_seed

SRC_ROOT = os.path.join(REPO, "dataset_uta")
OLD_CLEAN_ROOT = os.path.join(REPO, "dataset_uta_cleaned")
EXTRACTOR_PATH = os.path.join(REPO, "uta_workspace", "optimized_uta_feature_extractor.py")
CLEAN_PATH = os.path.join(REPO, "clean_uta_labels.py")
NAME_RE = re.compile(r"^sub_(\d+)_chunk_(\d+)\.(mp4|avi|mov|mkv|webm)$", re.IGNORECASE)
SPLITS = ["Train", "Validation"]


def out_dir(smoke):
    return os.path.join(REPO, "uta_v2_smoke" if smoke else "uta_v2")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. manifest
# ---------------------------------------------------------------------------
def build_manifest(od, smoke):
    rows = []
    for split in SPLITS:
        for cls in ("0", "1", "2"):
            d = os.path.join(SRC_ROOT, split, cls)
            if not os.path.isdir(d):
                raise SystemExit(f"Thiếu thư mục {d}")
            for fn in os.listdir(d):
                m = NAME_RE.match(fn)
                if not m:
                    if fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                        raise SystemExit(f"Tên file không đúng mẫu sub_XX_chunk_N: {d}\\{fn}")
                    continue
                rows.append({"split_orig": split, "L0": int(cls), "subject": int(m.group(1)),
                             "chunk": int(m.group(2)),
                             "rel_path": os.path.join("dataset_uta", split, cls, fn),
                             "bytes": os.path.getsize(os.path.join(d, fn))})
    rows.sort(key=lambda r: (SPLITS.index(r["split_orig"]), r["subject"], r["L0"], r["chunk"]))
    if smoke:
        rows = rows[:3] + [r for r in rows if r["split_orig"] == "Validation"][:3]
    for i, r in enumerate(rows):
        r["sample_id"] = i
    os.makedirs(od, exist_ok=True)
    keys = ["sample_id", "split_orig", "subject", "L0", "chunk", "rel_path", "bytes"]
    with open(os.path.join(od, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    subj = {}
    for r in rows:
        subj.setdefault(r["split_orig"], set()).add(r["subject"])
    print(f"manifest: {len(rows)} đoạn | " + " | ".join(
        f"{s}: {len(v)} người ({min(v)}-{max(v)})" for s, v in subj.items()))
    print("phân bố L0:", np.bincount([r["L0"] for r in rows], minlength=3).tolist())
    return rows


def read_manifest(od):
    with open(os.path.join(od, "manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("sample_id", "subject", "L0", "chunk", "bytes"):
            r[k] = int(r[k])
    return rows


# ---------------------------------------------------------------------------
# 2. rules (CPU, đa tiến trình)
# ---------------------------------------------------------------------------
_CLEAN = None


def _rule_worker(args):
    global _CLEAN
    sid, path, L0 = args
    if _CLEAN is None:
        _CLEAN = _load(CLEAN_PATH, "clean_uta_labels")
    try:
        mtr = _CLEAN.analyze_chunk(path)
    except Exception as e:                    # giống bản gốc: lỗi -> giữ nhãn
        print(f"  ! lỗi {path}: {e}", flush=True)
        mtr = None
    if mtr is None:
        return {"sample_id": sid, "face_frames": 0, "perclos": "", "max_mar": "",
                "mean_mar": "", "pitch_var": "", "L1": L0}
    ear, mar, pitch = (np.asarray(mtr["ear_list"]), np.asarray(mtr["mar_list"]),
                       np.asarray(mtr["pitch_list"]))
    return {"sample_id": sid, "face_frames": int(mtr["frames_processed"]),
            "perclos": float(np.mean(ear < _CLEAN.EAR_THRESHOLD)),
            "max_mar": float(np.max(mar)), "mean_mar": float(np.mean(mar)),
            "pitch_var": float(np.var(pitch)), "L1": int(_CLEAN.decide_label(L0, mtr))}


def run_rules(od, workers):
    import multiprocessing as mp
    rows = read_manifest(od)
    out = os.path.join(od, "rules.csv")
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {int(r["sample_id"]) for r in csv.DictReader(f)}
    todo = [(r["sample_id"], os.path.join(REPO, r["rel_path"]), r["L0"])
            for r in rows if r["sample_id"] not in done]
    print(f"rules: {len(done)} đã có, còn {len(todo)} đoạn, {workers} tiến trình", flush=True)
    keys = ["sample_id", "face_frames", "perclos", "max_mar", "mean_mar", "pitch_var", "L1"]
    new_file = not os.path.exists(out)
    t0 = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f, mp.Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=keys)
        if new_file:
            w.writeheader()
        for k, res in enumerate(pool.imap_unordered(_rule_worker, todo, chunksize=4)):
            w.writerow(res)
            if (k + 1) % 50 == 0:
                f.flush()
                el = time.time() - t0
                print(f"  rules {k + 1}/{len(todo)}  {el / 60:.1f} phút, còn ~"
                      f"{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} phút", flush=True)
    with open(os.path.join(od, "rules.done"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("rules: xong", flush=True)


# ---------------------------------------------------------------------------
# 3. features (GPU) — resume theo mảng done
# ---------------------------------------------------------------------------
def run_features(od):
    import cv2
    import torch
    import mediapipe as mp
    from numpy.lib.format import open_memmap

    E = _load(EXTRACTOR_PATH, "optimized_uta_feature_extractor")
    rows = read_manifest(od)
    N = len(rows)
    T, DIM = E.NUM_FRAMES, 1280

    def mm(name, shape, dtype):
        p = os.path.join(od, name)
        if os.path.exists(p):
            a = np.load(p, mmap_mode="r+")
            assert a.shape == shape, f"{name}: {a.shape} != {shape}"
            return a
        return open_memmap(p, mode="w+", dtype=dtype, shape=shape)

    full = mm("full.npy", (N, T, DIM), np.float16)
    face = mm("face.npy", (N, T, DIM), np.float16)
    eye = mm("eye.npy", (N, T, 8), np.float32)
    status = mm("status.npy", (N,), np.int8)          # 0 chưa, 1 xong, -1 không đọc được
    todo = [r for r in rows if status[r["sample_id"]] == 0]
    print(f"features: N={N}, còn {len(todo)} đoạn", flush=True)
    if not todo:
        return

    device = E.select_device()
    print(f"Device: {device} | AMP: {E.USE_AMP}", flush=True)
    model = E.build_model(device)
    cascade = cv2.CascadeClassifier(E.FACE_CASCADE_PATH)
    q = queue.Queue(maxsize=E.PREFETCH)

    def producer():
        for r in todo:
            fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                 refine_landmarks=True,
                                                 min_detection_confidence=0.5)
            try:
                prep = E.prepare_video(os.path.join(REPO, r["rel_path"]), fm, cascade)
            except Exception as e:
                print(f"  ! lỗi đọc {r['rel_path']}: {e}", flush=True)
                prep = None
            fm.close()
            q.put((r["sample_id"], prep))
        q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    t0, k = time.time(), 0
    while True:
        item = q.get()
        if item is None:
            break
        sid, prep = item
        if prep is None:
            status[sid] = -1
        else:
            fl, fc, ey = prep
            f_nd, c_nd = E.gpu_infer(model, device, fl, fc)
            full[sid] = f_nd.astype(np.float16)
            face[sid] = c_nd.astype(np.float16)
            eye[sid] = ey
            status[sid] = 1
        k += 1
        if k % 100 == 0:
            for a in (full, face, eye, status):
                a.flush()
            el = time.time() - t0
            print(f"  features {k}/{len(todo)}  {k / el:.2f} đoạn/s, còn ~"
                  f"{(len(todo) - k) / (k / el) / 3600:.1f} giờ", flush=True)
    th.join()
    for a in (full, face, eye, status):
        a.flush()
    print(f"features: xong {k} đoạn trong {(time.time() - t0) / 3600:.2f} giờ", flush=True)


# ---------------------------------------------------------------------------
# 4. merge
# ---------------------------------------------------------------------------
def run_merge(od):
    rows = read_manifest(od)
    with open(os.path.join(od, "rules.csv"), encoding="utf-8") as f:
        rules = {int(r["sample_id"]): r for r in csv.DictReader(f)}
    status = np.load(os.path.join(od, "status.npy"))
    missing = [r["sample_id"] for r in rows if r["sample_id"] not in rules]
    if missing:
        raise SystemExit(f"rules.csv thiếu {len(missing)} đoạn — chạy lại 'rules'")
    if (status == 0).any():
        raise SystemExit(f"features còn {(status == 0).sum()} đoạn chưa trích — chạy lại 'features'")
    keys = ["sample_id", "split_orig", "subject", "chunk", "L0", "L1", "relabeled", "feat_ok",
            "face_frames", "perclos", "max_mar", "mean_mar", "pitch_var", "rel_path"]
    trans = {}
    with open(os.path.join(od, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            ru = rules[r["sample_id"]]
            L1 = int(ru["L1"])
            rec = {**{k: r[k] for k in ("sample_id", "split_orig", "subject", "chunk", "L0",
                                         "rel_path")},
                   "L1": L1, "relabeled": int(L1 != r["L0"]),
                   "feat_ok": int(status[r["sample_id"]] == 1),
                   **{k: ru[k] for k in ("face_frames", "perclos", "max_mar", "mean_mar",
                                         "pitch_var")}}
            w.writerow(rec)
            if L1 != r["L0"]:
                trans[f"{r['L0']}->{L1}"] = trans.get(f"{r['L0']}->{L1}", 0) + 1
    print(f"index.csv: {len(rows)} đoạn, feat_ok={int((status == 1).sum())}, "
          f"đổi nhãn={sum(trans.values())} {trans}")


def read_index(od):
    with open(os.path.join(od, "index.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {k: np.array([int(r[k]) for r in rows]) for k in
           ("sample_id", "subject", "chunk", "L0", "L1", "relabeled", "feat_ok")}
    out["split_orig"] = np.array([r["split_orig"] for r in rows])
    for k in ("perclos", "max_mar", "mean_mar", "pitch_var"):
        out[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    out["rel_path"] = [r["rel_path"] for r in rows]
    return out


# ---------------------------------------------------------------------------
# 5. verify
# ---------------------------------------------------------------------------
def run_verify(od, smoke, n_check=12):
    import cv2
    import mediapipe as mp
    E = _load(EXTRACTOR_PATH, "optimized_uta_feature_extractor")
    idx = read_index(od)
    N = len(idx["sample_id"])
    eye = np.load(os.path.join(od, "eye.npy"), mmap_mode="r")
    full = np.load(os.path.join(od, "full.npy"), mmap_mode="r")
    rep = {"N": N, "feat_ok": int(idx["feat_ok"].sum())}
    assert np.array_equal(idx["sample_id"], np.arange(N)), "sample_id không liên tục"
    keys = list(zip(idx["split_orig"], idx["subject"], idx["L0"], idx["chunk"]))
    assert len(set(keys)) == N, "trùng (split, người, lớp, chunk)"
    tr_s = set(idx["subject"][idx["split_orig"] == "Train"])
    va_s = set(idx["subject"][idx["split_orig"] == "Validation"])
    rep["subjects_train"] = sorted(int(s) for s in tr_s)
    rep["subjects_val"] = sorted(int(s) for s in va_s)
    rep["train_val_subject_overlap"] = sorted(int(s) for s in tr_s & va_s)
    ok = idx["feat_ok"] == 1
    rep["eye_face_detect_ratio_mean"] = float((np.abs(eye[ok]).sum(-1) > 0).mean()) if ok.any() else None
    rep["full_has_nan"] = bool(np.isnan(np.asarray(full[:min(N, 200)], dtype=np.float32)).any())
    # kiểm tra căn chỉnh: trích lại 8 chiều của vài đoạn ngẫu nhiên và so với eye.npy
    rng = np.random.default_rng(0)
    cascade = cv2.CascadeClassifier(E.FACE_CASCADE_PATH)
    chk = []
    for sid in rng.choice(np.where(ok)[0], size=min(n_check, int(ok.sum())), replace=False):
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                             refine_landmarks=True, min_detection_confidence=0.5)
        prep = E.prepare_video(os.path.join(REPO, idx["rel_path"][sid]), fm, cascade)
        fm.close()
        diff = float(np.abs(prep[2] - eye[sid]).max())
        chk.append({"sample_id": int(sid), "max_abs_diff": diff})
    rep["realign_check"] = chk
    rep["realign_ok"] = all(c["max_abs_diff"] < 1e-3 for c in chk)
    rep["realign_gross_mismatch"] = any(c["max_abs_diff"] > 0.05 for c in chk)
    rep["L0_counts"] = np.bincount(idx["L0"], minlength=3).tolist()
    rep["L1_counts"] = np.bincount(idx["L1"], minlength=3).tolist()
    rep["relabeled"] = int(idx["relabeled"].sum())
    rep["relabeled_ratio"] = float(idx["relabeled"].mean())
    tr = {}
    for a, b in zip(idx["L0"], idx["L1"]):
        if a != b:
            tr[f"{a}->{b}"] = tr.get(f"{a}->{b}", 0) + 1
    rep["transitions"] = tr
    # đối chiếu với tập "đã làm sạch" cũ (lỗi ghi đè)
    if not smoke and os.path.isdir(OLD_CLEAN_ROOT):
        old = {}
        for split in SPLITS:
            n = 0
            for cls in ("0", "1", "2"):
                d = os.path.join(OLD_CLEAN_ROOT, split, cls)
                if os.path.isdir(d):
                    n += sum(1 for fn in os.listdir(d) if NAME_RE.match(fn))
            old[split] = n
        new = {s: int((idx["split_orig"] == s).sum()) for s in SPLITS}
        rep["old_cleaned_counts"] = old
        rep["original_counts"] = new
        rep["lost_by_overwrite"] = {s: new[s] - old[s] for s in SPLITS}
        # đoạn bị đổi lớp mà lớp đích đã có file trùng tên -> chắc chắn có một file bị mất
        names = {(s, su, l0, c) for s, su, l0, c in keys}
        coll = sum(1 for s, su, l0, c, l1 in zip(idx["split_orig"], idx["subject"], idx["L0"],
                                                   idx["chunk"], idx["L1"])
                   if l1 != l0 and (s, su, l1, c) in names)
        rep["relabels_colliding_with_existing_name"] = int(coll)
    with open(os.path.join(od, "verify.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if rep["realign_gross_mismatch"]:
        raise SystemExit("LỖI: đặc trưng lệch lớn khi trích lại (nghi lệch căn chỉnh) — dừng")
    if not rep["realign_ok"]:
        print("CẢNH BÁO: sai khác nhỏ khi trích lại (MediaPipe không tất định tuyệt đối) — vẫn tiếp tục")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["manifest", "rules", "features", "merge", "verify", "all"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    od = out_dir(args.smoke)
    set_seed(0)
    steps = ["manifest", "rules", "features", "merge", "verify"] if args.step == "all" else [args.step]
    with Run(f"uta_build_{args.step}" + ("_SMOKE" if args.smoke else ""), vars(args), __file__,
             extra_files=[EXTRACTOR_PATH, CLEAN_PATH]) as run:
        for st in steps:
            print(f"\n===== {st} =====", flush=True)
            if st == "manifest":
                rows = build_manifest(od, args.smoke)
                res = {"n": len(rows)}
            elif st == "rules":
                run_rules(od, args.workers)
                res = {}
            elif st == "features":
                run_features(od)
                res = {}
            elif st == "merge":
                run_merge(od)
                res = {}
            else:
                run_verify(od, args.smoke)
                with open(os.path.join(od, "verify.json"), encoding="utf-8") as f:
                    res = json.load(f)
        run.finish({"step": args.step, "out_dir": od, "result": res})


if __name__ == "__main__":
    main()
