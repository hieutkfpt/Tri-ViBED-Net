# -*- coding: utf-8 -*-
"""Tạo train/val/test STRATIFIED 70/15/15 cho YawDD (3 lớp Normal/Talking/Yawning).

KHÁC UTA & DAiSEE: YawDD không có split gốc -> nguồn chỉ là MỘT khối
`yawndd_all_*.pkl`, nên index toàn cục chính là index mảng (không cần
offset/split_local như 2 script trước).

⚠️ ANTI-MISALIGNMENT (bài học từ bug đã làm hỏng pipeline UTA): build feature
theo ĐÚNG thứ tự của mảng `ids` được chọn, KHÔNG gom theo nhóm rồi
concatenate — vì split có xáo trộn thứ tự, feature[i] BẮT BUỘC phải khớp
label[i] theo cùng index. Cuối script có bước VERIFY bắt buộc.

CHIA THEO NHÓM (mặc định --group-by video):
  stride 2s làm 2 chunk liền kề trùng 50% số khung. Nếu random ở mức chunk thì
  cùng một đoạn pixel nằm cả ở train lẫn test -> rò rỉ nặng hơn cả rò rỉ danh
  tính. Nhóm theo video: mọi chunk của một video đi cùng một split.
  Vì mỗi video YawDD chỉ có MỘT nhãn, ta chia STRATIFIED ở mức VIDEO rồi
  ánh xạ chunk -> giữ nguyên tinh thần stratified như UTA/DAiSEE.

  --group-by subject : chặt hơn nữa, một người chỉ ở một split (dùng
                       StratifiedGroupKFold vì 1 subject có nhiều nhãn).
  --group-by chunk   : random thuần ở mức chunk (giống UTA/DAiSEE, LỎNG nhất).

Output: ../yawndd_features/yawndd_{train,val,test}_*_strat.pkl
"""
import os
import gc
import pickle
import argparse
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

CLASS_NAMES = ["Normal", "Talking", "Yawning"]
FEAT_KEYS = ["video_features_60", "face_deep_features_60", "eye_features"]


def load(feat_dir, name):
    with open(os.path.join(feat_dir, f"yawndd_all_{name}.pkl"), "rb") as f:
        return pickle.load(f)


def split_by_video(labels, groups, seed):
    """Mỗi video có đúng 1 nhãn -> chia stratified ở mức video rồi ánh xạ chunk."""
    vid_label = {}
    for i, (vid, _sid) in enumerate(groups):
        vid_label[vid] = labels[i]
    vids = np.array(sorted(vid_label))
    y_vid = np.array([vid_label[v] for v in vids])

    v_train, v_tmp = train_test_split(
        vids, test_size=0.30, stratify=y_vid, random_state=seed)
    y_tmp = np.array([vid_label[v] for v in v_tmp])
    v_val, v_test = train_test_split(
        v_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    member = {}
    for v in v_train: member[v] = "train"
    for v in v_val:   member[v] = "val"
    for v in v_test:  member[v] = "test"

    out = {"train": [], "val": [], "test": []}
    for i, (vid, _sid) in enumerate(groups):
        out[member[vid]].append(i)
    print(f"  Video: train={len(v_train)}, val={len(v_val)}, test={len(v_test)}")
    return {k: np.array(v) for k, v in out.items()}


def split_by_subject(labels, groups, seed):
    """Một subject có nhiều nhãn -> StratifiedGroupKFold để vừa nhóm vừa cân lớp."""
    subj = np.array([sid for _vid, sid in groups])
    y = np.asarray(labels)
    idx = np.arange(len(y))

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf.split(idx, y, groups=subj))
    # 10 fold: 7 train / 1.5 val / 1.5 test -> lấy fold 0,1 làm holdout rồi chia đôi
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    used = set(test_idx.tolist()) | set(val_idx.tolist())
    train_idx = np.array([i for i in idx if i not in used])
    print(f"  Subject: train={len(set(subj[train_idx]))}, "
          f"val={len(set(subj[val_idx]))}, test={len(set(subj[test_idx]))}")
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def split_by_chunk(labels, groups, seed):
    """Random thuần ở mức chunk — giống UTA/DAiSEE. LỎNG: chunk trùng khung nằm 2 phía."""
    y = np.asarray(labels)
    idx = np.arange(len(y))
    i_train, i_tmp, y_train, y_tmp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=seed)
    rel_val, rel_test, _, _ = train_test_split(
        np.arange(len(i_tmp)), y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return {"train": i_train, "val": i_tmp[rel_val], "test": i_tmp[rel_test]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="../yawndd_features")
    ap.add_argument("--group-by", choices=["video", "subject", "chunk"], default="video")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    FEAT_DIR = args.feat_dir
    labels = np.asarray(load(FEAT_DIR, "labels"))
    ids = load(FEAT_DIR, "chunk_ids")
    groups = load(FEAT_DIR, "groups")
    N = len(labels)
    assert len(ids) == N and len(groups) == N, "labels/ids/groups lệch số lượng!"

    print(f"Tổng chunk: {N}")
    print("Phân bố lớp: " + ", ".join(
        f"{CLASS_NAMES[c]}={int((labels == c).sum())}" for c in range(3)))
    print(f"Số video: {len(set(v for v, _ in groups))}, "
          f"số subject: {len(set(s for _, s in groups))}")
    print(f"\nChia theo nhóm: --group-by {args.group_by}")

    splitter = {"video": split_by_video, "subject": split_by_subject,
                "chunk": split_by_chunk}[args.group_by]
    parts = splitter(labels, groups, args.seed)

    for name in ("train", "val", "test"):
        ii = parts[name]
        cnt = np.bincount(labels[ii], minlength=3)
        print(f"  {name:5s}: {len(ii):5d} chunk ({len(ii)/N*100:4.1f}%)  dist={cnt.tolist()}")

    # --- Kiểm tra không rò rỉ video/subject giữa các split ---
    if args.group_by in ("video", "subject"):
        key = 0 if args.group_by == "video" else 1
        sets = {n: set(groups[i][key] for i in parts[n]) for n in parts}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            inter = sets[a] & sets[b]
            status = "OK" if not inter else f"RÒ RỈ {len(inter)}: {sorted(inter)[:5]}"
            print(f"  giao {a}∩{b}: {status}")

    # ---------- Lưu labels / ids / groups theo ĐÚNG thứ tự index ----------
    for name in ("train", "val", "test"):
        ii = parts[name]
        with open(f"{FEAT_DIR}/yawndd_{name}_labels_strat.pkl", "wb") as f:
            pickle.dump(np.array([labels[i] for i in ii]), f)
        with open(f"{FEAT_DIR}/yawndd_{name}_chunk_ids_strat.pkl", "wb") as f:
            pickle.dump([ids[i] for i in ii], f)
        with open(f"{FEAT_DIR}/yawndd_{name}_groups_strat.pkl", "wb") as f:
            pickle.dump([groups[i] for i in ii], f)
    print("\nĐã lưu labels/chunk_ids/groups.")

    # ---------- Features: build theo ĐÚNG thứ tự ii (anti-misalignment) ----------
    for feat_key in FEAT_KEYS:
        raw = load(FEAT_DIR, feat_key)
        for name in ("train", "val", "test"):
            ii = parts[name]
            arr = np.stack([np.asarray(raw[i], dtype=np.float32) for i in ii])
            out = f"{FEAT_DIR}/yawndd_{name}_{feat_key}_strat.pkl"
            with open(out, "wb") as f:
                pickle.dump(arr, f)
            print(f"Saved {out} shape={arr.shape} dtype={arr.dtype}")
            del arr
            gc.collect()
        del raw
        gc.collect()

    # ---------- VERIFY ALIGNMENT (bắt buộc — bug này từng làm hỏng pipeline UTA) ----------
    print(f"\n{'='*64}\nVERIFY ALIGNMENT\n{'='*64}")
    raw_eye = load(FEAT_DIR, "eye_features")
    rng = np.random.default_rng(0)
    all_ok = True
    for name in ("train", "val", "test"):
        ii = parts[name]
        with open(f"{FEAT_DIR}/yawndd_{name}_eye_features_strat.pkl", "rb") as f:
            strat = pickle.load(f)
        with open(f"{FEAT_DIR}/yawndd_{name}_labels_strat.pkl", "rb") as f:
            slab = pickle.load(f)
        with open(f"{FEAT_DIR}/yawndd_{name}_chunk_ids_strat.pkl", "rb") as f:
            sids = pickle.load(f)
        pick = rng.choice(len(ii), size=min(8, len(ii)), replace=False)
        max_diff = 0.0
        for k in pick:
            g = ii[k]
            max_diff = max(max_diff, float(np.abs(
                np.asarray(strat[k], dtype=np.float32) -
                np.asarray(raw_eye[g], dtype=np.float32)).max()))
            assert sids[k] == ids[g], f"chunk_id lệch ở {name}[{k}]"
            assert int(slab[k]) == int(labels[g]), f"label lệch ở {name}[{k}]"
        ok = max_diff == 0.0
        all_ok &= ok
        print(f"  {name:5s}: max_diff={max_diff:.5f}  id/label khớp  -> "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"\n{'=== ALIGNMENT PASS ===' if all_ok else '!!! ALIGNMENT FAIL !!!'}")

    # ---------- Sanity: feature có phân biệt được nhãn không? ----------
    print(f"\n{'='*64}\nSANITY CHECK: logistic regression trên eye thô (5-fold CV)\n{'='*64}")
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        X = np.asarray(raw_eye, dtype=np.float32).reshape(len(raw_eye), -1)
        maj = np.bincount(labels).max() / len(labels)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, multi_class="auto"))
        sc = cross_val_score(clf, X, labels, cv=5, n_jobs=1)
        print(f"  CV accuracy = {sc.mean():.4f} (±{sc.std():.4f})")
        print(f"  majority baseline = {maj:.4f}")
        print("  -> " + ("CÓ TÍN HIỆU, train được" if sc.mean() > maj + 0.05
                         else "NGHI NGỜ: gần baseline, ĐIỀU TRA trước khi train"))
    except Exception as exc:
        print(f"  (bỏ qua sanity check: {exc})")

    print("\n=== DONE: YawDD stratified split đã tạo xong ===")


if __name__ == "__main__":
    main()
