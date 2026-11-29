# -*- coding: utf-8 -*-
"""
_create_daisee_subject_split.py
================================
Chia DAiSEE 70/15/15 **THEO SUBJECT** (không người nào nằm ở 2 split).

Gộp 3 split gốc rồi chia lại 70/15/15 bằng `StratifiedGroupKFold` (groups=subject, y=nhãn):
không người nào nằm ở hai split, và lớp hiếm được chia đều hơn split gốc (test gốc chỉ có
4 clip lớp 0, nên macro-F1 trên đó không có ý nghĩa).

ĐẦU RA CHỈ LÀ **INDEX**, không chép đặc trưng: mọi thứ tra cứu qua một nguồn duy nhất
(`meta.pkl` của daisee_frames).

Script cũng gom **đặc trưng sinh lý 8 chiều** từ 3 split cũ, sắp lại theo ĐÚNG thứ tự
`clip_ids` của daisee_frames -> `daisee_eye_all.pkl` (7919, 60, 8), để luồng physio dùng chung
hệ index với khung hình.

Chạy (từ daisee_workspace/):
    python _create_daisee_subject_split.py
"""
import os
import pickle
import argparse
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

CLASS_NAMES = ["Very Low", "Low", "High", "Very High"]
NUM_CLASSES = 4
OLD_SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="../daisee_frames")
    ap.add_argument("--feat-dir", default="../daisee_features_cleaned")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(os.path.join(args.frames_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    clip_ids = list(meta["clip_ids"])
    labels = np.asarray(meta["labels"])
    subjects = np.asarray(meta["subjects"])
    N = len(clip_ids)

    print(f"Tổng clip: {N}")
    print(f"  phân bố lớp: {np.bincount(labels, minlength=NUM_CLASSES).tolist()}")
    print(f"  số subject : {len(set(subjects))}")

    # ---------- 1. Chia 70/15/15 theo SUBJECT ----------
    idx = np.arange(N)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    folds = [te for _tr, te in sgkf.split(idx, labels, groups=subjects)]
    # 7 fold ~ 14.3% mỗi fold: 5 fold train (~71%), 1 val (~14%), 1 test (~14%)
    test_idx = np.sort(folds[0])
    val_idx = np.sort(folds[1])
    train_idx = np.sort(np.concatenate(folds[2:]))

    parts = {"train": train_idx, "val": val_idx, "test": test_idx}
    for name, ii in parts.items():
        cnt = np.bincount(labels[ii], minlength=NUM_CLASSES)
        print(f"  {name:5s}: {len(ii):5d} clip ({len(ii)/N*100:4.1f}%)  "
              f"{len(set(subjects[ii])):3d} subject  dist={cnt.tolist()}")

    # ---------- 2. KIỂM TRA BẮT BUỘC: subject-disjoint ----------
    print("\nKiểm tra subject-disjoint (bản cũ FAIL bước này với 98 subject chung):")
    ok = True
    sets = {n: set(subjects[ii]) for n, ii in parts.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        inter = sets[a] & sets[b]
        ok &= not inter
        print(f"  giao {a}∩{b}: {len(inter)} "
              f"{'OK' if not inter else 'RÒ RỈ ' + str(sorted(inter)[:5])}")
    if not ok:
        raise SystemExit("!!! SUBJECT BỊ RÒ RỈ — dừng, không ghi file.")
    # mọi clip phải thuộc đúng 1 split
    allc = np.concatenate([parts[n] for n in parts])
    assert len(allc) == N and len(set(allc.tolist())) == N, "Index trùng hoặc thiếu!"
    print("  mỗi clip thuộc đúng 1 split: OK")

    # ---------- 3. Gom eye features 8 chiều theo ĐÚNG thứ tự clip_ids ----------
    print("\nGom đặc trưng sinh lý 8 chiều từ 3 split cũ...")
    eye_by_id = {}
    for sp in OLD_SPLITS:
        with open(f"{args.feat_dir}/daisee_{sp}_clip_ids.pkl", "rb") as f:
            ids = pickle.load(f)
        with open(f"{args.feat_dir}/daisee_{sp}_eye_features.pkl", "rb") as f:
            eye = pickle.load(f)
        for cid, e in zip(ids, eye):
            cid = str(cid)
            if cid.endswith("_aug1"):
                continue          # bỏ bản augment: fine-tune sẽ augment on-the-fly
            eye_by_id[cid] = np.asarray(e, dtype=np.float32)
    print(f"  có eye features cho {len(eye_by_id)} clip gốc")

    missing = [c for c in clip_ids if c not in eye_by_id]
    if missing:
        print(f"  ⚠️ {len(missing)} clip thiếu eye features -> điền 0 "
              f"(vd: {missing[:3]})")
    dim = next(iter(eye_by_id.values())).shape
    eye_all = np.zeros((N,) + dim, dtype=np.float32)
    for i, cid in enumerate(clip_ids):
        if cid in eye_by_id:
            eye_all[i] = eye_by_id[cid]

    out_eye = os.path.join(args.frames_dir, "daisee_eye_all.pkl")
    tmp = out_eye + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(eye_all, f)
    os.replace(tmp, out_eye)      # atomic
    print(f"  Saved {out_eye} shape={eye_all.shape} dtype={eye_all.dtype}")

    # ---------- 4. VERIFY: eye_all[i] đúng là của clip_ids[i] ----------
    rng = np.random.default_rng(0)
    pick = rng.choice([i for i in range(N) if clip_ids[i] in eye_by_id], 8, replace=False)
    max_diff = max(float(np.abs(eye_all[i] - eye_by_id[clip_ids[i]]).max()) for i in pick)
    print(f"\nVERIFY ALIGNMENT eye_all ↔ clip_ids: max_diff={max_diff:.6f} "
          f"-> {'PASS' if max_diff == 0.0 else 'FAIL'}")
    if max_diff != 0.0:
        raise SystemExit("!!! ALIGNMENT FAIL")

    # ---------- 5. Lưu split (chỉ index) ----------
    split_obj = {"train": train_idx, "val": val_idx, "test": test_idx,
                 "clip_ids": clip_ids, "labels": labels, "subjects": subjects,
                 "seed": args.seed, "n_classes": NUM_CLASSES}
    out = os.path.join(args.frames_dir, "subject_split.pkl")
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(split_obj, f)
    os.replace(tmp, out)
    print(f"Saved {out}")

    # ---------- 6. Sanity: LogReg trên stats-80 với split MỚI ----------
    print(f"\n{'='*66}\nSANITY: LogReg stats-80 trên split subject-disjoint MỚI\n{'='*66}")
    try:
        import sys
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        from physio_features import batch_temporal_stats
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import accuracy_score, f1_score

        S = batch_temporal_stats(eye_all)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(S[train_idx], labels[train_idx])
        p = clf.predict(S[test_idx])
        acc = accuracy_score(labels[test_idx], p)
        base = np.bincount(labels[test_idx], minlength=NUM_CLASSES).max() / len(test_idx)
        print(f"  acc={acc:.4f}  macroF1={f1_score(labels[test_idx], p, average='macro'):.4f}"
              f"  (baseline {base:.4f})")
        print(f"  mốc so sánh: 0.5311 trên split gốc subject-disjoint")
    except Exception as exc:
        print(f"  (bỏ qua sanity check: {exc})")

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
