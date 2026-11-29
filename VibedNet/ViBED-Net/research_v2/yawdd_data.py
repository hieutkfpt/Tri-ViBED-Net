# -*- coding: utf-8 -*-
"""
yawdd_data.py — nạp YawDD từ khối yawndd_all_*.pkl và dựng các phép chia.

  orig    : đúng phép chia đã dùng trong bài (theo VIDEO, stratified 70/15/15, seed 42),
            dựng lại bằng chunk_id của các file *_strat.pkl  -> so sánh trực tiếp.
  subject : 5-fold StratifiedGroupKFold theo NGƯỜI (F1, M1, ...). Mỗi fold: test = 1 phần,
            val = 1/5 số người còn lại (cũng theo nhóm), train = phần còn lại.
"""
import os
import pickle

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from rv2_common import REPO

FEAT_DIR = os.path.join(REPO, "yawndd_features")
CLASS_NAMES = ["Normal", "Talking", "Yawning"]
NUM_CLASSES = 3
STREAM_FILE = {"full": "video_features_60", "face": "face_deep_features_60",
               "eye": "eye_features"}


def _pk(name, feat_dir=FEAT_DIR):
    with open(os.path.join(feat_dir, name), "rb") as f:
        return pickle.load(f)


def load_meta(feat_dir=FEAT_DIR):
    labels = np.asarray(_pk("yawndd_all_labels.pkl", feat_dir), dtype=int)
    groups = _pk("yawndd_all_groups.pkl", feat_dir)
    chunk_ids = list(_pk("yawndd_all_chunk_ids.pkl", feat_dir))
    videos = np.array([g[0] for g in groups])
    subjects = np.array([g[1] for g in groups])
    return {"labels": labels, "videos": videos, "subjects": subjects, "chunk_ids": chunk_ids}


def load_stream(stream, feat_dir=FEAT_DIR, dtype=np.float32):
    return np.asarray(_pk(f"yawndd_all_{STREAM_FILE[stream]}.pkl", feat_dir), dtype=dtype)


def orig_split(meta, feat_dir=FEAT_DIR):
    pos = {c: i for i, c in enumerate(meta["chunk_ids"])}
    out = {}
    for sp in ("train", "val", "test"):
        ids = _pk(f"yawndd_{sp}_chunk_ids_strat.pkl", feat_dir)
        out[sp] = np.array([pos[c] for c in ids], dtype=int)
        lab = np.asarray(_pk(f"yawndd_{sp}_labels_strat.pkl", feat_dir), dtype=int)
        assert np.array_equal(lab, meta["labels"][out[sp]]), f"lệch nhãn ở split {sp}"
    return [out]


def subject_folds(meta, k=5, seed=42):
    y, g = meta["labels"], meta["subjects"]
    idx = np.arange(len(y))
    folds = []
    outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (tr_all, te) in enumerate(outer.split(idx, y, groups=g)):
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + f)
        tr_rel, va_rel = next(inner.split(tr_all, y[tr_all], groups=g[tr_all]))
        tr, va = tr_all[tr_rel], tr_all[va_rel]
        assert not (set(g[tr]) & set(g[te])) and not (set(g[va]) & set(g[te]))
        assert not (set(g[tr]) & set(g[va]))
        folds.append({"train": tr, "val": va, "test": te})
    return folds


def get_folds(meta, protocol, feat_dir=FEAT_DIR):
    if protocol == "orig":
        return orig_split(meta, feat_dir)
    if protocol == "subject":
        return subject_folds(meta)
    raise ValueError(protocol)
