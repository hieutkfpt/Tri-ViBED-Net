# -*- coding: utf-8 -*-
"""
rv2_common.py — hạ tầng lưu vết dùng chung cho mọi thí nghiệm research_v2.

QUY TẮC: một con số chỉ được đưa vào luận văn / bài báo khi có thư mục
runs/<thời điểm>_<tên>/ chứa đủ:
    config.json   cấu hình + môi trường (python, torch, GPU, git commit, sha256 script)
    log.txt       toàn bộ stdout/stderr
    metrics.json  kết quả cuối
    <script>.py   bản sao script đã chạy
    preds_*.csv   dự đoán từng mẫu (khi có)
"""
import os
import sys
import json
import time
import random
import shutil
import hashlib
import platform
import datetime
import subprocess

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                     # .../ViBED-Net
RUNS = os.path.join(HERE, "runs")
if REPO not in sys.path:
    sys.path.insert(0, REPO)


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred, n_classes):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(n_classes))
    cnt = np.bincount(y_true, minlength=n_classes)
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, labels=labels,
                                                     average=None, zero_division=0)],
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "majority_baseline": float(cnt.max() / max(cnt.sum(), 1)),
        "class_counts": cnt.tolist(),
    }


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v)),
            "values": [float(x) for x in v]}


def aggregate(list_of_metric_dicts, keys=("acc", "macro_f1", "balanced_acc")):
    return {k: mean_std([m[k] for m in list_of_metric_dicts]) for k in keys}


# ---------------------------------------------------------------------------
# Run directory + tee log
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            self.stream.write(s.encode("ascii", "replace").decode("ascii"))
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_info():
    try:
        rev = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"],
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return {"commit": rev, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def _env_info():
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "numpy": np.__version__, "hostname": platform.node()}
    try:
        import sklearn
        env["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        env["torch"] = None
    return env


class Run:
    """with Run("yawdd_orig", cfg, __file__) as run: ...; run.finish(metrics)"""

    def __init__(self, name, config, script_file, extra_files=()):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(RUNS, f"{ts}_{name}")
        os.makedirs(self.dir, exist_ok=False)
        self.t0 = time.time()
        files = [script_file, os.path.join(HERE, "rv2_common.py")] + list(extra_files)
        cfg = {"name": name, "started": ts, "config": config, "env": _env_info(),
               "git": _git_info(),
               "scripts": {os.path.basename(p): _sha256(p) for p in files if os.path.exists(p)},
               "argv": sys.argv}
        for p in files:
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(self.dir, os.path.basename(p)))
        self.save_json("config.json", cfg)
        self._fh = open(os.path.join(self.dir, "log.txt"), "a", encoding="utf-8")
        self._old = (sys.stdout, sys.stderr)
        sys.stdout = _Tee(sys.stdout, self._fh)
        sys.stderr = _Tee(sys.stderr, self._fh)
        print(f"[run] {self.dir}")

    def path(self, name):
        return os.path.join(self.dir, name)

    def save_json(self, name, obj):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    def save_preds(self, name, ids, columns):
        """columns: dict tên_cột -> mảng cùng độ dài ids."""
        keys = list(columns)
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            f.write(",".join(["id"] + keys) + "\n")
            for i, sid in enumerate(ids):
                f.write(",".join([str(sid)] + [str(columns[k][i]) for k in keys]) + "\n")

    def finish(self, metrics_obj):
        metrics_obj = dict(metrics_obj)
        metrics_obj["elapsed_sec"] = round(time.time() - self.t0, 1)
        self.save_json("metrics.json", metrics_obj)
        print(f"[run] xong sau {metrics_obj['elapsed_sec']}s -> {self.path('metrics.json')}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            import traceback
            traceback.print_exception(exc_type, exc, tb)
            self.save_json("FAILED.json", {"error": repr(exc)})
        sys.stdout, sys.stderr = self._old
        self._fh.close()
        return False


def load_pickle(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)
