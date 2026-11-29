# -*- coding: utf-8 -*-
"""
robust_case.py — CASE STUDY BỔ SUNG (2026-11-22): "Nếu đầu vào bị nhiễu thì sao?"

MỤC ĐÍCH: giải thích VÌ SAO kiến trúc nhiều luồng (toàn khung + khuôn mặt + sinh lý) có giá trị
khi webcam / đường truyền làm hỏng ảnh. Đây CHỈ là phần THÊM:
  * KHÔNG ghi đè dữ liệu, đặc trưng, checkpoint hay kết quả cũ nào. Mọi thứ mới nằm trong
    research_v2/robust_work/ và runs/<thời điểm>_robust_*.
  * KHÔNG đổi kiến trúc. Mô hình YawDD được huấn luyện lại trên dữ liệu SẠCH với đúng mã,
    seed và cấu hình của yawdd_deep.py (vì bản cũ chỉ lưu checkpoint fold 0) — dự đoán được
    so khớp với preds_*.csv của lần chạy trong luận văn. DaiseeNet dùng nguyên checkpoint cũ.
  * Nhiễu chỉ áp lên TẬP KIỂM TRA, lên KHUNG HÌNH GỐC, trước khi vào MediaPipe, bộ cắt mặt Haar
    và CNN -> ba luồng chịu cùng một mức nhiễu.

Bốn loại nhiễu x 3 mức:
  noise    : tối + nhiễu Gauss        (hệ số sáng, sigma) = (0.85,10) (0.70,25) (0.55,50)
  compress : nén H.264 + giảm phân giải (chiều cao, CRF)  = (480,32) (240,36) (120,40)
  blur     : mờ chuyển động             kernel 5 / 11 / 21 (hướng ngẫu nhiên cố định mỗi video)
  drop     : mất khung (đứng hình)      20% / 40% / 60%

Công tắc chất lượng TỰ NHẬN BIẾT (không biết loại / mức nhiễu đã cho vào):
  chỉ số tính từ chính đầu vào: tỷ lệ thấy mặt, độ rung điểm mốc, độ nét vùng mặt, mức nhiễu,
  độ sáng, tỷ lệ khung trùng. Ngưỡng = phân vị 0,5% / 99,5% trên dữ liệu SẠCH không thuộc tập
  kiểm tra (YawDD: các người KHÔNG thuộc fold kiểm tra; DAiSEE: tập kiểm định).
  Khi "kém": tắt luồng sinh lý (YawDD: mô hình có cổng E và I; DAiSEE: stats-80 = giá trị TB).
  TIÊU CHÍ ĐẶT TRƯỚC (công tắc chỉ được đưa vào luận văn khi ĐẠT):
     báo nhầm trên dữ liệu sạch <= 5%  VÀ  phát hiện >= 80% (trung bình mức 2 và 3)
     ở ít nhất 3/4 loại nhiễu.

CÁC BƯỚC (run_all.py gọi lần lượt; bước nào xong sẽ bỏ qua, chạy lại được):
    python robust_case.py setup            kiểm tra đường dẫn, cài/tìm ffmpeg
    python robust_case.py smoke            chạy thử toàn bộ chuỗi trên vài mẫu (robust_work_SMOKE)
    python robust_case.py train            huấn luyện lại 5 mô hình YawDD x 5 fold x 3 seed (sạch)
    python robust_case.py daisee           trích DAiSEE có nhiễu + suy luận (~2-3 giờ)
    python robust_case.py yawdd            trích YawDD có nhiễu (~16 giờ, theo từng cấu hình)
    python robust_case.py report           bảng, hình, REPORT.md
"""
import os
import re
import sys
import json
import time
import zlib
import shutil
import pickle
import argparse
import threading
import queue
import subprocess
import importlib.util
from collections import OrderedDict, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from rv2_common import Run, metrics, REPO, load_pickle   # noqa: E402

if REPO not in sys.path:
    sys.path.insert(0, REPO)

YAWDD_SRC = os.path.join(REPO, "dataset_yawndd", "archive")
DAISEE_SRC = os.path.normpath(os.path.join(REPO, "..", "DaiSEE", "archive", "DAiSEE"))
DAISEE_FR = os.path.join(REPO, "daisee_frames")
DAISEE_CK = os.path.join(REPO, "daisee_models", "best_daisee_finetuned.pt")
YX_PATH = os.path.join(REPO, "yawndd_workspace", "yawndd_feature_extractor.py")
DX_PATH = os.path.join(REPO, "daisee_workspace", "daisee_extract_frames.py")
DF_DIR = os.path.join(REPO, "daisee_workspace")
THESIS_RUN = os.path.join(HERE, "runs", "20261020_210806_yawdd_subject_deep")

LEVELS = {
    "noise": [(0.85, 10.0), (0.70, 25.0), (0.55, 50.0)],
    "compress": [(480, 32), (240, 36), (120, 40)],
    "blur": [5, 11, 21],
    "drop": [0.2, 0.4, 0.6],
}
TYPES = ["noise", "compress", "blur", "drop"]
TYPE_VI = {"noise": "Tối + nhiễu Gauss", "compress": "Nén + giảm độ phân giải",
           "blur": "Mờ chuyển động", "drop": "Mất khung (đứng hình)"}
LEVEL_VI = {"noise": ["σ=10", "σ=25", "σ=50"], "compress": ["480p", "240p", "120p"],
            "blur": ["k=5", "k=11", "k=21"], "drop": ["20%", "40%", "60%"]}
CONFIGS = ["clean"] + [f"{t}_{k}" for t in TYPES for k in (1, 2, 3)]

YAWDD_MODELS = ["F_eye_stats_concat", "E_quad_gated_feature", "I_quad_gated_logit",
                "A_tri_concat", "C_appearance_only"]
YAWDD_SEEDS = [42, 7, 2024]
MODEL_VI = {
    "F_eye_stats_concat": "Chỉ sinh lý + stats-80 (LSTM)",
    "hgb": "Chỉ sinh lý, gradient boosting stats-80",
    "E_quad_gated_feature": "Ba luồng + stats, cổng đặc trưng (E)",
    "I_quad_gated_logit": "Ba luồng + stats, cổng logit (I)",
    "A_tri_concat": "Ba luồng nối thẳng (A)",
    "C_appearance_only": "Chỉ hai luồng CNN (toàn khung + mặt)",
    "E+switch": "E + công tắc chất lượng",
    "I+switch": "I + công tắc chất lượng",
    "logreg": "Chỉ sinh lý, hồi quy logistic stats-80",
    "daiseenet": "DaiseeNet (mặt CNN + sinh lý)",
    "daiseenet+switch": "DaiseeNet + công tắc chất lượng",
    "daiseenet_nophys": "DaiseeNet, tắt sinh lý mọi lúc",
}

# chỉ số chất lượng và chiều cảnh báo
QUALITY = {"face_ratio": "low", "jitter": "high", "sharp": "both",
           "noise": "high", "bright": "both", "dup": "high"}
Q_TAIL = 0.005
CRIT_FPR, CRIT_DET, CRIT_TYPES = 0.05, 0.80, 3

STABLE_LM = [33, 133, 362, 263, 1, 168]      # khoé mắt, mũi, sống mũi (ít cử động)

WORK = os.path.join(HERE, "robust_work")


def set_work(smoke):
    global WORK
    WORK = os.path.join(HERE, "robust_work_SMOKE" if smoke else "robust_work")
    for d in ("models", "yawdd", "daisee", "tmp", "report"):
        os.makedirs(os.path.join(WORK, d), exist_ok=True)


def parse_cfg(c):
    if c == "clean":
        return None, 0
    t, k = c.rsplit("_", 1)
    return t, int(k)


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0xFFFFFFFF


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def atomic_savez(path, **arrs):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ===========================================================================
# 1. LÀM HỎNG KHUNG HÌNH
# ===========================================================================
_FF = {"exe": None, "checked": False}


def ffmpeg_exe():
    if not _FF["checked"]:
        _FF["checked"] = True
        try:
            import imageio_ffmpeg
            _FF["exe"] = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            _FF["exe"] = shutil.which("ffmpeg")
    return _FF["exe"]


def motion_kernel(ks, angle):
    import cv2
    k = np.zeros((ks, ks), np.float32)
    k[ks // 2, :] = 1.0
    M = cv2.getRotationMatrix2D(((ks - 1) / 2.0, (ks - 1) / 2.0), angle, 1.0)
    k = cv2.warpAffine(k, M, (ks, ks))
    s = k.sum()
    return k / s if s > 0 else np.full((ks, ks), 1.0 / (ks * ks), np.float32)


class Corruptor:
    """Làm hỏng một LUỒNG video (một video YawDD / một clip DAiSEE), tất định theo (cfg, key)."""

    def __init__(self, cfg, key):
        self.cfg, self.key = cfg, key
        self.t, self.k = parse_cfg(cfg)
        self.cache = OrderedDict()
        self.last_j = 0
        if self.t == "blur":
            ang = float(np.random.default_rng(_seed(cfg, key, "angle")).uniform(0, 180))
            self.kernel = motion_kernel(LEVELS["blur"][self.k - 1], ang)
        if self.t == "drop":
            self.p = LEVELS["drop"][self.k - 1]
            self.rng = np.random.default_rng(_seed(cfg, key, "drop"))

    def deliver(self, i):
        """Chỉ số khung GỐC thực sự được giao ở vị trí i (mất khung -> lặp khung trước)."""
        if self.t == "drop" and i > 0 and self.rng.random() < self.p:
            return self.last_j
        self.last_j = i
        return i

    def pixels(self, j, raw):
        import cv2
        if self.t not in ("noise", "blur"):
            return raw
        if j in self.cache:
            return self.cache[j]
        if self.t == "noise":
            g, s = LEVELS["noise"][self.k - 1]
            rng = np.random.default_rng(_seed(self.cfg, self.key, j))
            out = raw.astype(np.float32) * g + rng.normal(0.0, s, raw.shape).astype(np.float32)
            out = np.clip(out, 0, 255).astype(np.uint8)
        else:
            out = cv2.filter2D(raw, -1, self.kernel)
        self.cache[j] = out
        if len(self.cache) > 300:
            self.cache.popitem(last=False)
        return out


def _jpeg_fallback(frame, level):
    """Chỉ dùng khi KHÔNG có ffmpeg: giảm phân giải + JPEG từng khung (ghi rõ trong kết quả)."""
    import cv2
    H, W = frame.shape[:2]
    h2, crf = LEVELS["compress"][level - 1]
    h2 = min(h2, H)
    w2 = max(int(round(W * h2 / H)), 2)
    q = {32: 40, 36: 22, 40: 10}[crf]
    small = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(dec, (W, H), interpolation=cv2.INTER_LINEAR)


def frame_source(path, cfg, tmp_tag):
    """Đọc tuần tự khung BGR của video; với 'compress' thì mã hoá lại bằng H.264 trước.
    Khung sau khi giải mã được phóng về đúng kích thước gốc (như trình phát video)."""
    import cv2
    t, k = parse_cfg(cfg)
    src, up, fallback = path, False, False
    W = H = None
    if t == "compress":
        cap0 = cv2.VideoCapture(path)
        ok, fr0 = cap0.read()
        cap0.release()
        if not ok:
            return
        H, W = fr0.shape[:2]
        ff = ffmpeg_exe()
        if ff:
            h2, crf = LEVELS["compress"][k - 1]
            h2 = min(h2, H)
            w2 = int(round(W * h2 / H / 2.0)) * 2
            h2 = int(round(h2 / 2.0)) * 2
            dst = os.path.join(WORK, "tmp", f"{tmp_tag}.mp4")
            cmd = [ff, "-y", "-v", "error", "-i", path, "-vf", f"scale={w2}:{h2}",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-an", dst]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            src, up = dst, True
        else:
            fallback = True
    cap = cv2.VideoCapture(src)
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if up and fr.shape[:2] != (H, W):
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_LINEAR)
            if fallback:
                fr = _jpeg_fallback(fr, k)
            yield fr
    finally:
        cap.release()


# ===========================================================================
# 2. CHỈ SỐ CHẤT LƯỢNG (tính từ chính đầu vào)
# ===========================================================================
_LAP3 = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def stable_points(lm):
    if lm is None:
        return None
    return np.array([[lm[i].x, lm[i].y] for i in STABLE_LM], np.float32)


def quality_indicators(full_rgb, face_rgb, eye, pts):
    """full_rgb / face_rgb: list ảnh RGB; eye: (T,8); pts: list (k,2) hoặc None."""
    import cv2
    eye = np.asarray(eye, np.float32)
    face_ratio = float((np.abs(eye).sum(axis=1) > 0).mean())
    disp = []
    for a, b in zip(pts[:-1], pts[1:]):
        if a is None or b is None:
            continue
        iod = float(np.linalg.norm(b[0] - b[3]))
        if iod > 1e-6:
            disp.append(float(np.linalg.norm(b - a, axis=1).mean()) / iod)
    jitter = float(np.median(disp)) if disp else float("nan")
    sharp = []
    for f in face_rgb[::2]:
        g = cv2.cvtColor(cv2.resize(f, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    smalls, noise, bright = [], [], []
    for i, f in enumerate(full_rgb):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        smalls.append(cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32))
        bright.append(float(g.mean()))
        if i % 4 == 0:
            g3 = cv2.resize(g, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            conv = cv2.filter2D(g3, -1, _LAP3)[1:-1, 1:-1]
            noise.append(float(np.sqrt(np.pi / 2.0) * np.abs(conv).mean() / 6.0))
    dups = [float(np.abs(a - b).mean() < 0.5) for a, b in zip(smalls[:-1], smalls[1:])]
    return {"face_ratio": face_ratio, "jitter": jitter, "sharp": float(np.mean(sharp)),
            "noise": float(np.mean(noise)), "bright": float(np.mean(bright)),
            "dup": float(np.mean(dups)) if dups else 0.0}


def fit_bounds(Q):
    """Q: dict tên -> mảng (dữ liệu SẠCH tham chiếu). Trả ngưỡng mỗi chỉ số."""
    b = {}
    for name, side in QUALITY.items():
        v = np.asarray(Q[name], float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            b[name] = (-np.inf, np.inf)
            continue
        lo = float(np.quantile(v, Q_TAIL)) if side in ("low", "both") else -np.inf
        hi = float(np.quantile(v, 1 - Q_TAIL)) if side in ("high", "both") else np.inf
        b[name] = (lo, hi)
    return b


def flag_quality(Q, bounds):
    n = len(np.asarray(Q["face_ratio"]))
    flag = np.zeros(n, bool)
    why = {}
    for name, (lo, hi) in bounds.items():
        v = np.asarray(Q[name], float)
        f = np.isfinite(v) & ((v < lo) | (v > hi))
        why[name] = f
        flag |= f
    return flag, why


# ===========================================================================
# 3. SETUP
# ===========================================================================
def stage_setup():
    ok = True
    print(f"REPO       : {REPO}")
    for name, p in [("YawDD gốc", YAWDD_SRC), ("DAiSEE gốc", DAISEE_SRC), ("daisee_frames", DAISEE_FR),
                    ("DaiseeNet ckpt", DAISEE_CK), ("YawDD extractor", YX_PATH),
                    ("DAiSEE frames script", DX_PATH), ("lần chạy luận văn YawDD", THESIS_RUN)]:
        e = os.path.exists(p)
        ok &= e
        print(f"  [{'OK' if e else 'THIẾU'}] {name}: {p}")
    if ffmpeg_exe() is None:
        print("  chưa có ffmpeg -> thử pip install imageio-ffmpeg ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "imageio-ffmpeg"])
        _FF["checked"] = False
    ff = ffmpeg_exe()
    print(f"  ffmpeg: {ff or 'KHÔNG CÓ -> nhiễu nén sẽ dùng phương án dự phòng JPEG (ghi trong kết quả)'}")
    try:
        import mediapipe as mp
        _ = mp.solutions.face_mesh
        print(f"  mediapipe {mp.__version__}: OK")
    except Exception as exc:
        ok = False
        print(f"  mediapipe LỖI: {exc}")
    total, used, free = shutil.disk_usage(HERE)
    print(f"  ổ đĩa còn trống: {free / 1e9:.1f} GB (cần khoảng 8 GB cho robust_work)")
    if free < 8e9:
        print("  ! CẢNH BÁO: ổ đĩa có thể không đủ chỗ")
    if not ok:
        raise SystemExit("Thiếu thành phần, dừng.")
    print("SETUP OK")


# ===========================================================================
# 4. HUẤN LUYỆN LẠI YAWDD (SẠCH) — đúng mã yawdd_deep.py
# ===========================================================================
def read_thesis_preds(name, fi, seed):
    p = os.path.join(THESIS_RUN, f"preds_{name}_fold{fi}_seed{seed}.csv")
    if not os.path.exists(p):
        return None
    ids, yp, yt = [], [], []
    with open(p, encoding="utf-8") as f:
        next(f)
        for line in f:
            a = line.strip().split(",")
            if len(a) < 3:
                continue
            ids.append(a[0])
            yt.append(int(a[1]))
            yp.append(int(a[2]))
    return ids, np.array(yp), np.array(yt)


def stage_train(smoke):
    import torch
    import yawdd_data as D
    import yawdd_deep as YD
    from sklearn.ensemble import HistGradientBoostingClassifier
    from physio_features import batch_temporal_stats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y = YD.load_ablation_module()
    meta = D.load_meta()
    folds = D.subject_folds(meta)
    ids = [str(c) for c in meta["chunk_ids"]]
    src = YD.ArraySource(meta)
    Y.load = src.load
    vmap = {v[0]: v for v in YD.VARIANTS}
    names, seeds, epochs = YAWDD_MODELS, YAWDD_SEEDS, Y.EPOCHS
    fis = list(range(len(folds)))
    if smoke:
        names, seeds, epochs, fis = ["F_eye_stats_concat", "E_quad_gated_feature",
                                     "I_quad_gated_logit", "C_appearance_only"], [42], 1, [0, 1, 2, 3, 4]
    stats = batch_temporal_stats(D.load_stream("eye"))
    summ_path = os.path.join(WORK, "models", "train_summary.json")
    summ = json.load(open(summ_path, encoding="utf-8")) if os.path.exists(summ_path) else {}
    for fi in fis:
        fold = folds[fi]
        src.fold = fold
        Y._RAW_CACHE.clear()
        test_ids = [ids[i] for i in fold["test"]]
        for name in names:
            _, streams, hiddens, fusion, md, ew = vmap[name]
            for seed in seeds:
                ck = os.path.join(WORK, "models", f"yawdd_{name}_f{fi}_s{seed}.pt")
                if os.path.exists(ck):
                    continue
                t0 = time.time()
                yt, yp, info, state, dims = YD.train_eval(Y, streams, hiddens, fusion, md, ew,
                                                          seed, device, epochs)
                m = metrics(yt, yp, D.NUM_CLASSES)
                old = read_thesis_preds(name, fi, seed)
                agree = None
                if old is not None and old[0] == test_ids:
                    agree = float((old[1] == yp).mean())
                torch.save({"state_dict": state, "streams": streams, "hiddens": hiddens,
                            "dims": dims, "fusion": fusion, "mod_drop": md, "entropy_w": ew,
                            "seed": seed, "fold": fi}, ck)
                summ[f"{name}|{fi}|{seed}"] = {"acc": m["acc"], "macro_f1": m["macro_f1"],
                                               "agree_with_thesis": agree,
                                               "sec": round(time.time() - t0, 1)}
                save_json(summ_path, summ)
                print(f"  {name:22s} fold={fi} seed={seed:<5d} acc={m['acc']:.4f} "
                      f"mF1={m['macro_f1']:.4f} khớp-luận-văn={agree}", flush=True)
        # gradient boosting stats-80 (mô hình nông tốt nhất trong Bảng 4.2)
        for seed in (seeds if not smoke else [42]):
            hp = os.path.join(WORK, "models", f"yawdd_hgb_f{fi}_s{seed}.pkl")
            if os.path.exists(hp):
                continue
            clf = HistGradientBoostingClassifier(random_state=seed)
            clf.fit(stats[fold["train"]], meta["labels"][fold["train"]])
            with open(hp, "wb") as f:
                pickle.dump(clf, f)
    ag = [v["agree_with_thesis"] for v in summ.values() if v.get("agree_with_thesis") is not None]
    if ag:
        print(f"\nKhớp dự đoán với lần chạy trong luận văn: trung bình {np.mean(ag):.4f}, "
              f"thấp nhất {np.min(ag):.4f} ({len(ag)} mô hình)")
    return summ


def build_yawdd_model(Y, ck):
    import torch
    encs = Y.build_encoders(ck["streams"], ck["dims"], ck["hiddens"])
    if ck["fusion"] in ("gated", "gated_logit"):
        model = Y.GatedMultiStream(encs, ck["hiddens"], Y.NUM_CLASSES,
                                   modality_dropout=ck["mod_drop"],
                                   fusion_mode=("logit" if ck["fusion"] == "gated_logit" else "feature"),
                                   entropy_weight=ck["entropy_w"])
    else:
        model = Y.ConcatMultiStream(encs, ck["hiddens"], Y.NUM_CLASSES)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def yawdd_forward(model, xs, streams):
    """Trả (logit bình thường, logit khi TẮT luồng sinh lý)."""
    import torch
    feats = [enc(x) for enc, x in zip(model.encoders, xs)]
    phys = [i for i, s in enumerate(streams) if s in ("eye", "stats")]
    off = [torch.zeros_like(f) if i in phys else f for i, f in enumerate(feats)]
    mlp = getattr(model, "mlp", None)
    if hasattr(model, "gate"):
        if model.fusion_mode == "logit":
            a = model.gate.alphas()
            terms = [a[i] * h(f) for i, (h, f) in enumerate(zip(model.gate.heads, feats))]
            normal = torch.stack(terms).sum(0)
            keep = [i for i in range(len(feats)) if i not in phys]
            o = torch.stack([terms[i] for i in keep]).sum(0) / a[keep].sum() if keep else normal
            return normal, o
        n, _ = model.gate(feats)
        o, _ = model.gate(off)
        return mlp(n), mlp(o)
    return mlp(torch.cat(feats, 1)), mlp(torch.cat(off, 1))


# ===========================================================================
# 5. YAWDD: trích lại đặc trưng trên tập kiểm tra có nhiễu
# ===========================================================================
def yawdd_select(meta, smoke):
    """Mỗi video: lấy xen kẽ 1 đoạn bỏ 1 đoạn (các đoạn chồng nhau 50%)."""
    ids = [str(c) for c in meta["chunk_ids"]]
    by_vid = {}
    for i, c in enumerate(ids):
        v, w = c.rsplit("#w", 1)
        by_vid.setdefault(v, []).append((int(w), i))
    sel = {}
    for v, lst in sorted(by_vid.items()):
        lst.sort()
        sel[v] = [(w, i) for k, (w, i) in enumerate(lst) if k % 2 == 0]
    if smoke:
        sel = {v: sel[v][:2] for v in list(sel)[:3]}
    return sel


def yawdd_prep(YX, picked, mesh, cascade):
    """Bản sao ĐÚNG của extract_from_frames (YawDD) + chỉ số chất lượng."""
    import cv2
    full_list, face_list, eye, pts = [], [], [], []
    for frame in picked:
        small = cv2.resize(frame, (YX.RESIZE, YX.RESIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)
        lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
        eye.append(YX.physiological_8d(lm))
        pts.append(stable_points(lm))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        smallg = cv2.resize(gray, (int(YX.RESIZE * YX.SCALE_F), int(YX.RESIZE * YX.SCALE_F)))
        faces = cascade.detectMultiScale(smallg, scaleFactor=1.1, minNeighbors=5)
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            x, y = int(fx / YX.SCALE_F), int(fy / YX.SCALE_F)
            w, h = int(fw / YX.SCALE_F), int(fh / YX.SCALE_F)
            face = cv2.resize(rgb[y:y + h, x:x + w], (YX.RESIZE, YX.RESIZE))
        else:
            face = rgb
        full_list.append(rgb)
        face_list.append(face)
    eye = np.array(eye, np.float32)
    q = quality_indicators(full_list, face_list, eye, pts)
    return full_list, face_list, eye, q


def yawdd_video_windows(path, cfg, vid, sel_ws, tmp_tag, window, stride, nframes):
    """Bản sao logic iter_windows trên luồng ĐÃ LÀM HỎNG; chỉ trả các cửa sổ được chọn."""
    corr = Corruptor(cfg, vid)
    buf = deque(maxlen=window)
    next_emit, w, maxw = window, 0, max(sel_ws)
    last = None
    gen = frame_source(path, cfg, tmp_tag)
    try:
        for i, raw in enumerate(gen):
            j = corr.deliver(i)
            if j == i or last is None:
                last = (i, raw)
            buf.append(last)
            if i + 1 >= next_emit:
                if w in sel_ws:
                    frames = list(buf)
                    idxs = np.linspace(0, len(frames) - 1, nframes, dtype=int)
                    yield w, [corr.pixels(*frames[q]) for q in idxs]
                w += 1
                next_emit += stride
                if w > maxw:
                    break
    finally:
        gen.close()      # nhả file video (Windows không cho ghi đè file đang mở)


def stage_yawdd(smoke, workers=2):
    import cv2
    import torch
    import mediapipe as mp
    import yawdd_data as D
    YX = load_module("yawndd_feature_extractor", YX_PATH)
    meta = D.load_meta()
    sel = yawdd_select(meta, smoke)
    n_sel = sum(len(v) for v in sel.values())
    items = {v: p for v, p, _l, _s, _look in YX.collect_items(YAWDD_SRC)}
    miss = [v for v in sel if v not in items]
    if miss:
        print(f"  ! {len(miss)} video không tìm thấy file gốc: {miss[:5]}")
    vids = [v for v in sel if v in items]
    print(f"YawDD: {len(vids)} video, {n_sel} đoạn được chọn (xen kẽ), "
          f"ổ đĩa cần ~{len(CONFIGS) * n_sel * 60 * 1280 * 2 * 2 / 1e9:.1f} GB")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YX.build_model(device)
    for cfg in CONFIGS:
        out = os.path.join(WORK, "yawdd", f"{cfg}.npz")
        if os.path.exists(out):
            print(f"[bỏ qua] {cfg} (đã có)")
            continue
        t0 = time.time()
        vq = queue.Queue()
        for v in vids:
            vq.put(v)
        wq = queue.Queue(maxsize=6)
        errors = []

        def producer(tid):
            mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                   refine_landmarks=True, min_detection_confidence=0.5)
            cascade = cv2.CascadeClassifier(YX.FACE_CASCADE_PATH)
            while True:
                try:
                    v = vq.get_nowait()
                except queue.Empty:
                    break
                wmap = {w: gi for w, gi in sel[v]}
                try:
                    for w, picked in yawdd_video_windows(items[v], cfg, v, set(wmap), f"y{tid}",
                                                         YX.WINDOW, YX.STRIDE, YX.NUM_FRAMES):
                        full, face, eye, q = yawdd_prep(YX, picked, mesh, cascade)
                        wq.put((wmap[w], full, face, eye, q))
                except Exception as exc:
                    errors.append(f"{v}: {exc!r}")
                    print(f"  ! lỗi {v}: {exc!r}", flush=True)
            wq.put(None)

        ths = [threading.Thread(target=producer, args=(t,), daemon=True) for t in range(workers)]
        for th in ths:
            th.start()
        rec = {}
        done_threads = 0
        while done_threads < workers:
            it = wq.get()
            if it is None:
                done_threads += 1
                continue
            gi, full, face, eye, q = it
            f_full, f_face = YX.gpu_infer(model, device, full, face)
            rec[gi] = (f_full.astype(np.float16), f_face.astype(np.float16), eye, q)
            if len(rec) % 100 == 0:
                el = time.time() - t0
                print(f"  {cfg}: {len(rec)}/{n_sel} đoạn | {el / 60:.1f} phút | còn ~"
                      f"{(n_sel - len(rec)) * el / len(rec) / 60:.0f} phút", flush=True)
        for th in ths:
            th.join()
        if not rec:
            raise RuntimeError(f"YawDD {cfg}: không đoạn nào trích được. Lỗi đầu: {errors[:3]}")
        gis = np.array(sorted(rec), dtype=np.int64)
        Q = {k: np.array([rec[g][3][k] for g in gis], np.float32) for k in QUALITY}
        atomic_savez(out, gidx=gis,
                     full=np.stack([rec[g][0] for g in gis]) if len(gis) else np.zeros((0, 60, 1280), np.float16),
                     face=np.stack([rec[g][1] for g in gis]) if len(gis) else np.zeros((0, 60, 1280), np.float16),
                     eye=np.stack([rec[g][2] for g in gis]) if len(gis) else np.zeros((0, 60, 8), np.float32),
                     compress_method=np.array("ffmpeg_h264" if ffmpeg_exe() else "jpeg_fallback"),
                     errors=np.array(errors if errors else [""]),
                     **{f"q_{k}": v for k, v in Q.items()})
        print(f"[xong] {cfg}: {len(gis)}/{n_sel} đoạn, {len(errors)} lỗi, "
              f"{(time.time() - t0) / 60:.1f} phút", flush=True)


# ===========================================================================
# 6. DAiSEE: trích lại + suy luận DaiseeNet / LogReg trên tập kiểm tra có nhiễu
# ===========================================================================
_W = {}


def _daisee_init():
    import cv2
    import mediapipe as mp
    _W["YX"] = load_module("yawndd_feature_extractor", YX_PATH)    # cùng physiological_8d
    _W["mesh"] = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                 refine_landmarks=True, min_detection_confidence=0.5)
    _W["cascade"] = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def daisee_worker(args):
    """Một clip: (gi, path, cfg, work) -> (gi, eye60, face16, q, lỗi)."""
    import cv2
    gi, path, cfg, work = args
    global WORK
    WORK = work
    try:
        YX, mesh, cascade = _W["YX"], _W["mesh"], _W["cascade"]
        raw = list(frame_source(path, cfg, f"d{os.getpid()}"))
        if not raw:
            return gi, None, None, None, "không đọc được"
        corr = Corruptor(cfg, f"daisee:{gi}")
        deliv = [corr.deliver(i) for i in range(len(raw))]
        n = len(raw)

        def frame(i):
            j = deliv[i]
            return corr.pixels(j, raw[j])

        # luồng sinh lý: như daisee_feature_extractor.extract_from_frames (60 khung, 600x600)
        idx60 = np.linspace(0, n - 1, 60, dtype=int) if n > 60 else np.arange(n)
        eye, pts, full = [], [], []
        for i in idx60:
            small = cv2.resize(frame(int(i)), (600, 600), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)
            lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
            eye.append(YX.physiological_8d(lm))
            pts.append(stable_points(lm))
            full.append(rgb)
        while len(eye) < 60:
            eye.append(eye[-1])
        eye = np.array(eye, np.float32)
        # luồng khuôn mặt: như daisee_extract_frames.read_clip_frames (16 khung, Haar, nới 15%, 224)
        idx16 = np.linspace(0, n - 1, 16, dtype=int)
        face16 = np.zeros((16, 224, 224, 3), np.uint8)
        for k, i in enumerate(idx16):
            rgb = cv2.cvtColor(frame(int(i)), cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            h, w = gray.shape
            sm = cv2.resize(gray, (max(int(w * 0.3), 1), max(int(h * 0.3), 1)))
            faces = cascade.detectMultiScale(sm, scaleFactor=1.1, minNeighbors=5)
            crop = rgb
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                x, y = int(fx / 0.3), int(fy / 0.3)
                ww, hh = int(fw / 0.3), int(fh / 0.3)
                pw, ph = int(ww * 0.15), int(hh * 0.15)
                x0, y0 = max(x - pw, 0), max(y - ph, 0)
                x1, y1 = min(x + ww + pw, rgb.shape[1]), min(y + hh + ph, rgb.shape[0])
                c = rgb[y0:y1, x0:x1]
                if c.size > 0:
                    crop = c
            face16[k] = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        q = quality_indicators(full, list(face16), eye, pts)
        return gi, eye, face16, q, None
    except Exception as exc:
        return gi, None, None, None, repr(exc)


def load_daiseenet(dev):
    import torch
    if DF_DIR not in sys.path:
        sys.path.insert(0, DF_DIR)
    import daisee_finetune as DF
    ck = torch.load(DAISEE_CK, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = DF.DaiseeNet(a["backbone"], a["freeze_until"], stats_dim=80,
                         use_physio=not a.get("no_physio", False)).to(dev)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), DF


def daiseenet_batch(model, DF, faces, stats, dev):
    """faces: (B,16,224,224,3) uint8; stats: (B,80) đã chuẩn hoá.
    Trả xác suất bình thường, xác suất khi TẮT sinh lý (stats = TB), embedding ảnh (B,D)."""
    import torch
    x = faces.astype(np.float32) / 255.0
    x = (x - DF.IMAGENET_MEAN) / DF.IMAGENET_STD
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 1, 4, 2, 3))).to(dev)
    st = torch.from_numpy(stats.astype(np.float32)).to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        B, T = x.shape[:2]
        f = model.backbone(x.flatten(0, 1)).view(B, T, -1)
        emb = f.float().mean(1)
        v = model.visual_head(model.pool(f))
        if model.use_physio:
            l1 = model.classifier(torch.cat([v, model.physio_head(st)], 1))
            l0 = model.classifier(torch.cat([v, model.physio_head(torch.zeros_like(st))], 1))
        else:
            l1 = l0 = model.classifier(v)
    sm = lambda t: torch.softmax(t.float(), 1).cpu().numpy()   # noqa: E731
    return sm(l1), sm(l0), emb.cpu().numpy()


def stage_daisee(smoke, workers=4):
    import multiprocessing as mpc
    import torch
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from physio_features import batch_temporal_stats
    DX = load_module("daisee_extract_frames", DX_PATH)
    sp = load_pickle(os.path.join(DAISEE_FR, "subject_split.pkl"))
    clip_ids = list(sp["clip_ids"])
    labels = np.asarray(sp["labels"], int)
    eye_all = np.asarray(load_pickle(os.path.join(DAISEE_FR, "daisee_eye_all.pkl")), np.float32)
    S = batch_temporal_stats(eye_all)
    tr = np.asarray(sp["train"])
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(S[tr], labels[tr])
    paths = {cid: p for cid, p, _l, _s in DX.collect_all(DAISEE_SRC)}
    test, val = np.asarray(sp["test"]), np.asarray(sp["val"])
    if smoke:
        test, val = test[:6], val[:6]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, DF = load_daiseenet(dev)
    print(f"DAiSEE: test={len(test)} val={len(val)} | {dev} | ffmpeg={ffmpeg_exe()}")
    ctx = mpc.get_context("spawn")
    with ctx.Pool(workers, initializer=_daisee_init) as pool:
        for cfg in CONFIGS:
            out = os.path.join(WORK, "daisee", f"{cfg}.npz")
            if os.path.exists(out):
                print(f"[bỏ qua] {cfg} (đã có)")
                continue
            t0 = time.time()
            idx = np.concatenate([test, val]) if cfg == "clean" else test
            jobs = [(int(g), paths.get(clip_ids[g], ""), cfg, WORK) for g in idx]
            res = {}
            errors = []
            pend = []

            def flush():
                if not pend:
                    return
                faces = np.stack([r[2] for r in pend])
                st = (batch_temporal_stats(np.stack([r[1] for r in pend])) - mu) / sd
                p1, p0, emb = daiseenet_batch(net, DF, faces, st, dev)
                plr = lr.predict_proba(batch_temporal_stats(np.stack([r[1] for r in pend])))
                for k, r in enumerate(pend):
                    res[r[0]] = (r[1], r[3], p1[k], p0[k], emb[k], plr[k])
                pend.clear()

            for k, r in enumerate(pool.imap(daisee_worker, jobs, chunksize=2)):
                if r[4] is not None:
                    errors.append(f"{clip_ids[r[0]]}: {r[4]}")
                    continue
                pend.append(r)
                if len(pend) >= 16:
                    flush()
                if (k + 1) % 200 == 0:
                    el = time.time() - t0
                    print(f"  {cfg}: {k + 1}/{len(jobs)} | {el / 60:.1f} phút | còn ~"
                          f"{(len(jobs) - k - 1) * el / (k + 1) / 60:.0f} phút", flush=True)
            flush()
            if not res:
                raise RuntimeError(f"DAiSEE {cfg}: không clip nào trích được. Lỗi đầu: {errors[:3]}")
            g = np.array(sorted(res), np.int64)
            atomic_savez(out, gidx=g, y=labels[g],
                         eye=np.stack([res[i][0] for i in g]),
                         p_net=np.stack([res[i][2] for i in g]),
                         p_net_nophys=np.stack([res[i][3] for i in g]),
                         emb=np.stack([res[i][4] for i in g]).astype(np.float32),
                         p_lr=np.stack([res[i][5] for i in g]),
                         is_test=np.isin(g, test),
                         compress_method=np.array("ffmpeg_h264" if ffmpeg_exe() else "jpeg_fallback"),
                         errors=np.array(errors if errors else [""]),
                         **{f"q_{k}": np.array([res[i][1][k] for i in g], np.float32) for k in QUALITY})
            print(f"[xong] {cfg}: {len(g)} clip, {len(errors)} lỗi, {(time.time() - t0) / 60:.1f} phút",
                  flush=True)


# ===========================================================================
# 7. BÁO CÁO
# ===========================================================================
def _ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()) if len(v) else float("nan"),
            "std": float(v.std()) if len(v) else float("nan"), "n": int(len(v))}


def _rel_change(a, b, axis=-1):
    """TB ||a-b|| / TB ||b|| (tỷ số của hai trung bình — không bị nổ khi khung sạch = 0)."""
    num = np.linalg.norm(a - b, axis=axis)
    den = np.linalg.norm(b, axis=axis)
    return float(num.mean() / (den.mean() + 1e-8))


def _look_group(vid):
    m = re.match(r"^\d+-(Female|Male)(.*)-(Normal|Talking|Yawning)$", vid, re.I)
    look = (m.group(2) if m else "").lower()
    if "sunglasses" in look:
        return "Kính râm"
    if "noglasses" in look:
        return "Không kính"
    if "glasses" in look:
        return "Kính thường"
    return "Không kính"


def report_yawdd(rep):
    import torch
    import yawdd_data as D
    import yawdd_deep as YD
    from physio_features import batch_temporal_stats
    Y = YD.load_ablation_module()
    meta = D.load_meta()
    folds = D.subject_folds(meta)
    ids = np.array([str(c) for c in meta["chunk_ids"]])
    y_all = meta["labels"]
    subj = meta["subjects"]
    fold_of = np.full(len(ids), -1)
    for fi, f in enumerate(folds):
        fold_of[f["test"]] = fi
    data = {}
    for cfg in CONFIGS:
        p = os.path.join(WORK, "yawdd", f"{cfg}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            data[cfg] = {k: z[k] for k in z.files}
    if "clean" not in data:
        print("YawDD: chưa có cấu hình clean -> bỏ qua")
        return
    # các đoạn có mặt ở MỌI cấu hình đã chạy (so sánh ghép cặp)
    common = set(data["clean"]["gidx"].tolist())
    for c in data:
        common &= set(data[c]["gidx"].tolist())
    common = np.array(sorted(common), np.int64)
    rep["yawdd"] = {"n_chunks": int(len(common)), "configs": list(data),
                    "compress_method": str(data["clean"]["compress_method"])}
    for c in data:
        rep["yawdd"].setdefault("compress_method_by_cfg", {})[c] = str(data[c]["compress_method"])

    def take(c, key):
        d = data[c]
        pos = {g: i for i, g in enumerate(d["gidx"].tolist())}
        return d[key][[pos[g] for g in common]]

    # --- ngưỡng chất lượng theo fold: dữ liệu SẠCH của người KHÔNG thuộc fold kiểm tra
    Qc = {k: take("clean", f"q_{k}") for k in QUALITY}
    fo = fold_of[common]
    bounds = {}
    for fi in range(len(folds)):
        ref = fo != fi
        bounds[fi] = fit_bounds({k: v[ref] for k, v in Qc.items()})
    flags = {}
    for c in data:
        Qx = {k: take(c, f"q_{k}") for k in QUALITY}
        fl = np.zeros(len(common), bool)
        for fi in range(len(folds)):
            m = fo == fi
            f, _ = flag_quality({k: v[m] for k, v in Qx.items()}, bounds[fi])
            fl[m] = f
        flags[c] = fl
    rep["yawdd"]["flag_rate"] = {c: float(flags[c].mean()) for c in data}
    rep["yawdd"]["bounds"] = {str(fi): b for fi, b in bounds.items()}

    # --- H1: tín hiệu đầu vào bị méo bao nhiêu so với bản sạch (cùng quy trình)
    eye0 = take("clean", "eye")
    full0 = take("clean", "full").astype(np.float32)
    face0 = take("clean", "face").astype(np.float32)
    h1 = {}
    for c in data:
        e = take(c, "eye")
        h1[c] = {"physio_rel": _rel_change(e[..., 4:7], eye0[..., 4:7]),
                 "ear_abs": float(np.abs(e[..., 4:6] - eye0[..., 4:6]).mean()),
                 "mar_abs": float(np.abs(e[..., 6] - eye0[..., 6]).mean()),
                 "face_ratio": float((np.abs(e).sum(-1) > 0).mean()),
                 "cnn_full_rel": _rel_change(take(c, "full").astype(np.float32), full0),
                 "cnn_face_rel": _rel_change(take(c, "face").astype(np.float32), face0)}
    rep["yawdd"]["h1"] = h1

    # --- H2: mô hình (huấn luyện SẠCH) trên đầu vào có nhiễu
    dev = torch.device("cpu")
    res = {}
    yv = y_all[common]
    for c in data:
        full = torch.from_numpy(take(c, "full").astype(np.float32))
        face = torch.from_numpy(take(c, "face").astype(np.float32))
        eye_np = take(c, "eye")
        eye = torch.from_numpy(eye_np)
        st_np = batch_temporal_stats(eye_np)
        st = torch.from_numpy(st_np)
        X = {"full": full, "face": face, "eye": eye, "stats": st}
        preds = {}
        for name in YAWDD_MODELS:
            for seed in YAWDD_SEEDS:
                for fi in range(len(folds)):
                    ckp = os.path.join(WORK, "models", f"yawdd_{name}_f{fi}_s{seed}.pt")
                    m = fo == fi
                    if not os.path.exists(ckp) or not m.any():
                        continue
                    ck = torch.load(ckp, map_location="cpu", weights_only=False)
                    mdl = build_yawdd_model(Y, ck)
                    with torch.no_grad():
                        outs_n, outs_o = [], []
                        ii = np.where(m)[0]
                        for s in range(0, len(ii), 256):
                            b = ii[s:s + 256]
                            n_, o_ = yawdd_forward(mdl, [X[k][b] for k in ck["streams"]], ck["streams"])
                            outs_n.append(n_.argmax(1).numpy())
                            outs_o.append(o_.argmax(1).numpy())
                    pn, po = np.concatenate(outs_n), np.concatenate(outs_o)
                    preds.setdefault((name, seed), {})[fi] = (ii, pn, po)
        for seed in YAWDD_SEEDS:
            for fi in range(len(folds)):
                hp = os.path.join(WORK, "models", f"yawdd_hgb_f{fi}_s{seed}.pkl")
                m = fo == fi
                if os.path.exists(hp) and m.any():
                    clf = pickle.load(open(hp, "rb"))
                    ii = np.where(m)[0]
                    p = clf.predict(st_np[ii])
                    preds.setdefault(("hgb", seed), {})[fi] = (ii, p, p)
        out = {}
        fl = flags[c]
        for (name, seed), byf in preds.items():
            for fi, (ii, pn, po) in byf.items():
                variants = {name: pn}
                if name in ("E_quad_gated_feature", "I_quad_gated_logit"):
                    tag = name[0] + "+switch"
                    variants[tag] = np.where(fl[ii], po, pn)
                    variants[name[0] + "_physio_off"] = po
                for vn, pp in variants.items():
                    mm = metrics(yv[ii], pp, 3)
                    out.setdefault(vn, {"acc": [], "macro_f1": []})
                    out[vn]["acc"].append(mm["acc"])
                    out[vn]["macro_f1"].append(mm["macro_f1"])
        # hệ thống chuyển luồng F -> C khi chất lượng kém (tham khảo)
        if ("F_eye_stats_concat", 42) in preds and ("C_appearance_only", 42) in preds:
            for seed in YAWDD_SEEDS:
                bf, bc = preds.get(("F_eye_stats_concat", seed)), preds.get(("C_appearance_only", seed))
                if not bf or not bc:
                    continue
                for fi in bf:
                    if fi not in bc:
                        continue
                    ii, pf, _ = bf[fi]
                    _, pc, _ = bc[fi]
                    mm = metrics(yv[ii], np.where(fl[ii], pc, pf), 3)
                    out.setdefault("F->C switch", {"acc": [], "macro_f1": []})
                    out["F->C switch"]["acc"].append(mm["acc"])
                    out["F->C switch"]["macro_f1"].append(mm["macro_f1"])
        res[c] = {k: {"acc": _ms(v["acc"]), "macro_f1": _ms(v["macro_f1"])} for k, v in out.items()}
        if c == "clean":
            # Phần A trên dữ liệu sạch trích lại: theo nhóm kính, kèm công tắc
            grp = np.array([_look_group(ids[g].rsplit("#w", 1)[0]) for g in common])
            pa = {}
            for (name, seed), byf in preds.items():
                for fi, (ii, pn, po) in byf.items():
                    vs = {name: pn}
                    if name in ("E_quad_gated_feature", "I_quad_gated_logit"):
                        vs[name[0] + "+switch"] = np.where(fl[ii], po, pn)
                    for vn, pp in vs.items():
                        for gname in np.unique(grp):
                            k = grp[ii] == gname
                            if k.sum() < 5:
                                continue
                            mm = metrics(yv[ii][k], pp[k], 3)
                            pa.setdefault(vn, {}).setdefault(gname, []).append(mm["macro_f1"])
            rep["yawdd"]["partA_clean_by_group"] = {v: {g: _ms(x) for g, x in d.items()}
                                                    for v, d in pa.items()}
            rep["yawdd"]["partA_flag_rate_by_group"] = {
                g: float(fl[grp == g].mean()) for g in sorted(set(grp.tolist()))}
            rep["yawdd"]["partA_face_ratio_by_group"] = {
                g: float((np.abs(eye_np[grp == g]).sum(-1) > 0).mean()) for g in sorted(set(grp.tolist()))}
    rep["yawdd"]["h2"] = res


def report_partA_thesis(rep):
    """Phần A: tách dự đoán CÓ SẴN của lần chạy trong luận văn theo nhóm kính (không chạy gì mới)."""
    import yawdd_data as D
    meta = D.load_meta()
    ids = [str(c) for c in meta["chunk_ids"]]
    eye = D.load_stream("eye")
    grp_of = {c: _look_group(c.rsplit("#w", 1)[0]) for c in ids}
    out = {}
    for name in ["F_eye_stats_concat", "E_quad_gated_feature", "I_quad_gated_logit",
                 "A_tri_concat", "C_appearance_only"]:
        for seed in YAWDD_SEEDS:
            yy, pp, gg = [], [], []
            for fi in range(5):
                r = read_thesis_preds(name, fi, seed)
                if r is None:
                    continue
                pid, p, yt = r
                yy.append(yt)
                pp.append(p)
                gg += [grp_of.get(c, "?") for c in pid]
            if not yy:
                continue
            yy, pp, gg = np.concatenate(yy), np.concatenate(pp), np.array(gg)
            for g in np.unique(gg):
                k = gg == g
                m = metrics(yy[k], pp[k], 3)
                out.setdefault(name, {}).setdefault(g, {"acc": [], "macro_f1": [], "n": int(k.sum())})
                out[name][g]["acc"].append(m["acc"])
                out[name][g]["macro_f1"].append(m["macro_f1"])
    rep["partA_thesis"] = {n: {g: {"acc": _ms(v["acc"]), "macro_f1": _ms(v["macro_f1"]), "n": v["n"]}
                               for g, v in d.items()} for n, d in out.items()}
    grp = np.array([grp_of[c] for c in ids])
    det = (np.abs(eye).sum(-1) > 0)
    ear = eye[..., 4:6].mean(-1)
    rep["partA_signal"] = {g: {"n_chunks": int((grp == g).sum()),
                               "face_ratio": float(det[grp == g].mean()),
                               "ear_mean": float(ear[grp == g][det[grp == g]].mean()),
                               "ear_temporal_std": float(np.nanmean(
                                   [ear[i][det[i]].std() if det[i].sum() > 1 else np.nan
                                    for i in np.where(grp == g)[0]]))}
                           for g in sorted(set(grp.tolist()))}


def _boot_ci(y, p, K, n=1000, seed=0):
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y))
        v.append(f1_score(y[b], p[b], labels=list(range(K)), average="macro", zero_division=0))
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def report_daisee(rep):
    data = {}
    for cfg in CONFIGS:
        p = os.path.join(WORK, "daisee", f"{cfg}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            data[cfg] = {k: z[k] for k in z.files}
    if "clean" not in data:
        print("DAiSEE: chưa có cấu hình clean -> bỏ qua")
        return
    cl = data["clean"]
    val = ~cl["is_test"]
    bounds = fit_bounds({k: cl[f"q_{k}"][val] for k in QUALITY})
    test_ids = set(cl["gidx"][cl["is_test"]].tolist())
    for c in data:
        test_ids &= set(data[c]["gidx"].tolist())
    common = np.array(sorted(test_ids), np.int64)

    def take(c, key):
        d = data[c]
        pos = {g: i for i, g in enumerate(d["gidx"].tolist())}
        return d[key][[pos[g] for g in common]]

    y = take("clean", "y")
    eye0, emb0 = take("clean", "eye"), take("clean", "emb")
    out = {"n_clips": int(len(common)), "bounds": bounds, "flag_rate": {}, "h1": {}, "h2": {},
           "compress_method_by_cfg": {c: str(data[c]["compress_method"]) for c in data}}
    for c in data:
        Q = {k: take(c, f"q_{k}") for k in QUALITY}
        fl, why = flag_quality(Q, bounds)
        out["flag_rate"][c] = float(fl.mean())
        e = take(c, "eye")
        out["h1"][c] = {"physio_rel": _rel_change(e[..., 4:7], eye0[..., 4:7]),
                        "face_ratio": float((np.abs(e).sum(-1) > 0).mean()),
                        "cnn_face_rel": _rel_change(take(c, "emb"), emb0)}
        p_net, p0, plr = take(c, "p_net"), take(c, "p_net_nophys"), take(c, "p_lr")
        preds = {"logreg": plr.argmax(1), "daiseenet": p_net.argmax(1),
                 "daiseenet+switch": np.where(fl, p0.argmax(1), p_net.argmax(1)),
                 "daiseenet_nophys": p0.argmax(1)}
        out["h2"][c] = {}
        for k, pp in preds.items():
            m = metrics(y, pp, 4)
            out["h2"][c][k] = {"acc": m["acc"], "macro_f1": m["macro_f1"],
                               "balanced_acc": m["balanced_acc"], "mf1_ci95": _boot_ci(y, pp, 4)}
    rep["daisee"] = out


def detector_verdict(flag_rate):
    fpr = flag_rate.get("clean", float("nan"))
    det = {}
    for t in TYPES:
        v = [flag_rate[f"{t}_{k}"] for k in (2, 3) if f"{t}_{k}" in flag_rate]
        det[t] = float(np.mean(v)) if v else float("nan")
    n_ok = sum(1 for v in det.values() if np.isfinite(v) and v >= CRIT_DET)
    passed = bool(np.isfinite(fpr) and fpr <= CRIT_FPR and n_ok >= CRIT_TYPES)
    return {"fpr_clean": fpr, "detect_mid_heavy": det, "types_ok": n_ok, "PASS": passed}


def _fmt(d, key="macro_f1"):
    if d is None:
        return "—"
    v = d[key]
    if isinstance(v, dict):
        return f"{v['mean']:.3f} ± {v['std']:.3f}" if v["n"] > 1 else f"{v['mean']:.3f}"
    return f"{v:.3f}"


def make_figures(rep, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  (không vẽ hình: {exc})")
        return []
    files = []
    for ds, models, h1keys in [
        ("yawdd", ["F_eye_stats_concat", "hgb", "E_quad_gated_feature", "E+switch",
                   "I+switch", "C_appearance_only"],
         [("physio_rel", "Sinh lý (EAR, MAR)"), ("cnn_full_rel", "CNN toàn khung"),
          ("cnn_face_rel", "CNN khuôn mặt")]),
        ("daisee", ["logreg", "daiseenet", "daiseenet+switch"],
         [("physio_rel", "Sinh lý (EAR, MAR)"), ("cnn_face_rel", "CNN khuôn mặt")]),
    ]:
        if ds not in rep:
            continue
        R = rep[ds]
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharey="row")
        for j, t in enumerate(TYPES):
            xs = [0, 1, 2, 3]
            cfgs = ["clean"] + [f"{t}_{k}" for k in (1, 2, 3)]
            ax = axes[0, j]
            for key, lab in h1keys:
                ys = [R["h1"][c][key] if c in R["h1"] else np.nan for c in cfgs]
                ax.plot(xs, ys, marker="o", label=lab)
            ax.set_title(TYPE_VI[t], fontsize=10)
            ax.set_xticks(xs)
            ax.set_xticklabels(["sạch"] + LEVEL_VI[t], fontsize=8)
            ax.grid(alpha=0.3)
            ax = axes[1, j]
            for mname in models:
                ys = []
                for c in cfgs:
                    d = R["h2"].get(c, {}).get(mname)
                    if d is None:
                        ys.append(np.nan)
                    else:
                        v = d["macro_f1"]
                        ys.append(v["mean"] if isinstance(v, dict) else v)
                ax.plot(xs, ys, marker="o", label=MODEL_VI.get(mname, mname))
            ax.set_xticks(xs)
            ax.set_xticklabels(["sạch"] + LEVEL_VI[t], fontsize=8)
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("Độ thay đổi tương đối\nso với bản sạch")
        axes[1, 0].set_ylabel("Macro-F1")
        axes[0, 3].legend(fontsize=8, loc="upper left")
        axes[1, 3].legend(fontsize=7, loc="lower left")
        fig.suptitle({"yawdd": "YawDD (5 fold theo người)", "daisee": "DAiSEE (972 clip kiểm tra)"}[ds])
        fig.tight_layout()
        p = os.path.join(outdir, f"fig_{ds}.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        files.append(p)
    return files


def write_markdown(rep, outdir):
    L = ["# Case study: đầu vào bị nhiễu — kết quả", "",
         "Mọi mô hình huấn luyện trên dữ liệu SẠCH; nhiễu chỉ áp lên tập kiểm tra. "
         "Macro-F1; YawDD là trung bình ± độ lệch chuẩn qua 5 fold × 3 seed trên các đoạn được chọn "
         "(xen kẽ); DAiSEE là một tập kiểm tra.", ""]
    for ds, models in [("yawdd", ["F_eye_stats_concat", "hgb", "E_quad_gated_feature", "E+switch",
                                  "I_quad_gated_logit", "I+switch", "A_tri_concat",
                                  "C_appearance_only", "F->C switch"]),
                       ("daisee", ["logreg", "daiseenet", "daiseenet+switch", "daiseenet_nophys"])]:
        if ds not in rep:
            continue
        R = rep[ds]
        L += [f"## {ds.upper()}", ""]
        n = R.get("n_chunks", R.get("n_clips"))
        L += [f"Số mẫu ghép cặp: {n}. Phương pháp nén: {R.get('compress_method_by_cfg', {}).get('compress_1', '?')}", ""]
        cfgs = [c for c in CONFIGS if c in R["h2"]]
        L += ["### H2 — Macro-F1 theo cấu hình", "",
              "| Mô hình | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
        for mname in models:
            row = [_fmt(R["h2"][c].get(mname)) for c in cfgs]
            if all(r == "—" for r in row):
                continue
            L.append(f"| {MODEL_VI.get(mname, mname)} | " + " | ".join(row) + " |")
        L += ["", "### H1 — Tín hiệu đầu vào thay đổi bao nhiêu so với bản sạch", "",
              "| Cấu hình | " + " | ".join(R["h1"]["clean"].keys()) + " | tỷ lệ bị gắn cờ |",
              "|---|" + "---|" * (len(R["h1"]["clean"]) + 1)]
        for c in cfgs:
            L.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in R["h1"][c].values())
                     + f" | {R['flag_rate'][c]:.3f} |")
        v = detector_verdict(R["flag_rate"])
        L += ["", f"**Bộ tự nhận biết chất lượng:** báo nhầm trên sạch = {v['fpr_clean']:.3f}; "
              f"phát hiện mức vừa/nặng = " + ", ".join(f"{t} {x:.2f}" for t, x in v["detect_mid_heavy"].items())
              + f"; đạt {v['types_ok']}/4 loại → **{'ĐẠT' if v['PASS'] else 'KHÔNG ĐẠT'}** tiêu chí đặt trước "
              f"(≤ {CRIT_FPR:.0%} báo nhầm, ≥ {CRIT_DET:.0%} phát hiện ở ≥ {CRIT_TYPES}/4 loại).", ""]
    if "partA_thesis" in rep:
        L += ["## Phần A — nhiễu tự nhiên YawDD (kính râm), từ dự đoán CÓ SẴN của luận văn", "",
              "| Mô hình | " + " | ".join(["Không kính", "Kính thường", "Kính râm"]) + " |", "|---|---|---|---|"]
        for name, d in rep["partA_thesis"].items():
            L.append(f"| {MODEL_VI.get(name, name)} | " + " | ".join(
                _fmt(d.get(g)) + (f" (n={d[g]['n']})" if g in d else "")
                for g in ["Không kính", "Kính thường", "Kính râm"]) + " |")
        L += ["", "Tín hiệu sinh lý theo nhóm: " + "; ".join(
            f"{g}: thấy mặt {v['face_ratio']:.3f}, EAR TB {v['ear_mean']:.3f}, dao động EAR {v['ear_temporal_std']:.4f}"
            for g, v in rep["partA_signal"].items()), ""]
    if "yawdd" in rep and "partA_clean_by_group" in rep["yawdd"]:
        R = rep["yawdd"]
        L += ["Trên dữ liệu sạch trích lại (có công tắc): tỷ lệ gắn cờ theo nhóm = "
              + ", ".join(f"{g} {v:.3f}" for g, v in R["partA_flag_rate_by_group"].items()), ""]
        L += ["| Mô hình | Không kính | Kính thường | Kính râm |", "|---|---|---|---|"]
        for name, d in R["partA_clean_by_group"].items():
            L.append(f"| {MODEL_VI.get(name, name)} | " + " | ".join(
                _fmt({"macro_f1": d[g]}) if g in d else "—" for g in ["Không kính", "Kính thường", "Kính râm"]) + " |")
    with open(os.path.join(outdir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def stage_report(smoke):
    rep = {"smoke": smoke, "levels": LEVELS, "criteria": {"fpr": CRIT_FPR, "det": CRIT_DET,
                                                          "types": CRIT_TYPES, "tail": Q_TAIL}}
    ts = os.path.join(WORK, "models", "train_summary.json")
    if os.path.exists(ts):
        s = json.load(open(ts, encoding="utf-8"))
        ag = [v["agree_with_thesis"] for v in s.values() if v.get("agree_with_thesis") is not None]
        rep["train_agreement"] = {"mean": float(np.mean(ag)) if ag else None,
                                  "min": float(np.min(ag)) if ag else None, "n": len(ag)}
    try:
        report_partA_thesis(rep)
    except Exception as exc:
        print(f"  Phần A lỗi: {exc!r}")
    report_daisee(rep)
    report_yawdd(rep)
    for ds in ("yawdd", "daisee"):
        if ds in rep:
            rep[ds]["detector"] = detector_verdict(rep[ds]["flag_rate"])
    outdir = os.path.join(WORK, "report")
    save_json(os.path.join(outdir, "report.json"), rep)
    figs = make_figures(rep, outdir)
    write_markdown(rep, outdir)
    print(open(os.path.join(outdir, "REPORT.md"), encoding="utf-8").read())
    print("Hình:", figs)
    return rep


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["setup", "smoke", "train", "daisee", "yawdd", "report"])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    smoke = args.stage == "smoke"
    set_work(smoke)
    name = f"robust_{args.stage}"
    with Run(name, {"stage": args.stage, "work": WORK, "levels": LEVELS}, __file__,
             extra_files=[YX_PATH, DX_PATH]) as run:
        t0 = time.time()
        if args.stage == "setup":
            stage_setup()
        elif args.stage == "smoke":
            stage_setup()
            stage_train(True)
            stage_daisee(True, workers=args.workers or 2)
            stage_yawdd(True, workers=args.workers or 2)
            stage_report(True)
        elif args.stage == "train":
            stage_train(False)
        elif args.stage == "daisee":
            stage_daisee(False, workers=args.workers or 4)
        elif args.stage == "yawdd":
            stage_yawdd(False, workers=args.workers or 2)
        elif args.stage == "report":
            stage_report(False)
        run.finish({"stage": args.stage, "work": WORK, "sec": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
