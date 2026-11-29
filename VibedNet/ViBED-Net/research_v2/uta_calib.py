# -*- coding: utf-8 -*-
"""
uta_calib.py — cải thiện nhận diện buồn ngủ trên NGƯỜI MỚI (UTA-RLDD) theo đúng giao thức của
tác giả bộ dữ liệu [Ghoddoosian et al., 2019], vẫn chia 5 fold theo người, nhãn đích là L0.

Ba kỹ thuật (đều không làm rò rỉ người):
  (1) ĐẶC TRƯNG CHỚP MẮT ở đủ khung hình (uta_series.py): tần suất, thời lượng, biên độ, vận tốc
      mở/nhắm mắt, PERCLOS, số lần nhắm lâu... — thay vì chuỗi 60 khung (≈6 khung/giây).
  (2) HIỆU CHỈNH THEO NGƯỜI: với mỗi người, 1/3 ĐẦU video Tỉnh táo dùng làm mẫu hiệu chỉnh
      (mức mở mắt nền, trung bình/độ lệch chuẩn của đặc trưng); các đoạn này bị LOẠI khỏi
      huấn luyện/kiểm định/kiểm tra. Mô phỏng việc người dùng hiệu chỉnh vài phút đầu ca làm việc.
  (3) QUYẾT ĐỊNH THEO CỬA SỔ DÀI: ngoài mức đoạn 10 s, báo cáo cửa sổ 1 phút (6 đoạn liên tiếp,
      trung bình xác suất) và cả video (như bài gốc: bỏ phiếu trên toàn video).

    python uta_calib.py --part shallow      # mô hình nông, nhanh (CPU)
    python uta_calib.py --part deep         # LSTM sinh lý / ba luồng đã hiệu chỉnh (GPU)
    python uta_calib.py --part shallow --smoke
"""
import os
import sys
import csv
import json
import time
import argparse

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

from rv2_common import Run, metrics, aggregate, set_seed, REPO

K = 3
WIN = 6                        # 6 đoạn x 10 s = 1 phút
BLINK_MAX_S = 0.5              # nhắm > 0,5 s coi là nhắm lâu / vi ngủ
CLOSE_RATIO = 0.70             # nhắm khi EAR < 0,70 x mức mở mắt nền
BLINK_NAMES = ["blink_rate", "blink_dur_mean", "blink_dur_std", "blink_amp_mean",
               "open_vel_mean", "close_vel_mean", "perclos", "long_closures", "max_closure_s",
               "ear_mean_rel", "ear_std_rel", "ear_p10_rel", "mar_mean", "mar_max", "mar_p90",
               "yawn_frac", "pitch_mean", "pitch_std", "pitch_range", "face_ratio"]


# ---------------------------------------------------------------------------
# Đặc trưng chớp mắt từ chuỗi đủ khung
# ---------------------------------------------------------------------------
def _runs(mask):
    """Các đoạn liên tiếp True -> list (start, end_exclusive)."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def open_level(series):
    ear = np.nanmean(series[:, :2], axis=1)
    ear = ear[np.isfinite(ear)]
    return float(np.percentile(ear, 90)) if len(ear) >= 5 else np.nan


def blink_features(series, fps, open_lv):
    """series (T,6): EAR_L, EAR_R, MAR, pitch, face, t. Trả vector theo BLINK_NAMES."""
    out = np.full(len(BLINK_NAMES), np.nan, dtype=np.float32)
    if series is None or len(series) < 10 or not np.isfinite(open_lv) or open_lv <= 0:
        return out
    fps = fps if fps and fps > 1 else 30.0
    face = series[:, 4] > 0.5
    out[19] = face.mean()
    if face.sum() < 10:
        return out
    ear = np.nanmean(series[:, :2], axis=1)
    idx = np.arange(len(ear))
    ear = np.interp(idx, idx[face], ear[face])            # nội suy khung mất mặt ngắn
    rel = ear / open_lv
    closed = rel < CLOSE_RATIO
    runs = _runs(closed)
    dur_s, amp, vo, vc, long_n, max_cl = [], [], [], [], 0, 0.0
    for a, b in runs:
        d = (b - a) / fps
        max_cl = max(max_cl, d)
        if d > BLINK_MAX_S:
            long_n += 1
            continue
        seg = rel[a:b]
        k = a + int(np.argmin(seg))
        amp.append(1.0 - rel[k])
        e = min(b + 1, len(rel) - 1)
        s = max(a - 1, 0)
        vo.append((rel[e] - rel[k]) / max((e - k) / fps, 1.0 / fps))
        vc.append((rel[s] - rel[k]) / max((k - s) / fps, 1.0 / fps))
        dur_s.append(d)
    minutes = len(ear) / fps / 60.0
    out[0] = len(dur_s) / max(minutes, 1e-6)
    out[1] = np.mean(dur_s) if dur_s else 0.0
    out[2] = np.std(dur_s) if dur_s else 0.0
    out[3] = np.mean(amp) if amp else 0.0
    out[4] = np.mean(vo) if vo else 0.0
    out[5] = np.mean(vc) if vc else 0.0
    out[6] = closed.mean()
    out[7] = long_n
    out[8] = max_cl
    out[9], out[10], out[11] = rel.mean(), rel.std(), np.percentile(rel, 10)
    mar = series[face, 2]
    pit = series[face, 3]
    out[12], out[13], out[14] = mar.mean(), mar.max(), np.percentile(mar, 90)
    out[15] = (mar > 0.5).mean()
    out[16], out[17] = pit.mean(), pit.std()
    out[18] = np.percentile(pit, 95) - np.percentile(pit, 5)
    return out


# ---------------------------------------------------------------------------
# Dữ liệu + hiệu chỉnh
# ---------------------------------------------------------------------------
def load_all(smoke, need_deep):
    import uta_cv as U
    d = U.load_data(smoke)
    n = len(d["L0"])
    if smoke:
        rng = np.random.default_rng(1)
        # 12 đoạn mỗi người: 4 đoạn mỗi video -> chỉ số đoạn 0..3 trong mỗi video
        d["chunk"] = np.tile(np.arange(4), n // 4)
        series = []
        for i in range(n):
            T = 300
            t = np.arange(T) / 30.0
            ear = 0.3 - 0.05 * d["L0"][i] + 0.01 * rng.standard_normal(T)
            ear[rng.random(T) < 0.03 * (1 + d["L0"][i])] = 0.08
            s = np.stack([ear, ear, 0.2 + 0.05 * rng.random(T), 1 + 0.02 * rng.standard_normal(T),
                          np.ones(T), t], 1).astype(np.float32)
            series.append(s)
        fps = np.full(n, 30.0)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from uta_build import read_index, out_dir
        idx = read_index(out_dir(False))
        pos = {s: i for i, s in enumerate(idx["sample_id"])}
        d["chunk"] = np.array([idx["chunk"][pos[s]] for s in d["sample_id"]])
        od = out_dir(False)
        meta = {}
        with open(os.path.join(od, "series_meta.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[int(r["sample_id"])] = float(r["fps"])
        series, fps = [], []
        for s in d["sample_id"]:
            p = os.path.join(od, "series", f"{int(s)}.npy")
            series.append(np.load(p) if os.path.exists(p) else None)
            fps.append(meta.get(int(s), 30.0))
        fps = np.array(fps)
        miss = sum(x is None for x in series)
        print(f"series: thiếu {miss}/{n} đoạn", flush=True)
    d["series"], d["fps"] = series, fps
    if not need_deep:
        d.pop("full", None)
        d.pop("face", None)
    return d


def calib_mask(d, y=None):
    """1/3 đầu (theo thứ tự đoạn) video Tỉnh táo (nhãn 0) của mỗi người."""
    y = d["L0"] if y is None else y
    m = np.zeros(len(y), bool)
    for s in np.unique(d["subject"]):
        ids = np.where((d["subject"] == s) & (y == 0))[0]
        if len(ids) == 0:
            continue                    # người không có video Tỉnh táo -> dùng thống kê chung
        ids = ids[np.argsort(d["chunk"][ids])]
        m[ids[:max(1, int(np.ceil(len(ids) / 3)))]] = True
    return m


def subject_zscore(X, subj, cal, eps=1e-6):
    """Chuẩn hoá theo người bằng thống kê của các mẫu hiệu chỉnh của chính người đó.
    Người không có mẫu hiệu chỉnh -> dùng thống kê chung của mọi mẫu hiệu chỉnh.
    Độ lệch chuẩn được chặn dưới bởi 10 % độ lệch chuẩn chung để tránh chia cho ~0."""
    X = np.asarray(X, dtype=np.float32)
    out = np.empty_like(X)
    g_mu = np.nanmean(X[cal], axis=0)
    g_sd = np.nanstd(X[cal], axis=0)
    floor = 0.1 * np.where(np.isfinite(g_sd), g_sd, 0) + eps
    for s in np.unique(subj):
        m = subj == s
        ref = X[m & cal]
        if len(ref) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(ref, axis=0)
                sd = np.nanstd(ref, axis=0)
            mu = np.where(np.isfinite(mu), mu, g_mu)
            sd = np.where(np.isfinite(sd), sd, g_sd)
        else:
            mu, sd = g_mu, g_sd
        out[m] = (X[m] - mu) / np.maximum(sd, floor)
    return out


def build_features(d, cal):
    n = len(d["L0"])
    subj = d["subject"]
    # mức mở mắt: từng đoạn (không hiệu chỉnh) và theo người (hiệu chỉnh)
    lv_chunk = np.array([open_level(s) if s is not None else np.nan for s in d["series"]])
    lv_subj = {s: np.nanmedian(lv_chunk[(subj == s) & cal]) for s in np.unique(subj)}
    B_raw = np.stack([blink_features(d["series"][i], d["fps"][i], lv_chunk[i]) for i in range(n)])
    B_cal = np.stack([blink_features(d["series"][i], d["fps"][i], lv_subj[subj[i]]) for i in range(n)])
    F = {"stats80": d["stats"], "blink": B_raw,
         "stats80_cal": subject_zscore(d["stats"], subj, cal),
         "blink_cal": subject_zscore(B_cal, subj, cal)}
    F["stats80+blink"] = np.concatenate([F["stats80"], F["blink"]], 1)
    F["stats80+blink_cal"] = np.concatenate([F["stats80_cal"], F["blink_cal"]], 1)
    # bỏ 4 kênh vị trí mống mắt (phụ thuộc vị trí camera/người ngồi): còn EAR trái/phải, MAR, cúi đầu
    noiris = np.array([k for k in range(80) if (k % 8) >= 4])
    F["stats40_noiris_cal"] = F["stats80_cal"][:, noiris]
    F["stats40_noiris+blink_cal"] = np.concatenate([F["stats40_noiris_cal"], F["blink_cal"]], 1)
    return F


def calibrate_sequences(d, cal, clip=10.0):
    """Hiệu chỉnh chuỗi theo người cho mô hình sâu: z-score từng chiều theo mẫu hiệu chỉnh.
    Tính bằng float32, chặn dưới độ lệch chuẩn (10 % mức chung) và cắt về ±clip trước khi
    ép về kiểu gốc (fp16) -> không còn NaN/inf (lỗi lần chạy 2026-10-22 17:42)."""
    subj = d["subject"]
    out = {}
    cal_ids = np.where(cal)[0]
    for s_name in ("eye", "full", "face"):
        if s_name not in d:
            continue
        A = d[s_name]
        D = A.shape[-1]
        g = np.asarray(A[cal_ids], dtype=np.float32).reshape(-1, D)
        g_mu, g_sd = g.mean(0), g.std(0)
        floor = 0.1 * g_sd + 1e-4
        del g
        R = np.empty(A.shape, dtype=A.dtype)
        for s in np.unique(subj):
            ids = np.where(subj == s)[0]
            rid = np.where((subj == s) & cal)[0]
            if len(rid) >= 2:
                ref = np.asarray(A[rid], dtype=np.float32).reshape(-1, D)
                mu, sd = ref.mean(0), ref.std(0)
            else:
                mu, sd = g_mu, g_sd
            sd = np.maximum(sd, floor)
            for a in range(0, len(ids), 512):
                b = ids[a:a + 512]
                z = (np.asarray(A[b], dtype=np.float32) - mu) / sd
                R[b] = np.clip(z, -clip, clip).astype(A.dtype)
        bad = int((~np.isfinite(np.asarray(R[:64], dtype=np.float32))).sum())
        print(f"hiệu chỉnh chuỗi {s_name}: {A.shape}, giá trị không hữu hạn (64 mẫu đầu) = {bad}", flush=True)
        out[s_name] = R
    return out


# ---------------------------------------------------------------------------
# Đánh giá: đoạn 10 s / cửa sổ 1 phút / cả video
# ---------------------------------------------------------------------------
def evaluate_levels(d, te, probs, labels, classes=(0, 1, 2)):
    classes = tuple(classes)
    kk = len(classes)
    remap = {c: i for i, c in enumerate(classes)}
    y = np.array([remap[v] for v in labels[te]])
    pred = probs.argmax(1)
    res = {"chunk": metrics(y, pred, kk)}
    win_y, win_p, vid_y, vid_p = [], [], [], []
    keys = list(zip(d["subject"][te], d["L0"][te]))
    for key in sorted(set(keys)):
        ids = np.where([k == key for k in keys])[0]
        ids = ids[np.argsort(d["chunk"][te][ids])]
        vid_y.append(y[ids[0]])
        vid_p.append(int(probs[ids].mean(0).argmax()))
        for a in range(0, len(ids), WIN):
            w = ids[a:a + WIN]
            if len(w) < WIN // 2:
                continue
            win_y.append(y[w[0]])
            win_p.append(int(probs[w].mean(0).argmax()))
    res["minute"] = metrics(win_y, win_p, kk)
    res["video"] = metrics(vid_y, vid_p, kk)
    return res


def folds_without_calib(d, cal):
    import uta_cv as U
    folds = U.make_folds(d, "subject")
    return [{k: v[~cal[v]] for k, v in f.items()} for f in folds]


def run_shallow(d, folds, F, write, done, seeds, y=None, tag="", models=("logreg", "hgb")):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    makers = {
        "logreg": lambda s: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(max_iter=5000)),
        "hgb": lambda s: HistGradientBoostingClassifier(random_state=s),
    }
    y = d["L0"] if y is None else y
    # lowvig_vs_drowsy (1 vs 2) là ĐỐI CHỨNG buổi quay: cả hai video đều KHÁC buổi với đoạn hiệu chỉnh
    # (lấy từ video Tỉnh táo), nên "nhận ra cùng buổi quay" không giúp gì; mọi mức vượt 50 % phải
    # đến từ tín hiệu trạng thái thật.
    for task, cls in (("3class", (0, 1, 2)), ("alert_vs_drowsy", (0, 2)), ("lowvig_vs_drowsy", (1, 2))):
        for fname, X in F.items():
            for mname in models:
                mk = makers[mname]
                for fi, f in enumerate(folds):
                    key = (task, fname + tag, mname, fi, seeds[0])
                    if key in done:
                        continue
                    tr, te = f["train"], f["test"]
                    if task != "3class":
                        tr = tr[np.isin(y[tr], cls)]
                        te = te[np.isin(y[te], cls)]
                    mdl = mk(seeds[0])
                    mdl.fit(X[tr], y[tr])
                    pr = mdl.predict_proba(X[te])
                    write(key, te, pr, cls, {}, y)


def run_deep(d, folds, write, done, seeds, smoke):
    import torch
    import uta_cv as U
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build = U.build_torch_modules()
    cal_seq = calibrate_sequences(d, d["_cal"])
    d_cal = dict(d)
    d_cal.update(cal_seq)
    d_cal["stats"] = subject_zscore(d["stats"], d["subject"], d["_cal"])
    print("stats hiệu chỉnh: không hữu hạn =", int((~np.isfinite(d_cal["stats"])).sum()), flush=True)
    grid = [("physio_stats", True), ("physio", True), ("tri", True), ("dual", True),
            ("physio_stats", False), ("tri", False)]
    for mname, use_cal in grid:
        D = d_cal if use_cal else d
        for fi, f in enumerate(folds):
            for seed in seeds:
                key = ("3class", f"{mname}{'_cal' if use_cal else ''}", "lstm", fi, seed)
                if key in done:
                    continue
                t0 = time.time()
                pred, probs, info, _ = U.train_unit(D, f, mname, "nb_lstm", "L0", seed, device,
                                                    build, 1 if smoke else None, return_probs=True)
                info["sec"] = round(time.time() - t0, 1)
                write(key, f["test"], probs, (0, 1, 2), info)
                # đối chứng buổi quay từ cùng xác suất: chỉ đoạn nhãn 1/2, so xác suất lớp 1 với lớp 2
                te = f["test"]
                sub = np.isin(d["L0"][te], (1, 2))
                write(("lowvig_vs_drowsy_from3",) + key[1:], te[sub], probs[sub][:, [1, 2]], (1, 2), {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["shallow", "deep"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    name = f"uta_calib_{args.part}" + ("_SMOKE" if args.smoke else "")
    cfg = {"part": args.part, "seeds": args.seeds, "WIN": WIN, "BLINK_MAX_S": BLINK_MAX_S,
           "CLOSE_RATIO": CLOSE_RATIO, "calibration": "1/3 đầu video Tỉnh táo của mỗi người",
           "target": "L0", "protocol": "5 fold theo người (giống uta_cv)"}
    run = Run(name, cfg, __file__, extra_files=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "uta_cv.py")])
    with run:
        res_path = run.path("results.jsonl")
        done = set()
        if args.resume and os.path.exists(os.path.join(args.resume, "results.jsonl")):
            with open(os.path.join(args.resume, "results.jsonl"), encoding="utf-8") as f, \
                    open(res_path, "w", encoding="utf-8") as g:
                for line in f:
                    done.add(tuple(json.loads(line)["key"]))
                    g.write(line)
        d = load_all(args.smoke, need_deep=(args.part == "deep"))
        cal = calib_mask(d)
        d["_cal"] = cal
        folds = folds_without_calib(d, cal)
        print(f"hiệu chỉnh: {int(cal.sum())} đoạn ({cal.mean():.1%}) bị loại khỏi train/val/test", flush=True)
        for fi, f in enumerate(folds):
            print(f"fold {fi}: train={len(f['train'])} val={len(f['val'])} test={len(f['test'])}", flush=True)

        def write(key, te, probs, cls, info, labels=None):
            ev = evaluate_levels(d, te, probs, d["L0"] if labels is None else labels, cls)
            rec = {"key": list(key), "eval": ev, **info}
            with open(res_path, "a", encoding="utf-8") as g:
                g.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  {key}  đoạn={ev['chunk']['acc']:.3f} (mF1 {ev['chunk']['macro_f1']:.3f})  "
                  f"1 phút={ev['minute']['acc']:.3f}  video={ev['video']['acc']:.3f}", flush=True)

        if args.part == "shallow":
            F = build_features(d, cal)
            nan_rate = {k: float(np.isnan(v).mean()) for k, v in F.items()}
            print("tỷ lệ NaN đặc trưng:", nan_rate, flush=True)
            run_shallow(d, folds, F, write, done, args.seeds)
        else:
            run_deep(d, folds, write, done, args.seeds, args.smoke)

        recs = [json.loads(l) for l in open(res_path, encoding="utf-8")]
        groups = {}
        for r in recs:
            groups.setdefault("|".join(map(str, r["key"][:3])), []).append(r["eval"])
        summary = {g: {lv: aggregate([e[lv] for e in evs]) for lv in ("chunk", "minute", "video")}
                   for g, evs in groups.items()}
        print("\n=== TỔNG HỢP (so với L0, mean ± std qua fold × seed) ===")
        for g, s in sorted(summary.items(), key=lambda kv: -kv[1]["video"]["acc"]["mean"]):
            print(f"{g:40s} đoạn={s['chunk']['acc']['mean']:.3f}±{s['chunk']['acc']['std']:.3f} "
                  f"1phút={s['minute']['acc']['mean']:.3f}±{s['minute']['acc']['std']:.3f} "
                  f"video={s['video']['acc']['mean']:.3f}±{s['video']['acc']['std']:.3f}")
        run.finish({"part": args.part, "summary": summary, "n_units": len(recs)})


if __name__ == "__main__":
    main()
