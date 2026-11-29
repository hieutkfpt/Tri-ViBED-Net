# -*- coding: utf-8 -*-
"""
bao_cao_nhanh.py — hai thí nghiệm nhanh cho buổi báo cáo (2026-11-09).

(1) DAiSEE — lớp ít mẫu (Rất thấp ~60 đoạn cả bộ):
    --part daisee_shallow : stats-80 (luồng sinh lý), 3 cách gộp nhãn (4 / 3 / 2 lớp),
                            mô hình thường vs cân bằng lớp, + CHỈNH NGƯỠNG trên tập kiểm định
                            (cộng độ lệch log-xác suất từng lớp để tối đa macro-F1);
                            2 giao thức: phép chia theo người hiện tại (train/val/test) và
                            kiểm định chéo 7 phần theo người (mọi mẫu được chấm đúng 1 lần).
    --part daisee_net     : DaiseeNet đã huấn luyện (best_daisee_finetuned.pt): suy luận lại
                            val + test, lưu xác suất, rồi cùng 3 cách gộp nhãn + chỉnh ngưỡng.

(2) Hợp nhất "sinh lý làm chính" (physio-first late fusion):
    p = (1 - w) * p_sinh_lý + w * p_hình_ảnh, w ∈ {0; 0,1; …; 1} CHỌN TRÊN TẬP KIỂM ĐỊNH.
    w = 0 nghĩa là mô hình tự bỏ luồng hình ảnh -> đa luồng không bao giờ kém sinh lý một mình
    trên tập kiểm định, và w chọn được đo đúng mức đóng góp của luồng hình ảnh cho tác vụ đó.
    Ghép sớm (nối đặc trưng) được chạy cùng để đối chiếu.
    --part fusion_uta     : UTA-RLDD, 5 fold theo người, hiệu chỉnh theo người, so với L0.
    --part fusion_yawdd   : YawDD, 5 fold theo người.

    python bao_cao_nhanh.py --part daisee_shallow [--smoke]
"""
import os
import sys
import json
import argparse
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rv2_common import Run, metrics, aggregate, load_pickle, REPO   # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCHEMES = {  # DAiSEE: 0 Rất thấp, 1 Thấp, 2 Cao, 3 Rất cao
    "4lop": ([0, 1, 2, 3], ["Rất thấp", "Thấp", "Cao", "Rất cao"]),
    "3lop": ([0, 0, 1, 2], ["Thấp (gộp)", "Cao", "Rất cao"]),
    "2lop": ([0, 0, 1, 1], ["Không tập trung", "Tập trung"]),
}
W_GRID = np.round(np.arange(0, 1.0001, 0.1), 2)


# ---------------------------------------------------------------------------
# tiện ích
# ---------------------------------------------------------------------------
def full_metrics(y, pred, K, probs=None):
    m = metrics(y, pred, K)
    cm = np.asarray(m["confusion"], dtype=float)
    m["per_class_recall"] = [float(cm[k, k] / cm[k].sum()) if cm[k].sum() else 0.0
                             for k in range(K)]
    if probs is not None and K == 2 and len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score
        m["auc"] = float(roc_auc_score(y, probs[:, 1]))
    return m


def macro_f1(y, pred, K):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def tune_bias(pv, yv, K, rounds=3):
    """Độ lệch b (cộng vào log-xác suất) tối đa macro-F1 trên tập kiểm định. b của lớp đông nhất = 0."""
    lp = np.log(np.clip(pv, 1e-9, 1))
    b = np.zeros(K)
    ref = np.bincount(yv, minlength=K).argmax()
    best = macro_f1(yv, (lp + b).argmax(1), K)
    grid = np.round(np.arange(-3, 6.01, 0.25), 2)
    for _ in range(rounds):
        for k in range(K):
            if k == ref:
                continue
            for g in grid:
                bb = b.copy()
                bb[k] = g
                s = macro_f1(yv, (lp + bb).argmax(1), K)
                if s > best + 1e-9:
                    best, b = s, bb
    return b


def apply_bias(p, b):
    return (np.log(np.clip(p, 1e-9, 1)) + b).argmax(1)


def merge_probs(p4, scheme):
    mp, _ = SCHEMES[scheme]
    K = max(mp) + 1
    out = np.zeros((len(p4), K))
    for c, t in enumerate(mp):
        out[:, t] += p4[:, c]
    return out


def show(tag, m, names):
    rec = " ".join(f"{n}={r:.2f}" for n, r in zip(names, m["per_class_recall"]))
    auc = f" AUC={m['auc']:.3f}" if "auc" in m else ""
    print(f"  {tag:46s} acc={m['acc']:.3f} mF1={m['macro_f1']:.3f} balAcc={m['balanced_acc']:.3f}"
          f"{auc} | recall: {rec}", flush=True)


# ---------------------------------------------------------------------------
# (1a) DAiSEE — mô hình nông trên stats-80
# ---------------------------------------------------------------------------
def daisee_data(smoke):
    if smoke:
        rng = np.random.default_rng(0)
        n, ns = 1400, 70
        subj = np.repeat(np.arange(ns), n // ns)
        y = rng.choice(4, n, p=[0.01, 0.06, 0.48, 0.45])
        X = rng.standard_normal((n, 80)) + 0.4 * y[:, None] * (np.arange(80) < 5)
        sp = {"train": np.where(subj < 50)[0], "val": np.where((subj >= 50) & (subj < 60))[0],
              "test": np.where(subj >= 60)[0]}
        return X.astype(np.float32), y, subj, sp, [str(i) for i in range(n)]
    from physio_features import batch_temporal_stats
    fr = os.path.join(REPO, "daisee_frames")
    sp = load_pickle(os.path.join(fr, "subject_split.pkl"))
    eye = np.asarray(load_pickle(os.path.join(fr, "daisee_eye_all.pkl")), dtype=np.float32)
    X = batch_temporal_stats(eye).astype(np.float32)
    y = np.asarray(sp["labels"], dtype=int)
    subj = np.asarray(sp["subjects"])
    split = {k: np.asarray(sp[k]) for k in ("train", "val", "test")}
    return X, y, subj, split, list(sp["clip_ids"])


def shallow_models(seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "logreg_bal": lambda: make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=5000, class_weight="balanced")),
        "hgb": lambda: HistGradientBoostingClassifier(random_state=seed),
        "hgb_bal": lambda: HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
    }


def daisee_folds(y, subj, split, protocol, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold
    if protocol == "split":
        return [split]
    idx = np.arange(len(y))
    out = []
    for f, (tr_all, te) in enumerate(StratifiedGroupKFold(7, shuffle=True, random_state=seed)
                                     .split(idx, y, groups=subj)):
        a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed + f)
                    .split(tr_all, y[tr_all], groups=subj[tr_all]))
        out.append({"train": tr_all[a], "val": tr_all[b], "test": te})
    for f in out:
        s = {k: set(subj[v]) for k, v in f.items()}
        assert not (s["train"] & s["test"]) and not (s["val"] & s["test"]) and not (s["train"] & s["val"])
    return out


def run_daisee_shallow(run, smoke):
    X, y4, subj, split, ids = daisee_data(smoke)
    print(f"DAiSEE: N={len(y4)} phân bố={np.bincount(y4, minlength=4).tolist()} người={len(set(subj))}")
    res = {}
    for protocol in ("split", "cv7"):
        folds = daisee_folds(y4, subj, split, protocol)
        for scheme, (mp, names) in SCHEMES.items():
            y = np.asarray(mp)[y4]
            K = max(mp) + 1
            print(f"\n--- {protocol} | {scheme} ({len(folds)} phần) phân bố={np.bincount(y, minlength=K).tolist()}")
            for mname, mk in shallow_models(42).items():
                pooled = {"argmax": ([], []), "chinh_nguong": ([], [])}
                pooled_p = []
                for f in folds:
                    tr, va, te = f["train"], f["val"], f["test"]
                    mdl = mk()
                    mdl.fit(X[tr], y[tr])
                    pv, pt = mdl.predict_proba(X[va]), mdl.predict_proba(X[te])
                    if pv.shape[1] < K:       # lớp vắng trong train (chỉ khi smoke)
                        continue
                    b = tune_bias(pv, y[va], K)
                    pooled["argmax"][0].append(y[te]); pooled["argmax"][1].append(pt.argmax(1))
                    pooled["chinh_nguong"][0].append(y[te]); pooled["chinh_nguong"][1].append(apply_bias(pt, b))
                    pooled_p.append(pt)
                if not pooled_p:
                    continue
                P = np.concatenate(pooled_p)
                for mode, (yy, pp) in pooled.items():
                    yy, pp = np.concatenate(yy), np.concatenate(pp)
                    m = full_metrics(yy, pp, K, P)
                    key = f"{protocol}|{scheme}|{mname}|{mode}"
                    res[key] = m
                    show(key, m, names)
    run.save_json("daisee_shallow.json", res)
    return res


# ---------------------------------------------------------------------------
# (1b) DAiSEE — DaiseeNet đã huấn luyện, chỉnh ngưỡng hậu kỳ
# ---------------------------------------------------------------------------
def run_daisee_net(run, smoke):
    import torch
    from torch.utils.data import DataLoader
    ws = os.path.join(REPO, "daisee_workspace")
    sys.path.insert(0, ws)
    sys.path.insert(0, REPO)
    import daisee_finetune as DF
    from physio_features import batch_temporal_stats
    fr = os.path.join(REPO, "daisee_frames")
    ck = torch.load(os.path.join(REPO, "daisee_models", "best_daisee_finetuned.pt"),
                    map_location="cpu", weights_only=False)
    a = ck["args"]
    sp = load_pickle(os.path.join(fr, "subject_split.pkl"))
    labels = np.asarray(sp["labels"])
    eye = load_pickle(os.path.join(fr, "daisee_eye_all.pkl"))
    stats = batch_temporal_stats(eye)
    mu, sd = stats[sp["train"]].mean(0), stats[sp["train"]].std(0) + 1e-6
    stats = ((stats - mu) / sd).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DF.DaiseeNet(a["backbone"], a["freeze_until"], stats_dim=stats.shape[1],
                         use_physio=not a.get("no_physio", False)).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"DaiseeNet nạp xong (test_acc lưu trong checkpoint = {ck.get('test_acc')}) | {dev}", flush=True)
    probs = {}
    for part in ("val", "test"):
        ii = np.asarray(sp[part])
        if smoke:
            ii = ii[:16]
        ds = DF.DaiseeClipDataset(fr, ii, labels, stats, train=False)
        dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        out = []
        with torch.no_grad():
            for k, (clip, st, _y) in enumerate(dl):
                with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                    o = model(clip.to(dev), st.to(dev))
                out.append(torch.softmax(o.float(), 1).cpu().numpy())
                if (k + 1) % 50 == 0:
                    print(f"  {part}: {(k + 1) * 8}/{len(ii)}", flush=True)
        probs[part] = (ii, np.concatenate(out))
    np.savez(run.path("daiseenet_probs.npz"), val_idx=probs["val"][0], val_p=probs["val"][1],
             test_idx=probs["test"][0], test_p=probs["test"][1])
    res = {}
    for scheme, (mp, names) in SCHEMES.items():
        K = max(mp) + 1
        pv, pt = merge_probs(probs["val"][1], scheme), merge_probs(probs["test"][1], scheme)
        yv, yt = np.asarray(mp)[labels[probs["val"][0]]], np.asarray(mp)[labels[probs["test"][0]]]
        b = tune_bias(pv, yv, K)
        for mode, pred in (("argmax", pt.argmax(1)), ("chinh_nguong", apply_bias(pt, b))):
            m = full_metrics(yt, pred, K, pt)
            m["bias"] = b.tolist()
            key = f"DaiseeNet|{scheme}|{mode}"
            res[key] = m
            show(key, m, names)
    run.save_json("daisee_net.json", res)
    return res


# ---------------------------------------------------------------------------
# (2) Hợp nhất sinh lý làm chính
# ---------------------------------------------------------------------------
def fusion_eval(physio_X, app_X, y, folds, K, evaluate, seed=42, tag=""):
    """Trả về {cấu hình: [đánh giá từng fold]} và danh sách w chọn được."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = {k: [] for k in ("sinh_ly", "hinh_anh", "ghep_som", "hop_nhat_sinh_ly_chinh")}
    ws = []
    for fi, f in enumerate(folds):
        tr, va, te = f["train"], f["val"], f["test"]
        P = HistGradientBoostingClassifier(random_state=seed).fit(physio_X[tr], y[tr])
        A = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PCA(n_components=min(128, len(tr) - 1), random_state=seed),
                          LogisticRegression(max_iter=3000, C=0.1)).fit(app_X[tr], y[tr])
        pca_e = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              PCA(n_components=min(32, len(tr) - 1), random_state=seed)).fit(app_X[tr])
        E = HistGradientBoostingClassifier(random_state=seed).fit(
            np.concatenate([physio_X[tr], pca_e.transform(app_X[tr])], 1), y[tr])
        pv_p, pv_a = P.predict_proba(physio_X[va]), A.predict_proba(app_X[va])
        scores = [((pv_p * (1 - w) + pv_a * w).argmax(1) == y[va]).mean() for w in W_GRID]
        w = float(W_GRID[int(np.argmax(np.round(scores, 6)))])   # hoà -> w nhỏ nhất
        ws.append(w)
        pt_p, pt_a = P.predict_proba(physio_X[te]), A.predict_proba(app_X[te])
        pt_e = E.predict_proba(np.concatenate([physio_X[te], pca_e.transform(app_X[te])], 1))
        for k, pr in (("sinh_ly", pt_p), ("hinh_anh", pt_a), ("ghep_som", pt_e),
                      ("hop_nhat_sinh_ly_chinh", pt_p * (1 - w) + pt_a * w)):
            out[k].append(evaluate(te, pr))
        print(f"  {tag} fold {fi}: w hình ảnh chọn trên kiểm định = {w:.1f} | "
              + " ".join(f"{k}={out[k][-1]['chunk']['acc']:.3f}" for k in out), flush=True)
    return out, ws


def summarize_fusion(run, name, out, ws, levels):
    summ = {k: {lv: aggregate([e[lv] for e in v]) for lv in levels} for k, v in out.items()}
    print(f"\n=== {name}: TỔNG HỢP (mean ± std qua fold) | w hình ảnh chọn được: {ws} ===")
    for k, s in summ.items():
        print(f"  {k:24s} " + "  ".join(f"{lv}={s[lv]['acc']['mean']:.3f}±{s[lv]['acc']['std']:.3f}"
                                        f" (mF1 {s[lv]['macro_f1']['mean']:.3f})" for lv in levels), flush=True)
    run.save_json(f"{name}.json", {"summary": summ, "w_selected": ws})
    return summ


def run_fusion_uta(run, smoke):
    import uta_calib as C
    d = C.load_all(smoke, need_deep=True)
    cal = C.calib_mask(d)
    folds = C.folds_without_calib(d, cal)
    subj = d["subject"]
    F = C.build_features(d, cal)
    physio = F["stats80_cal"]
    app = np.concatenate([np.asarray(d["full"], dtype=np.float32).mean(1),
                          np.asarray(d["face"], dtype=np.float32).mean(1)], 1)
    app = C.subject_zscore(app, subj, cal)
    print(f"UTA: physio {physio.shape}, hình ảnh (trung bình theo thời gian, hiệu chỉnh) {app.shape}", flush=True)
    y = d["L0"]
    ev = lambda te, pr: C.evaluate_levels(d, te, pr, y, (0, 1, 2))
    out, ws = fusion_eval(physio, app, y, folds, 3, ev, tag="UTA")
    return summarize_fusion(run, "fusion_uta", out, ws, ("chunk", "minute", "video"))


def run_fusion_yawdd(run, smoke):
    from physio_features import batch_temporal_stats
    if smoke:
        rng = np.random.default_rng(3)
        n = 600
        y = rng.integers(0, 3, n)
        subj = rng.integers(0, 30, n)
        eye = rng.random((n, 60, 8)).astype(np.float32) + 0.3 * y[:, None, None]
        full = rng.standard_normal((n, 60, 64)).astype(np.float16)
        face = rng.standard_normal((n, 60, 64)).astype(np.float16)
        from sklearn.model_selection import StratifiedGroupKFold
        folds = []
        for f, (tr_all, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.arange(n), y, subj)):
            a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=f).split(tr_all, y[tr_all], subj[tr_all]))
            folds.append({"train": tr_all[a], "val": tr_all[b], "test": te})
    else:
        import yawdd_data as Y
        meta = Y.load_meta()
        y = meta["labels"]
        eye = Y.load_stream("eye")
        full = Y.load_stream("full", dtype=np.float16)
        face = Y.load_stream("face", dtype=np.float16)
        folds = Y.get_folds(meta, "subject")
    physio = batch_temporal_stats(eye)
    app = np.concatenate([np.asarray(full, dtype=np.float32).mean(1),
                          np.asarray(face, dtype=np.float32).mean(1)], 1)
    del full, face
    print(f"YawDD: N={len(y)} physio {physio.shape} hình ảnh {app.shape}", flush=True)
    ev = lambda te, pr: {"chunk": full_metrics(y[te], pr.argmax(1), 3)}
    out, ws = fusion_eval(physio, app, y, folds, 3, ev, tag="YawDD")
    return summarize_fusion(run, "fusion_yawdd", out, ws, ("chunk",))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["daisee_shallow", "daisee_net", "fusion_uta", "fusion_yawdd"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    fn = {"daisee_shallow": run_daisee_shallow, "daisee_net": run_daisee_net,
          "fusion_uta": run_fusion_uta, "fusion_yawdd": run_fusion_yawdd}[args.part]
    with Run(f"bcn_{args.part}" + ("_SMOKE" if args.smoke else ""), vars(args), __file__) as run:
        res = fn(run, args.smoke)
        run.finish({"part": args.part, "n_keys": len(res)})


if __name__ == "__main__":
    main()
