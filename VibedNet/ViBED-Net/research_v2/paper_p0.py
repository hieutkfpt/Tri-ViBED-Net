# -*- coding: utf-8 -*-
"""
paper_p0.py — các thí nghiệm P0 cho bài báo Applied Intelligence (thêm 2026-11-23).
CHỈ THÊM, không sửa hay ghi đè kết quả cũ. Mỗi phần ghi một thư mục runs/<thời điểm>_p0_<phần>/.

  rule      Ghi quy tắc chọn kiến trúc TRƯỚC khi chạy so sánh (selection_rule.json).
  fusion    E10a: hợp nhất neo sinh lý + các chuyên gia, CV theo người lặp 3 lần
            (3 cách chia: seed 42 / 7 / 2024) trên YawDD và UTA (UTA có hiệu chỉnh).
            Lần lặp seed 42 phải khớp kết quả cũ (YawDD 0,9072; UTA 0,5643).
  gated     E10b: mạng 4 đường có cổng (E: cổng đặc trưng + modality dropout 0,2;
            I: cổng logit) trên cùng 3 cách chia, YawDD và UTA (UTA có hiệu chỉnh).
  identity  E1: thăm dò danh tính — từ đặc trưng của từng luồng, đoán người là ai,
            huấn luyện trên các trạng thái khác, kiểm tra trên trạng thái còn lại.
  stats     E3: kiểm định Wilcoxon + t-test hiệu chỉnh Nadeau-Bengio, Friedman + Nemenyi,
            biểu đồ critical-difference; áp quy tắc chọn kiến trúc -> selection_result.json.

    python paper_p0.py --part rule
    python paper_p0.py --part fusion   [--smoke]
    python paper_p0.py --part gated    [--smoke]
    python paper_p0.py --part identity [--smoke]
    python paper_p0.py --part stats    [--smoke]
"""
import os
import sys
import glob
import json
import time
import argparse
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rv2_common import Run, metrics, aggregate, set_seed, REPO, RUNS   # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

REPS = [42, 7, 2024]                      # 3 cách chia theo người (CV lặp)
W_GRID = np.round(np.arange(0, 1.0001, 0.1), 2)
GATED = {  # giống hệt yawdd_deep.VARIANTS
    "E_quad_gated_feature": (["full", "face", "eye", "stats"], [128, 128, 64, 64], "gated", 0.2, 0.0),
    "I_quad_gated_logit":   (["full", "face", "eye", "stats"], [128, 128, 64, 64], "gated_logit", 0.0, 0.0),
}

SELECTION_RULE = {
    "written": "2026-11-23, trước khi chạy E10/E11",
    "candidates": {
        "anchored": "Tri-ViBED-Net, hợp nhất neo sinh lý: p = (1-w) p_sinh_lý + w p_hình_ảnh, w chọn trên tập kiểm định theo người",
        "symmetric": "mạng 4 đường có cổng đặc trưng + modality dropout (E_quad_gated_feature)",
    },
    "metric": "macro_f1 (mức đoạn), trung bình qua các cặp (cách chia x fold)",
    "test": "Wilcoxon có cặp, hai phía, alpha = 0.05 (kèm t-test hiệu chỉnh Nadeau-Bengio để tham khảo)",
    "choose_anchored_if": [
        "macro-F1 trung bình của anchored >= symmetric trên ít nhất 2/3 bộ dữ liệu có kết quả",
        "VÀ không có bộ nào mà anchored kém hơn có ý nghĩa (p < 0.05)",
    ],
    "otherwise": "chọn symmetric",
    "report_both": True,
    "datasets": ["yawdd", "uta", "daisee"],
    "note": "DAiSEE vào quy tắc khi E11 có kết quả; trước đó quy tắc áp trên các bộ đã có và ghi rõ.",
}


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
def _smoke_folds(y, subj, rep):
    from sklearn.model_selection import StratifiedGroupKFold
    folds = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
    for f, (tr_all, te) in enumerate(outer.split(np.arange(len(y)), y, subj)):
        a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=rep + f)
                    .split(tr_all, y[tr_all], subj[tr_all]))
        folds.append({"train": tr_all[a], "val": tr_all[b], "test": te})
    return folds


def load_yawdd(smoke):
    """Trả về dict: y, subject, video, eye (N,60,8), full/face (N,60,D) fp16, folds_fn(rep)."""
    if smoke:
        rng = np.random.default_rng(3)
        n_subj, per = 30, 24
        n = n_subj * per
        subj = np.repeat(np.arange(n_subj), per)
        y = np.tile(np.repeat([0, 1, 2], per // 3), n_subj)
        video = np.array([f"{s}_{c}" for s, c in zip(subj, y)])
        eye = (rng.random((n, 60, 8)) + 0.3 * y[:, None, None] + 0.2 * subj[:, None, None] / n_subj).astype(np.float32)
        ident = rng.standard_normal((n_subj, 64))
        full = (ident[subj][:, None, :] + 0.5 * rng.standard_normal((n, 60, 64))).astype(np.float16)
        face = (ident[subj][:, None, :] + 0.5 * rng.standard_normal((n, 60, 64))).astype(np.float16)
        return {"y": y, "subject": subj, "video": video, "eye": eye, "full": full, "face": face,
                "folds": lambda rep: _smoke_folds(y, subj, rep), "name": "yawdd"}
    import yawdd_data as D
    meta = D.load_meta()
    d = {"y": meta["labels"], "subject": meta["subjects"], "video": meta["videos"],
         "eye": D.load_stream("eye"),
         "full": D.load_stream("full", dtype=np.float16),
         "face": D.load_stream("face", dtype=np.float16),
         "folds": lambda rep: D.subject_folds(meta, k=5, seed=rep), "name": "yawdd",
         "chunk_ids": meta["chunk_ids"]}
    return d


def load_uta(smoke):
    """UTA: nạp đủ luồng, mặt nạ hiệu chỉnh, đặc trưng stats80_cal; folds_fn(rep) bỏ mẫu hiệu chỉnh."""
    import uta_calib as C
    import uta_cv as U
    d = C.load_all(smoke, need_deep=True)
    cal = C.calib_mask(d)
    d["_cal"] = cal
    d["y"] = d["L0"]
    d["name"] = "uta"

    def folds(rep):
        fs = U.make_folds(d, "subject", seed=rep)
        return [{k: v[~cal[v]] for k, v in f.items()} for f in fs]
    d["folds"] = folds
    return d


def time_mean(A, chunk=512):
    out = np.empty((A.shape[0], A.shape[-1]), dtype=np.float32)
    for a in range(0, A.shape[0], chunk):
        out[a:a + chunk] = np.asarray(A[a:a + chunk], dtype=np.float32).mean(1)
    return out


# ---------------------------------------------------------------------------
# E10a — hợp nhất neo sinh lý, CV lặp
# ---------------------------------------------------------------------------
def fusion_fold(physio, app, y, f, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr, va, te = f["train"], f["val"], f["test"]
    P = HistGradientBoostingClassifier(random_state=seed).fit(physio[tr], y[tr])
    A = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      PCA(n_components=min(128, len(tr) - 1), random_state=seed),
                      LogisticRegression(max_iter=3000, C=0.1)).fit(app[tr], y[tr])
    pca_e = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PCA(n_components=min(32, len(tr) - 1), random_state=seed)).fit(app[tr])
    E = HistGradientBoostingClassifier(random_state=seed).fit(
        np.concatenate([physio[tr], pca_e.transform(app[tr])], 1), y[tr])
    pv_p, pv_a = P.predict_proba(physio[va]), A.predict_proba(app[va])
    scores = [((pv_p * (1 - w) + pv_a * w).argmax(1) == y[va]).mean() for w in W_GRID]
    w = float(W_GRID[int(np.argmax(np.round(scores, 6)))])          # hoà -> w nhỏ nhất
    pt_p, pt_a = P.predict_proba(physio[te]), A.predict_proba(app[te])
    pt_e = E.predict_proba(np.concatenate([physio[te], pca_e.transform(app[te])], 1))
    probs = {"physio_hgb": pt_p, "appearance_lr": pt_a, "early_fusion": pt_e,
             "anchored": pt_p * (1 - w) + pt_a * w}
    return probs, w


def part_fusion(run, smoke):
    res = {}
    for dname in ("yawdd", "uta"):
        t0 = time.time()
        if dname == "yawdd":
            from physio_features import batch_temporal_stats
            d = load_yawdd(smoke)
            physio = batch_temporal_stats(d["eye"])
            app = np.concatenate([time_mean(d["full"]), time_mean(d["face"])], 1)
            ev = lambda te, pr, d=d: {"chunk": metrics(d["y"][te], pr.argmax(1), 3)}
            levels = ("chunk",)
        else:
            import uta_calib as C
            d = load_uta(smoke)
            F = C.build_features(d, d["_cal"])
            physio = F["stats80_cal"]
            app = np.concatenate([time_mean(d["full"]), time_mean(d["face"])], 1)
            app = C.subject_zscore(app, d["subject"], d["_cal"])
            ev = lambda te, pr, d=d, C=C: C.evaluate_levels(d, te, pr, d["y"], (0, 1, 2))
            levels = ("chunk", "minute", "video")
        y = d["y"]
        print(f"\n===== {dname}: N={len(y)} physio {physio.shape} appearance {app.shape} "
              f"(nạp {time.time() - t0:.0f}s) =====", flush=True)
        out = {}
        for rep in REPS:
            for fi, f in enumerate(d["folds"](rep)):
                probs, w = fusion_fold(physio, app, y, f, rep)
                row = {"rep": rep, "fold": fi, "w": w}
                for k, pr in probs.items():
                    e = ev(f["test"], pr)
                    row[k] = {lv: {m: e[lv][m] for m in ("acc", "macro_f1", "balanced_acc")} for lv in levels}
                    run.save_preds(f"preds_{dname}_{k}_rep{rep}_fold{fi}.csv", f["test"],
                                   {"y_true": y[f["test"]], **{f"p{c}": pr[:, c] for c in range(pr.shape[1])}})
                out.setdefault("rows", []).append(row)
                print(f"  {dname} rep={rep} fold={fi} w={w:.1f} | " + " ".join(
                    f"{k}={row[k]['chunk']['macro_f1']:.3f}" for k in probs), flush=True)
        summ = {}
        for k in ("physio_hgb", "appearance_lr", "early_fusion", "anchored"):
            summ[k] = {lv: {m: _ms([r[k][lv][m] for r in out["rows"]]) for m in ("acc", "macro_f1", "balanced_acc")}
                       for lv in levels}
            rep42 = [r[k]["chunk"]["acc"] for r in out["rows"] if r["rep"] == 42]
            summ[k]["rep42_chunk_acc_mean"] = float(np.mean(rep42))
        summ["w_selected"] = [r["w"] for r in out["rows"]]
        out["summary"] = summ
        res[dname] = out
        print(f"--- {dname}: tổng hợp 3 lần lặp x 5 fold ---")
        for k in ("anchored", "physio_hgb", "early_fusion", "appearance_lr"):
            s = summ[k]["chunk"]
            print(f"  {k:14s} acc={s['acc']['mean']:.4f}±{s['acc']['std']:.4f} mF1={s['macro_f1']['mean']:.4f}±"
                  f"{s['macro_f1']['std']:.4f} | rep42 acc={summ[k]['rep42_chunk_acc_mean']:.4f}", flush=True)
        ref = {"yawdd": 0.9072, "uta": 0.5643}[dname]
        if not smoke:
            got = summ["anchored"]["rep42_chunk_acc_mean"]
            print(f"  KIỂM TRA TÁI LẬP: anchored rep42 = {got:.4f} (bản 08/11: {ref:.4f}) -> "
                  f"{'KHỚP' if abs(got - ref) < 0.002 else 'LỆCH — kiểm tra lại!'}", flush=True)
        run.save_json(f"fusion_{dname}.json", out)
        del d, physio, app
    return res


def _ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}


# ---------------------------------------------------------------------------
# E10b — mạng có cổng (bản đối xứng)
# ---------------------------------------------------------------------------
class _View:
    """Dòng float32 lấy lười từ mảng lớn (giữ fp16 trong RAM)."""

    def __init__(self, arr, idx):
        self.arr, self.idx = arr, np.asarray(idx)
        self.shape = (len(self.idx),) + tuple(arr.shape[1:])

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return np.asarray(self.arr[self.idx[i]], dtype=np.float32)


def train_eval_probs(Y, streams, hiddens, fusion, mod_drop, entropy_w, seed, device, epochs):
    """Cùng thuật toán với yawdd_deep.train_eval, trả thêm xác suất trên tập test."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    set_seed(seed)
    ds = {sp: Y.StreamDataset(sp, streams) for sp in ("train", "val", "test")}
    loaders = {sp: DataLoader(ds[sp], batch_size=Y.BATCH, shuffle=(sp == "train"),
                              collate_fn=Y.collate) for sp in ds}
    dims = [d.shape[-1] for d in ds["train"].data]
    encs = Y.build_encoders(streams, dims, hiddens)
    model = Y.GatedMultiStream(encs, hiddens, Y.NUM_CLASSES, modality_dropout=mod_drop,
                               fusion_mode=("logit" if fusion == "gated_logit" else "feature"),
                               entropy_weight=entropy_w).to(device)
    ytr = ds["train"].labels
    cnt = np.bincount(ytr, minlength=Y.NUM_CLASSES).astype(np.float64)
    w = cnt.sum() / (Y.NUM_CLASSES * np.maximum(cnt, 1))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-1)
    best, best_state, bad, best_ep, ep = float("inf"), None, 0, 0, 0
    for ep in range(epochs):
        model.train()
        for xs, yb in loaders["train"]:
            xs = [x.to(device) for x in xs]
            yb = yb.to(device)
            opt.zero_grad()
            loss = crit(model(xs), yb) + model.gate_penalty()
            loss.backward()
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xs, yb in loaders["val"]:
                xs = [x.to(device) for x in xs]
                yb = yb.to(device)
                vl += crit(model(xs), yb).item() * yb.size(0)
        vl /= len(ds["val"])
        if vl < best:
            best, bad, best_ep = vl, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= Y.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    probs = []
    with torch.no_grad():
        for xs, _ in loaders["test"]:
            xs = [x.to(device) for x in xs]
            probs.append(torch.softmax(model(xs), dim=1).cpu().numpy())
    alphas = model.gate.alphas().detach().cpu().numpy().tolist()
    return np.concatenate(probs), {"best_epoch": best_ep, "stopped_epoch": ep + 1,
                                   "best_val_loss": float(best), "alphas": alphas}


def part_gated(run, smoke):
    import torch
    import yawdd_deep as YD
    from physio_features import batch_temporal_stats
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y = YD.load_ablation_module()
    epochs = 1 if smoke else Y.EPOCHS
    names = ["E_quad_gated_feature"] if smoke else list(GATED)
    res = {}
    for dname in ("yawdd", "uta"):
        if dname == "yawdd":
            d = load_yawdd(smoke)
            arrays = {"full": d["full"], "face": d["face"], "eye": d["eye"],
                      "stats": batch_temporal_stats(d["eye"]).astype(np.float32)}
            evaluate = lambda te, pr, d=d: {"chunk": metrics(d["y"][te], pr.argmax(1), 3)}
        else:
            import uta_calib as C
            d = load_uta(smoke)
            seq = C.calibrate_sequences(d, d["_cal"])
            arrays = {"full": seq["full"], "face": seq["face"], "eye": seq["eye"],
                      "stats": C.subject_zscore(d["stats"], d["subject"], d["_cal"])}
            evaluate = lambda te, pr, d=d, C=C: C.evaluate_levels(d, te, pr, d["y"], (0, 1, 2))
        y = d["y"]
        state = {"fold": None}

        def get_stream(split, stream):
            return _View(arrays[stream], state["fold"][split])

        def load(split, name):
            assert name == "labels"
            return y[state["fold"][split]]
        Y.get_stream, Y.load = get_stream, load
        rows = []
        for rep in REPS[:1] if smoke else REPS:
            for fi, f in enumerate(d["folds"](rep)):
                state["fold"] = f
                for name in names:
                    streams, hiddens, fusion, md, ew = GATED[name]
                    t0 = time.time()
                    pr, info = train_eval_probs(Y, streams, hiddens, fusion, md, ew, rep, device, epochs)
                    e = evaluate(f["test"], pr)
                    row = {"model": name, "rep": rep, "fold": fi, "sec": round(time.time() - t0, 1), **info}
                    for lv, m in e.items():
                        row[lv] = {k: m[k] for k in ("acc", "macro_f1", "balanced_acc")}
                    rows.append(row)
                    run.save_preds(f"preds_{dname}_{name}_rep{rep}_fold{fi}.csv", f["test"],
                                   {"y_true": y[f["test"]], **{f"p{c}": pr[:, c] for c in range(pr.shape[1])}})
                    print(f"  {dname} {name} rep={rep} fold={fi} acc={row['chunk']['acc']:.4f} "
                          f"mF1={row['chunk']['macro_f1']:.4f} alpha=" + "/".join(f"{a:.3f}" for a in info["alphas"])
                          + f" ep*={info['best_epoch']} ({row['sec']}s)", flush=True)
                    run.save_json("partial_results.json", {**res, dname: rows})
                if smoke:
                    break
        res[dname] = rows
        for name in names:
            r = [x for x in rows if x["model"] == name]
            print(f"--- {dname} {name}: mF1={np.mean([x['chunk']['macro_f1'] for x in r]):.4f} "
                  f"acc={np.mean([x['chunk']['acc'] for x in r]):.4f} (n={len(r)}) ---", flush=True)
        del d, arrays
    run.save_json("gated.json", res)
    return res


# ---------------------------------------------------------------------------
# E1 — thăm dò danh tính
# ---------------------------------------------------------------------------
def identity_probe(feats, subj, state, dims=80):
    """Huấn luyện trên các trạng thái khác, kiểm tra trên trạng thái còn lại (leave-one-state-out).
    Đặc trưng nhiều chiều được giảm về `dims` thành phần chính (khớp số chiều stats-80)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    out = {}
    for name, X in feats.items():
        accs, chance = [], []
        for st in np.unique(state):
            te = np.where(state == st)[0]
            tr = np.where(state != st)[0]
            keep = np.isin(subj[te], np.unique(subj[tr]))
            te = te[keep]
            steps = [StandardScaler()]
            if X.shape[1] > dims:
                steps.append(PCA(n_components=dims, random_state=0))
            steps.append(LogisticRegression(max_iter=3000, C=1.0))
            mdl = make_pipeline(*steps).fit(X[tr], subj[tr])
            accs.append(float((mdl.predict(X[te]) == subj[te]).mean()))
            chance.append(1.0 / len(np.unique(subj[tr])))
        out[name] = {"acc_per_state": accs, "acc_mean": float(np.mean(accs)),
                     "chance": float(np.mean(chance)), "n_subjects": int(len(np.unique(subj)))}
        print(f"    {name:22s} nhận đúng người {out[name]['acc_mean']:.3f} "
              f"(ngẫu nhiên {out[name]['chance']:.3f}; theo trạng thái {np.round(accs, 3).tolist()})", flush=True)
    return out


def part_identity(run, smoke):
    from physio_features import batch_temporal_stats
    res = {}
    d = load_yawdd(smoke)
    feats = {"physio_stats80": batch_temporal_stats(d["eye"]),
             "full_frame_mean": time_mean(d["full"]), "face_mean": time_mean(d["face"])}
    print("\nYawDD: đoán người từ từng luồng (train: 2 điều kiện, test: điều kiện còn lại)", flush=True)
    res["yawdd"] = identity_probe(feats, np.asarray(d["subject"]), np.asarray(d["y"]))
    del d, feats
    import uta_calib as C
    d = load_uta(smoke)
    F = C.build_features(d, d["_cal"])
    feats = {"physio_stats80": F["stats80"], "physio_stats80_calibrated": F["stats80_cal"],
             "full_frame_mean": time_mean(d["full"]), "face_mean": time_mean(d["face"])}
    print("\nUTA-RLDD: đoán người từ từng luồng (train: 2 trạng thái, test: trạng thái còn lại)", flush=True)
    res["uta"] = identity_probe(feats, np.asarray(d["subject"]), np.asarray(d["y"]))
    run.save_json("identity.json", res)
    return res


# ---------------------------------------------------------------------------
# E3 — kiểm định thống kê + áp quy tắc chọn
# ---------------------------------------------------------------------------
def nb_corrected_ttest(diff, n_train, n_test):
    """t-test hiệu chỉnh cho CV lặp (Nadeau & Bengio 2003)."""
    from scipy import stats as st
    diff = np.asarray(diff, float)
    k = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return {"t": 0.0, "p": 1.0}
    t = diff.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    return {"t": float(t), "p": float(2 * st.t.sf(abs(t), k - 1))}


def wilcoxon(a, b):
    from scipy import stats as st
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return {"stat": 0.0, "p": 1.0, "n": int(len(a))}
    r = st.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"stat": float(r.statistic), "p": float(r.pvalue), "n": int(len(a))}


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(table, names):
    """table: (n_blocks, k) điểm (cao = tốt). Trả về hạng trung bình, p Friedman, CD Nemenyi (alpha 0.05)."""
    from scipy import stats as st
    X = np.asarray(table, float)
    n, k = X.shape
    ranks = np.vstack([st.rankdata(-row) for row in X])
    avg = ranks.mean(0)
    p = float(st.friedmanchisquare(*[X[:, j] for j in range(k)]).pvalue) if k >= 3 else None
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"avg_rank": dict(zip(names, map(float, avg))), "friedman_p": p, "cd": float(cd), "n_blocks": n}


def cd_plot(fr, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(fr["avg_rank"].items(), key=lambda kv: kv[1])
    k = len(items)
    fig, ax = plt.subplots(figsize=(6.0, 0.5 + 0.32 * k))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-k - 0.5, 1.2)
    ax.axhline(0, color="#52514e", lw=0.8)
    for r in range(1, k + 1):
        ax.plot([r, r], [0, 0.12], color="#52514e", lw=0.8)
        ax.text(r, 0.25, str(r), ha="center", fontsize=7)
    for i, (n, rk) in enumerate(items):
        yv = -(i + 1) * 0.8
        ax.plot([rk, rk], [0, yv], color="#2a78d6", lw=0.8)
        ax.plot([rk, k + 0.5 if i >= k / 2 else 0.5], [yv, yv], color="#2a78d6", lw=0.8)
        ax.text(k + 0.45 if i >= k / 2 else 0.55, yv + 0.08, f"{n} ({rk:.2f})",
                ha="right" if i >= k / 2 else "left", fontsize=6.5)
    ax.plot([1, 1 + fr["cd"]], [0.8, 0.8], color="#0b0b0b", lw=1.2)
    ax.text(1 + fr["cd"] / 2, 0.92, f"CD = {fr['cd']:.2f}", ha="center", fontsize=7)
    ax.set_title(title, fontsize=8, loc="left")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"))
    plt.close(fig)


def _latest(pattern):
    c = sorted(d for d in glob.glob(os.path.join(RUNS, pattern))
               if os.path.exists(os.path.join(d, "metrics.json")))
    return c[-1] if c else None


def part_stats(run, smoke):
    suf = "_SMOKE" if smoke else ""
    fdir, gdir = _latest(f"*_p0_fusion{suf}"), _latest(f"*_p0_gated{suf}")
    if fdir is None:
        raise SystemExit("Chưa có kết quả p0_fusion — chạy --part fusion trước.")
    print(f"fusion: {fdir}\ngated : {gdir}", flush=True)
    out = {"sources": {"fusion": fdir, "gated": gdir}}
    verdict = {}
    for dname in ("yawdd", "uta"):
        fu = json.load(open(os.path.join(fdir, f"fusion_{dname}.json"), encoding="utf-8"))["rows"]
        key = lambda r: (r["rep"], r["fold"])
        F = {k: {key(r): r[k]["chunk"]["macro_f1"] for r in fu}
             for k in ("anchored", "physio_hgb", "early_fusion", "appearance_lr")}
        G = {}
        if gdir and os.path.exists(os.path.join(gdir, "gated.json")):
            gj = json.load(open(os.path.join(gdir, "gated.json"), encoding="utf-8")).get(dname, [])
            for r in gj:
                G.setdefault(r["model"], {})[key(r)] = r["chunk"]["macro_f1"]
        models = {**F, **{f"gated_{m}": v for m, v in G.items()}}
        blocks = sorted(set.intersection(*[set(v) for v in models.values()]))
        names = list(models)
        table = np.array([[models[n][b] for n in names] for b in blocks])
        res = {"blocks": len(blocks), "mean_macro_f1": {n: float(table[:, j].mean()) for j, n in enumerate(names)}}
        pair = {}
        if len(blocks) < 5:
            print(f"  {dname}: chỉ có {len(blocks)} cặp chung — bỏ qua kiểm định", flush=True)
            out[dname] = res
            continue
        for other in [n for n in names if n != "anchored"]:
            a = table[:, names.index("anchored")]
            b = table[:, names.index(other)]
            nb = nb_corrected_ttest(a - b, 4, 1)          # 5-fold: tỉ lệ test/train = 1/4
            pair[other] = {"diff_mean": float((a - b).mean()), "wilcoxon": wilcoxon(a, b), "nb_ttest": nb}
            print(f"  {dname}: anchored - {other:22s} = {(a - b).mean():+.4f} | Wilcoxon p={pair[other]['wilcoxon']['p']:.4f}"
                  f" | NB t-test p={nb['p']:.4f} (n={len(a)})", flush=True)
        res["anchored_vs"] = pair
        if len(names) >= 3:
            fr = friedman_nemenyi(table, names)
            res["friedman_nemenyi"] = fr
            cd_plot(fr, run.path(f"cd_{dname}.png"), f"{dname}: macro-F1 average ranks (n={len(blocks)})")
            print(f"  {dname}: Friedman p={fr['friedman_p']:.2e}, CD={fr['cd']:.2f}, hạng: "
                  + ", ".join(f"{k}={v:.2f}" for k, v in sorted(fr['avg_rank'].items(), key=lambda kv: kv[1])), flush=True)
        out[dname] = res
        sym = "gated_E_quad_gated_feature"
        if sym in pair:
            verdict[dname] = {"anchored_mean": res["mean_macro_f1"]["anchored"],
                              "symmetric_mean": res["mean_macro_f1"][sym],
                              "p": pair[sym]["wilcoxon"]["p"]}
    # quy tắc chọn
    avail = {k: v for k, v in verdict.items()}
    not_worse = sum(v["anchored_mean"] >= v["symmetric_mean"] for v in avail.values())
    sig_worse = [k for k, v in avail.items() if v["anchored_mean"] < v["symmetric_mean"] and v["p"] < 0.05]
    need = int(np.ceil(2 * len(avail) / 3)) if avail else None
    choice = None
    if avail:
        choice = "anchored" if (not_worse >= need and not sig_worse) else "symmetric"
    sel = {"rule": SELECTION_RULE, "per_dataset": avail, "datasets_available": sorted(avail),
           "datasets_missing": [d for d in SELECTION_RULE["datasets"] if d not in avail],
           "anchored_not_worse_count": not_worse, "required": need,
           "significantly_worse_on": sig_worse, "choice": choice}
    run.save_json("selection_result.json", sel)
    out["selection"] = sel
    print(f"\nQUY TẮC CHỌN: có {len(avail)} bộ {sorted(avail)}; anchored không thua ở {not_worse}/{len(avail)} "
          f"(cần {need}); kém có ý nghĩa ở {sig_worse} -> CHỌN: {choice}"
          + (f" (thiếu {sel['datasets_missing']})" if sel["datasets_missing"] else ""), flush=True)
    run.save_json("stats.json", out)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["rule", "fusion", "gated", "identity", "stats"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    extra = [os.path.join(HERE, f) for f in ("uta_calib.py", "uta_cv.py", "yawdd_data.py", "yawdd_deep.py")]
    with Run(f"p0_{args.part}" + ("_SMOKE" if args.smoke else ""), vars(args), __file__, extra_files=extra) as run:
        if args.part == "rule":
            run.save_json("selection_rule.json", SELECTION_RULE)
            print(json.dumps(SELECTION_RULE, ensure_ascii=False, indent=2))
            run.finish({"part": "rule"})
            return
        fn = {"fusion": part_fusion, "gated": part_gated, "identity": part_identity,
              "stats": part_stats}[args.part]
        res = fn(run, args.smoke)
        run.finish({"part": args.part, "keys": list(res)})


if __name__ == "__main__":
    main()
