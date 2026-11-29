# -*- coding: utf-8 -*-
"""
paper_p1.py — thí nghiệm BỔ SUNG cho bài báo Applied Intelligence (thêm 2026-11-28).
CHỈ THÊM: mỗi phần ghi một thư mục runs/<thời điểm>_p1_<phần>/, không sửa kết quả cũ.

  ablate  Bỏ từng thành phần của Tri-ViBED-Net (hợp nhất neo sinh lý), 3 cách chia x 5 fold
          (seed 42 / 7 / 2024, ĐÚNG như paper_p0 --part fusion), YawDD và UTA:
            - từng nhóm tín hiệu sinh lý: bỏ mống mắt / EAR / MAR / cúi đầu;
            - bỏ đạo hàm bậc 1 (stats-40 thay cho stats-80);
            - chuyên gia ngoại hình chỉ dùng toàn khung / chỉ dùng mặt;
            - UTA: bỏ hiệu chỉnh theo người.
          Kèm Wilcoxon có cặp so với bản đầy đủ.                      (~30-45 phút, CPU)
  alpha   E7: kiểm chứng Mệnh đề 1 — CỐ ĐỊNH alpha của mạng 4 đường có cổng (đặc trưng E,
          logit I) ở giá trị lệch hẳn về ngoại hình / về sinh lý / đều, so với alpha học được
          (lấy từ runs/*_p0_gated). YawDD, 3 x 5.                       (~1 giờ, GPU)
  robust  E4b: Tri-ViBED-Net trên YawDD có nhiễu: huấn luyện trên dữ liệu SẠCH (cách chia 1,
          3 seed như robust_case), kiểm tra trên robust_work/yawdd/<cấu hình>.npz.  (~20 phút)
  daisee  E11 rút gọn: Tri-ViBED-Net trên DAiSEE từ xác suất DaiseeNet ĐÃ LƯU + HGB sinh lý,
          phép chia theo người hiện có, bootstrap theo người.         (~2 phút, CPU)
  cost    E13: FLOPs + tham số (EfficientNetV2-L 600x600, các đầu LSTM), độ trễ p50/p95 của
          chuyên gia HGB (sklearn và NumPy của app), tên CPU.              (~3 phút)

    python paper_p1.py --part ablate [--smoke]
    python paper_p1.py --part alpha  [--smoke]
    python paper_p1.py --part robust [--smoke]
    python paper_p1.py --part cost   [--smoke]
"""
import os
import sys
import glob
import json
import time
import argparse
import platform
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rv2_common import Run, metrics, set_seed, REPO, RUNS   # noqa: E402
import paper_p0 as P0                                         # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

REPS = P0.REPS
W_GRID = P0.W_GRID
SIG = {"iris": [0, 1, 2, 3], "ear": [4, 5], "mar": [6], "pitch": [7]}


def _ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}


def _wilcoxon(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.allclose(a, b):
        return {"diff_mean": float((a - b).mean()), "p": None, "n": int(len(a))}
    return {"diff_mean": float((a - b).mean()), "p": float(wilcoxon(a, b).pvalue), "n": int(len(a))}


def cpu_name():
    if sys.platform.startswith("win"):
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------
# Các chuyên gia (giống hệt paper_p0.fusion_fold)
# ---------------------------------------------------------------------------
def fit_physio(X, y, tr, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(random_state=seed).fit(X[tr], y[tr])


def fit_app(X, y, tr, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(n_components=min(128, len(tr) - 1, X.shape[1]), random_state=seed),
                         LogisticRegression(max_iter=3000, C=0.1)).fit(X[tr], y[tr])


def select_w(pv_p, pv_a, yva):
    scores = [((pv_p * (1 - w) + pv_a * w).argmax(1) == yva).mean() for w in W_GRID]
    return float(W_GRID[int(np.argmax(np.round(scores, 6)))])        # hoà -> w nhỏ nhất


def keep_cols(drop_groups, n=80, deriv=True):
    bad = set(sum([SIG[g] for g in drop_groups], []))
    cols = [k for k in range(n) if (k % 8) not in bad]
    if not deriv:
        cols = [k for k in cols if k < 40]
    return np.array(cols)


PHYSIO_VARIANTS = {          # tên -> cột giữ lại trong stats-80
    "full": keep_cols([]),
    "no_deriv": keep_cols([], deriv=False),
    "no_iris": keep_cols(["iris"]),
    "no_ear": keep_cols(["ear"]),
    "no_mar": keep_cols(["mar"]),
    "no_pitch": keep_cols(["pitch"]),
}


# ---------------------------------------------------------------------------
# ablate
# ---------------------------------------------------------------------------
def part_ablate(run, smoke):
    res = {}
    for dname in ("yawdd", "uta"):
        t0 = time.time()
        if dname == "yawdd":
            from physio_features import batch_temporal_stats
            d = P0.load_yawdd(smoke)
            phys = batch_temporal_stats(d["eye"])
            app_full, app_face = P0.time_mean(d["full"]), P0.time_mean(d["face"])
            extra = {}
            ev = lambda te, pr, d=d: {"chunk": metrics(d["y"][te], pr.argmax(1), 3)}
            levels = ("chunk",)
        else:
            import uta_calib as C
            d = P0.load_uta(smoke)
            F = C.build_features(d, d["_cal"])
            phys = F["stats80_cal"]
            raw_full, raw_face = P0.time_mean(d["full"]), P0.time_mean(d["face"])
            app_full = C.subject_zscore(raw_full, d["subject"], d["_cal"])
            app_face = C.subject_zscore(raw_face, d["subject"], d["_cal"])
            extra = {"no_calib": (F["stats80"], np.concatenate([raw_full, raw_face], 1))}
            ev = lambda te, pr, d=d, C=C: C.evaluate_levels(d, te, pr, d["y"], (0, 1, 2))
            levels = ("chunk", "minute", "video")
        y = d["y"]
        apps = {"full+face": np.concatenate([app_full, app_face], 1),
                "full_only": app_full, "face_only": app_face}
        print(f"\n===== ablate {dname}: N={len(y)} (nạp {time.time() - t0:.0f}s) =====", flush=True)
        rows = []
        for rep in REPS[:1] if smoke else REPS:
            for fi, f in enumerate(d["folds"](rep)):
                tr, va, te = f["train"], f["val"], f["test"]
                P = {k: fit_physio(phys[:, c], y, tr, rep) for k, c in PHYSIO_VARIANTS.items()}
                A = {k: fit_app(X, y, tr, rep) for k, X in apps.items()}
                pv = {k: m.predict_proba(phys[va][:, PHYSIO_VARIANTS[k]]) for k, m in P.items()}
                pt = {k: m.predict_proba(phys[te][:, PHYSIO_VARIANTS[k]]) for k, m in P.items()}
                av = {k: m.predict_proba(apps[k][va]) for k, m in A.items()}
                at = {k: m.predict_proba(apps[k][te]) for k, m in A.items()}
                combos = {"anchored_full": ("full", "full+face")}
                for k in PHYSIO_VARIANTS:
                    if k != "full":
                        combos[f"anchored_{k}"] = (k, "full+face")
                combos["anchored_app_full_only"] = ("full", "full_only")
                combos["anchored_app_face_only"] = ("full", "face_only")
                row = {"rep": rep, "fold": fi, "w": {}}
                for name, (pk, ak) in combos.items():
                    w = select_w(pv[pk], av[ak], y[va])
                    pr = pt[pk] * (1 - w) + at[ak] * w
                    e = ev(te, pr)
                    row["w"][name] = w
                    row[name] = {lv: {m: e[lv][m] for m in ("acc", "macro_f1", "balanced_acc")} for lv in levels}
                for k in PHYSIO_VARIANTS:                      # chuyên gia sinh lý đứng riêng (w = 0)
                    e = ev(te, pt[k])
                    row[f"physio_{k}"] = {lv: {m: e[lv][m] for m in ("acc", "macro_f1", "balanced_acc")}
                                          for lv in levels}
                for name, (Xp, Xa) in extra.items():           # UTA: không hiệu chỉnh
                    Pm, Am = fit_physio(Xp, y, tr, rep), fit_app(Xa, y, tr, rep)
                    w = select_w(Pm.predict_proba(Xp[va]), Am.predict_proba(Xa[va]), y[va])
                    pr = Pm.predict_proba(Xp[te]) * (1 - w) + Am.predict_proba(Xa[te]) * w
                    e = ev(te, pr)
                    row["w"][f"anchored_{name}"] = w
                    row[f"anchored_{name}"] = {lv: {m: e[lv][m] for m in ("acc", "macro_f1", "balanced_acc")}
                                               for lv in levels}
                rows.append(row)
                print(f"  {dname} rep={rep} fold={fi} | " + " ".join(
                    f"{k.replace('anchored_', 'A:')}={row[k]['chunk']['macro_f1']:.3f}"
                    for k in row if k.startswith("anchored_")), flush=True)
                run.save_json(f"partial_{dname}.json", rows)
                if smoke and fi >= 1:
                    break
        keys = [k for k in rows[0] if k.startswith(("anchored_", "physio_"))]
        summ = {k: {lv: {m: _ms([r[k][lv][m] for r in rows]) for m in ("acc", "macro_f1", "balanced_acc")}
                    for lv in levels} for k in keys}
        ref = [r["anchored_full"]["chunk"]["macro_f1"] for r in rows]
        tests = {k: _wilcoxon([r[k]["chunk"]["macro_f1"] for r in rows], ref)
                 for k in keys if k != "anchored_full"}
        out = {"rows": rows, "summary": summ, "vs_anchored_full": tests,
               "w_selected": {k: [r["w"][k] for r in rows] for k in rows[0]["w"]}}
        res[dname] = out
        run.save_json(f"ablate_{dname}.json", out)
        print(f"--- {dname}: macro-F1 mức đoạn (3 x 5), so với bản đầy đủ ---")
        for k in keys:
            s = summ[k]["chunk"]["macro_f1"]
            t = tests.get(k, {})
            print(f"  {k:28s} {s['mean']:.4f}±{s['std']:.4f}  Δ={t.get('diff_mean', 0):+.4f} "
                  f"p={t.get('p')}", flush=True)
        del d, phys, apps
    return res


# ---------------------------------------------------------------------------
# alpha (E7)
# ---------------------------------------------------------------------------
FIXED = {"app_heavy": [0.4, 0.4, 0.1, 0.1], "physio_heavy": [0.1, 0.1, 0.4, 0.4],
         "uniform": [0.25, 0.25, 0.25, 0.25]}


def train_eval_fixed(Y, streams, hiddens, fusion, mod_drop, entropy_w, seed, device, epochs, fixed):
    """= paper_p0.train_eval_probs, nhưng alpha bị KHOÁ ở `fixed` (không học)."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    set_seed(seed)
    ds = {sp: Y.StreamDataset(sp, streams) for sp in ("train", "val", "test")}
    loaders = {sp: DataLoader(ds[sp], batch_size=Y.BATCH, shuffle=(sp == "train"),
                              collate_fn=Y.collate) for sp in ds}
    dims = [dd.shape[-1] for dd in ds["train"].data]
    encs = Y.build_encoders(streams, dims, hiddens)
    model = Y.GatedMultiStream(encs, hiddens, Y.NUM_CLASSES, modality_dropout=mod_drop,
                               fusion_mode=("logit" if fusion == "gated_logit" else "feature"),
                               entropy_weight=entropy_w).to(device)
    gp = model.gate.logits_gate if hasattr(model.gate, "logits_gate") else model.gate.logits
    with torch.no_grad():
        gp.copy_(torch.log(torch.tensor(fixed, dtype=torch.float32, device=device)) * float(model.gate.tau))
    gp.requires_grad_(False)
    ytr = ds["train"].labels
    cnt = np.bincount(ytr, minlength=Y.NUM_CLASSES).astype(np.float64)
    w = cnt.sum() / (Y.NUM_CLASSES * np.maximum(cnt, 1))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-1)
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


def latest_run(tag):
    c = sorted(d for d in glob.glob(os.path.join(RUNS, f"*_{tag}"))
               if os.path.exists(os.path.join(d, "gated.json")))
    return c[-1] if c else None


def part_alpha(run, smoke):
    import torch
    import yawdd_deep as YD
    from physio_features import batch_temporal_stats
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y = YD.load_ablation_module()
    epochs = 1 if smoke else Y.EPOCHS
    d = P0.load_yawdd(smoke)
    arrays = {"full": d["full"], "face": d["face"], "eye": d["eye"],
              "stats": batch_temporal_stats(d["eye"]).astype(np.float32)}
    y = d["y"]
    state = {"fold": None}
    Y.get_stream = lambda split, stream: P0._View(arrays[stream], state["fold"][split])

    def load(split, name):
        assert name == "labels"
        return y[state["fold"][split]]
    Y.load = load
    names = ["E_quad_gated_feature"] if smoke else ["E_quad_gated_feature", "I_quad_gated_logit"]
    settings = ["app_heavy"] if smoke else list(FIXED)
    rows = []
    for rep in REPS[:1] if smoke else REPS:
        for fi, f in enumerate(d["folds"](rep)):
            state["fold"] = f
            for name in names:
                streams, hiddens, fusion, md, ew = P0.GATED[name]
                for st in settings:
                    t0 = time.time()
                    pr, info = train_eval_fixed(Y, streams, hiddens, fusion, md, ew, rep, device, epochs,
                                                FIXED[st])
                    m = metrics(y[f["test"]], pr.argmax(1), 3)
                    rows.append({"model": name, "setting": st, "rep": rep, "fold": fi,
                                 "sec": round(time.time() - t0, 1), **info,
                                 "chunk": {k: m[k] for k in ("acc", "macro_f1", "balanced_acc")}})
                    print(f"  {name} {st:12s} rep={rep} fold={fi} acc={m['acc']:.4f} "
                          f"mF1={m['macro_f1']:.4f} alpha={np.round(info['alphas'], 3).tolist()} "
                          f"ep*={info['best_epoch']} ({rows[-1]['sec']}s)", flush=True)
                    run.save_json("partial_alpha.json", rows)
            if smoke:
                break
    # so với alpha HỌC ĐƯỢC (cùng cách chia, cùng seed) từ runs/*_p0_gated
    learned = {}
    lr = latest_run("p0_gated")
    if lr and not smoke:
        g = json.load(open(os.path.join(lr, "gated.json"), encoding="utf-8"))
        for r in g.get("yawdd", []):
            learned[(r["model"], r["rep"], r["fold"])] = r["chunk"]["macro_f1"]
    summ = {}
    for name in names:
        for st in settings:
            rr = [r for r in rows if r["model"] == name and r["setting"] == st]
            a = [r["chunk"]["macro_f1"] for r in rr]
            b = [learned.get((name, r["rep"], r["fold"])) for r in rr]
            key = f"{name}|{st}"
            summ[key] = {"macro_f1": _ms(a), "acc": _ms([r["chunk"]["acc"] for r in rr]),
                         "alphas_after": np.mean([r["alphas"] for r in rr], 0).tolist()}
            if all(v is not None for v in b) and b:
                summ[key]["vs_learned"] = _wilcoxon(a, b)
                summ[key]["learned_macro_f1"] = _ms(b)
    out = {"rows": rows, "summary": summ, "learned_source": lr, "fixed": FIXED}
    run.save_json("alpha.json", out)
    print("--- E7: alpha cố định vs học được (macro-F1, YawDD 3 x 5) ---")
    for k, v in summ.items():
        print(f"  {k:36s} {v['macro_f1']['mean']:.4f}±{v['macro_f1']['std']:.4f} "
              f"vs học được {v.get('learned_macro_f1', {}).get('mean')}  p={v.get('vs_learned', {}).get('p')}",
              flush=True)
    return out


# ---------------------------------------------------------------------------
# robust (E4b)
# ---------------------------------------------------------------------------
def part_robust(run, smoke):
    import yawdd_data as D
    from physio_features import batch_temporal_stats
    work = os.path.join(HERE, "robust_work_SMOKE" if smoke else "robust_work", "yawdd")
    cfgs = ["clean"] + [f"{t}_{k}" for t in ("noise", "compress", "blur", "drop") for k in (1, 2, 3)]
    if smoke:
        d = P0.load_yawdd(True)
        meta = {"labels": d["y"]}
        folds = d["folds"](42)
        eye, full, face = d["eye"], d["full"], d["face"]
        rng = np.random.default_rng(0)
        data = {}
        for c in cfgs[:3]:
            noise = 0 if c == "clean" else 0.3
            data[c] = {"gidx": np.arange(len(eye)), "eye": eye + noise * rng.standard_normal(eye.shape).astype(np.float32),
                       "full": full, "face": face}
    else:
        meta = D.load_meta()
        folds = D.subject_folds(meta)
        eye = D.load_stream("eye")
        full = D.load_stream("full", dtype=np.float16)
        face = D.load_stream("face", dtype=np.float16)
        data = {}
    y = meta["labels"]
    stats = batch_temporal_stats(eye)
    app = np.concatenate([P0.time_mean(full), P0.time_mean(face)], 1)
    del full, face
    if smoke:                       # dữ liệu giả: KHÔNG đụng robust_work thật
        avail = [c for c in cfgs if c in data]
    else:
        avail = [c for c in cfgs if os.path.exists(os.path.join(work, f"{c}.npz"))]
    print(f"robust: {len(avail)} cấu hình có sẵn: {avail}", flush=True)

    def load_cfg(c):
        if smoke:
            z = data[c]
            return z["gidx"], batch_temporal_stats(z["eye"]), np.concatenate(
                [P0.time_mean(z["full"]), P0.time_mean(z["face"])], 1)
        z = np.load(os.path.join(work, f"{c}.npz"), allow_pickle=False)
        g = z["gidx"]
        st = batch_temporal_stats(z["eye"])
        ap = np.concatenate([P0.time_mean(z["full"]), P0.time_mean(z["face"])], 1)
        return g, st, ap

    gsets = {}
    for c in avail:
        if smoke:
            gsets[c] = set(data[c]["gidx"].tolist())
        else:
            with np.load(os.path.join(work, f"{c}.npz"), allow_pickle=False) as z:
                gsets[c] = set(z["gidx"].tolist())
    common = np.array(sorted(set.intersection(*gsets.values())), np.int64)
    fold_of = np.full(len(y), -1)
    for fi, f in enumerate(folds):
        fold_of[f["test"]] = fi
    seeds = [42] if smoke else [42, 7, 2024]
    experts = {}
    for seed in seeds:
        for fi, f in enumerate(folds):
            P = fit_physio(stats, y, f["train"], seed)
            A = fit_app(app, y, f["train"], seed)
            w = select_w(P.predict_proba(stats[f["val"]]), A.predict_proba(app[f["val"]]), y[f["val"]])
            experts[(seed, fi)] = (P, A, w)
            print(f"  seed={seed} fold={fi} w={w:.1f}", flush=True)
    res = {"n_common": int(len(common)), "configs": avail, "w": {f"{s}|{fi}": e[2] for (s, fi), e in experts.items()}}
    for c in avail:
        g, st_c, ap_c = load_cfg(c)
        pos = {int(v): i for i, v in enumerate(g.tolist())}
        ii = np.array([pos[int(v)] for v in common])
        st_c, ap_c = st_c[ii], ap_c[ii]
        yc, fo = y[common], fold_of[common]
        out = {"anchored": [], "physio_hgb": [], "appearance_lr": []}
        for seed in seeds:
            pred = {k: np.zeros(len(common), int) for k in out}
            for fi in range(len(folds)):
                m = fo == fi
                if not m.any():
                    continue
                P, A, w = experts[(seed, fi)]
                pp, pa = P.predict_proba(st_c[m]), A.predict_proba(ap_c[m])
                pred["physio_hgb"][m] = pp.argmax(1)
                pred["appearance_lr"][m] = pa.argmax(1)
                pred["anchored"][m] = (pp * (1 - w) + pa * w).argmax(1)
            for k in out:
                mm = metrics(yc, pred[k], 3)
                out[k].append({"seed": seed, "acc": mm["acc"], "macro_f1": mm["macro_f1"]})
        res[c] = {k: {"macro_f1": _ms([r["macro_f1"] for r in v]), "acc": _ms([r["acc"] for r in v])}
                  for k, v in out.items()}
        print(f"  {c:12s} " + " ".join(f"{k}={res[c][k]['macro_f1']['mean']:.3f}" for k in out), flush=True)
        run.save_json("robust_partial.json", res)
    deg = [c for c in avail if c != "clean"]
    if deg:
        res["mean_degraded"] = {k: float(np.mean([res[c][k]["macro_f1"]["mean"] for c in deg]))
                                for k in ("anchored", "physio_hgb", "appearance_lr")}
        print("  trung bình các cấu hình nhiễu:", res["mean_degraded"], flush=True)
    run.save_json("robust_anchored.json", res)
    return res


# ---------------------------------------------------------------------------
# cost (E13)
# ---------------------------------------------------------------------------
def _bench(fn, n, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return {"p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n": n}


def part_cost(run, smoke):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    import importlib.util
    res = {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
           "platform": platform.platform()}

    def flops(model, inputs, T=60):
        """FLOPs = 2 x MAC. FlopCounterMode không đếm nn.LSTM -> cộng thêm theo công thức
        4 cổng x (W_ih x + W_hh h) mỗi bước: 2 * 4 * h * (in + h) * T, cho từng lớp LSTM."""
        model.eval()
        fc = FlopCounterMode(display=False)
        with torch.no_grad(), fc:
            model(*inputs)
        total = int(fc.get_total_flops())
        for mod in model.modules():
            if isinstance(mod, torch.nn.LSTM):
                i, h = mod.input_size, mod.hidden_size
                for layer in range(mod.num_layers):
                    total += 2 * 4 * h * ((i if layer == 0 else h) + h) * T
        return total

    # EfficientNetV2-L đúng như bộ trích đặc trưng (600x600)
    try:
        import torchvision
        bb = torchvision.models.efficientnet_v2_l(weights=None)
        bb.classifier = torch.nn.Identity()
        size = 64 if smoke else 600
        res["efficientnet_v2_l"] = {"input": size, "params": int(sum(p.numel() for p in bb.parameters())),
                                    "flops": flops(bb, [torch.randn(1, 3, size, size)])}
        del bb
    except Exception as exc:
        res["efficientnet_v2_l"] = {"error": repr(exc)}
    # các đầu chuỗi (cùng mã với latency_bench / uta_cv)
    try:
        from uta_cv import build_torch_modules, MODELS
        build = build_torch_modules()
        for hname, key in (("tri_lstm", "tri"), ("physio_lstm", "physio"), ("physio_stats_lstm", "physio_stats")):
            hs = MODELS[key]
            dims = [1280 if s in ("full", "face") else (80 if s == "stats" else 8) for s in hs["streams"]]
            m = build(hs, dims).eval()
            xs = [torch.randn(1, 60, dd) if s != "stats" else torch.randn(1, dd) for s, dd in zip(hs["streams"], dims)]
            try:
                fl = flops(m, [xs])
            except Exception as exc:
                fl = repr(exc)
            res[hname] = {"params": int(sum(p.numel() for p in m.parameters())), "flops": fl}
    except Exception as exc:
        res["heads_error"] = repr(exc)
    # chuyên gia HGB: sklearn (nghiên cứu) và NumPy (app)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400 if smoke else 3000, 80)).astype(np.float32)
    yy = rng.integers(0, 3, len(X))
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(random_state=42).fit(X, yy)
    x1 = X[:1]
    res["hgb_sklearn_1clip"] = _bench(lambda: clf.predict_proba(x1), 50 if smoke else 500)
    fm = os.path.normpath(os.path.join(REPO, "..", "..", "FatigueMonitor"))
    if os.path.isdir(os.path.join(fm, "app")):
        try:
            sys.path.insert(0, fm)
            from app.core.model_zoo import load_app_models, temporal_stats
            from pathlib import Path
            am = load_app_models(Path(fm) / "models")
            seq = rng.standard_normal((60, 8)).astype(np.float32)
            v = temporal_stats(seq)[None]
            if am.drowsy_hgb is not None:
                res["hgb_numpy_app_1clip"] = _bench(lambda: am.drowsy_hgb.predict_proba(v), 500)
            if am.yawn is not None:
                res["yawn_lstm_numpy_app_1clip"] = _bench(
                    lambda: am.yawn.predict_proba([seq[None].astype(np.float64), v.astype(np.float64)]), 500)
            res["stats80_numpy_1clip"] = _bench(lambda: temporal_stats(seq), 2000)
        except Exception as exc:
            res["app_models_error"] = repr(exc)
    for k, v in res.items():
        print(f"  {k:28s} {v}", flush=True)
    run.save_json("cost.json", res)
    return res


# ---------------------------------------------------------------------------
# daisee (E11 rút gọn): Tri-ViBED-Net trên DAiSEE từ kết quả ĐÃ CÓ
# ---------------------------------------------------------------------------
def part_daisee(run, smoke):
    """Chuyên gia sinh lý = HGB trên stats-80 (huấn luyện lại, 3 seed); chuyên gia ngoại hình =
    DaiseeNet đã huấn luyện (xác suất val/test lấy từ runs/*_bcn_daisee_net/daiseenet_probs.npz,
    KHÔNG huấn luyện lại). w chọn trên val như mọi nơi. Phép chia theo người hiện có
    (daisee_frames/subject_split.pkl). Khoảng tin cậy bootstrap theo NGƯỜI trong tập test."""
    from physio_features import batch_temporal_stats
    from rv2_common import load_pickle
    from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
    fr = os.path.join(REPO, "daisee_frames")
    sp = load_pickle(os.path.join(fr, "subject_split.pkl"))
    y = np.asarray(sp["labels"], int)
    subj = np.asarray(sp["subjects"])
    tr, va, te = (np.asarray(sp[k]) for k in ("train", "val", "test"))
    X = batch_temporal_stats(np.asarray(load_pickle(os.path.join(fr, "daisee_eye_all.pkl")),
                                        dtype=np.float32)).astype(np.float32)
    src = sorted(glob.glob(os.path.join(RUNS, "*_bcn_daisee_net", "daiseenet_probs.npz")))
    src = [p for p in src if "SMOKE" not in p]
    assert src, "thiếu runs/*_bcn_daisee_net/daiseenet_probs.npz"
    z = np.load(src[-1])
    assert np.array_equal(z["val_idx"], va) and np.array_equal(z["test_idx"], te), "lệch chỉ số val/test"
    av, at = z["val_p"].astype(np.float64), z["test_p"].astype(np.float64)
    assert np.allclose(av.sum(1), 1, atol=1e-3)
    S = {k: set(subj[v]) for k, v in (("tr", tr), ("va", va), ("te", te))}
    assert not (S["tr"] & S["te"]) and not (S["va"] & S["te"]) and not (S["tr"] & S["va"])
    K = 4

    def m(yt, pred):
        return {"acc": float(accuracy_score(yt, pred)),
                "macro_f1": float(f1_score(yt, pred, average="macro", labels=list(range(K)), zero_division=0)),
                "balanced_acc": float(balanced_accuracy_score(yt, pred))}
    seeds = [42] if smoke else [42, 7, 2024]
    out = {"source_probs": src[-1], "n": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
           "test_subjects": int(len(S["te"])), "test_dist": np.bincount(y[te], minlength=K).tolist()}
    maj = int(np.bincount(y[tr], minlength=K).argmax())
    out["majority"] = m(y[te], np.full(len(te), maj))
    out["daiseenet"] = m(y[te], at.argmax(1))
    runs_ = []
    for seed in seeds:
        P = fit_physio(X, y, tr, seed)
        pv, pt = P.predict_proba(X[va]), P.predict_proba(X[te])
        w = select_w(pv, av, y[va])
        pa = pt * (1 - w) + at * w
        r = {"seed": seed, "w": w, "physio": m(y[te], pt.argmax(1)), "anchored": m(y[te], pa.argmax(1)),
             "pred_physio": pt.argmax(1), "pred_anchored": pa.argmax(1)}
        runs_.append(r)
        print(f"  seed={seed} w={w:.1f} anchored acc={r['anchored']['acc']:.4f} mF1={r['anchored']['macro_f1']:.4f}"
              f" | physio acc={r['physio']['acc']:.4f} | DaiseeNet acc={out['daiseenet']['acc']:.4f}", flush=True)
    for k in ("physio", "anchored"):
        out[k] = {mm: _ms([r[k][mm] for r in runs_]) for mm in ("acc", "macro_f1", "balanced_acc")}
    out["w"] = [r["w"] for r in runs_]
    # bootstrap theo người (seed 42 của chuyên gia), 2000 lần
    rng = np.random.default_rng(0)
    tsub = subj[te]
    us = np.array(sorted(set(tsub)))
    rows_of = {u: np.where(tsub == u)[0] for u in us}
    preds = {"anchored": runs_[0]["pred_anchored"], "physio": runs_[0]["pred_physio"],
             "daiseenet": at.argmax(1), "majority": np.full(len(te), maj)}
    B = 200 if smoke else 2000
    bs = {k: {"acc": [], "macro_f1": []} for k in preds}
    for _ in range(B):
        pick = np.concatenate([rows_of[u] for u in rng.choice(us, len(us), replace=True)])
        for k, pr in preds.items():
            mm = m(y[te][pick], pr[pick])
            bs[k]["acc"].append(mm["acc"])
            bs[k]["macro_f1"].append(mm["macro_f1"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["bootstrap"] = {k: {mm: ci(v[mm]) for mm in v} for k, v in bs.items()}
    for a, b in (("anchored", "daiseenet"), ("anchored", "physio"), ("daiseenet", "physio"),
                 ("anchored", "majority")):
        for mm in ("acc", "macro_f1"):
            d = np.array(bs[a][mm]) - np.array(bs[b][mm])
            out["bootstrap"][f"{a}-{b}|{mm}"] = {"ci": ci(d), "p_le0": float((d <= 0).mean())}
    for k in ("majority", "daiseenet", "physio", "anchored"):
        v = out[k]
        print(f"  {k:10s} {json.dumps(v)}", flush=True)
    for k, v in out["bootstrap"].items():
        print(f"  boot {k:28s} {v}", flush=True)
    run.save_json("daisee_anchored.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["ablate", "alpha", "robust", "cost", "daisee"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    fn = {"ablate": part_ablate, "alpha": part_alpha, "robust": part_robust, "cost": part_cost,
          "daisee": part_daisee}[args.part]
    extra = [os.path.join(HERE, f) for f in ("paper_p0.py", "uta_calib.py", "uta_cv.py", "yawdd_data.py",
                                              "yawdd_deep.py")]
    extra = [p for p in extra if os.path.exists(p)]
    with Run(f"p1_{args.part}" + ("_SMOKE" if args.smoke else ""), vars(args), __file__,
             extra_files=extra) as run:
        out = fn(run, args.smoke)
        run.finish({"part": args.part, "ok": True} if not isinstance(out, dict) else
                   {"part": args.part, "ok": True})


if __name__ == "__main__":
    main()
