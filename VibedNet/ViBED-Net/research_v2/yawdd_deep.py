# -*- coding: utf-8 -*-
"""
yawdd_deep.py — CHẠY LẠI ablation luồng YawDD với lưu vết đầy đủ (GĐ1).

Dùng NGUYÊN mã mô hình/huấn luyện của yawndd_workspace/yawndd_stream_ablation.py
(LSTMClassifier, StatsMLP, ConcatMultiStream, GatedMultiStream, EPOCHS=40, PATIENCE=12,
AdamW 5e-4 / wd 0.1, CE có trọng số lớp, chọn mô hình theo val loss) — chỉ thêm:
  * 5 seed (3 seed gốc 42/7/2024 + 1/2) thay vì 3;
  * lưu dự đoán từng mẫu, metrics đầy đủ, checkpoint seed 42;
  * phép chia theo NGƯỜI (5-fold) bên cạnh phép chia theo video của bài.

    python yawdd_deep.py --protocol orig
    python yawdd_deep.py --protocol subject
    python yawdd_deep.py --protocol orig --smoke      (1 epoch, 2 biến thể — kiểm tra nhanh)
"""
import os
import sys
import time
import argparse
import importlib.util

import numpy as np

from rv2_common import Run, metrics, aggregate, set_seed, REPO
import yawdd_data as D

ABL_PATH = os.path.join(REPO, "yawndd_workspace", "yawndd_stream_ablation.py")

# (tag, streams, hiddens, fusion, modality_dropout, entropy_weight) — giống hệt bản gốc
VARIANTS = [
    ("A_tri_concat",          ["full", "face", "eye"],          [128, 128, 16],      "concat",      0.0, 0.0),
    ("B_eye_only",            ["eye"],                          [64],                "concat",      0.0, 0.0),
    ("C_appearance_only",     ["full", "face"],                 [128, 128],          "concat",      0.0, 0.0),
    ("D_tri_gated_feature",   ["full", "face", "eye"],          [128, 128, 64],      "gated",       0.0, 0.0),
    ("E_quad_gated_feature",  ["full", "face", "eye", "stats"], [128, 128, 64, 64],  "gated",       0.2, 0.0),
    ("F_eye_stats_concat",    ["eye", "stats"],                 [64, 64],            "concat",      0.0, 0.0),
    ("G_tri_gated_logit",     ["full", "face", "eye"],          [128, 128, 64],      "gated_logit", 0.0, 0.0),
    ("H_tri_gated_logit_ent", ["full", "face", "eye"],          [128, 128, 64],      "gated_logit", 0.0, 0.02),
    ("I_quad_gated_logit",    ["full", "face", "eye", "stats"], [128, 128, 64, 64],  "gated_logit", 0.0, 0.0),
    ("J_quad_logit_ent_md",   ["full", "face", "eye", "stats"], [128, 128, 64, 64],  "gated_logit", 0.2, 0.02),
]
SUBJECT_VARIANTS = ["A_tri_concat", "B_eye_only", "C_appearance_only",
                    "E_quad_gated_feature", "F_eye_stats_concat", "I_quad_gated_logit"]


def load_ablation_module():
    spec = importlib.util.spec_from_file_location("yawndd_stream_ablation", ABL_PATH)
    Y = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Y)
    return Y


class ArraySource:
    """Thay Y.load(split, name) bằng tra mảng trong RAM theo index của fold hiện tại."""

    def __init__(self, meta):
        self.meta = meta
        self.arrays = {}
        self.fold = None

    def need(self, file_key):
        if file_key not in self.arrays:
            stream = {v: k for k, v in D.STREAM_FILE.items()}[file_key]
            print(f"  nạp luồng {stream} ...", flush=True)
            self.arrays[file_key] = D.load_stream(stream)
        return self.arrays[file_key]

    def load(self, split, name):
        idx = self.fold[split]
        if name == "labels":
            return self.meta["labels"][idx]
        return self.need(name)[idx]


def train_eval(Y, streams, hiddens, fusion, mod_drop, entropy_w, seed, device, epochs):
    """Bản sao Y.run_variant (cùng thuật toán) nhưng trả thêm dự đoán và thông tin dừng."""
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
    is_gated = fusion in ("gated", "gated_logit")
    if is_gated:
        model = Y.GatedMultiStream(encs, hiddens, Y.NUM_CLASSES, modality_dropout=mod_drop,
                                   fusion_mode=("logit" if fusion == "gated_logit" else "feature"),
                                   entropy_weight=entropy_w).to(device)
    else:
        model = Y.ConcatMultiStream(encs, hiddens, Y.NUM_CLASSES).to(device)

    ytr = ds["train"].labels
    cnt = np.bincount(ytr, minlength=Y.NUM_CLASSES).astype(np.float64)
    w = cnt.sum() / (Y.NUM_CLASSES * np.maximum(cnt, 1))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-1)

    best, best_state, bad, best_ep, ep = float("inf"), None, 0, 0, 0
    for ep in range(epochs):
        model.train()
        for xs, y in loaders["train"]:
            xs = [x.to(device) for x in xs]
            y = y.to(device)
            opt.zero_grad()
            loss = crit(model(xs), y)
            if is_gated:
                loss = loss + model.gate_penalty()
            loss.backward()
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xs, y in loaders["val"]:
                xs = [x.to(device) for x in xs]
                y = y.to(device)
                vl += crit(model(xs), y).item() * y.size(0)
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
    preds, trues = [], []
    with torch.no_grad():
        for xs, y in loaders["test"]:
            xs = [x.to(device) for x in xs]
            preds.extend(torch.argmax(model(xs), dim=1).cpu().numpy().tolist())
            trues.extend(y.numpy().tolist())
    alphas = model.gate.alphas().detach().cpu().numpy().tolist() if is_gated else None
    info = {"best_val_loss": float(best), "best_epoch": best_ep, "stopped_epoch": ep + 1,
            "alphas": alphas, "class_weight": w.tolist()}
    return np.array(trues), np.array(preds), info, best_state, dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["orig", "subject"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y = load_ablation_module()
    meta = D.load_meta()
    folds = D.get_folds(meta, args.protocol)

    seeds = args.seeds or ([42, 7, 2024, 1, 2] if args.protocol == "orig" else [42, 7, 2024])
    names = args.variants or ([v[0] for v in VARIANTS] if args.protocol == "orig" else SUBJECT_VARIANTS)
    epochs = Y.EPOCHS
    if args.smoke:
        seeds, names, epochs = [42], ["B_eye_only", "A_tri_concat"], 1
    vmap = {v[0]: v for v in VARIANTS}
    cfg = {"protocol": args.protocol, "seeds": seeds, "variants": [vmap[n] for n in names],
           "epochs": epochs, "patience": Y.PATIENCE, "batch": Y.BATCH, "device": str(device),
           "n_folds": len(folds), "smoke": args.smoke}
    tag = f"yawdd_{args.protocol}_deep" + ("_SMOKE" if args.smoke else "")

    with Run(tag, cfg, __file__, extra_files=[ABL_PATH, os.path.join(REPO, "gated_fusion.py"),
                                             os.path.join(HERE_DATA, "yawdd_data.py")]) as run:
        src = ArraySource(meta)
        if args.protocol == "orig":
            Y.FEAT_DIR = D.FEAT_DIR               # dùng đúng file *_strat.pkl gốc
        else:
            Y.load = src.load                    # tra theo fold
        results = {}
        for fi, fold in enumerate(folds):
            print(f"\n######## fold {fi}: train={len(fold['train'])} val={len(fold['val'])} "
                  f"test={len(fold['test'])} ########", flush=True)
            src.fold = fold
            Y._RAW_CACHE.clear()
            test_ids = [str(meta["chunk_ids"][i]) for i in fold["test"]]
            for name in names:
                _, streams, hiddens, fusion, md, ew = vmap[name]
                for seed in seeds:
                    t0 = time.time()
                    yt, yp, info, state, dims = train_eval(Y, streams, hiddens, fusion, md, ew,
                                                           seed, device, epochs)
                    if args.protocol == "orig":
                        assert [str(c) for c in D._pk("yawndd_test_chunk_ids_strat.pkl")] == test_ids
                    m = metrics(yt, yp, D.NUM_CLASSES)
                    m.update(info)
                    m.update({"fold": fi, "seed": seed, "sec": round(time.time() - t0, 1)})
                    results.setdefault(name, []).append(m)
                    run.save_preds(f"preds_{name}_fold{fi}_seed{seed}.csv", test_ids,
                                   {"y_true": yt, "y_pred": yp})
                    if seed == seeds[0] and fi == 0:
                        torch.save({"state_dict": state, "streams": streams, "hiddens": hiddens,
                                    "dims": dims, "fusion": fusion, "seed": seed,
                                    "protocol": args.protocol},
                                   run.path(f"ckpt_{name}_seed{seed}.pt"))
                    a = "" if info["alphas"] is None else " alpha=" + "/".join(
                        f"{x:.3f}" for x in info["alphas"])
                    print(f"  {name:24s} fold={fi} seed={seed:<5d} acc={m['acc']:.4f} "
                          f"mF1={m['macro_f1']:.4f} ep*={info['best_epoch']}{a} ({m['sec']}s)",
                          flush=True)
                    run.save_json("partial_results.json", results)
        summary = {n: aggregate(r) for n, r in results.items()}
        print("\n=== TỔNG HỢP ===")
        for n, s in sorted(summary.items(), key=lambda kv: -kv[1]["acc"]["mean"]):
            print(f"{n:24s} acc={s['acc']['mean']:.4f}±{s['acc']['std']:.4f} "
                  f"mF1={s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f} "
                  f"balAcc={s['balanced_acc']['mean']:.4f}")
        run.finish({"protocol": args.protocol, "summary": summary, "runs": results})


HERE_DATA = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    main()
