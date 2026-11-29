# -*- coding: utf-8 -*-
"""
uta_cv.py — thí nghiệm chính trên UTA-RLDD dựng lại (GĐ3), đánh giá THEO NGƯỜI.

Giao thức:
  subject : 5-fold StratifiedGroupKFold theo người (48 người), val = 1/5 số người của phần train.
  orig    : phép chia gốc của bộ dữ liệu — Train (người 1-40) / Validation (người 41-48) làm test;
            val lấy theo người từ phần Train.
Nhãn: huấn luyện trên L0 (nhãn gốc của video) hoặc L1 (nhãn sau luật làm sạch);
      LUÔN đánh giá trên cả L0 và L1, và riêng trên nhóm đoạn bị đổi nhãn / giữ nguyên.

Lưới thí nghiệm (--grid):
  main    : {tri, physio, dual, tri_mar0, physio_stats} x {L1, L0}, quy trình gốc của notebook LSTM
  ctrl    : tri-LSTM vs tri-Transformer, CÙNG một quy trình huấn luyện (so sánh có kiểm soát)
  orig    : tri / dual / physio trên phép chia gốc (người 1-40 -> 41-48)
  shallow : LogReg / HGB trên stats-80, cây quyết định độ sâu 3 trên các chỉ số của luật (CPU)
Mỗi đơn vị (cấu hình, fold, seed) ghi ngay vào results.jsonl -> chạy lại với --resume <thư mục>
sẽ bỏ qua đơn vị đã xong.

    python uta_cv.py --grid main
    python uta_cv.py --grid main --resume runs/2026..._uta_cv_main
    python uta_cv.py --grid main --smoke            (dữ liệu giả, 1 epoch — kiểm tra mã)
"""
import os
import sys
import json
import time
import argparse

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from rv2_common import Run, metrics, aggregate, set_seed, REPO, RUNS
from physio_features import batch_temporal_stats

K = 3
CLASS_NAMES = ["Alert", "Low Vigilance", "Drowsy"]
MAR_DIM = 6

MODELS = {
    "tri":          {"streams": ["full", "face", "eye"], "enc": "lstm", "hiddens": [128, 128, 16]},
    "dual":         {"streams": ["full", "face"], "enc": "lstm", "hiddens": [128, 128]},
    "physio":       {"streams": ["eye"], "enc": "lstm", "hiddens": [64]},
    "physio_stats": {"streams": ["eye", "stats"], "enc": "lstm", "hiddens": [64, 64]},
    "tri_mar0":     {"streams": ["full", "face", "eye"], "enc": "lstm", "hiddens": [128, 128, 16],
                     "zero_mar": True},
    "tri_tf":       {"streams": ["full", "face", "eye"], "enc": "transformer",
                     "hiddens": [256, 256, 256]},
}
# nb_lstm: đúng quy trình notebook uta-lstm-training (CE không trọng số, AdamW 5e-4/wd 0.1,
#          40 epoch cố định, giữ checkpoint val loss nhỏ nhất)
# ctrl   : đúng quy trình notebook uta-transformer-training (CE trọng số nghịch tần suất,
#          AdamW 5e-4/wd 1e-2, cosine 80 epoch, patience 15, clip 1.0) — áp cho CẢ HAI bộ mã hoá
PROTOCOLS = {
    "nb_lstm": {"weighted": False, "lr": 5e-4, "wd": 1e-1, "epochs": 40, "patience": None,
                "cosine": False, "clip": None, "batch": 32},
    "ctrl":    {"weighted": True, "lr": 5e-4, "wd": 1e-2, "epochs": 80, "patience": 15,
                "cosine": True, "clip": 1.0, "batch": 32},
}
GRIDS = {
    "main": ("subject", [("tri", "nb_lstm", "L1"), ("physio", "nb_lstm", "L1"),
                         ("dual", "nb_lstm", "L1"), ("tri", "nb_lstm", "L0"),
                         ("dual", "nb_lstm", "L0"), ("physio", "nb_lstm", "L0"),
                         ("tri_mar0", "nb_lstm", "L1"), ("physio_stats", "nb_lstm", "L1"),
                         ("tri_mar0", "nb_lstm", "L0"), ("physio_stats", "nb_lstm", "L0")]),
    "ctrl": ("subject", [("tri", "ctrl", "L1"), ("tri_tf", "ctrl", "L1")]),
    "orig": ("orig", [("tri", "nb_lstm", "L1"), ("tri", "nb_lstm", "L0"),
                      ("dual", "nb_lstm", "L1"), ("physio", "nb_lstm", "L1")]),
    # ĐỐI CHỨNG: chia ở mức ĐOẠN (cùng một người có thể ở cả train lẫn test).
    # Nếu ở đây lại đạt ~0,8 thì mức sụt khi chia theo người là do rò rỉ, không phải lỗi dữ liệu.
    "chunk": ("chunk", [("tri", "nb_lstm", "L1"), ("physio", "nb_lstm", "L1"),
                        ("dual", "nb_lstm", "L1"), ("tri", "nb_lstm", "L0")]),
}


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
def load_data(smoke):
    if smoke:                       # dữ liệu giả cùng hình dạng, 48 người x 12 đoạn
        rng = np.random.default_rng(0)
        n = 48 * 12
        subj = np.repeat(np.arange(1, 49), 12)
        L0 = np.tile(np.repeat([0, 1, 2], 4), 48)
        L1 = L0.copy()
        flip = rng.random(n) < 0.2
        L1[flip] = (L0[flip] + 1) % 3
        d = {"full": rng.standard_normal((n, 60, 1280)).astype(np.float16),
             "face": rng.standard_normal((n, 60, 1280)).astype(np.float16),
             "eye": rng.random((n, 60, 8)).astype(np.float32),
             "subject": subj, "L0": L0, "L1": L1,
             "split_orig": np.where(subj <= 40, "Train", "Validation"),
             "sample_id": np.arange(n),
             "rule_feats": rng.random((n, 4)).astype(np.float32)}
        d["relabeled"] = (d["L0"] != d["L1"]).astype(int)
        d["stats"] = batch_temporal_stats(d["eye"])
        return d
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from uta_build import read_index, out_dir
    od = out_dir(False)
    idx = read_index(od)
    ok = idx["feat_ok"] == 1
    print(f"index: {len(ok)} đoạn, dùng {ok.sum()} đoạn có đặc trưng", flush=True)
    d = {k: idx[k][ok] for k in ("subject", "L0", "L1", "relabeled", "sample_id", "split_orig")}
    t0 = time.time()
    for s, fn in (("full", "full.npy"), ("face", "face.npy"), ("eye", "eye.npy")):
        a = np.load(os.path.join(od, fn), mmap_mode="r")
        d[s] = np.ascontiguousarray(a[np.where(ok)[0]])
    print(f"nạp đặc trưng vào RAM trong {time.time() - t0:.0f}s", flush=True)
    d["stats"] = batch_temporal_stats(d["eye"])
    rf = np.stack([idx[k][ok] for k in ("perclos", "max_mar", "mean_mar", "pitch_var")], 1)
    rf = np.where(np.isnan(rf), np.nanmedian(rf, 0), rf).astype(np.float32)
    d["rule_feats"] = rf
    return d


def make_folds(d, protocol, seed=42):
    subj, y = d["subject"], d["L0"]
    idx = np.arange(len(y))

    def inner(tr_all, s):
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        a, b = next(sg.split(tr_all, y[tr_all], groups=subj[tr_all]))
        return tr_all[a], tr_all[b]

    folds = []
    if protocol == "subject":
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for f, (tr_all, te) in enumerate(outer.split(idx, y, groups=subj)):
            tr, va = inner(tr_all, seed + f)
            folds.append({"train": tr, "val": va, "test": te})
    elif protocol == "orig":
        tr_all = idx[d["split_orig"] == "Train"]
        te = idx[d["split_orig"] == "Validation"]
        tr, va = inner(tr_all, seed)
        folds.append({"train": tr, "val": va, "test": te})
    elif protocol == "chunk":
        from sklearn.model_selection import StratifiedKFold, train_test_split
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for f, (tr_all, te) in enumerate(outer.split(idx, y)):
            tr, va = train_test_split(tr_all, test_size=0.2, stratify=y[tr_all],
                                      random_state=seed + f)
            folds.append({"train": tr, "val": va, "test": te})
        return folds                      # cố ý KHÔNG kiểm tra giao người (đây là đối chứng rò rỉ)
    else:
        raise ValueError(protocol)
    for f in folds:
        a, b, c = (set(subj[f[k]]) for k in ("train", "val", "test"))
        assert not (a & b) and not (a & c) and not (b & c), "rò rỉ người giữa các tập"
    return folds


# ---------------------------------------------------------------------------
# Mô hình — sao chép đúng từ notebook / yawndd_stream_ablation
# ---------------------------------------------------------------------------
def build_torch_modules():
    import torch
    import torch.nn as nn

    class LSTMClassifier(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=1, dropout_rate=0.5):
            super().__init__()
            self.use_bottleneck = input_size > 100
            if self.use_bottleneck:
                self.bottleneck = nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(),
                                                nn.LayerNorm(64), nn.Dropout(dropout_rate))
                lstm_input = 64
            else:
                lstm_input = input_size
            self.lstm = nn.LSTM(lstm_input, hidden_size, num_layers=num_layers, batch_first=True,
                                dropout=dropout_rate if num_layers > 1 else 0.0)
            self.dropout = nn.Dropout(dropout_rate)

        def forward(self, x):
            if self.use_bottleneck:
                x = self.bottleneck(x)
            _, (hn, _) = self.lstm(x)
            return self.dropout(hn[-1])

    class LearnablePositionalEncoding(nn.Module):
        def __init__(self, max_len, d_model):
            super().__init__()
            self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))

        def forward(self, x):
            return x + self.pos_embedding[:, :x.size(1)]

    class CustomTransformerModel(nn.Module):
        def __init__(self, input_dim=1280, seq_len=60, nhead=4, hidden_dim=256, ff_dim=512,
                     num_layers=1, dropout=0.3):
            super().__init__()
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
            self.input_projection = nn.Linear(input_dim, hidden_dim)
            self.pos_encoder = LearnablePositionalEncoding(seq_len + 1, hidden_dim)
            layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead,
                                               dim_feedforward=ff_dim, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.dropout = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, x):
            B = x.size(0)
            x = self.input_projection(x)
            x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
            x = self.dropout(self.pos_encoder(x))
            x = self.transformer_encoder(x)
            return self.norm(x[:, 0])

    class StatsMLP(nn.Module):
        def __init__(self, input_size, hidden_size, dropout_rate=0.5):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(input_size, 128), nn.ReLU(), nn.LayerNorm(128),
                                     nn.Dropout(dropout_rate), nn.Linear(128, hidden_size),
                                     nn.ReLU(), nn.Dropout(dropout_rate))

        def forward(self, x):
            return self.net(x)

    class MultiStream(nn.Module):
        def __init__(self, encoders, hiddens, mlp_hidden, dropout):
            super().__init__()
            self.encoders = nn.ModuleList(encoders)
            self.mlp = nn.Sequential(nn.Linear(sum(hiddens), mlp_hidden), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(mlp_hidden, K))

        def forward(self, xs):
            return self.mlp(torch.cat([e(x) for e, x in zip(self.encoders, xs)], dim=1))

    def build(spec, dims):
        encs = []
        for s, dim, h in zip(spec["streams"], dims, spec["hiddens"]):
            if s == "stats":
                encs.append(StatsMLP(dim, h))
            elif spec["enc"] == "transformer":
                encs.append(CustomTransformerModel(input_dim=dim, hidden_dim=h))
            else:
                encs.append(LSTMClassifier(dim, h))
        if spec["enc"] == "transformer":
            return MultiStream(encs, spec["hiddens"], 128, 0.3)
        return MultiStream(encs, spec["hiddens"], 64, 0.5)

    return build


def train_unit(d, fold, model_name, proto_name, label_key, seed, device, build, epochs_override,
               return_probs=False):
    import torch
    import torch.nn as nn
    spec, P = MODELS[model_name], dict(PROTOCOLS[proto_name])
    if epochs_override:
        P["epochs"] = epochs_override
    set_seed(seed)
    arrays = []
    for s in spec["streams"]:
        a = d[s]
        if spec.get("zero_mar") and s == "eye":
            a = a.copy()
            a[:, :, MAR_DIM] = 0.0
        arrays.append(a)
    dims = [a.shape[-1] for a in arrays]
    model = build(spec, dims).to(device)
    y = d[label_key]
    tr, va, te = fold["train"], fold["val"], fold["test"]
    if P["weighted"]:
        cnt = np.bincount(y[tr], minlength=K).astype(np.float32)
        w = 1.0 / (cnt + 1e-6)
        w = w / w.sum() * K
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P["epochs"]) if P["cosine"] else None
    gen = np.random.default_rng(seed)

    def batch(ids):
        return [torch.from_numpy(np.asarray(a[ids], dtype=np.float32)).to(device) for a in arrays]

    def run_eval(ids):
        model.eval()
        out, prob, tot = [], [], 0.0
        with torch.no_grad():
            for i in range(0, len(ids), 256):
                b = ids[i:i + 256]
                lg = model(batch(b))
                tot += crit(lg, torch.from_numpy(y[b]).long().to(device)).item() * len(b)
                out.append(lg.argmax(1).cpu().numpy())
                prob.append(torch.softmax(lg.float(), 1).cpu().numpy())
        run_eval.last_probs = np.concatenate(prob)
        return tot / len(ids), np.concatenate(out)

    best, best_state, best_ep, bad, ep = float("inf"), None, 0, 0, 0
    for ep in range(P["epochs"]):
        model.train()
        perm = gen.permutation(tr)
        for i in range(0, len(perm), P["batch"]):
            b = np.sort(perm[i:i + P["batch"]])
            opt.zero_grad()
            loss = crit(model(batch(b)), torch.from_numpy(y[b]).long().to(device))
            loss.backward()
            if P["clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), P["clip"])
            opt.step()
        vl, _ = run_eval(va)
        if sched is not None:
            sched.step()
        if vl < best:
            best, best_ep, bad = vl, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if P["patience"] and bad >= P["patience"]:
                break
    if best_state is None:          # val loss không hữu hạn suốt quá trình -> báo rõ thay vì sập
        raise FloatingPointError(f"val loss không hữu hạn ({best}) cho {model_name}/{proto_name} "
                                 f"seed {seed}: kiểm tra NaN/inf trong dữ liệu vào")
    model.load_state_dict(best_state)
    _, pred = run_eval(te)
    n_par = sum(p.numel() for p in model.parameters())
    if return_probs:
        return pred, run_eval.last_probs, {"best_val_loss": float(best), "best_epoch": best_ep,
                                           "stopped_epoch": ep + 1, "n_params": int(n_par)}, best_state
    return pred, {"best_val_loss": float(best), "best_epoch": best_ep, "stopped_epoch": ep + 1,
                  "n_params": int(n_par)}, best_state


def evaluate(d, te, pred):
    out = {}
    for lab in ("L0", "L1"):
        out[f"vs_{lab}"] = metrics(d[lab][te], pred, K)
        for nm, msk in (("relabeled", d["relabeled"][te] == 1), ("kept", d["relabeled"][te] == 0)):
            if msk.any():
                out[f"vs_{lab}_{nm}"] = metrics(d[lab][te][msk], pred[msk], K)
    return out


def shallow_units(d, folds, seeds):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier
    makers = {
        "logreg_stats80": ("stats", lambda s: make_pipeline(StandardScaler(),
                                                            LogisticRegression(max_iter=5000))),
        "hgb_stats80": ("stats", lambda s: HistGradientBoostingClassifier(random_state=s)),
        "ruletree_d3": ("rule_feats", lambda s: DecisionTreeClassifier(max_depth=3, random_state=s)),
    }
    for fi, f in enumerate(folds):
        for lab in ("L1", "L0"):
            for name, (feat, mk) in makers.items():
                mdl = mk(seeds[0])
                mdl.fit(d[feat][f["train"]], d[lab][f["train"]])
                yield (name, "sklearn", lab, fi, seeds[0]), mdl.predict(d[feat][f["test"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=list(GRIDS) + ["shallow"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="giới hạn mô hình, vd: tri physio")
    args = ap.parse_args()

    protocol = "subject" if args.grid == "shallow" else GRIDS[args.grid][0]
    units = [] if args.grid == "shallow" else GRIDS[args.grid][1]
    if args.only:
        units = [u for u in units if u[0] in args.only]
    epochs_override = 1 if args.smoke else None
    cfg = {"grid": args.grid, "protocol": protocol, "units": units, "seeds": args.seeds,
           "models": MODELS, "protocols": PROTOCOLS, "smoke": args.smoke}
    name = f"uta_cv_{args.grid}" + ("_SMOKE" if args.smoke else "")

    run = Run(name, cfg, __file__, extra_files=[os.path.join(REPO, "physio_features.py")])
    with run:
        res_path = run.path("results.jsonl")
        done = set()
        if args.resume:
            prev = os.path.join(args.resume, "results.jsonl")
            if os.path.exists(prev):
                with open(prev, encoding="utf-8") as f, open(res_path, "w", encoding="utf-8") as g:
                    for line in f:
                        r = json.loads(line)
                        done.add(tuple(r["key"]))
                        g.write(line)
            print(f"resume: {len(done)} đơn vị đã xong từ {args.resume}")
        d = load_data(args.smoke)
        folds = make_folds(d, protocol)
        for fi, f in enumerate(folds):
            print(f"fold {fi}: train={len(f['train'])} ({len(set(d['subject'][f['train']]))} người) "
                  f"val={len(f['val'])} test={len(f['test'])} "
                  f"({len(set(d['subject'][f['test']]))} người)", flush=True)

        def write(key, pred, extra, te):
            rec = {"key": list(key), "eval": evaluate(d, te, pred), **extra}
            with open(res_path, "a", encoding="utf-8") as g:
                g.write(json.dumps(rec, ensure_ascii=False) + "\n")
            run.save_preds("preds_{}_{}_{}_fold{}_seed{}.csv".format(*key),
                           d["sample_id"][te].tolist(),
                           {"L0": d["L0"][te], "L1": d["L1"][te], "pred": pred})
            e = rec["eval"]
            print(f"  {key}  acc(L1)={e['vs_L1']['acc']:.4f} mF1(L1)={e['vs_L1']['macro_f1']:.4f}"
                  f"  acc(L0)={e['vs_L0']['acc']:.4f} mF1(L0)={e['vs_L0']['macro_f1']:.4f}",
                  flush=True)

        if args.grid == "shallow":
            for key, pred in shallow_units(d, folds, args.seeds):
                if tuple(key) not in done:
                    write(key, pred, {}, folds[key[3]]["test"])
        else:
            import torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            build = build_torch_modules()
            for (mname, pname, lab) in units:
                for fi, f in enumerate(folds):
                    for seed in args.seeds:
                        key = (mname, pname, lab, fi, seed)
                        if key in done:
                            continue
                        t0 = time.time()
                        pred, info, state = train_unit(d, f, mname, pname, lab, seed, device,
                                                       build, epochs_override)
                        info["sec"] = round(time.time() - t0, 1)
                        write(key, pred, info, f["test"])
                        if fi == 0 and seed == args.seeds[0]:
                            torch.save({"state_dict": state, "model": mname, "spec": MODELS[mname],
                                        "protocol": pname, "label": lab},
                                       run.path(f"ckpt_{mname}_{pname}_{lab}_fold0.pt"))
        # tổng hợp
        recs = [json.loads(l) for l in open(res_path, encoding="utf-8")]
        groups = {}
        for r in recs:
            groups.setdefault(tuple(r["key"][:3]), []).append(r["eval"])
        summary = {}
        for g, evs in groups.items():
            summary["|".join(g)] = {ev: aggregate([e[ev] for e in evs if ev in e])
                                    for ev in evs[0]}
        print("\n=== TỔNG HỢP (mean ± std qua fold x seed) ===")
        for g, s in summary.items():
            print(f"{g:32s} L1: acc={s['vs_L1']['acc']['mean']:.4f}±{s['vs_L1']['acc']['std']:.4f} "
                  f"mF1={s['vs_L1']['macro_f1']['mean']:.4f} | L0: acc={s['vs_L0']['acc']['mean']:.4f}"
                  f"±{s['vs_L0']['acc']['std']:.4f} mF1={s['vs_L0']['macro_f1']['mean']:.4f}")
        run.finish({"grid": args.grid, "protocol": protocol, "summary": summary,
                    "n_units": len(recs)})


if __name__ == "__main__":
    main()
