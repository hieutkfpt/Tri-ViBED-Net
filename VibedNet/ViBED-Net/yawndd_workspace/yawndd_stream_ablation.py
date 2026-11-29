# -*- coding: utf-8 -*-
"""
yawndd_stream_ablation.py
==========================
ĐO ĐỊNH LƯỢNG: luồng nào mang tín hiệu trên YawDD, và làm sao GIỮ kiến trúc 3 luồng
mà vẫn đạt hiệu năng của physio-only.

KẾT QUẢ ĐÃ CÓ (split video-independent, test n=392, baseline 0.4821, 3 seed):
  C. chỉ luồng eye ................ 0.8257 ±0.0064   <- trần hiện tại
  A. 3 luồng nối thẳng (128/128/16) 0.5952 ±0.0829
  D. chỉ ngoại hình (full+face) ... 0.4031 ±0.0652   (DƯỚI baseline)
  LogReg 5 chiều thống kê MAR ..... 0.8776           (cao hơn mọi model sâu)

VẤN ĐỀ: bỏ luồng bằng tay thì mỗi dataset một kiến trúc -> không so sánh ngang hàng
được trong báo cáo. GIẢI PHÁP: `GatedFusion` — giữ 3 luồng, để mô hình TỰ học trọng số
mỗi luồng. Script này kiểm chứng xem cổng có lấy lại được ~0.83 hay không.

Thêm biến thể dùng NHÁNH THỐNG KÊ (`physio_features.temporal_stats`): cùng 8 chiều đó
nhưng tổng hợp theo thời gian — biểu diễn mạnh nhất theo đo đạc, KHÔNG cần trích lại gì.

Chạy:  python yawndd_stream_ablation.py
"""
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from physio_features import batch_temporal_stats          # noqa: E402
from gated_fusion import GatedMultiStream                 # noqa: E402

FEAT_DIR = "../yawndd_features"
CLASS_NAMES = ["Normal", "Talking", "Yawning"]
NUM_CLASSES = 3
BATCH = 32
EPOCHS = 40
PATIENCE = 12
SEEDS = [42, 7, 2024]

STREAM_FILE = {
    "full": "video_features_60",
    "face": "face_deep_features_60",
    "eye": "eye_features",
    "stats": "eye_features",      # dẫn xuất: thống kê thời gian của chính eye
}

_RAW_CACHE = {}


def load(split, name):
    with open(os.path.join(FEAT_DIR, f"yawndd_{split}_{name}_strat.pkl"), "rb") as f:
        return pickle.load(f)


def get_stream(split, stream):
    """Nạp (và cache) MỘT luồng. Cache theo từng luồng để không nhân bản mảng 600MB."""
    key = (split, stream)
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]
    arr = np.asarray(load(split, STREAM_FILE[stream]), dtype=np.float32)
    if stream == "stats":
        arr = batch_temporal_stats(arr)      # (N, 60, 8) -> (N, 80)
    _RAW_CACHE[key] = arr
    return arr


class StreamDataset(Dataset):
    def __init__(self, split, streams):
        self.data = [get_stream(split, s) for s in streams]
        self.labels = np.asarray(load(split, "labels"))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return ([torch.from_numpy(d[i]) for d in self.data],
                torch.tensor(int(self.labels[i]), dtype=torch.long))


def collate(batch):
    n = len(batch[0][0])
    return ([torch.stack([b[0][k] for b in batch]) for k in range(n)],
            torch.stack([b[1] for b in batch]))


class LSTMClassifier(nn.Module):
    """Giống hệt bản trong notebook: bottleneck khi input_size > 100."""

    def __init__(self, input_size, hidden_size, num_layers=1, dropout_rate=0.5):
        super().__init__()
        self.use_bottleneck = input_size > 100
        if self.use_bottleneck:
            self.bottleneck = nn.Sequential(
                nn.Linear(input_size, 64), nn.ReLU(),
                nn.LayerNorm(64), nn.Dropout(dropout_rate))
            lstm_input = 64
        else:
            lstm_input = input_size
        self.lstm = nn.LSTM(lstm_input, hidden_size, num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        if self.use_bottleneck:
            x = self.bottleneck(x)
        _, (hn, _) = self.lstm(x)
        return self.dropout(hn[-1])


class StatsMLP(nn.Module):
    """Encoder cho nhánh thống kê (vector 80 chiều, không phải chuỗi)."""

    def __init__(self, input_size, hidden_size, dropout_rate=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Dropout(dropout_rate),
            nn.Linear(128, hidden_size), nn.ReLU(), nn.Dropout(dropout_rate))

    def forward(self, x):
        return self.net(x)


class ConcatMultiStream(nn.Module):
    """Nối thẳng — kiến trúc GỐC, để đối chứng với bản có cổng."""

    def __init__(self, encoders, hiddens, num_classes, dropout=0.5):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.mlp = nn.Sequential(
            nn.Linear(sum(hiddens), 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, num_classes))
        self.last_alphas = None

    def forward(self, xs):
        return self.mlp(torch.cat([e(x) for e, x in zip(self.encoders, xs)], dim=1))


def build_encoders(streams, dims, hiddens, dropout=0.5):
    encs = []
    for s, d, h in zip(streams, dims, hiddens):
        encs.append(StatsMLP(d, h, dropout) if s == "stats"
                    else LSTMClassifier(d, h, dropout_rate=dropout))
    return encs


def run_variant(tag, streams, hiddens, device, seed=42, fusion="concat",
                mod_drop=0.0, verbose=True, save_path=None, entropy_w=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = {sp: StreamDataset(sp, streams) for sp in ("train", "val", "test")}
    loaders = {sp: DataLoader(ds[sp], batch_size=BATCH, shuffle=(sp == "train"),
                              collate_fn=collate) for sp in ds}
    dims = [d.shape[-1] for d in ds["train"].data]
    encs = build_encoders(streams, dims, hiddens)

    is_gated = fusion in ("gated", "gated_logit")
    if is_gated:
        model = GatedMultiStream(
            encs, hiddens, NUM_CLASSES, modality_dropout=mod_drop,
            fusion_mode=("logit" if fusion == "gated_logit" else "feature"),
            entropy_weight=entropy_w).to(device)
    else:
        model = ConcatMultiStream(encs, hiddens, NUM_CLASSES).to(device)

    ytr = ds["train"].labels
    cnt = np.bincount(ytr, minlength=NUM_CLASSES).astype(np.float64)
    w = cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-1)

    best, best_state, bad, ep = float("inf"), None, 0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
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
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xs, y in loaders["test"]:
            xs = [x.to(device) for x in xs]
            preds.extend(torch.argmax(model(xs), dim=1).cpu().numpy())
            trues.extend(y.numpy())
    acc = accuracy_score(trues, preds)
    mf1 = f1_score(trues, preds, average="macro")

    alpha_str = ""
    if is_gated:
        alpha_str = model.alpha_report(streams)

    if verbose:
        print(f"\n{'='*74}\n{tag}  (seed={seed})\n{'='*74}")
        print(f"luồng={streams} hidden={hiddens} fusion={fusion} "
              f"mod_drop={mod_drop} val_loss={best:.4f} epoch dừng={ep+1} "
              f"({time.time()-t0:.0f}s)")
        if alpha_str:
            print(f"  ALPHA HỌC ĐƯỢC: {alpha_str}")
        print(classification_report(trues, preds, target_names=CLASS_NAMES, digits=4))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"state_dict": best_state, "streams": streams, "hiddens": hiddens,
                    "dims": dims, "fusion": fusion, "num_classes": NUM_CLASSES,
                    "test_acc": acc, "test_macro_f1": mf1, "seed": seed}, save_path)
        print(f"  -> đã lưu {save_path}")

    alphas = None
    if is_gated:
        alphas = model.gate.alphas().detach().cpu().numpy()
    return acc, mf1, alphas


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yte = np.asarray(load("test", "labels"))
    baseline = np.bincount(yte).max() / len(yte)
    print(f"Device: {device} | test n={len(yte)} | majority baseline={baseline:.4f}")

    # (tag, streams, hiddens, fusion, modality_dropout, entropy_weight)
    F3 = ["full", "face", "eye"]
    F4 = ["full", "face", "eye", "stats"]
    VARIANTS = [
        ("A. 3 luong NOI THANG (goc)",        F3, [128, 128, 16],      "concat",      0.0, 0.0),
        ("B. CHI eye (moc physio-only)",      ["eye"], [64],           "concat",      0.0, 0.0),
        ("C. CHI ngoai hinh (full+face)",     ["full","face"], [128,128], "concat",   0.0, 0.0),
        ("D. 3 luong + gated MUC DAC TRUNG",  F3, [128, 128, 64],      "gated",       0.0, 0.0),
        ("E. 4 luong + gated DAC TRUNG+stats",F4, [128,128,64,64],     "gated",       0.2, 0.0),
        ("F. eye + stats (khong cong)",       ["eye","stats"], [64,64],"concat",      0.0, 0.0),
        ("G. 3 luong + gated MUC LOGIT",      F3, [128, 128, 64],      "gated_logit", 0.0, 0.0),
        ("H. 3 luong + gated LOGIT + entropy",F3, [128, 128, 64],      "gated_logit", 0.0, 0.02),
        ("I. 4 luong + gated LOGIT + stats",  F4, [128,128,64,64],     "gated_logit", 0.0, 0.0),
        ("J. 4 luong gated LOGIT+ent+moddrop",F4, [128,128,64,64],     "gated_logit", 0.2, 0.02),
    ]

    agg = {}
    for tag, streams, hiddens, fusion, md, ew in VARIANTS:
        accs, f1s, alist = [], [], []
        for si, sd in enumerate(SEEDS):
            a, m, al = run_variant(tag, streams, hiddens, device, seed=sd,
                                   fusion=fusion, mod_drop=md, verbose=(si == 0),
                                   entropy_w=ew)
            accs.append(a)
            f1s.append(m)
            if al is not None:
                alist.append(al)
        mean_alpha = np.mean(alist, axis=0) if alist else None
        agg[tag] = (np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s),
                    accs, streams, mean_alpha)
        extra = ""
        if mean_alpha is not None:
            extra = "  alpha TB: " + " ".join(
                f"{n}={v:.3f}" for n, v in zip(streams, mean_alpha))
        print(f"  >> {tag}: {[round(a,4) for a in accs]} "
              f"TB={np.mean(accs):.4f} ±{np.std(accs):.4f}{extra}")

    print(f"\n\n{'='*86}\nBẢNG TỔNG HỢP — YawDD, split video-independent, test n={len(yte)}")
    print(f"{len(SEEDS)} seed {SEEDS}, trung bình ± độ lệch chuẩn\n{'='*86}")
    print(f"{'Biến thể':40s} {'Acc':>16s} {'MacroF1':>16s} {'vs base':>8s}")
    print("-" * 86)
    for tag, (ma, sa, mf, sf, _, _, _) in sorted(agg.items(), key=lambda r: -r[1][0]):
        print(f"{tag:40s} {ma:8.4f}±{sa:<6.4f} {mf:8.4f}±{sf:<6.4f} {ma-baseline:+8.4f}")
    print("-" * 86)
    print(f"{'majority baseline':40s} {baseline:8.4f}")

    print(f"\n{'='*86}\nALPHA HỌC ĐƯỢC (trung bình 3 seed) — mô hình tự chọn luồng nào\n{'='*86}")
    for tag, (_, _, _, _, _, streams, ma_) in agg.items():
        if ma_ is not None:
            print(f"  {tag:40s} " + "  ".join(
                f"{n}={v:.3f}" for n, v in zip(streams, ma_)))

    best_tag = max(agg, key=lambda t: agg[t][0])
    print(f"\nTốt nhất: {best_tag} ({agg[best_tag][0]:.4f})")


if __name__ == "__main__":
    main()
