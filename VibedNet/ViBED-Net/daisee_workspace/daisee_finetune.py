# -*- coding: utf-8 -*-
"""
daisee_finetune.py
===================
Fine-tune backbone CNN END-TO-END trên DAiSEE (4 lớp Engagement), split subject-disjoint.

VÌ SAO PHẢI FINE-TUNE (chẩn đoán 2026-09-13, LogReg, split subject-disjoint):
    eye stats-80 ......................... 0.5311 (split gốc) / 0.4938 (split mới)
    eye stats + face deep ................ 0.4173   <- gộp luồng deep làm HỎNG
    face-crop deep (EfficientNet đóng băng) 0.3622
    full-frame deep (đóng băng) .......... 0.3076
    High(2) vs Very High(3) — 90.1% test — không đặc trưng nào hơn baseline quá 2 điểm.

=> Đặc trưng ĐÓNG BĂNG pretrain ImageNet không mã hoá được mức độ chăm chú. ImageNet dạy
   phân biệt vật thể, không dạy đọc biểu cảm. Cách duy nhất còn lại để vượt 0.60 là cho
   backbone HỌC trên chính DAiSEE.

RÀNG BUỘC PHẦN CỨNG (đã đo): RTX 4060 8188 MiB nhưng desktop chiếm ~4578 MiB
-> chỉ ~3.5 GB khả dụng. Cấu hình mặc định được chọn để vừa mức đó:
    ResNet-18 + 16 khung 224x224 + batch 4 clip (=64 ảnh) + grad-accum 4 (batch hiệu dụng 16)
    + AMP fp16 + đóng băng 2 block đầu.
Đóng bớt Chrome/Word sẽ cho phép tăng --batch.

KIẾN TRÚC (giữ tinh thần đa luồng của ViBED-Net):
    luồng 1 (thị giác)  : ResNet-18 fine-tune -> 16 khung -> ATTENTION POOLING -> hidden
    luồng 2 (sinh lý)   : stats-80 (từ chính 8 chiều cũ, không trích lại) -> MLP -> hidden
    hợp nhất            : nối -> MLP -> 4 lớp

CHỐNG OVERFIT (chỉ 5683 clip train, 73 subject):
  - đóng băng block 1-2, chỉ fine-tune block 3-4 + head
  - layer-wise LR: backbone 1e-4, head 1e-3
  - augment on-the-fly, ÁP CÙNG PHÉP BIẾN ĐỔI cho cả 16 khung của một clip
    (nếu mỗi khung augment khác nhau sẽ phá vỡ tính liên tục thời gian)
  - class weights ∝ (1/n)^0.5 — dịu hơn nghịch tần suất thuần, tránh hy sinh cặp lớp 2/3
    vốn chiếm 90% dữ liệu
  - early stopping theo val accuracy

CHẠY (từ daisee_workspace/):
    python daisee_finetune.py --epochs 1 --limit-batches 20   # smoke test, chốt VRAM
    python daisee_finetune.py                                  # chạy thật
"""
import os
import sys
import time
import json
import pickle
import argparse

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from physio_features import batch_temporal_stats     # noqa: E402

CLASS_NAMES = ["Very Low", "Low", "High", "Very High"]
NUM_CLASSES = 4
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Dataset: đọc khung hình từ memmap, augment nhất quán theo thời gian
# ---------------------------------------------------------------------------
class DaiseeClipDataset(Dataset):
    def __init__(self, frames_dir, indices, labels, stats, train=True, size=224):
        self.frames_dir = frames_dir
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels)
        self.stats = stats
        self.train = train
        self.size = size
        with open(os.path.join(frames_dir, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        self.shape = tuple(meta["shape"])
        self.n_frames = meta["n_frames"]
        self._mm = None          # mở lười, mỗi worker một handle

    def _memmap(self):
        if self._mm is None:
            self._mm = np.memmap(os.path.join(self.frames_dir, "frames.dat"),
                                 dtype=np.uint8, mode="r", shape=self.shape)
        return self._mm

    def __len__(self):
        return len(self.indices)

    def _augment(self, clip):
        """
        clip: (T, H, W, 3) uint8. MỘT bộ tham số augment dùng cho CẢ T khung
        -> giữ nhất quán thời gian (khung 1 và khung 16 phải là cùng một góc nhìn).
        """
        T, H, W, _ = clip.shape

        # random resized crop (cùng một khung cắt cho mọi frame)
        scale = np.random.uniform(0.80, 1.0)
        ch, cw = int(H * scale), int(W * scale)
        y0 = np.random.randint(0, H - ch + 1)
        x0 = np.random.randint(0, W - cw + 1)
        clip = clip[:, y0:y0 + ch, x0:x0 + cw]
        if (ch, cw) != (self.size, self.size):
            clip = np.stack([cv2.resize(f, (self.size, self.size),
                                        interpolation=cv2.INTER_LINEAR) for f in clip])

        if np.random.rand() < 0.5:                      # lật ngang
            clip = clip[:, :, ::-1]

        # jitter độ sáng / tương phản nhẹ (cùng hệ số cho mọi frame)
        a = np.float32(np.random.uniform(0.85, 1.15))   # contrast
        b = np.float32(np.random.uniform(-18, 18))      # brightness
        clip = np.clip(clip.astype(np.float32) * a + b, 0, 255)
        return clip

    def __getitem__(self, i):
        g = int(self.indices[i])
        clip = np.asarray(self._memmap()[g])            # (T, 224, 224, 3) uint8
        clip = self._augment(clip) if self.train else clip.astype(np.float32)
        clip = clip / 255.0
        clip = (clip - IMAGENET_MEAN) / IMAGENET_STD
        clip = np.ascontiguousarray(clip.transpose(0, 3, 1, 2))   # (T,3,H,W)
        return (torch.from_numpy(clip.astype(np.float32)),
                torch.from_numpy(self.stats[g].astype(np.float32)),
                torch.tensor(int(self.labels[g]), dtype=torch.long))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class AttentionPool(nn.Module):
    """
    Gộp T khung thành 1 vector bằng trọng số học được.
    Hơn `hn[-1]` của LSTM ở chỗ: engagement là tín hiệu RẢI ĐỀU theo thời gian, lấy
    hidden state cuối sẽ đánh mất phần đầu clip.
    """

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):                    # (B, T, D)
        a = torch.softmax(self.score(x), dim=1)
        return (a * x).sum(dim=1)


def build_backbone(name, freeze_until):
    """ResNet-18 / EfficientNet-B0 pretrain ImageNet, bỏ classifier, đóng băng block đầu."""
    import torchvision.models as tvm
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
        blocks = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3, m.layer4]
        # freeze_until=2 -> đóng băng conv1+bn1+layer1+layer2
        for blk in blocks[:2 + freeze_until]:
            for p in blk.parameters():
                p.requires_grad = False
    elif name == "effb0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        feat_dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
        for i, blk in enumerate(m.features):
            if i < 2 + freeze_until:
                for p in blk.parameters():
                    p.requires_grad = False
    else:
        raise ValueError(name)
    return m, feat_dim


class DaiseeNet(nn.Module):
    def __init__(self, backbone="resnet18", freeze_until=2, hidden=256,
                 stats_dim=80, dropout=0.5, use_physio=True):
        super().__init__()
        self.backbone, feat_dim = build_backbone(backbone, freeze_until)
        self.pool = AttentionPool(feat_dim)
        self.visual_head = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.use_physio = use_physio
        fuse_dim = hidden
        if use_physio:
            self.physio_head = nn.Sequential(
                nn.Linear(stats_dim, 128), nn.ReLU(), nn.LayerNorm(128),
                nn.Dropout(dropout), nn.Linear(128, hidden), nn.ReLU(),
                nn.Dropout(dropout))
            fuse_dim += hidden
        self.classifier = nn.Sequential(
            nn.Linear(fuse_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES))

    def forward(self, clip, stats):
        B, T = clip.shape[:2]
        f = self.backbone(clip.flatten(0, 1)).view(B, T, -1)   # (B,T,D)
        v = self.visual_head(self.pool(f))
        if self.use_physio:
            v = torch.cat([v, self.physio_head(stats)], dim=1)
        return self.classifier(v)


# ---------------------------------------------------------------------------
def evaluate(model, loader, device, amp):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for clip, stats, y in loader:
            clip, stats = clip.to(device, non_blocking=True), stats.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(clip, stats)
            preds.extend(torch.argmax(out.float(), 1).cpu().numpy())
            trues.extend(y.numpy())
    return np.array(trues), np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="../daisee_frames")
    ap.add_argument("--out", default="../daisee_models/best_daisee_finetuned.pt")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "effb0"])
    ap.add_argument("--batch", type=int, default=4, help="số CLIP mỗi bước")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--freeze-until", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="class weight ∝ (1/n)^beta; 1.0 = nghịch tần suất thuần")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-physio", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit-batches", type=int, default=None, help="smoke test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp) and device.type == "cuda"

    with open(os.path.join(args.frames_dir, "subject_split.pkl"), "rb") as f:
        sp = pickle.load(f)
    labels = np.asarray(sp["labels"])
    with open(os.path.join(args.frames_dir, "daisee_eye_all.pkl"), "rb") as f:
        eye_all = pickle.load(f)
    stats = batch_temporal_stats(eye_all)
    mu, sd = stats[sp["train"]].mean(0), stats[sp["train"]].std(0) + 1e-6
    stats = ((stats - mu) / sd).astype(np.float32)     # chuẩn hoá theo THỐNG KÊ TRAIN
    del eye_all

    print(f"Device: {device} | AMP: {amp} | backbone: {args.backbone}")
    print(f"batch={args.batch} clip x accum={args.accum} -> batch hiệu dụng "
          f"{args.batch*args.accum} | freeze_until={args.freeze_until}")
    for n in ("train", "val", "test"):
        print(f"  {n:5s}: {len(sp[n]):5d} clip  dist="
              f"{np.bincount(labels[sp[n]], minlength=NUM_CLASSES).tolist()}")

    ds = {n: DaiseeClipDataset(args.frames_dir, sp[n], labels, stats,
                               train=(n == "train")) for n in ("train", "val", "test")}
    loaders = {n: DataLoader(ds[n], batch_size=args.batch, shuffle=(n == "train"),
                             num_workers=args.workers, pin_memory=True,
                             persistent_workers=args.workers > 0,
                             drop_last=(n == "train"))
               for n in ds}

    model = DaiseeNet(args.backbone, args.freeze_until,
                      stats_dim=stats.shape[1], use_physio=not args.no_physio).to(device)
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  tham số huấn luyện: {n_train_p/1e6:.2f}M")

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    opt = optim.AdamW([{"params": bb_params, "lr": args.lr_backbone},
                       {"params": head_params, "lr": args.lr_head}], weight_decay=1e-2)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    cnt = np.bincount(labels[sp["train"]], minlength=NUM_CLASSES).astype(np.float64)
    w = (1.0 / np.maximum(cnt, 1)) ** args.beta
    w = w / w.mean()
    print(f"  class counts={cnt.astype(int).tolist()}  weights(beta={args.beta})="
          f"{np.round(w, 3).tolist()}")
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    best_acc, best_state, bad = -1.0, None, 0
    hist = []
    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, (clip, st, y) in enumerate(loaders["train"]):
            if args.limit_batches and bi >= args.limit_batches:
                break
            clip, st, y = clip.to(device, non_blocking=True), st.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = crit(model(clip, st), y) / args.accum
            scaler.scale(loss).backward()
            if (bi + 1) % args.accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * args.accum
            nb += 1
        sched.step()

        yt, yp = evaluate(model, loaders["val"], device, amp)
        vacc = accuracy_score(yt, yp)
        vf1 = f1_score(yt, yp, average="macro")
        vram = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"Epoch {ep+1}/{args.epochs} train_loss={tot/max(nb,1):.4f} "
              f"val_acc={vacc:.4f} val_macroF1={vf1:.4f} "
              f"({time.time()-t0:.0f}s, VRAM đỉnh {vram:.2f}GB)", flush=True)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(nb, 1),
                     "val_acc": float(vacc), "val_macro_f1": float(vf1)})

        if vacc > best_acc:
            best_acc, bad = vacc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  --> val_acc tốt nhất {best_acc:.4f}, lưu lại")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stopping (không cải thiện {args.patience} epoch)")
                break
        if args.limit_batches:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    yt, yp = evaluate(model, loaders["test"], device, amp)
    acc = accuracy_score(yt, yp)
    mf1 = f1_score(yt, yp, average="macro")
    base = np.bincount(yt, minlength=NUM_CLASSES).max() / len(yt)

    print(f"\n{'='*70}\nKẾT QUẢ TEST (split subject-disjoint)\n{'='*70}")
    print(classification_report(yt, yp, target_names=CLASS_NAMES, digits=4, zero_division=0))
    print(f"Accuracy={acc:.4f}  MacroF1={mf1:.4f}  (majority baseline={base:.4f})")
    print(f"Mốc so sánh: LogReg stats-80 = 0.4938")

    if not args.limit_batches:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"state_dict": best_state, "args": vars(args),
                    "test_acc": float(acc), "test_macro_f1": float(mf1),
                    "history": hist}, args.out)
        print(f"Đã lưu {args.out}")
        with open(args.out.replace(".pt", "_history.json"), "w") as f:
            json.dump({"history": hist, "test_acc": float(acc),
                       "test_macro_f1": float(mf1)}, f, indent=1)


if __name__ == "__main__":
    main()
