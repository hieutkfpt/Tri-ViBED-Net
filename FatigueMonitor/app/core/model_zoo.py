# -*- coding: utf-8 -*-
"""
model_zoo.py — Nạp và chạy các mô hình triển khai BẰNG NUMPY THUẦN (không cần PyTorch).
=========================================================================================
Từ bản 2026-10, app chỉ dùng LUỒNG SINH LÝ:
nghiên cứu cho thấy luồng ngoại hình EfficientNetV2-L không giúp tổng quát hoá sang người
mới (UTA ba luồng hiệu chỉnh 0,433 < sinh lý + stats 0,552; YawDD C chỉ-ngoại-hình 0,364).
Bỏ nó đi thì app không còn cần GPU, torch hay torchvision — chạy được trên MacBook Air.

Các mô hình được XUẤT từ research_v2 bằng `research_v2/export_app_models.py`
(chạy trên máy Windows có dữ liệu) vào thư mục `FatigueMonitor/models/`:

  drowsy_hgb.npz    HistGradientBoosting 3 lớp trên stats-80 đã hiệu chỉnh theo người
                    (UTA, nhãn gốc L0, đủ 48 người). Kết quả CV theo người: đoạn 10 s 0,558,
                    1 phút 0,580, cả video 0,643 (runs/20261022_200228_uta_calib_shallow).
  drowsy_lstm.npz   LSTM sinh lý + nhánh stats, cùng hiệu chỉnh (0,552 / 0,571 / 0,597).
  yawn_lstm.npz     YawDD biến thể F (LSTM sinh lý + nhánh stats), 0,8999 ± 0,0105 theo người.
  drowsy_global.npz thống kê chung của các đoạn hiệu chỉnh lúc huấn luyện (chặn dưới độ
                    lệch chuẩn khi hiệu chỉnh theo người — đúng như subject_zscore()).
  manifest.json     nguồn gốc (thư mục runs, phiên bản sklearn/torch) + kết quả tự kiểm.

VÌ SAO NUMPY THUẦN:
  • HGB: tệp pickle của scikit-learn gắn với phiên bản sklearn VÀ numpy (môi trường nghiên
    cứu dùng numpy 2.2, app buộc numpy < 2 vì MediaPipe 0.10.21) -> pickle không mở được
    chéo. Xuất cây ra mảng rồi tự duyệt cây thì không phụ thuộc phiên bản nào.
  • LSTM 1 lớp, ẩn 64: forward bằng numpy mất ~1 ms; bỏ được gói torch ~2 GB khỏi máy demo.
  Script xuất tự so kết quả numpy với sklearn/torch gốc trên dữ liệu thật và ghi sai số
  vào manifest.json — app từ chối nạp nếu sai số vượt ngưỡng.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Đặc trưng thống kê thời gian — SAO CHÉP NGUYÊN VĂN physio_features.temporal_stats
# ---------------------------------------------------------------------------
STAT_NAMES = ["mean", "std", "min", "max", "p90"]


def _stat_block(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a.mean(axis=0), a.std(axis=0), a.min(axis=0),
                           a.max(axis=0), np.percentile(a, 90, axis=0)])


def temporal_stats(seq: np.ndarray) -> np.ndarray:
    """(T, D) -> (10·D,): [mean, std, min, max, p90] của tín hiệu rồi của đạo hàm bậc 1."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.shape[0] < 2:
        seq = np.repeat(seq, 2, axis=0)
    d = np.diff(seq, axis=0)
    return np.concatenate([_stat_block(seq), _stat_block(d)]).astype(np.float32)


# ---------------------------------------------------------------------------
# Kết quả một đầu
# ---------------------------------------------------------------------------
@dataclass
class HeadOutput:
    key: str
    label: str
    class_names: List[str]
    probs: np.ndarray              # (C,) float, tổng = 1
    pred_index: int
    pred_name: str
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        return float(self.probs[self.pred_index])


def make_output(key: str, label: str, class_names: List[str], probs,
                extra: Optional[dict] = None) -> HeadOutput:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    i = int(np.argmax(p))
    return HeadOutput(key, label, list(class_names), p, i, class_names[i], dict(extra or {}))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# HistGradientBoosting — duyệt cây bằng numpy
# ---------------------------------------------------------------------------
class HGBPredictor:
    """
    Tái tạo `HistGradientBoostingClassifier.predict_proba` từ mảng nút đã xuất.
      raw[k] = baseline[k] + Σ_lần_lặp cây[lần][k](x)
      đa lớp  -> softmax(raw);  nhị phân -> sigmoid(raw)
    Duyệt nút giống TreePredictor của sklearn: NaN đi theo `missing_go_to_left`;
    còn lại x <= ngưỡng -> trái.
    """

    def __init__(self, npz_path: Path):
        z = np.load(npz_path, allow_pickle=False)
        self.feature = z["feature"].astype(np.int64)
        self.threshold = z["threshold"].astype(np.float64)
        self.left = z["left"].astype(np.int64)
        self.right = z["right"].astype(np.int64)
        self.missing_left = z["missing_left"].astype(bool)
        self.is_leaf = z["is_leaf"].astype(bool)
        self.value = z["value"].astype(np.float64)
        self.offsets = z["tree_offsets"].astype(np.int64)      # (n_trees+1,)
        self.tree_class = z["tree_class"].astype(np.int64)     # (n_trees,)
        self.baseline = z["baseline"].astype(np.float64).reshape(-1)
        self.n_classes = int(z["n_classes"])
        self.n_features = int(z["n_features"])

    def raw(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.n_features:
            raise ValueError(f"HGB cần {self.n_features} đặc trưng, nhận {X.shape[1]}")
        n = X.shape[0]
        k_out = 1 if self.n_classes == 2 else self.n_classes
        raw = np.tile(self.baseline[:k_out], (n, 1)).astype(np.float64)
        rows = np.arange(n)
        for t in range(len(self.tree_class)):
            base = self.offsets[t]
            node = np.zeros(n, dtype=np.int64)
            # Độ sâu tối đa của cây sklearn mặc định nhỏ (≤ ~15) — lặp tới khi mọi mẫu tới lá.
            for _ in range(64):
                g = base + node
                leaf = self.is_leaf[g]
                if leaf.all():
                    break
                f = self.feature[g]
                x = X[rows, f]
                go_left = np.where(np.isnan(x), self.missing_left[g], x <= self.threshold[g])
                nxt = np.where(go_left, self.left[g], self.right[g])
                node = np.where(leaf, node, nxt)
            raw[:, self.tree_class[t]] += self.value[base + node]
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        r = self.raw(X)
        if self.n_classes == 2:
            p1 = _sigmoid(r[:, 0])
            return np.stack([1.0 - p1, p1], axis=1)
        return _softmax(r)


# ---------------------------------------------------------------------------
# Mạng nhiều luồng (LSTM + StatsMLP) — forward bằng numpy
# ---------------------------------------------------------------------------
class _LSTMEncoder:
    """nn.LSTM 1 lớp (batch_first), trả h cuối. Thứ tự cổng của PyTorch: i, f, g, o."""

    def __init__(self, W: Dict[str, np.ndarray], prefix: str):
        if f"{prefix}bottleneck.0.weight" in W:
            raise ValueError("Luồng có bottleneck (đầu vào > 100 chiều) không được hỗ trợ — "
                             "app chỉ dùng luồng sinh lý 8 chiều.")
        self.Wih = W[f"{prefix}lstm.weight_ih_l0"]
        self.Whh = W[f"{prefix}lstm.weight_hh_l0"]
        self.b = W[f"{prefix}lstm.bias_ih_l0"] + W[f"{prefix}lstm.bias_hh_l0"]
        self.H = self.Whh.shape[1]

    def __call__(self, x: np.ndarray) -> np.ndarray:        # x: (B, T, I)
        B, T, _ = x.shape
        H = self.H
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        xw = x @ self.Wih.T + self.b                           # (B, T, 4H)
        for t in range(T):
            gates = xw[:, t] + h @ self.Whh.T
            i = _sigmoid(gates[:, 0:H])
            f = _sigmoid(gates[:, H:2 * H])
            g = np.tanh(gates[:, 2 * H:3 * H])
            o = _sigmoid(gates[:, 3 * H:4 * H])
            c = f * c + i * g
            h = o * np.tanh(c)
        return h


def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class _StatsMLPEncoder:
    """Linear(80,128) → ReLU → LayerNorm(128) → [Dropout] → Linear(128,H) → ReLU → [Dropout]."""

    def __init__(self, W: Dict[str, np.ndarray], prefix: str):
        p = f"{prefix}net."
        self.w0, self.b0 = W[p + "0.weight"], W[p + "0.bias"]
        self.ln_w, self.ln_b = W[p + "2.weight"], W[p + "2.bias"]
        self.w4, self.b4 = W[p + "4.weight"], W[p + "4.bias"]

    def __call__(self, x: np.ndarray) -> np.ndarray:        # x: (B, D)
        h = np.maximum(x @ self.w0.T + self.b0, 0.0)
        h = _layer_norm(h, self.ln_w, self.ln_b)
        return np.maximum(h @ self.w4.T + self.b4, 0.0)


class MultiStreamNet:
    """
    ConcatMultiStream / MultiStream của research: nối đặc trưng các luồng rồi
    Linear(ΣH, 64) → ReLU → [Dropout] → Linear(64, C). Dropout không có tác dụng lúc suy luận.
    """

    def __init__(self, npz_path: Path, streams: List[str]):
        z = np.load(npz_path, allow_pickle=False)
        W = {k: z[k].astype(np.float64) for k in z.files}
        self.streams = list(streams)
        self.encoders = []
        for i, s in enumerate(self.streams):
            pre = f"encoders.{i}."
            self.encoders.append(_StatsMLPEncoder(W, pre) if s == "stats" else _LSTMEncoder(W, pre))
        self.w0, self.b0 = W["mlp.0.weight"], W["mlp.0.bias"]
        self.w3, self.b3 = W["mlp.3.weight"], W["mlp.3.bias"]
        self.n_classes = int(self.w3.shape[0])

    def logits(self, inputs: List[np.ndarray]) -> np.ndarray:
        feats = [enc(np.asarray(x, dtype=np.float64)) for enc, x in zip(self.encoders, inputs)]
        h = np.maximum(np.concatenate(feats, axis=1) @ self.w0.T + self.b0, 0.0)
        return h @ self.w3.T + self.b3

    def predict_proba(self, inputs: List[np.ndarray]) -> np.ndarray:
        return _softmax(self.logits(inputs))


# ---------------------------------------------------------------------------
# Bộ mô hình của app
# ---------------------------------------------------------------------------
DROWSY_CLASSES = ["Tỉnh táo", "Hơi buồn ngủ", "Buồn ngủ"]      # nhãn gốc L0 của UTA-RLDD
YAWN_CLASSES = ["Bình thường", "Nói chuyện", "Ngáp"]           # YawDD
MAX_SELFCHECK_ERR = 1e-4


@dataclass
class AppModels:
    root: Path
    manifest: dict = field(default_factory=dict)
    drowsy_hgb: Optional[HGBPredictor] = None
    drowsy_lstm: Optional[MultiStreamNet] = None
    yawn: Optional[MultiStreamNet] = None
    g_mu_stats: Optional[np.ndarray] = None
    g_sd_stats: Optional[np.ndarray] = None
    g_mu_eye: Optional[np.ndarray] = None
    g_sd_eye: Optional[np.ndarray] = None
    errors: Dict[str, str] = field(default_factory=dict)

    @property
    def has_drowsy(self) -> bool:
        return self.drowsy_hgb is not None and self.g_sd_stats is not None

    def summary(self) -> Dict[str, dict]:
        m = self.manifest or {}
        out = {}
        if self.has_drowsy:
            out["drowsy"] = {"label": "Buồn ngủ", "classes": DROWSY_CLASSES,
                             "note": (m.get("drowsy", {}) or {}).get("note", ""),
                             "lstm": self.drowsy_lstm is not None}
        if self.yawn is not None:
            out["yawn"] = {"label": "Ngáp", "classes": YAWN_CLASSES,
                           "note": (m.get("yawn", {}) or {}).get("note", "")}
        return out


def load_app_models(root: Path) -> AppModels:
    """Nạp mọi thứ có trong `models/`. Thiếu tệp nào thì ghi vào `errors`, KHÔNG ném lỗi."""
    root = Path(root)
    am = AppModels(root=root)
    mpath = root / "manifest.json"
    if not mpath.exists():
        am.errors["manifest"] = ("chưa có models/manifest.json — chạy "
                                 "research_v2\\EXPORT_APP_MODELS.bat trên máy có dữ liệu")
        return am
    try:
        am.manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        am.errors["manifest"] = f"manifest.json hỏng: {exc}"
        return am
    checks = (am.manifest.get("selfcheck") or {})

    def ok(name):
        err = checks.get(name)
        if err is None:
            am.errors[name] = "manifest không có kết quả tự kiểm — xuất lại mô hình"
            return False
        if not (err <= MAX_SELFCHECK_ERR):
            am.errors[name] = f"sai số tự kiểm {err:.2e} > {MAX_SELFCHECK_ERR:.0e} — không dùng"
            return False
        return True

    try:
        g = np.load(root / "drowsy_global.npz", allow_pickle=False)
        am.g_mu_stats, am.g_sd_stats = g["mu_stats"], g["sd_stats"]
        am.g_mu_eye, am.g_sd_eye = g["mu_eye"], g["sd_eye"]
    except Exception as exc:
        am.errors["drowsy_global"] = f"{type(exc).__name__}: {exc}"
    for key, fname, loader in (
            ("drowsy_hgb", "drowsy_hgb.npz", lambda p: HGBPredictor(p)),
            ("drowsy_lstm", "drowsy_lstm.npz", lambda p: MultiStreamNet(p, ["eye", "stats"])),
            ("yawn", "yawn_lstm.npz", lambda p: MultiStreamNet(p, ["eye", "stats"]))):
        p = root / fname
        if not p.exists():
            am.errors[key] = f"thiếu {fname}"
            continue
        if not ok(key):
            continue
        try:
            setattr(am, key, loader(p))
        except Exception as exc:
            am.errors[key] = f"{type(exc).__name__}: {exc}"
    return am
