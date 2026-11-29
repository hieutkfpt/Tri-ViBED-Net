# -*- coding: utf-8 -*-
"""
config.py — Cấu hình tập trung cho toàn ứng dụng.
==================================================
Mọi hằng số "ma thuật" (kích thước ảnh, số khung cửa sổ, ngưỡng cảnh báo, đường dẫn
checkpoint) đều nằm ở ĐÚNG MỘT CHỖ này. Các module khác chỉ đọc `AppConfig`, không
tự định nghĩa lại — nhờ vậy khi đổi ngưỡng không phải đi sửa 5 file.

⚠️ NHÓM HẰNG SỐ `PipelineConfig` PHẢI KHỚP TUYỆT ĐỐI VỚI LÚC HUẤN LUYỆN.
Chúng được sao chép nguyên văn từ `yawndd_feature_extractor.py` / `optimized_uta_feature_extractor.py`:
    RESIZE = 600 (ép vuông INTER_AREA), NUM_FRAMES = 60.
Đổi bất kỳ giá trị nào trong nhóm đó = đưa mô hình ra ngoài phân phối nó đã học
-> dự đoán sai mà KHÔNG báo lỗi. Các nhóm còn lại (ngưỡng, trọng số, UI) thì tự do chỉnh.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Đường dẫn gốc
# ---------------------------------------------------------------------------
APP_ROOT = Path(__file__).resolve().parent.parent          # .../FatigueMonitor
CONFIG_PATH = APP_ROOT / "config.json"
LOG_DIR = APP_ROOT / "logs"
# Mô hình đã XUẤT từ research_v2 (export_app_models.py) + MiniFASNet ONNX tuỳ chọn.
# Toàn bộ là mảng numpy -> copy nguyên thư mục FatigueMonitor/ sang MacBook là chạy được.
MODELS_DIR = APP_ROOT / "models"
PROFILES_DIR = APP_ROOT / "profiles"      # mức nền tỉnh táo đã lưu
DATA_DIR = APP_ROOT / "data"              # CSDL người dùng + số liệu tập trung (SQLite)
DB_PATH = DATA_DIR / "fatigue_monitor.db"
BASELINE_PATH = PROFILES_DIR / "baseline_last.json"      # bản gần nhất (tham khảo)
BASELINE_DIR = PROFILES_DIR / "baselines"                 # một tệp cho mỗi nguồn video


def baseline_path_for(source_key: str) -> Path:
    """
    Mức nền được lưu THEO NGUỒN: mỗi webcam / mỗi thư mục video một tệp. Nhờ vậy:
      • đo trên UTA .../31/0.mp4 (Tỉnh táo) rồi mở .../31/10.mp4 (Buồn ngủ) -> tự dùng lại;
      • mở video của người khác (thư mục khác) -> tự đo mới, không dùng nhầm mức nền.
    """
    import hashlib
    h = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:12]
    return BASELINE_DIR / f"{h}.json"

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform.startswith("win")


def platform_label() -> str:
    """'macOS 14.5 · arm64' / 'Windows 10 · AMD64' — hiện ở thanh tiêu đề."""
    if IS_MAC:
        return f"macOS {platform.mac_ver()[0] or ''} · {platform.machine()}".replace("  ", " ")
    if IS_WIN:
        return f"Windows {platform.release()} · {platform.machine()}"
    return f"{platform.system()} · {platform.machine()}"


# ---------------------------------------------------------------------------
# 1. Pipeline đặc trưng — KHOÁ CỨNG THEO LÚC TRAIN
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """Sao chép verbatim từ các file `*_feature_extractor.py`. KHÔNG tự ý đổi."""

    resize: int = 600              # RESIZE — khung ép vuông 600x600 trước MediaPipe
    num_frames: int = 60           # NUM_FRAMES — độ dài cửa sổ (số mẫu) của cả hai đầu
    physio_dim: int = 8            # số chiều vector sinh lý học mỗi khung

    # Tỉ lệ khung của VIDEO GỐC lúc trích đặc trưng. YawDD là 640x480.
    #
    # VÌ SAO QUAN TRỌNG: mọi khung đều bị ép về 600x600 VUÔNG. Khung 4:3 bị ép ngang còn
    # 75% — mô hình và các ngưỡng (MAR 0.50) đã quen với mức méo đó. Nhưng webcam 16:9
    # (1280x720) bị ép ngang còn 56%: mặt gầy hẳn đi, MediaPipe đặt landmark kém chính xác,
    # và EAR/MAR (đều là tỉ lệ dọc/ngang) bị phóng thêm 1.78/1.33 = 1.33 lần so với lúc train.
    # Cắt giữa về đúng 4:3 TRƯỚC khi ép vuông -> hình học y hệt lúc train.
    train_aspect: float = 4.0 / 3.0


# ---------------------------------------------------------------------------
# 2. Camera
# ---------------------------------------------------------------------------
@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"          # "auto" | "dshow" | "msmf" | "avfoundation" | "any"
    mirror: bool = True            # lật gương — tự nhiên hơn khi ngồi trước webcam
    max_scan_index: int = 6        # quét camera từ 0..max_scan_index
    # ---- nguồn FILE VIDEO (core/video_source.py) ----
    file_path: str = ""            # file mở gần nhất — chỉ để hộp thoại nhớ thư mục
    file_loop: bool = False        # hết video thì tua lại (mặc định: dừng phiên)
    file_speed: float = 1.0        # 1.0 = đúng FPS gốc; 0.5 = chậm một nửa
    file_max_width: int = 1920     # file 4K thu nhỏ về chiều rộng này khi đọc


# ---------------------------------------------------------------------------
# 3. Suy luận
# ---------------------------------------------------------------------------
@dataclass
class InferenceConfig:
    """
    Bản 2026-10 chỉ còn LUỒNG SINH LÝ 8 chiều (bỏ EfficientNetV2-L — research_v2 cho thấy
    nó không giúp người mới), nên không còn chế độ FULL/LITE và không cần GPU.

    Hai đầu, hai nhịp — mỗi đầu đúng nhịp lúc nó được huấn luyện:
      Ngáp (YawDD)     : 60 mẫu ở 15 Hz = cửa sổ 4 s, đúng chunk YawDD. Chạy lại mỗi 5 mẫu.
      Buồn ngủ (UTA)   : 60 khung cách đều trong 10 s (≈ 6 Hz), lấy từ lịch sử MỌI khung —
                         xem core/drowsiness.py. Tính mỗi 5 s, kết luận theo cửa sổ 1 phút.
    MediaPipe vẫn chạy MỌI khung camera (~30 Hz) để bắt chớp mắt.
    """

    yawn_sample_hz: float = 15.0   # KHOÁ theo YawDD — đổi là lệch phân phối
    predict_every: int = 5         # cứ N mẫu mới thì chạy lại đầu Ngáp
    min_fill: int = 30             # số mẫu tối thiểu trước khi đầu Ngáp bắt đầu dự đoán
    pre_downscale: bool = False    # thu nhỏ về 640px trước khi tiền xử lý (xem README)
    pre_downscale_width: int = 640
    # Cắt giữa khung về tỉ lệ lúc train (4:3) trước khi ép 600x600. Xem PipelineConfig.train_aspect.
    # Chỉ ảnh hưởng ảnh ĐƯA VÀO MÔ HÌNH — video hiển thị vẫn đủ khung.
    crop_to_train_aspect: bool = True


# ---------------------------------------------------------------------------
# 4. Đầu Buồn ngủ — hiệu chỉnh mức nền theo người (core/drowsiness.py)
# ---------------------------------------------------------------------------
@dataclass
class DrowsyConfig:
    # MẶC ĐỊNH TỰ ĐỘNG: bấm BẮT ĐẦU -> nếu nguồn này (webcam / thư mục video) đã có mức nền
    # đã lưu thì dùng luôn, chưa có thì tự đo. Đo lại thủ công: Ctrl+B (macOS: ⌘B).
    # (Khoá mới — giá trị 1 phút của bản trước trong config.json không còn hiệu lực.)
    baseline_seconds: float = 120.0      # thời gian đo mức nền TỈNH TÁO, 60–300 s
    show_baseline_controls: bool = False # True = hiện lại khối "MỨC NỀN TỈNH TÁO" trên giao diện

    @property
    def calib_seconds(self) -> float:
        return float(self.baseline_seconds)

    @calib_seconds.setter
    def calib_seconds(self, v: float) -> None:
        self.baseline_seconds = float(v)
    show_lstm: bool = True         # hiện dòng đối chiếu LSTM trên thẻ Buồn ngủ


# ---------------------------------------------------------------------------
# 5. Ngưỡng sinh lý học + tổ hợp điểm mệt mỏi
# ---------------------------------------------------------------------------
@dataclass
class FatigueConfig:
    # --- ngưỡng trên tín hiệu thô ---
    ear_closed: float = 0.19       # EAR dưới mức này coi như mắt ĐANG NHẮM
    ear_hysteresis: float = 0.03   # phải vượt (ear_closed + mức này) mới tính là MỞ lại
    mar_yawn: float = 0.50         # MAR_YAWN_MIN — lấy đúng ngưỡng đã hiệu chỉnh trên YawDD
    # Trễ Schmitt cho miệng, giống hệt cách làm với mắt: vào trạng thái "há" khi MAR >= 0.50,
    # nhưng chỉ ra khỏi khi MAR < 0.50 - 0.15 = 0.35. Không có nó, MỘT mẫu nhiễu tụt xuống
    # 0.49 giữa cơn ngáp là đồng hồ 0.8 s bị đặt lại từ đầu — ngáp thật mà không bao giờ đếm.
    mar_hysteresis: float = 0.15
    yawn_min_seconds: float = 0.8  # miệng mở quá lâu mới tính là ngáp (loại bỏ nói chuyện)
    microsleep_seconds: float = 0.8  # nhắm mắt liên tục quá lâu = vi ngủ
    gaze_center_tol: float = 0.22  # |gaze_x| vượt mức này coi là nhìn đi chỗ khác
    perclos_window_s: float = 30.0 # cửa sổ trượt tính PERCLOS

    # --- trọng số tổ hợp điểm mệt mỏi (tự chuẩn hoá theo các đầu đang bật) ---
    w_drowsy: float = 0.40         # đầu Buồn ngủ (HGB, cửa sổ 1 phút) — chỉ khi đã có mức nền
    w_yawn: float = 0.20           # đầu Ngáp (YawDD)
    w_heuristic: float = 0.40      # PERCLOS / vi ngủ / hướng nhìn (+ đếm ngáp nếu KHÔNG có đầu Ngáp)

    ema_alpha: float = 0.25        # làm mượt điểm số: s = a*mới + (1-a)*cũ
    history_seconds: float = 180.0 # độ dài trục thời gian của biểu đồ


# ---------------------------------------------------------------------------
# 6. Cảnh báo
# ---------------------------------------------------------------------------
@dataclass
class AlertConfig:
    threshold: float = 0.75        # ngưỡng nhạy (0..1) — chỉnh được trên giao diện
    dwell_seconds: float = 3.0     # phải vượt ngưỡng LIÊN TỤC X giây mới báo
    cooldown_seconds: float = 12.0 # sau một lần báo, im lặng bấy nhiêu giây
    sound_enabled: bool = True
    beep_freq: int = 880
    beep_ms: int = 450
    beep_repeat: int = 2
    flash_border: bool = True
    show_banner: bool = True


# ---------------------------------------------------------------------------
# 6b. Chống giả mạo khuôn mặt (core/liveness.py)
# ---------------------------------------------------------------------------
@dataclass
class LivenessConfig:
    enabled: bool = True
    absent_grace_s: float = 1.0        # mất mặt lâu hơn mức này mới là NO_FACE
    verify_timeout_s: float = 30.0     # mặt mới, không dấu hiệu sống trong ngần này -> giả
    revalidate_s: float = 90.0         # đang REAL mà bất động ngần này -> giả
                                       # (người đọc màn hình chỉ chớp ~4 lần/phút)
    jump_iod: float = 1.5              # mặt nhảy > 1,5 lần khoảng cách 2 mắt / khung -> mặt mới
    # ① chớp mắt — ngưỡng TƯƠNG ĐỐI so với mức mở mắt của chính khuôn mặt đó
    blink_baseline_s: float = 3.0
    blink_drop_ratio: float = 0.70     # EAR < 70 % mức mở -> đang nhắm
    blink_reopen_ratio: float = 0.85   # EAR > 85 % mức mở -> đã mở lại
    blink_min_s: float = 0.04
    blink_max_s: float = 0.60
    blink_min_open_ear: float = 0.12   # mắt quá híp / không thấy mắt -> không đánh giá
    blink_noise_k: float = 4.0         # độ tụt còn phải ≥ 4σ nhiễu EAR (chặn rung landmark)
    # ② cử động cơ mặt
    activity_window_s: float = 4.0
    activity_interval_s: float = 0.2   # tính lại 5 lần/giây
    activity_threshold: float = 0.05   # biên độ tối thiểu của tỉ số hình học (sau khi bỏ phần do quay đầu)
    activity_snr: float = 5.0          # biên độ / nhiễu landmark tối thiểu
    # ③ độ phẳng
    planar_min_rotation_deg: float = 18.0     # góc lệch tối thiểu (tư thế hoặc độ co 2D) để thử
    planar_flat_threshold: float = 0.022      # sai số homography (đơn vị = khoảng cách 2 mắt):
                                              # mô phỏng: ảnh phẳng ~0,006 · mặt 3D xoay ≥18° ≥ 0,037
    planar_interval_s: float = 0.5
    planar_memory_s: float = 20.0
    planar_votes_needed: int = 3
    planar_ref_max_age_s: float = 8.0
    # ④ mô hình kết cấu MiniFASNet (tuỳ chọn — để trống / thiếu file = tắt)
    texture_model: str = "minifasnet_v2_2.7_80x80.onnx"   # tên file trong thư mục models/
    texture_scale: float = 2.7
    texture_input_size: int = 80
    texture_real_index: int = 1
    texture_input_scale: float = 1.0   # repo gốc đưa pixel 0..255 (không chia 255)
    texture_interval_s: float = 0.2
    texture_spoof_threshold: float = 0.25
    texture_real_threshold: float = 0.50
    texture_spoof_hold_s: float = 1.5


# ---------------------------------------------------------------------------
# 6c. Điểm tập trung 0–100 (core/focus.py)
# ---------------------------------------------------------------------------
@dataclass
class FocusConfig:
    window_s: float = 60.0             # cửa sổ trượt (30 hoặc 60 s)
    min_window_s: float = 5.0          # dưới mức này điểm còn đang "tích luỹ"
    # Trọng số — tổng = 1. Điểm = 100·P·(w_att·A + w_alert·L + w_pres)
    w_attention: float = 0.50
    w_alertness: float = 0.30
    w_presence: float = 0.20
    # Hướng nhìn / tư thế đầu (độ, so với TƯ THẾ CHUẨN của chính người dùng)
    yaw_tol_deg: float = 25.0
    pitch_down_tol_deg: float = 25.0
    pitch_up_tol_deg: float = 20.0
    gaze_gain_deg: float = 35.0        # gaze_x = ±1 tương đương mắt liếc ±35°
    glance_grace_s: float = 1.5        # liếc ngắn hơn mức này không bị trừ
    baseline_s: float = 10.0           # 10 s hiện diện đầu tiên: lấy tư thế chuẩn
    # Buồn ngủ
    long_closure_s: float = 1.0        # nhắm liên tục ≥ 1 s = nhắm mắt lâu
    head_drop_deg: float = 30.0        # cúi > 30° so với chuẩn …
    head_drop_s: float = 3.0           # … liên tục ≥ 3 s = gục đầu
    perclos_ref: float = 0.25          # PERCLOS cửa sổ 25 % -> thành phần buồn ngủ = 1
    drowsy_event_ref: float = 0.10     # 10 % thời gian nhắm lâu / gục đầu -> = 1


# ---------------------------------------------------------------------------
# 7. Giao diện
# ---------------------------------------------------------------------------
@dataclass
class UIConfig:
    show_landmarks: bool = True
    show_bbox: bool = True
    show_mesh: bool = False        # vẽ toàn bộ 468 điểm — đẹp nhưng tốn CPU
    show_hud: bool = True          # chữ EAR/MAR/FPS chồng lên video
    # Mở camera ngay khi app khởi động (chỉ hiển thị, CHƯA nạp mô hình). Bấm BẮT ĐẦU thì
    # luồng suy luận gắn vào đúng camera đang chạy — không phải mở lại thiết bị.
    auto_preview: bool = True
    window_w: int = 1480
    window_h: int = 900


# ---------------------------------------------------------------------------
# Gộp lại
# ---------------------------------------------------------------------------
@dataclass
class AppConfig:
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    drowsy: DrowsyConfig = field(default_factory=DrowsyConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    liveness: LivenessConfig = field(default_factory=LivenessConfig)
    focus: FocusConfig = field(default_factory=FocusConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    # ---- tuần tự hoá ----
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AppConfig":
        cfg = AppConfig()

        def fill(obj, src):
            if not isinstance(src, dict):
                return
            for k, v in src.items():
                # Chỉ nhận TRƯỜNG dataclass hiện có — khoá cũ / thuộc tính (vd. calib_seconds
                # của bản trước) bị bỏ qua.
                if k in getattr(obj, "__dataclass_fields__", {}) \
                        and not isinstance(getattr(obj, k), list):
                    setattr(obj, k, v)

        fill(cfg.pipeline, d.get("pipeline"))
        fill(cfg.camera, d.get("camera"))
        fill(cfg.inference, d.get("inference"))
        fill(cfg.fatigue, d.get("fatigue"))
        fill(cfg.alert, d.get("alert"))
        fill(cfg.liveness, d.get("liveness"))
        fill(cfg.focus, d.get("focus"))
        fill(cfg.ui, d.get("ui"))
        fill(cfg.drowsy, d.get("drowsy"))
        # Tệp cấu hình bản cũ (FULL/LITE, checkpoint .pt, đầu DAiSEE): các khoá đó bị bỏ qua.
        # Riêng trọng số heuristic cũ 0.25 được nâng lên mặc định mới vì đã bỏ đầu DAiSEE.
        if "w_disengage" in (d.get("fatigue") or {}):
            cfg.fatigue.w_heuristic = FatigueConfig.w_heuristic
        cfg.drowsy.baseline_seconds = float(min(300.0, max(60.0, cfg.drowsy.baseline_seconds)))
        return cfg

    def save(self, path: Path | str = CONFIG_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)      # ghi nguyên tử — không bao giờ để lại file cắt dở

    @staticmethod
    def load(path: Path | str = CONFIG_PATH) -> "AppConfig":
        path = Path(path)
        if not path.exists():
            return AppConfig()
        try:
            with open(path, "r", encoding="utf-8") as f:
                return AppConfig.from_dict(json.load(f))
        except Exception:
            # File cấu hình hỏng KHÔNG được làm chết app — quay về mặc định.
            return AppConfig()
