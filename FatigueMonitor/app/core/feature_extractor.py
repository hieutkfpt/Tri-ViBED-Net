# -*- coding: utf-8 -*-
"""
feature_extractor.py — Tiền xử lý MỘT khung hình thành đúng thứ mô hình đã học.
===============================================================================
Đây là file DỄ SAI NHẤT của cả dự án: chỉ cần lệch một bước resize hay quên chuẩn
hoá ImageNet là mô hình vẫn chạy, vẫn ra số, nhưng SAI HOÀN TOÀN mà không báo lỗi.

Vì vậy phần "8 chiều sinh lý học" và "tiền xử lý ảnh" ở đây được chép NGUYÊN VĂN từ
`yawndd_feature_extractor.py` / `optimized_uta_feature_extractor.py` (các hàm `_ear`,
`_mar`, `_pitch_proxy`, `physiological_8d`; ép 600x600 INTER_AREA, BGR->RGB, landmark
chuẩn hoá trên khung đã ép).

KHÁC BIỆT DUY NHẤT so với lúc huấn luyện — và là khác biệt BẮT BUỘC:
  Lúc train: đọc cả đoạn video rồi lấy đều 60 khung, xử lý theo LÔ.
  Lúc chạy : khung hình đến từng cái một từ webcam, không biết trước tương lai.
  => Ở đây xử lý TỪNG KHUNG; inference_worker / drowsiness.py dựng lại cửa sổ 60 mẫu
     đúng độ dài thời gian lúc train (Ngáp 4 s, Buồn ngủ 10 s).

ĐẦU RA MỖI KHUNG: `physio` (8,) — chỉ cần MediaPipe, chạy tốt trên CPU MacBook Air.
Kèm `FrameMetrics` — các chỉ số đọc được cho người dùng (EAR/MAR/gaze/pitch) và
`overlay` — toạ độ pixel để vẽ lên video.
(Bản trước có thêm 2 luồng EfficientNetV2-L 1280 chiều; đã bỏ vì research_v2 cho thấy
luồng ngoại hình không giúp tổng quát hoá sang người mới.)

⚠️ VỀ HƯỚNG NHÌN: bốn chiều iris trong vector 8 chiều là TOẠ ĐỘ TUYỆT ĐỐI trong ảnh
(hạn chế đã ghi trong `physio_features.py` của bạn) nên nó mã hoá VỊ TRÍ ĐẦU chứ không
phải hướng nhìn. Để hiển thị cho người dùng, module này tính THÊM một chỉ số gaze
chuẩn hoá theo khoé mắt (`gaze_x/gaze_y`). Chỉ số đó KHÔNG BAO GIỜ được đưa vào mô hình
— làm vậy sẽ lệch phân phối đầu vào. Nó chỉ phục vụ hiển thị và luật heuristic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Chỉ số landmark MediaPipe Face Mesh (topology 468 điểm + 10 điểm iris)
# GIỮ VERBATIM từ yawndd_feature_extractor.py
# ---------------------------------------------------------------------------
IRIS_LEFT = 468
IRIS_RIGHT = 473
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MAR_TOP = 13
MAR_BOTTOM = 14
MAR_LEFT = 78
MAR_RIGHT = 308
NOSE_TIP = 1
CHIN = 152
FOREHEAD_TOP = 10

# Khoé mắt — chỉ dùng để tính gaze hiển thị, KHÔNG nằm trong vector 8 chiều.
LEFT_EYE_INNER, LEFT_EYE_OUTER = 362, 263
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 133, 33
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 386, 374
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 159, 145

# Viền khuôn mặt để vẽ overlay
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269,
              267, 0, 37, 39, 40, 185]

MAR_IDX = 6   # vị trí MAR trong vector 8 chiều


# ---------------------------------------------------------------------------
# 8 chiều sinh lý học — VERBATIM
# ---------------------------------------------------------------------------
def _ear(lm, idx_list) -> float:
    pts = np.array([[lm[i].x, lm[i].y] for i in idx_list])
    v1 = np.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    v2 = np.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    h = np.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def _mar(lm) -> float:
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    vertical = np.hypot(*(pt(MAR_BOTTOM) - pt(MAR_TOP)))
    horizontal = np.hypot(*(pt(MAR_RIGHT) - pt(MAR_LEFT)))
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def _pitch_proxy(lm) -> float:
    def pt(i):
        return np.array([lm[i].x, lm[i].y])
    nose_to_chin = np.hypot(*(pt(CHIN) - pt(NOSE_TIP)))
    fore_to_nose = np.hypot(*(pt(NOSE_TIP) - pt(FOREHEAD_TOP)))
    if fore_to_nose == 0:
        return 1.0
    return nose_to_chin / fore_to_nose


def physiological_8d(lm) -> np.ndarray:
    """
    Vector 8 chiều sinh lý học cho MỘT khung hình:
      [0,1] iris_trái (x,y)   [2,3] iris_phải (x,y)
      [4] EAR trái            [5] EAR phải
      [6] MAR                 [7] head pitch proxy
    lm=None -> vector 0 (đúng như lúc train: khung mất mặt được mã hoá bằng số 0).
    """
    if lm is None:
        return np.zeros(8, dtype=np.float32)
    return np.array([
        lm[IRIS_LEFT].x, lm[IRIS_LEFT].y,
        lm[IRIS_RIGHT].x, lm[IRIS_RIGHT].y,
        _ear(lm, LEFT_EYE),
        _ear(lm, RIGHT_EYE),
        _mar(lm),
        _pitch_proxy(lm),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Chỉ số bổ sung CHỈ ĐỂ HIỂN THỊ (không vào mô hình)
# ---------------------------------------------------------------------------
def _gaze_normalized(lm) -> Tuple[float, float]:
    """
    Hướng nhìn chuẩn hoá theo khoé mắt: 0 = nhìn thẳng, ±1 = liếc hết cỡ.

    Cách tính: chiếu tâm iris lên đoạn nối hai khoé mắt, đưa về [-1, 1]. Vì đã chia
    cho CHIỀU RỘNG MẮT nên chỉ số này bất biến với khoảng cách tới camera và (phần lớn)
    với việc quay đầu — chính là thứ mà 4 chiều iris tuyệt đối trong vector 8 chiều
    KHÔNG làm được.
    """
    def p(i):
        return np.array([lm[i].x, lm[i].y], dtype=np.float64)

    out = []
    for iris, inner, outer, top, bottom in (
        (IRIS_LEFT, LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM),
        (IRIS_RIGHT, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM),
    ):
        pi, pin, pou = p(iris), p(inner), p(outer)
        ptop, pbot = p(top), p(bottom)
        center_x = (pin[0] + pou[0]) / 2.0
        half_w = abs(pou[0] - pin[0]) / 2.0
        center_y = (ptop[1] + pbot[1]) / 2.0
        half_h = abs(pbot[1] - ptop[1]) / 2.0
        gx = (pi[0] - center_x) / half_w if half_w > 1e-6 else 0.0
        gy = (pi[1] - center_y) / half_h if half_h > 1e-6 else 0.0
        out.append((gx, gy))

    gx = float(np.clip((out[0][0] + out[1][0]) / 2.0, -2.0, 2.0))
    gy = float(np.clip((out[0][1] + out[1][1]) / 2.0, -2.0, 2.0))
    return gx, gy


def _head_yaw_proxy(lm) -> float:
    """
    Ước lượng quay đầu trái/phải: so sánh khoảng cách mũi tới hai mép khuôn mặt.
    Âm = quay trái, dương = quay phải, 0 = chính diện.
    """
    def p(i):
        return np.array([lm[i].x, lm[i].y], dtype=np.float64)
    nose = p(NOSE_TIP)
    left_cheek = p(234)
    right_cheek = p(454)
    dl = abs(nose[0] - left_cheek[0])
    dr = abs(right_cheek[0] - nose[0])
    tot = dl + dr
    if tot < 1e-6:
        return 0.0
    return float(np.clip((dr - dl) / tot, -1.0, 1.0))


def center_crop_rect(w: int, h: int, aspect: float) -> Tuple[int, int, int, int]:
    """
    Hình chữ nhật (x, y, w, h) lớn nhất có tỉ lệ `aspect`, đặt giữa khung w x h.
      1280x720 (16:9), aspect 4:3 -> (160, 0, 960, 720)   cắt bớt hai bên
       640x480 (4:3),  aspect 4:3 -> (0, 0, 640, 480)     giữ nguyên
       720x1280 (dọc), aspect 4:3 -> (0, 370, 720, 540)   cắt bớt trên dưới
    """
    if w <= 0 or h <= 0 or aspect <= 0:
        return (0, 0, max(w, 1), max(h, 1))
    cur = w / float(h)
    if abs(cur - aspect) < 1e-3:
        return (0, 0, w, h)
    if cur > aspect:                       # quá rộng -> cắt ngang
        cw = max(1, int(round(h * aspect)))
        return ((w - cw) // 2, 0, cw, h)
    ch = max(1, int(round(w / aspect)))    # quá cao -> cắt dọc
    return (0, (h - ch) // 2, w, ch)


# ---------------------------------------------------------------------------
# Kết quả cho một khung
# ---------------------------------------------------------------------------
@dataclass
class OverlayData:
    """Toạ độ PIXEL trên khung hiển thị gốc — để UI vẽ, không dính dáng tới mô hình."""
    face_bbox: Optional[Tuple[int, int, int, int]] = None      # x, y, w, h
    left_eye: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    right_eye: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    lips: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    oval: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    iris: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    mesh: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    # Vùng khung hình THỰC SỰ đưa vào mô hình (x, y, w, h) trên khung hiển thị.
    # None = dùng cả khung. Giao diện làm tối phần ngoài vùng này để người xem biết
    # mô hình đang "nhìn" đâu.
    roi: Optional[Tuple[int, int, int, int]] = None


@dataclass
class FrameMetrics:
    face_found: bool = False
    ear: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    pitch: float = 1.0
    yaw: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    timestamp: float = 0.0


@dataclass
class FrameFeatures:
    physio: np.ndarray                      # (8,) float32 — LUÔN có (0 khi mất mặt)
    metrics: FrameMetrics
    overlay: OverlayData
    # Toàn bộ landmark trên KHUNG HIỂN THỊ, đúng tỉ lệ thật (không bị ép 600×600):
    #   x = roi_x + lm.x·roi_w,  y = roi_y + lm.y·roi_h,  z = lm.z·roi_w
    # Dùng cho tư thế đầu (solvePnP) và chống giả mạo. None = không thấy mặt.
    landmarks_px: Optional[np.ndarray] = None
    roi: Tuple[int, int, int, int] = (0, 0, 0, 0)   # vùng 4:3 đưa vào mô hình


# ---------------------------------------------------------------------------
# Bộ trích xuất chính
# ---------------------------------------------------------------------------
class FeatureExtractor:
    """
    ⚠️ PHẢI KHỞI TẠO BÊN TRONG LUỒNG SUY LUẬN.
    MediaPipe FaceMesh KHÔNG thread-safe (chính vì vậy `yawndd_feature_extractor.py`
    tạo instance riêng trong producer thread). Tạo ở luồng UI rồi gọi ở luồng khác sẽ
    cho kết quả sai hoặc crash ngẫu nhiên — lỗi rất khó truy vết.
    """

    def __init__(self, pipeline_cfg, max_num_faces: int = 1, crop_to_aspect: bool = True):
        import mediapipe as mp

        self.cfg = pipeline_cfg
        self.resize = pipeline_cfg.resize
        self.train_aspect = float(getattr(pipeline_cfg, "train_aspect", 4.0 / 3.0))
        self.crop_to_aspect = bool(crop_to_aspect)

        # `import mediapipe` có thể THÀNH CÔNG trong khi gói con `solutions` đã gãy lúc
        # nạp (hay gặp nhất: protobuf lệch phiên bản). Khi đó `mp.solutions` đơn giản là
        # không tồn tại, và AttributeError trần trụi không nói được gì cho người dùng.
        try:
            face_mesh_module = mp.solutions.face_mesh
        except AttributeError as exc:
            raise RuntimeError(
                "mediapipe nạp được nhưng KHÔNG có `mp.solutions` — gói con `solutions` "
                "đã gãy lúc import, gần như luôn do xung đột phiên bản protobuf hoặc bản "
                "cài hỏng.\n\n"
                "Xem lỗi thật bằng lệnh:\n"
                "    python -c \"import mediapipe.python.solutions.face_mesh\"\n\n"
                "Cách sửa thường dùng:\n"
                "    python -m pip install --force-reinstall --no-cache-dir "
                "mediapipe \"protobuf>=4.25.3\" \"numpy<2\""
            ) from exc

        self.face_mesh = face_mesh_module.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,          # BẮT BUỘC: không có nó sẽ không có điểm iris 468/473
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    # ---- overlay ----
    # Landmark MediaPipe trả về toạ độ chuẩn hoá [0,1] TRONG VÙNG ĐÃ CẮT (roi), không phải
    # trong khung hiển thị. Quy đổi: px = roi_x + x_norm * roi_w. Quên cộng roi_x là toàn bộ
    # overlay lệch sang trái đúng bằng phần bị cắt — lỗi rất dễ thấy nhưng cũng rất dễ mắc.
    @staticmethod
    def _lm_to_px(lm, indices, roi) -> np.ndarray:
        if lm is None:
            return np.zeros((0, 2), np.int32)
        ox, oy, w, h = roi
        return np.array([[int(ox + lm[i].x * w), int(oy + lm[i].y * h)] for i in indices],
                        np.int32)

    def _build_overlay(self, lm, box, roi, want_mesh: bool) -> OverlayData:
        ox, oy, rw, rh = roi
        ov = OverlayData()
        if box is not None:
            # bbox đang ở hệ toạ độ 600x600 của vùng cắt -> quy đổi về khung hiển thị
            sx, sy = rw / float(self.resize), rh / float(self.resize)
            x, y, w, h = box
            ov.face_bbox = (int(ox + x * sx), int(oy + y * sy), int(w * sx), int(h * sy))
        if lm is None:
            return ov
        ov.left_eye = self._lm_to_px(lm, LEFT_EYE, roi)
        ov.right_eye = self._lm_to_px(lm, RIGHT_EYE, roi)
        ov.lips = self._lm_to_px(lm, LIPS_OUTER, roi)
        ov.oval = self._lm_to_px(lm, FACE_OVAL, roi)
        ov.iris = self._lm_to_px(lm, [IRIS_LEFT, IRIS_RIGHT], roi)
        if want_mesh:
            ov.mesh = np.array(
                [[int(ox + p.x * rw), int(oy + p.y * rh)] for p in lm], np.int32)
        return ov

    # ---- API chính ----
    def process(self, frame_bgr: np.ndarray, timestamp: float,
                want_mesh: bool = False, pre_downscale_width: int = 0) -> FrameFeatures:
        """
        frame_bgr : khung BGR từ camera, độ phân giải BẤT KỲ.
        Trả `FrameFeatures`. Toạ độ overlay tính theo KÍCH THƯỚC KHUNG GỐC truyền vào.
        """
        disp_h, disp_w = frame_bgr.shape[:2]

        # --- Bước 0: cắt giữa về tỉ lệ khung lúc train (4:3) ---
        # Webcam 16:9 ép thẳng về 600x600 thì mặt bị bóp ngang còn 56% (lúc train: 75%).
        # Xem giải thích đầy đủ ở PipelineConfig.train_aspect.
        if self.crop_to_aspect:
            roi = center_crop_rect(disp_w, disp_h, self.train_aspect)
        else:
            roi = (0, 0, disp_w, disp_h)
        rx, ry, rw, rh = roi
        src = frame_bgr[ry:ry + rh, rx:rx + rw]

        # (tuỳ chọn) thu nhỏ trước để giảm tải MediaPipe với webcam 2K.
        # ⚠️ Thêm một lần nội suy so với lúc train. Mặc định TẮT.
        if pre_downscale_width and rw > pre_downscale_width:
            ratio = pre_downscale_width / float(rw)
            src = cv2.resize(src, (pre_downscale_width, max(1, int(rh * ratio))),
                             interpolation=cv2.INTER_AREA)

        # --- Bước 1: resize 600x600 + BGR->RGB, ĐÚNG như lúc train ---
        small = cv2.resize(src, (self.resize, self.resize), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # --- Bước 2: MediaPipe -> 8 chiều sinh lý học ---
        rgb.flags.writeable = False           # MediaPipe nhanh hơn khi buffer chỉ đọc
        res = self.face_mesh.process(rgb)
        rgb.flags.writeable = True
        lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
        physio = physiological_8d(lm)

        metrics = FrameMetrics(timestamp=timestamp)
        if lm is not None:
            metrics.face_found = True
            metrics.ear_left = float(physio[4])
            metrics.ear_right = float(physio[5])
            metrics.ear = float((physio[4] + physio[5]) / 2.0)
            metrics.mar = float(physio[6])
            metrics.pitch = float(physio[7])
            metrics.gaze_x, metrics.gaze_y = _gaze_normalized(lm)
            metrics.yaw = _head_yaw_proxy(lm)

        # Khung mặt để VẼ suy từ landmark.
        box = None
        if lm is not None:
            xs = np.array([p.x for p in lm]) * self.resize
            ys = np.array([p.y for p in lm]) * self.resize
            x0, y0 = int(max(0, xs.min())), int(max(0, ys.min()))
            x1, y1 = int(min(self.resize, xs.max())), int(min(self.resize, ys.max()))
            box = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

        overlay = self._build_overlay(lm, box, roi, want_mesh)
        if (rw, rh) != (disp_w, disp_h):
            overlay.roi = roi
        lm_px = None
        if lm is not None:
            lm_px = np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float64)
            lm_px[:, 0] = rx + lm_px[:, 0] * rw
            lm_px[:, 1] = ry + lm_px[:, 1] * rh
            lm_px[:, 2] = lm_px[:, 2] * rw
        return FrameFeatures(physio=physio, metrics=metrics, overlay=overlay,
                             landmarks_px=lm_px, roi=roi)

    def close(self) -> None:
        """Giải phóng tài nguyên. PHẢI gọi — MediaPipe giữ graph C++ ngoài tầm GC của Python."""
        try:
            self.face_mesh.close()
        except Exception:
            pass
