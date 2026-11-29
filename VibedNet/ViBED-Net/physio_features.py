# -*- coding: utf-8 -*-
"""
physio_features.py
===================
Tổng hợp THỐNG KÊ THỜI GIAN cho đặc trưng sinh lý học 8 chiều.
Dùng chung cho cả pipeline DAiSEE, UTA và YawDD.

⚠️ KHÔNG đổi định nghĩa 8 chiều, KHÔNG trích lại gì.
Module này chỉ đọc các file `*_eye_features.pkl` (N, 60, 8) ĐÃ CÓ trên đĩa và tổng hợp
lại theo trục thời gian. Báo cáo vẫn là "8 chiều sinh lý học", đồng nhất với UTA.

VÌ SAO CẦN (đo 2026-09-13, LogReg, cùng split):

    Biểu diễn                       DAiSEE(split gốc)   YawDD
    stats-80 (thống kê + đạo hàm)        0.5311           --
    stats-40 (chỉ thống kê)              0.5113         0.8597
    chuỗi thô (60 x 8)                   0.4765         0.6888
    majority baseline                    0.4927         0.4821

Tổng hợp theo thời gian LUÔN thắng chuỗi thô ở cả 2 bộ. Trên YawDD, chỉ 5 con số thống kê
của riêng MAR đã đạt 0.8776 — cao hơn mọi mô hình sâu chạy trên chuỗi.
Thêm đạo hàm bậc 1 giúp thêm ~2 điểm trên DAiSEE (0.5113 -> 0.5311).

8 CHIỀU GỐC (giữ nguyên, do `physiological_8d` trong các extractor sinh ra):
    [0,1] iris trái (x,y)    [2,3] iris phải (x,y)
    [4]   EAR trái           [5]   EAR phải
    [6]   MAR                [7]   head pitch proxy

⚠️ HẠN CHẾ ĐÃ BIẾT (nêu trong luận văn): chiều 0-3 là TOẠ ĐỘ IRIS TUYỆT ĐỐI trong ảnh,
nên mã hoá VỊ TRÍ ĐẦU chứ không phải HƯỚNG NHÌN — quay đầu và liếc mắt cho ra thay đổi
giống nhau. Muốn sửa phải chuẩn hoá iris theo khoé mắt và trích lại cả 3 bộ để giữ đồng nhất.
"""
import numpy as np

PHYSIO_DIM = 8
STATS_PER_DIM = 10                        # 5 thống kê x (tín hiệu, đạo hàm)
STATS_DIM = PHYSIO_DIM * STATS_PER_DIM    # 80

FEATURE_NAMES = ["iris_L_x", "iris_L_y", "iris_R_x", "iris_R_y",
                 "EAR_L", "EAR_R", "MAR", "pitch"]
STAT_NAMES = ["mean", "std", "min", "max", "p90"]


def stat_block(a):
    """5 thống kê theo trục thời gian (axis=0) của mảng (T, D) -> (5*D,)."""
    return np.concatenate([
        a.mean(axis=0), a.std(axis=0), a.min(axis=0),
        a.max(axis=0), np.percentile(a, 90, axis=0),
    ])


def temporal_stats(seq):
    """
    Chuỗi (T, D) -> vector (D*10,):
      [mean, std, min, max, p90] của TÍN HIỆU, rồi của ĐẠO HÀM BẬC 1 theo thời gian.
    Đạo hàm bắt ĐỘNG HỌC (nhịp chớp mắt, tốc độ mở miệng, rung lắc đầu) — thứ mà
    thống kê tĩnh bỏ sót.
    Trả float32 (bắt buộc — tránh RuntimeError: Input type DoubleTensor).
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError(f"temporal_stats cần (T, D), nhận {seq.shape}")
    if seq.shape[0] < 2:
        seq = np.repeat(seq, 2, axis=0)
    d = np.diff(seq, axis=0)
    return np.concatenate([stat_block(seq), stat_block(d)]).astype(np.float32)


def batch_temporal_stats(arr):
    """
    (N, T, D) -> (N, D*10) float32. Vector hoá, nhanh hơn nhiều so với vòng lặp Python.
    Dùng khi nạp cả file `*_eye_features.pkl`.
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 3:
        raise ValueError(f"batch_temporal_stats cần (N, T, D), nhận {a.shape}")
    if a.shape[1] < 2:
        a = np.repeat(a, 2, axis=1)
    d = np.diff(a, axis=1)

    def block(x):
        return np.concatenate([
            x.mean(axis=1), x.std(axis=1), x.min(axis=1),
            x.max(axis=1), np.percentile(x, 90, axis=1),
        ], axis=1)

    return np.concatenate([block(a), block(d)], axis=1).astype(np.float32)


def stats_feature_names():
    """Tên 80 chiều theo đúng thứ tự `temporal_stats` sinh ra — để diễn giải mô hình."""
    names = []
    for src in ("sig", "d1"):
        for st in STAT_NAMES:
            for f in FEATURE_NAMES:
                names.append(f"{src}_{st}_{f}")
    return names


def face_detection_ratio(seq):
    """Tỉ lệ khung phát hiện được landmark (vector 8 chiều khác 0). Lọc mẫu hỏng."""
    seq = np.asarray(seq, dtype=np.float32)
    return float((np.abs(seq).sum(axis=1) > 0).mean())
