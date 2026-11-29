# -*- coding: utf-8 -*-
"""
qt_helpers.py — Cầu nối giữa numpy/OpenCV và Qt.
=================================================
⚠️ CÁI BẪY LỚN NHẤT KHI HIỂN THỊ VIDEO TRONG QT:
`QImage(data, w, h, stride, fmt)` KHÔNG sao chép dữ liệu — nó chỉ trỏ vào bộ nhớ của
mảng numpy. Nếu mảng đó bị thu hồi (biến cục bộ hết phạm vi, hoặc luồng camera ghi đè),
Qt sẽ đọc vào vùng nhớ đã giải phóng: ảnh nhiễu, hoặc crash ngay lập tức mà traceback
chỉ vào một dòng vô hại.

Vì vậy `ndarray_to_qimage` LUÔN gọi `.copy()` trên QImage trước khi trả về. Tốn một
lần sao chép (~2 MB cho 720p) nhưng đổi lấy sự an toàn tuyệt đối — và vẫn thừa sức
chạy 60 FPS.

Tham số `stride` (bytesPerLine) cũng bắt buộc: mảng numpy sau khi cắt lát có thể KHÔNG
liền mạch, lúc đó Qt tự suy stride = w*3 sẽ cho ra ảnh xiên chéo kinh điển.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap


def ndarray_to_qimage(frame_bgr: np.ndarray) -> QImage:
    """Ảnh BGR (OpenCV) -> QImage RGB888 sở hữu dữ liệu riêng."""
    if frame_bgr is None or frame_bgr.size == 0:
        return QImage()
    if frame_bgr.ndim == 2:
        frame_bgr = np.stack([frame_bgr] * 3, axis=-1)
    arr = np.ascontiguousarray(frame_bgr[:, :, ::-1])      # BGR -> RGB
    h, w, ch = arr.shape
    img = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return img.copy()                                      # BẮT BUỘC — xem ghi chú trên


def ndarray_to_qpixmap(frame_bgr: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(ndarray_to_qimage(frame_bgr))


def scaled_pixmap(pix: QPixmap, w: int, h: int) -> QPixmap:
    """Co giãn giữ tỉ lệ, dùng nội suy mượt."""
    if pix.isNull() or w <= 0 or h <= 0:
        return pix
    return pix.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio,
                      Qt.TransformationMode.SmoothTransformation)


def format_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def set_style_cached(widget, css: str) -> None:
    """
    `setStyleSheet` chỉ khi CSS thật sự đổi.

    Vì sao cần: mỗi lần gọi setStyleSheet, Qt phân tích lại CSS và "polish" lại widget
    — tốn hơn setText hàng chục lần. Từ khi MediaPipe chạy mọi khung, giao diện nhận
    ~30 cập nhật/giây × 6 thẻ chỉ số; gọi thẳng sẽ đốt CPU của luồng giao diện vào việc
    tô lại đúng màu cũ, làm video giật. So chuỗi rẻ hơn rất nhiều.
    """
    if getattr(widget, "_cached_css", None) != css:
        widget._cached_css = css
        widget.setStyleSheet(css)


def freeze_label(label, lines: int = 1, font_px: int = 11, min_width: int = 0) -> None:
    """
    Khoá KÍCH THƯỚC của một nhãn có nội dung thay đổi liên tục (số đo, trạng thái).

    Vì sao cần: QLabel báo sizeHint theo độ dài chữ hiện tại. Chữ đổi 30 lần/giây
    ("yaw +9°" -> "yaw -12°", câu lý do dài/ngắn) thì layout tính lại 30 lần/giây —
    cột co giãn, thẻ bên dưới nhảy lên xuống. Ở đây:
      • chiều ngang: Ignored — nhãn nhận đúng phần chỗ layout chia, không đòi thêm;
      • chiều dọc  : cố định đủ `lines` dòng — chữ dài hơn bị cắt (xem đủ ở tooltip).
    """
    from PySide6.QtWidgets import QSizePolicy
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    label.setFixedHeight(int(round(font_px * 1.45 * lines)) + 2)
    if min_width:
        label.setMinimumWidth(min_width)
    if lines > 1:
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
