# -*- coding: utf-8 -*-
"""
theme.py — Bảng màu và StyleSheet (QSS) cho giao diện tối.
===========================================================
Toàn bộ màu nằm trong `PALETTE` và được ghép vào QSS bằng `str.format`. Nhờ vậy đổi
tông màu chỉ cần sửa MỘT nơi, không phải dò 300 dòng QSS.

NGUYÊN TẮC THIẾT KẾ ĐÃ ÁP DỤNG:
  • Nền KHÔNG dùng đen tuyệt đối (#000). Đen tuyệt đối cạnh trắng gây quầng sáng và
    mỏi mắt — trớ trêu cho một app đo mỏi mắt. Dùng #0D1117 (xanh đen rất tối).
  • Ba mức độ sâu: nền cửa sổ < thẻ < thành phần nổi. Phân cấp bằng ĐỘ SÁNG chứ không
    bằng viền dày, để giao diện phẳng và gọn.
  • Màu nhấn dùng RẤT tiết chế: xanh dương cho tương tác, còn xanh lá/cam/đỏ được
    DÀNH RIÊNG cho mức độ mệt mỏi. Nếu nút bấm cũng xanh lá thì khi chỉ số chuyển xanh
    lá người dùng sẽ không nhận ra đó là thông tin.
  • Bậc chữ: 20px tiêu đề / 13px nhãn / 11px phụ chú.
"""
from __future__ import annotations

PALETTE = {
    "bg": "#0D1117",
    "surface": "#151B23",
    "surface2": "#1C2430",
    "surface3": "#232D3B",
    "border": "#263141",
    "border_soft": "#1E2733",
    "text": "#E6EDF3",
    "text_dim": "#9AA7B8",
    "text_faint": "#6B7787",
    "accent": "#4AB4DE",
    "accent_dark": "#2C7FA4",
    "ok": "#5EC77E",
    "warn": "#F5B44D",
    "danger": "#EF5555",
    "danger_dark": "#8E2B2B",
    "purple": "#A98BE0",
}

# Màu theo mức độ mệt mỏi — dùng chung cho gauge, biểu đồ và chữ, để cùng một mức
# luôn có cùng một màu ở mọi chỗ trên giao diện.
LEVEL_COLORS = [
    (0.25, PALETTE["ok"]),
    (0.50, "#8FD17A"),
    (0.75, PALETTE["warn"]),
    (1.01, PALETTE["danger"]),
]


def level_color(score: float) -> str:
    for thr, col in LEVEL_COLORS:
        if score < thr:
            return col
    return LEVEL_COLORS[-1][1]


QSS = """
* {{
    font-family: "Segoe UI", ".AppleSystemUIFont", "Helvetica Neue", "Inter", "Noto Sans", sans-serif;
    font-size: 13px;
    color: {text};
}}

QMainWindow, QDialog {{ background-color: {bg}; }}
QWidget#CentralWidget {{ background-color: {bg}; }}

/* ---------- Thẻ ---------- */
QFrame#Card {{
    background-color: {surface};
    border: 1px solid {border_soft};
    border-radius: 10px;
}}
QFrame#CardFlat {{
    background-color: {surface2};
    border: 1px solid {border_soft};
    border-radius: 8px;
}}
QLabel#CardTitle {{
    color: {text_dim};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}}
QLabel#Muted   {{ color: {text_dim}; }}
QLabel#Faint   {{ color: {text_faint}; font-size: 11px; }}
QLabel#BigNum  {{ font-size: 26px; font-weight: 700; }}
QLabel#Unit    {{ color: {text_faint}; font-size: 11px; }}

/* ---------- Thanh tiêu đề ---------- */
QFrame#HeaderBar {{
    background-color: {surface};
    border-bottom: 1px solid {border};
}}
QLabel#AppTitle {{ font-size: 17px; font-weight: 700; letter-spacing: 0.4px; }}
QLabel#AppSubtitle {{ color: {text_faint}; font-size: 11px; }}

/* ---------- Huy hiệu ---------- */
QLabel#Badge {{
    background-color: {surface3};
    border: 1px solid {border};
    border-radius: 9px;
    padding: 3px 10px;
    color: {text_dim};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#BadgeOk     {{ background-color: rgba(94,199,126,0.14); border: 1px solid {ok};
                      color: {ok}; border-radius: 9px; padding: 3px 10px;
                      font-size: 11px; font-weight: 600; }}
QLabel#BadgeWarn   {{ background-color: rgba(245,180,77,0.14); border: 1px solid {warn};
                      color: {warn}; border-radius: 9px; padding: 3px 10px;
                      font-size: 11px; font-weight: 600; }}
QLabel#BadgeDanger {{ background-color: rgba(239,85,85,0.16); border: 1px solid {danger};
                      color: {danger}; border-radius: 9px; padding: 3px 10px;
                      font-size: 11px; font-weight: 600; }}

/* ---------- Nút ---------- */
QPushButton {{
    background-color: {surface3};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 7px 14px;
    color: {text};
    font-weight: 600;
}}
QPushButton:hover    {{ background-color: #2B3646; border-color: {accent_dark}; }}
QPushButton:pressed  {{ background-color: #202A38; }}
QPushButton:disabled {{ color: {text_faint}; background-color: {surface2};
                        border-color: {border_soft}; }}

QPushButton#PrimaryButton {{
    background-color: {accent};
    border: 1px solid {accent};
    color: #06222E;
}}
QPushButton#PrimaryButton:hover   {{ background-color: #61C4EA; }}
QPushButton#PrimaryButton:pressed {{ background-color: {accent_dark}; }}

QPushButton#DangerButton {{
    background-color: rgba(239,85,85,0.16);
    border: 1px solid {danger};
    color: {danger};
}}
QPushButton#DangerButton:hover {{ background-color: rgba(239,85,85,0.28); }}

QPushButton#GhostButton {{
    background-color: transparent;
    border: 1px solid {border};
    color: {text_dim};
    font-weight: 500;
}}
QPushButton#GhostButton:hover {{ color: {text}; border-color: {accent_dark}; }}

/* ---------- Ô chọn ---------- */
QComboBox {{
    background-color: {surface2};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 6px 10px;
    min-height: 18px;
}}
QComboBox:hover {{ border-color: {accent_dark}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {text_dim};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background-color: {surface2};
    border: 1px solid {border};
    border-radius: 6px;
    selection-background-color: {accent_dark};
    outline: none;
    padding: 4px;
}}

/* ---------- Số ---------- */
QSpinBox, QDoubleSpinBox {{
    background-color: {surface2};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 5px 8px;
}}
QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {accent_dark}; }}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background-color: {surface3}; border: none; width: 16px;
}}

/* ---------- Thanh trượt ---------- */
QSlider::groove:horizontal {{
    height: 5px; background: {surface3}; border-radius: 3px;
}}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 3px; }}
QSlider::handle:horizontal {{
    background: {text}; border: 2px solid {accent};
    width: 13px; height: 13px; margin: -5px 0; border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{ background: {accent}; }}

/* ---------- Hộp kiểm ---------- */
QCheckBox {{ spacing: 8px; color: {text_dim}; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px;
    border: 1px solid {border}; background: {surface2};
}}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QCheckBox::indicator:hover {{ border-color: {accent_dark}; }}

QRadioButton {{ spacing: 8px; color: {text_dim}; }}
QRadioButton::indicator {{
    width: 14px; height: 14px; border-radius: 8px;
    border: 1px solid {border}; background: {surface2};
}}
QRadioButton::indicator:checked {{
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5,
                fx:0.5, fy:0.5, stop:0 {accent}, stop:0.45 {accent},
                stop:0.5 {surface2}, stop:1 {surface2});
    border-color: {accent};
}}

/* ---------- Ô nhập liệu / danh sách (trang đăng nhập + quản trị) ---------- */
QLineEdit, QDateEdit, QTimeEdit {{
    background-color: {surface2};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: {accent_dark};
}}
QLineEdit:focus, QDateEdit:focus, QTimeEdit:focus {{ border-color: {accent}; }}
QListWidget {{
    background-color: {surface};
    border: 1px solid {border_soft};
    border-radius: 8px;
    padding: 6px;
    outline: none;
}}
QListWidget::item {{ padding: 9px 10px; border-radius: 6px; color: {text_dim}; }}
QListWidget::item:selected {{ background-color: {surface3}; color: {text};
                              border-left: 3px solid {accent}; }}
QListWidget::item:hover {{ background-color: {surface2}; }}
QCalendarWidget QWidget {{ background-color: {surface2}; }}
QMessageBox QLabel {{ color: {text}; }}
QTextBrowser {{ background-color: {surface}; border: 1px solid {border_soft};
                border-radius: 8px; padding: 8px; }}

/* ---------- Thanh tiến trình ---------- */
QProgressBar {{
    background-color: {surface3};
    border: none; border-radius: 5px;
    height: 9px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background-color: {accent}; border-radius: 5px; }}

/* ---------- Bảng ---------- */
QTableWidget {{
    background-color: {surface};
    alternate-background-color: {surface2};
    border: 1px solid {border_soft};
    border-radius: 8px;
    gridline-color: {border_soft};
    selection-background-color: {accent_dark};
    outline: none;
}}
QHeaderView::section {{
    background-color: {surface2};
    color: {text_dim};
    border: none;
    border-bottom: 1px solid {border};
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QTableWidget::item {{ padding: 4px 6px; border: none; }}

/* ---------- Thanh cuộn ---------- */
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{
    background: transparent; width: 9px; margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {surface3}; border-radius: 4px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: #33415A; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{
    background: {surface3}; border-radius: 4px; min-width: 28px;
}}

/* ---------- Bộ tách ---------- */
QSplitter::handle {{ background-color: {border_soft}; }}
QSplitter::handle:horizontal {{ width: 3px; }}
QSplitter::handle:vertical {{ height: 3px; }}
QSplitter::handle:hover {{ background-color: {accent_dark}; }}

/* ---------- Nhóm ---------- */
QGroupBox {{
    border: 1px solid {border_soft};
    border-radius: 8px;
    margin-top: 16px;
    padding-top: 10px;
    background-color: {surface};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px; top: 2px;
    color: {text_dim};
    font-size: 11px; font-weight: 600;
    letter-spacing: 1px;
}}

/* ---------- Tab ---------- */
QTabWidget::pane {{
    border: 1px solid {border_soft};
    border-radius: 8px;
    background: {surface};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {text_faint};
    padding: 7px 14px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabBar::tab:selected {{ color: {text}; border-bottom-color: {accent}; }}
QTabBar::tab:hover    {{ color: {text_dim}; }}

/* ---------- Thanh trạng thái ---------- */
QStatusBar {{
    background-color: {surface};
    border-top: 1px solid {border};
    color: {text_dim};
}}
QStatusBar::item {{ border: none; }}

/* ---------- Chú giải ---------- */
QToolTip {{
    background-color: {surface3};
    color: {text};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 6px 9px;
}}

/* ---------- Khu vực video ---------- */
QLabel#VideoCanvas {{
    background-color: #07090C;
    border: 1px solid {border};
    border-radius: 10px;
}}
QLabel#VideoCanvasAlert {{
    background-color: #07090C;
    border: 2px solid {danger};
    border-radius: 10px;
}}

/* ---------- Biểu ngữ cảnh báo ---------- */
QLabel#SpoofBanner {{
    background-color: rgba(40,22,10,0.90);
    color: #FFD9A8;
    font-size: 17px;
    font-weight: 700;
    border: 2px solid {warn};
    border-radius: 10px;
    padding: 14px 18px;
}}
QLabel#NoticeBanner {{
    background-color: rgba(21,27,35,0.92);
    color: {text};
    font-size: 16px;
    font-weight: 700;
    border: 2px solid {accent};
    border-radius: 10px;
    padding: 12px 16px;
}}
QLabel#AlertBanner {{
    background-color: rgba(239,85,85,0.92);
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    border-radius: 8px;
    padding: 9px 14px;
}}
""".format(**PALETTE)
