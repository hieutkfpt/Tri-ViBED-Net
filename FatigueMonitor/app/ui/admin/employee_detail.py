# -*- coding: utf-8 -*-
"""
employee_detail.py — Chi tiết MỘT nhân viên (dùng cho trang quản trị và "Lịch sử của tôi").
"""
from __future__ import annotations

import datetime as _dt
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (QComboBox, QDateEdit, QDialog, QDialogButtonBox, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout,
                               QWidget)

from ...data.store import STATUS_LABELS
from ..theme import PALETTE, QSS
from .common import (BarChart, HeatmapCard, KpiTile, LineChart, NoteBanner, RangeBar,
                     SortItem, _style_plot, card, fill_table, fmt, focus_color, hours,
                     make_table, section, ts_of)

EVENT_NAMES = {"alert": "Cảnh báo mệt mỏi", "microsleep": "Vi ngủ", "spoof": "Khuôn mặt không hợp lệ"}


class IntradayChart(QFrame):
    """Điểm tập trung + mệt mỏi từng phút trong MỘT ngày; nền xám = nghỉ / vắng."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.day = QDateEdit(QDate.currentDate())
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat("dd/MM/yyyy")
        self.plot = pg.PlotWidget()
        _style_plot(self.plot, (0, 100))
        self.plot.setMinimumHeight(200)
        self.plot.getAxis("bottom").setTicks([[(h, f"{h}h") for h in range(6, 22)]])
        head = QHBoxLayout()
        head.addWidget(section("TRONG NGÀY · TỪNG PHÚT"))
        head.addStretch(1)
        lg = QLabel(f"<span style='color:{PALETTE['ok']}'>●</span> tập trung &nbsp;&nbsp;"
                    f"<span style='color:{PALETTE['danger']}'>●</span> mệt mỏi ×100 &nbsp;&nbsp;"
                    f"<span style='color:{PALETTE['text_faint']}'>■</span> nghỉ / vắng")
        lg.setObjectName("Faint")
        head.addWidget(lg)
        head.addSpacing(10)
        head.addWidget(self.day)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.addLayout(head)
        lay.addWidget(self.plot)

    def set_rows(self, rows) -> None:
        self.plot.clear()
        if not rows:
            self.plot.setXRange(8, 18)
            return
        x, foc, fat = [], [], []
        for r in rows:
            d = _dt.datetime.fromtimestamp(r["ts"])
            h = d.hour + d.minute / 60.0
            if r["status"] != "work":
                self.plot.addItem(pg.BarGraphItem(
                    x=[h + 1 / 120.0], height=[100], width=1 / 60.0,
                    brush=pg.mkBrush(107, 119, 135, 50), pen=pg.mkPen(None)))
            x.append(h)
            foc.append(np.nan if r["focus"] is None or r["status"] == "break" else r["focus"])
            fat.append(np.nan if r["fatigue"] is None else r["fatigue"] * 100.0)
        x = np.array(x)
        self.plot.plot(x, np.array(foc, float), pen=pg.mkPen(PALETTE["ok"], width=1.6),
                       connect="finite")
        self.plot.plot(x, np.array(fat, float), pen=pg.mkPen(PALETTE["danger"], width=1.2),
                       connect="finite")
        self.plot.setXRange(max(6.0, float(x.min()) - 0.3), min(22.0, float(x.max()) + 0.3))


class EmployeeDetail(QWidget):
    """
    store  : Store
    actor  : người đang xem (quản trị viên) — để ghi nhật ký truy cập; None = chính nhân viên
    fixed_user : chỉ hiện đúng người này (màn hình "Lịch sử của tôi")
    """

    def __init__(self, store, actor=None, fixed_user=None, parent=None):
        super().__init__(parent)
        self.store = store
        self.actor = actor
        self.fixed = fixed_user
        self._uid: Optional[int] = int(fixed_user["id"]) if fixed_user is not None else None
        self._last_audit = None

        top = QHBoxLayout()
        self.user_combo = QComboBox()
        self.user_combo.setMinimumWidth(240)
        if fixed_user is None:
            top.addWidget(QLabel("Nhân viên"))
            top.addWidget(self.user_combo)
            self.reload_users()
            self.user_combo.currentIndexChanged.connect(self._on_user)
        else:
            name = QLabel(f"<b>{fixed_user['full_name']}</b>"
                          + (f" · {fixed_user['department']}" if fixed_user["department"] else ""))
            top.addWidget(name)
        top.addStretch(1)
        self.range = RangeBar(14)
        self.range.changed.connect(lambda *_: self.refresh())
        top.addWidget(self.range)

        self.k_focus = KpiTile("ĐIỂM TẬP TRUNG TB", "Trung bình các phút làm việc (không tính nghỉ)")
        self.k_pres = KpiTile("HIỆN DIỆN", "Thời gian thấy người thật / thời gian giám sát")
        self.k_time = KpiTile("THỜI GIAN GHI NHẬN", "Tổng phút làm việc (không tính nghỉ)")
        self.k_fat = KpiTile("MỆT MỎI TB", "Điểm mệt mỏi tổng hợp trung bình, 0–100")
        self.k_alert = KpiTile("CẢNH BÁO / VI NGỦ", "Số lần cảnh báo mệt mỏi / vi ngủ")
        kpis = QGridLayout()
        kpis.setSpacing(8)
        for i, k in enumerate((self.k_focus, self.k_pres, self.k_time, self.k_fat, self.k_alert)):
            kpis.addWidget(k, 0, i)

        self.daily = LineChart("XU HƯỚNG THEO NGÀY", height=200)
        self.hourly = BarChart("ĐIỂM TẬP TRUNG TB THEO GIỜ TRONG NGÀY", height=180)
        self.heat = HeatmapCard()
        self.intra = IntradayChart()
        self.intra.day.dateChanged.connect(lambda *_: self._refresh_intraday())

        self.sessions = make_table(["Bắt đầu", "Kết thúc", "Thời lượng", "Nguồn", "Lý do kết thúc"], 3)
        self.events = make_table(["Thời điểm", "Sự kiện", "Chi tiết"], 2)
        self.sessions.setMinimumHeight(160)
        self.events.setMinimumHeight(160)
        tables = QHBoxLayout()
        tables.addWidget(card(self.sessions, title="PHIÊN LÀM VIỆC"), 3)
        tables.addWidget(card(self.events, title="SỰ KIỆN"), 2)

        charts = QHBoxLayout()
        charts.addWidget(self.daily, 3)
        charts.addWidget(self.hourly, 2)

        body = QWidget()
        b = QVBoxLayout(body)
        b.setContentsMargins(0, 0, 0, 0)
        b.setSpacing(10)
        b.addLayout(kpis)
        b.addLayout(charts)
        b.addWidget(self.intra)
        b.addWidget(self.heat)
        b.addLayout(tables)
        b.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addLayout(top)
        lay.addWidget(scroll, 1)

    # ------------------------------------------------------------------
    def reload_users(self) -> None:
        if self.fixed is not None:
            return
        cur = self._uid
        self.user_combo.blockSignals(True)
        self.user_combo.clear()
        for u in self.store.users(role="employee"):
            off = "" if u["active"] else " [đã khoá]"
            dep = f" — {u['department']}" if u["department"] else ""
            self.user_combo.addItem(f"{u['full_name']}{dep}{off}", int(u["id"]))
        self.user_combo.blockSignals(False)
        pos = self.user_combo.findData(cur) if cur is not None else 0
        self.user_combo.setCurrentIndex(max(0, pos))
        self._uid = self.user_combo.currentData()

    def show_user(self, user_id: int) -> None:
        pos = self.user_combo.findData(int(user_id))
        if pos >= 0:
            self.user_combo.setCurrentIndex(pos)
        self._uid = int(user_id)
        self.refresh()

    def _on_user(self, *_):
        self._uid = self.user_combo.currentData()
        self.refresh()

    def refresh(self) -> None:
        if self._uid is None:
            return
        t0, t1 = self.range.range()
        uid = int(self._uid)
        if self.actor is not None:
            key = (uid, round(t0), round(t1))
            if key != self._last_audit:          # ghi nhật ký mỗi lần đổi người / khoảng ngày
                self._last_audit = key
                self.store.audit(self.actor, "xem chi tiết nhân viên", self.store.user(uid),
                                 self.range.label())
        rows = self.store.summary_by_user(t0, t1, user_id=uid)
        s = rows[0] if rows else None
        if s is None or not s["work_min"]:
            for k in (self.k_focus, self.k_pres, self.k_time, self.k_fat, self.k_alert):
                k.set("—", "chưa có dữ liệu")
        else:
            self.k_focus.set(fmt(s["focus_avg"]), "/100", focus_color(s["focus_avg"]))
            self.k_pres.set(fmt((s["presence_pct"] or 0) * 100) + "%")
            self.k_time.set(hours(s["work_min"]), f"nghỉ {hours(s['break_min'])}")
            self.k_fat.set(fmt((s["fatigue_avg"] or 0) * 100))
            self.k_alert.set(f"{s['alerts'] or 0} / {s['microsleeps'] or 0}",
                             f"ngáp {s['yawns'] or 0} · nhìn ra ngoài {s['distracted'] or 0}")

        daily = self.store.daily(t0, t1, user_id=uid)
        labels = [_dt.date.fromisoformat(r["day"]).strftime("%d/%m") for r in daily]
        self.daily.set_series(labels, {
            "Điểm tập trung": [r["focus_avg"] for r in daily],
            "Hiện diện %": [None if r["presence_pct"] is None else r["presence_pct"] * 100
                            for r in daily],
            "Mệt mỏi ×100": [None if r["fatigue_avg"] is None else r["fatigue_avg"] * 100
                             for r in daily]}, dashed=("Mệt mỏi ×100",))
        hourly = self.store.hourly(t0, t1, user_id=uid)
        self.hourly.set_bars([f"{r['hour']}h" for r in hourly], [r["focus_avg"] for r in hourly])
        self.heat.map.set_data(self.store.heatmap(t0, t1, user_id=uid))

        sess = self.store.sessions(uid, t0, t1)
        srows = []
        for r in sess:
            st = _dt.datetime.fromtimestamp(r["started_at"])
            en = r["ended_at"]
            dur = ((en or r["last_seen"] or r["started_at"]) - r["started_at"]) / 60.0
            srows.append([SortItem(st.strftime("%d/%m %H:%M"), r["started_at"]),
                          SortItem(_dt.datetime.fromtimestamp(en).strftime("%H:%M") if en
                                   else "đang chạy", en or 9e18),
                          SortItem(hours(dur), dur, align_right=True),
                          SortItem(r["source"] or ""), SortItem(r["end_reason"] or "")])
        fill_table(self.sessions, srows)
        ev = self.store.events(uid, t0, t1)
        fill_table(self.events, [[
            SortItem(_dt.datetime.fromtimestamp(r["ts"]).strftime("%d/%m %H:%M:%S"), r["ts"]),
            SortItem(EVENT_NAMES.get(r["kind"], r["kind"]),
                     color=PALETTE["danger"] if r["kind"] != "spoof" else PALETTE["warn"]),
            SortItem(r["detail"] or "")] for r in ev])
        self._refresh_intraday()

    def _refresh_intraday(self) -> None:
        if self._uid is None:
            return
        d = self.intra.day.date()
        self.intra.set_rows(self.store.minutes(int(self._uid), ts_of(d), ts_of(d, end=True)))


class MyStatsDialog(QDialog):
    """Nhân viên xem số liệu CỦA CHÍNH MÌNH (quyền được biết dữ liệu về bản thân)."""

    def __init__(self, store, user, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Lịch sử của tôi — {user['full_name']}")
        self.setStyleSheet(QSS)
        self.resize(1180, 820)
        info = QLabel("Đây là toàn bộ số liệu hệ thống lưu về bạn: chỉ các chỉ số tổng hợp mỗi "
                      "phút (điểm tập trung, mệt mỏi, hiện diện, số lần cảnh báo). Không có hình "
                      "ảnh hay video nào được lưu. Quản trị viên xem được cùng số liệu này; mỗi "
                      "lần xem đều được ghi nhật ký.")
        info.setWordWrap(True)
        info.setObjectName("Muted")
        self.detail = EmployeeDetail(store, actor=None, fixed_user=user)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(NoteBanner())
        lay.addWidget(self.detail, 1)
        lay.addWidget(bb)
        self.detail.refresh()
