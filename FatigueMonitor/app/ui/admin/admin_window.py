# -*- coding: utf-8 -*-
"""
admin_window.py — TRANG QUẢN TRỊ: theo dõi mức độ tập trung của nhân viên.
============================================================================
Bảy màn hình (thanh điều hướng bên trái):
  1. Tổng quan hôm nay   — KPI + trạng thái trực tiếp từng người + điểm TB theo giờ
  2. Nhân viên           — bảng tổng hợp theo khoảng ngày, so với kỳ trước
  3. Chi tiết nhân viên  — xu hướng, theo giờ, trong ngày, bản đồ nhiệt, phiên, sự kiện
  4. Phòng ban           — so sánh giữa các phòng
  5. Báo cáo             — xuất CSV (mở được bằng Excel)
  6. Tài khoản & cấu hình
  7. Nhật ký truy cập    — ai đã xem / xuất / sửa gì, lúc nào

Nguyên tắc: chỉ số tổng hợp, có dòng nhắc cách dùng cố định, mọi lần xem chi tiết / xuất
dữ liệu đều ghi `audit_log`. Không thao tác 30 phút (chỉnh được) -> tự đăng xuất.
"""
from __future__ import annotations

import csv
import datetime as _dt
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from ...config import LOG_DIR
from ...data import demo_seed
from ...data.auth import Auth
from ...data.store import STATUS_LABELS, Store, day_start
from ..login import ChangePasswordDialog
from ..theme import PALETTE, QSS
from .common import (BarChart, KpiTile, LineChart, NoteBanner, RangeBar, SortItem, card,
                     dept_combo, fill_table, fmt, focus_color, hours, make_table, section)
from .employee_detail import EmployeeDetail

LIVE_COLORS = {"work": PALETTE["ok"], "break": PALETTE["warn"], "absent": PALETTE["purple"],
               "offline": PALETTE["text_faint"]}


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.0f}%"


def _x100(v) -> str:
    return "—" if v is None else f"{v * 100:.0f}"


# =========================================================================== trang 1
class OverviewPage(QWidget):
    open_user = Signal(int)

    def __init__(self, store: Store, parent=None):
        super().__init__(parent)
        self.store = store
        self.k_online = KpiTile("ĐANG LÀM VIỆC", "Số người có phiên đang chạy (nhịp < 90 s)")
        self.k_focus = KpiTile("ĐIỂM TẬP TRUNG TB HÔM NAY", "Trung bình mọi phút làm việc hôm nay")
        self.k_pres = KpiTile("HIỆN DIỆN HÔM NAY", "Thời gian thấy người thật / thời gian giám sát")
        self.k_alert = KpiTile("CẢNH BÁO MỆT MỎI HÔM NAY", "Tổng số lần cảnh báo + vi ngủ")
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, k in enumerate((self.k_online, self.k_focus, self.k_pres, self.k_alert)):
            grid.addWidget(k, 0, i)

        self.table = make_table(["Nhân viên", "Phòng ban", "Trạng thái", "Điểm hiện tại",
                                 "TB hôm nay", "Hiện diện", "Mệt mỏi TB", "Cảnh báo",
                                 "Thời gian hôm nay"], 0)
        self.table.cellDoubleClicked.connect(self._open)
        self.table.setMinimumHeight(300)
        self.hourly = BarChart("ĐIỂM TẬP TRUNG TB TOÀN CÔNG TY THEO GIỜ · HÔM NAY", height=180)
        self.updated = QLabel("")
        self.updated.setObjectName("Faint")

        hint = QLabel("Nhấp đúp một dòng để xem chi tiết. Tự làm mới mỗi 10 giây.")
        hint.setObjectName("Faint")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addLayout(grid)
        lay.addWidget(card(self.table, hint, title="TRẠNG THÁI TỪNG NGƯỜI"), 1)
        lay.addWidget(self.hourly)
        lay.addWidget(self.updated)

    def _open(self, row: int, _col: int) -> None:
        it = self.table.item(row, 0)
        if it is not None:
            self.open_user.emit(int(it.data(Qt.ItemDataRole.UserRole)))

    def refresh(self) -> None:
        now = time.time()
        t0 = day_start(now)
        live = self.store.live_status(now)
        rows = self.store.summary_by_user(t0, now + 60)
        users = [r for r in rows if r["active"]]
        n_work = sum(1 for u in users if live.get(u["user_id"], {}).get("status") == "work")
        n_break = sum(1 for u in users if live.get(u["user_id"], {}).get("status") == "break")
        n_abs = sum(1 for u in users if live.get(u["user_id"], {}).get("status") == "absent")
        self.k_online.set(f"{n_work + n_break + n_abs}/{len(users)}",
                          f"làm {n_work} · nghỉ {n_break} · vắng {n_abs}")
        tot = self.store.summary_by_department(t0, now + 60)
        wm = sum(r["work_min"] or 0 for r in tot)
        if wm:
            f = sum((r["focus_avg"] or 0) * (r["work_min"] or 0) for r in tot) / wm
            p = sum((r["presence_pct"] or 0) * (r["work_min"] or 0) for r in tot) / wm
            self.k_focus.set(f"{f:.0f}", "/100", focus_color(f))
            self.k_pres.set(f"{p * 100:.0f}%")
        else:
            self.k_focus.set("—", "chưa có dữ liệu hôm nay")
            self.k_pres.set("—")
        al = sum(r["alerts"] or 0 for r in tot)
        ms = sum(r["microsleeps"] or 0 for r in tot)
        self.k_alert.set(str(al + ms), f"cảnh báo {al} · vi ngủ {ms}",
                         PALETTE["danger"] if al + ms else None)

        out, ids = [], []
        order = {"work": 0, "absent": 1, "break": 2, "offline": 3}
        for u in users:
            lv = live.get(u["user_id"])
            st = lv["status"] if lv else "offline"
            name = u["full_name"]
            cur = lv.get("focus") if lv else None
            out.append([
                SortItem(name, u["full_name"]),
                SortItem(u["department"] or "—"),
                SortItem("● " + (STATUS_LABELS.get(st, "Offline")), order.get(st, 9),
                         LIVE_COLORS.get(st)),
                SortItem(fmt(cur) if st == "work" else "—", cur if st == "work" else -1,
                         focus_color(cur) if st == "work" else None, True),
                SortItem(fmt(u["focus_avg"]), u["focus_avg"], focus_color(u["focus_avg"]), True),
                SortItem(_pct(u["presence_pct"]), u["presence_pct"], align_right=True),
                SortItem(_x100(u["fatigue_avg"]), u["fatigue_avg"], align_right=True),
                SortItem(str((u["alerts"] or 0) + (u["microsleeps"] or 0)),
                         (u["alerts"] or 0) + (u["microsleeps"] or 0),
                         PALETTE["danger"] if (u["alerts"] or 0) + (u["microsleeps"] or 0) else None,
                         True),
                SortItem(hours(u["work_min"]), u["work_min"] or 0, align_right=True)])
            ids.append(int(u["user_id"]))
        fill_table(self.table, out, ids)
        self.table.sortItems(2, Qt.SortOrder.AscendingOrder)

        hr = self.store.hourly(t0, now + 60)
        self.hourly.set_bars([f"{r['hour']}h" for r in hr], [r["focus_avg"] for r in hr])
        self.updated.setText("Cập nhật lúc " + _dt.datetime.now().strftime("%H:%M:%S"))


# =========================================================================== trang 2
class EmployeesPage(QWidget):
    open_user = Signal(int)

    def __init__(self, store: Store, parent=None):
        super().__init__(parent)
        self.store = store
        self.range = RangeBar(7)
        self.range.changed.connect(lambda *_: self.refresh())
        self.dept = dept_combo(store)
        self.dept.currentIndexChanged.connect(lambda *_: self.refresh())
        self.search = QLineEdit()
        self.search.setPlaceholderText("Tìm theo tên…")
        self.search.textChanged.connect(lambda *_: self.refresh())
        top = QHBoxLayout()
        top.addWidget(self.range)
        top.addStretch(1)
        top.addWidget(self.dept)
        top.addWidget(self.search)
        self.table = make_table(["Nhân viên", "Phòng ban", "Thời gian", "Điểm tập trung",
                                 "So với kỳ trước", "Chú ý", "Tỉnh táo", "Hiện diện",
                                 "Mệt mỏi TB", "Cảnh báo", "Vi ngủ", "Nhìn ra ngoài"], 0)
        self.table.cellDoubleClicked.connect(self._open)
        note = QLabel("“So với kỳ trước”: chênh lệch điểm tập trung TB so với khoảng ngày liền trước "
                      "có cùng độ dài. Nhấp đúp để xem chi tiết.")
        note.setObjectName("Faint")
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(card(self.table, note, title="TỔNG HỢP THEO NHÂN VIÊN"), 1)

    def reload(self) -> None:
        cur = self.dept.currentData()
        self.dept.blockSignals(True)
        self.dept.clear()
        self.dept.addItem("Tất cả phòng ban", None)
        for d in self.store.departments():
            self.dept.addItem(d["name"], int(d["id"]))
        pos = self.dept.findData(cur)
        self.dept.setCurrentIndex(max(0, pos))
        self.dept.blockSignals(False)

    def _open(self, row: int, _c: int) -> None:
        it = self.table.item(row, 0)
        if it is not None:
            self.open_user.emit(int(it.data(Qt.ItemDataRole.UserRole)))

    def refresh(self) -> None:
        t0, t1 = self.range.range()
        span = t1 - t0
        dep = self.dept.currentData()
        cur = self.store.summary_by_user(t0, t1, dept_id=dep)
        prev = {r["user_id"]: r for r in self.store.summary_by_user(t0 - span, t0, dept_id=dep)}
        q = self.search.text().strip().lower()
        out, ids = [], []
        for r in cur:
            if q and q not in r["full_name"].lower():
                continue
            p = prev.get(r["user_id"])
            delta = (r["focus_avg"] - p["focus_avg"]) if (
                p is not None and r["focus_avg"] is not None and p["focus_avg"] is not None) else None
            dtxt = "—" if delta is None else (f"▲ {delta:+.1f}" if delta > 0.5 else
                                              f"▼ {delta:+.1f}" if delta < -0.5 else f"= {delta:+.1f}")
            dcol = None if delta is None else (PALETTE["ok"] if delta > 0.5 else
                                               PALETTE["danger"] if delta < -0.5 else None)
            name = r["full_name"] + ("" if r["active"] else " [khoá]")
            out.append([
                SortItem(name, r["full_name"]), SortItem(r["department"] or "—"),
                SortItem(hours(r["work_min"]), r["work_min"] or 0, align_right=True),
                SortItem(fmt(r["focus_avg"]), r["focus_avg"], focus_color(r["focus_avg"]), True),
                SortItem(dtxt, delta, dcol, True),
                SortItem(_pct(r["attention_avg"]), r["attention_avg"], align_right=True),
                SortItem(_pct(r["alertness_avg"]), r["alertness_avg"], align_right=True),
                SortItem(_pct(r["presence_pct"]), r["presence_pct"], align_right=True),
                SortItem(_x100(r["fatigue_avg"]), r["fatigue_avg"], align_right=True),
                SortItem(str(r["alerts"] or 0), r["alerts"] or 0, align_right=True),
                SortItem(str(r["microsleeps"] or 0), r["microsleeps"] or 0, align_right=True),
                SortItem(str(r["distracted"] or 0), r["distracted"] or 0, align_right=True)])
            ids.append(int(r["user_id"]))
        fill_table(self.table, out, ids)


# =========================================================================== trang 4
class DepartmentsPage(QWidget):
    def __init__(self, store: Store, parent=None):
        super().__init__(parent)
        self.store = store
        self.range = RangeBar(14)
        self.range.changed.connect(lambda *_: self.refresh())
        self.table = make_table(["Phòng ban", "Số người", "Thời gian", "Điểm tập trung",
                                 "Hiện diện", "Mệt mỏi TB", "Cảnh báo", "Vi ngủ"], 0)
        self.table.setMinimumHeight(170)
        self.bars = BarChart("ĐIỂM TẬP TRUNG TB THEO PHÒNG", height=180)
        self.lines = LineChart("XU HƯỚNG THEO NGÀY TỪNG PHÒNG", height=220)
        top = QHBoxLayout()
        top.addWidget(self.range)
        top.addStretch(1)
        row = QHBoxLayout()
        row.addWidget(card(self.table, title="SO SÁNH PHÒNG BAN"), 3)
        row.addWidget(self.bars, 2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addLayout(row)
        lay.addWidget(self.lines, 1)

    def refresh(self) -> None:
        t0, t1 = self.range.range()
        rows = self.store.summary_by_department(t0, t1)
        fill_table(self.table, [[
            SortItem(r["department"]), SortItem(str(r["n_users"]), r["n_users"], align_right=True),
            SortItem(hours(r["work_min"]), r["work_min"] or 0, align_right=True),
            SortItem(fmt(r["focus_avg"]), r["focus_avg"], focus_color(r["focus_avg"]), True),
            SortItem(_pct(r["presence_pct"]), r["presence_pct"], align_right=True),
            SortItem(_x100(r["fatigue_avg"]), r["fatigue_avg"], align_right=True),
            SortItem(str(r["alerts"] or 0), r["alerts"] or 0, align_right=True),
            SortItem(str(r["microsleeps"] or 0), r["microsleeps"] or 0, align_right=True)]
            for r in rows])
        self.bars.set_bars([_short(r["department"]) for r in rows], [r["focus_avg"] for r in rows])
        daily = self.store.daily_by_department(t0, t1)
        days = sorted({r["day"] for r in daily})
        series = {}
        for r in daily:
            series.setdefault(r["department"], {})[r["day"]] = r["focus_avg"]
        self.lines.set_series([_dt.date.fromisoformat(d).strftime("%d/%m") for d in days],
                              {k: [v.get(d) for d in days] for k, v in series.items()})


# =========================================================================== trang 5
class ReportsPage(QWidget):
    def __init__(self, store: Store, actor, parent=None):
        super().__init__(parent)
        self.store = store
        self.actor = actor
        self.range = RangeBar(30)
        self.scope = QComboBox()
        self.kind = QComboBox()
        self.kind.addItem("Tổng hợp theo nhân viên (1 dòng / người)", "user")
        self.kind.addItem("Theo ngày (1 dòng / người / ngày)", "daily")
        self.kind.addItem("Chi tiết từng phút", "minute")
        self.btn = QPushButton("⤓  Xuất CSV…")
        self.btn.setObjectName("PrimaryButton")
        self.btn.clicked.connect(self.export)
        form = QFormLayout()
        form.addRow("Khoảng ngày", self.range)
        form.addRow("Phạm vi", self.scope)
        form.addRow("Loại báo cáo", self.kind)
        note = QLabel("Tệp CSV mã hoá UTF-8 có BOM — mở bằng Excel giữ đúng dấu tiếng Việt. "
                      "Mỗi lần xuất được ghi vào Nhật ký truy cập.")
        note.setObjectName("Faint")
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(card(form, note, self.btn, title="XUẤT BÁO CÁO"))
        lay.addStretch(1)
        self.reload()

    def reload(self) -> None:
        self.scope.clear()
        self.scope.addItem("Toàn công ty", ("all", None))
        for d in self.store.departments():
            self.scope.addItem(f"Phòng: {d['name']}", ("dept", int(d["id"])))
        for u in self.store.users(role="employee"):
            self.scope.addItem(f"Nhân viên: {u['full_name']}", ("user", int(u["id"])))

    def export(self) -> None:
        t0, t1 = self.range.range()
        kind = self.kind.currentData()
        sc, sid = self.scope.currentData() or ("all", None)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        name = f"baocao_taptrung_{kind}_{_dt.date.today():%Y%m%d}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Lưu báo cáo", str(LOG_DIR / name),
                                              "CSV (*.csv)")
        if not path:
            return
        uid = sid if sc == "user" else None
        did = sid if sc == "dept" else None
        n = 0
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if kind == "minute":
                rows = self.store.export_rows(t0, t1, user_id=uid, dept_id=did)
                cols = ["thoi_diem", "username", "full_name", "department", "status", "focus",
                        "attention", "alertness", "presence", "fatigue", "drowsy_class",
                        "drowsy_p", "present_s", "covered_s", "yawns", "microsleeps",
                        "distracted", "alerts", "spoof_s"]
                w.writerow(cols)
                for r in rows:
                    w.writerow([r[c] for c in cols])
                n = len(rows)
            else:
                users = self.store.summary_by_user(t0, t1, dept_id=did, user_id=uid)
                head = ["nhan_vien", "username", "phong_ban", "phut_lam_viec", "phut_nghi",
                        "diem_tap_trung_tb", "chu_y_tb", "tinh_tao_tb", "hien_dien",
                        "met_moi_tb", "canh_bao", "vi_ngu", "ngap", "nhin_ra_ngoai"]
                w.writerow(head if kind == "user" else ["ngay"] + head)
                for u in users:
                    if kind == "user":
                        recs = [(None, u)]
                    else:
                        recs = [(d["day"], d) for d in
                                self.store.daily(t0, t1, user_id=int(u["user_id"]))]
                    for day, r in recs:
                        line = [u["full_name"], u["username"], u["department"] or "",
                                r["work_min"], r["break_min"], _r(r["focus_avg"]),
                                _r(r["attention_avg"], 3), _r(r["alertness_avg"], 3),
                                _r(r["presence_pct"], 3), _r(r["fatigue_avg"], 3), r["alerts"],
                                r["microsleeps"], r["yawns"], r["distracted"]]
                        if kind == "user":
                            w.writerow(line)
                        else:
                            w.writerow([day] + line)
                        n += 1
        self.store.audit(self.actor, "xuất báo cáo", None,
                         f"{self.kind.currentText()} · {self.scope.currentText()} · "
                         f"{self.range.label()} · {n} dòng")
        QMessageBox.information(self, "Đã xuất", f"Đã lưu {n} dòng vào:\n{path}")


def _r(v, nd: int = 1):
    return "" if v is None else round(float(v), nd)


# =========================================================================== trang 6
class UserDialog(QDialog):
    def __init__(self, store: Store, user=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sửa tài khoản" if user is not None else "Thêm tài khoản")
        self.setStyleSheet(QSS)
        self.user = user
        self.username = QLineEdit(user["username"] if user is not None else "")
        self.full_name = QLineEdit(user["full_name"] if user is not None else "")
        self.role = QComboBox()
        self.role.addItem("Nhân viên", "employee")
        self.role.addItem("Quản trị viên", "admin")
        self.dept = dept_combo(store, with_all=False)
        self.dept.insertItem(0, "(không thuộc phòng nào)", None)
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText("để trống = tự sinh mật khẩu tạm")
        form = QFormLayout()
        form.addRow("Tên đăng nhập", self.username)
        form.addRow("Họ tên", self.full_name)
        form.addRow("Vai trò", self.role)
        form.addRow("Phòng ban", self.dept)
        if user is None:
            form.addRow("Mật khẩu ban đầu", self.password)
            note = QLabel("Nhân viên sẽ phải đổi mật khẩu và đọc thông báo dữ liệu ở lần đăng "
                          "nhập đầu tiên.")
            note.setObjectName("Faint")
            note.setWordWrap(True)
            form.addRow(note)
        else:
            self.username.setEnabled(False)
            self.role.setCurrentIndex(max(0, self.role.findData(user["role"])))
            self.dept.setCurrentIndex(max(0, self.dept.findData(user["department_id"])))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)


class AccountsPage(QWidget):
    changed = Signal()

    def __init__(self, store: Store, auth: Auth, actor, parent=None):
        super().__init__(parent)
        self.store = store
        self.auth = auth
        self.actor = actor
        self.table = make_table(["Tên đăng nhập", "Họ tên", "Vai trò", "Phòng ban", "Trạng thái",
                                 "Đồng ý thông báo", "Đăng nhập gần nhất"], 1)
        self.table.setMinimumHeight(260)
        btns = QHBoxLayout()
        for text, fn, obj in (("＋ Thêm", self.add, "PrimaryButton"),
                              ("✎ Sửa", self.edit, "GhostButton"),
                              ("⏻ Khoá / mở khoá", self.toggle_active, "GhostButton"),
                              ("🔑 Đặt lại mật khẩu", self.reset_pw, "GhostButton"),
                              ("🗑 Xoá tài khoản & dữ liệu", self.delete, "DangerButton")):
            b = QPushButton(text)
            b.setObjectName(obj)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)

        # --- phòng ban ---
        self.depts = make_table(["Phòng ban", "Số nhân viên"], 0)
        self.depts.setMinimumHeight(150)
        dbtn = QHBoxLayout()
        for text, fn in (("＋ Thêm phòng", self.add_dept), ("✎ Đổi tên", self.rename_dept),
                         ("🗑 Xoá phòng", self.del_dept)):
            b = QPushButton(text)
            b.setObjectName("GhostButton")
            b.clicked.connect(fn)
            dbtn.addWidget(b)
        dbtn.addStretch(1)

        # --- cấu hình ---
        self.retention = QSpinBox()
        self.retention.setRange(7, 730)
        self.retention.setSuffix(" ngày")
        self.idle = QSpinBox()
        self.idle.setRange(5, 240)
        self.idle.setSuffix(" phút")
        self.demo_live = QCheckBox("Dữ liệu mẫu chạy trực tiếp khi trang quản trị mở")
        save = QPushButton("Lưu cấu hình")
        save.setObjectName("PrimaryButton")
        save.clicked.connect(self.save_settings)
        form = QFormLayout()
        form.addRow("Giữ dữ liệu trong", self.retention)
        form.addRow("Tự đăng xuất khi không thao tác", self.idle)
        form.addRow(self.demo_live)
        form.addRow(save)

        demo = QHBoxLayout()
        for text, fn in (("Tạo lại dữ liệu mẫu (30 người × 2 tháng)", self.seed_demo),
                         ("Xoá toàn bộ dữ liệu mẫu", self.delete_demo),
                         ("Xoá ngay dữ liệu quá hạn", self.purge)):
            b = QPushButton(text)
            b.setObjectName("GhostButton")
            b.clicked.connect(fn)
            demo.addWidget(b)
        demo.addStretch(1)
        self.db_info = QLabel("")
        self.db_info.setObjectName("Faint")
        self.db_info.setWordWrap(True)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addWidget(card(self.table, btns, title="TÀI KHOẢN"))
        row = QHBoxLayout()
        row.addWidget(card(self.depts, dbtn, title="PHÒNG BAN"), 2)
        row.addWidget(card(form, title="CẤU HÌNH"), 3)
        lay.addLayout(row)
        lay.addWidget(card(demo, self.db_info, title="DỮ LIỆU"))
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        rows, ids = [], []
        for u in self.store.users():
            st = "Hoạt động" if u["active"] else "Đã khoá"
            if u["locked_until"] and u["locked_until"] > time.time():
                st = "Tạm khoá (sai mật khẩu)"
            rows.append([
                SortItem(u["username"]),
                SortItem(u["full_name"]),
                SortItem("Quản trị viên" if u["role"] == "admin" else "Nhân viên",
                         color=PALETTE["accent"] if u["role"] == "admin" else None),
                SortItem(u["department"] or "—"),
                SortItem(st, color=None if u["active"] else PALETTE["danger"]),
                SortItem(_dt.datetime.fromtimestamp(u["consent_at"]).strftime("%d/%m/%Y %H:%M")
                         if u["consent_at"] else ("—" if u["role"] == "admin" else "chưa"),
                         u["consent_at"] or 0),
                SortItem(_dt.datetime.fromtimestamp(u["last_login"]).strftime("%d/%m/%Y %H:%M")
                         if u["last_login"] else "—", u["last_login"] or 0)])
            ids.append(int(u["id"]))
        fill_table(self.table, rows, ids)
        fill_table(self.depts, [[SortItem(d["name"]), SortItem(str(d["n_users"]), d["n_users"],
                                                                 align_right=True)]
                                for d in self.store.departments()],
                   [int(d["id"]) for d in self.store.departments()])
        self.retention.setValue(self.store.setting_int("retention_days"))
        self.idle.setValue(self.store.setting_int("idle_lock_min"))
        self.demo_live.setChecked(self.store.setting("demo_live") == "1")
        self.db_info.setText(f"Tệp CSDL: {self.store.path}  ·  chỉ lưu số tổng hợp mỗi phút, "
                             "không lưu hình ảnh.")

    def _selected(self, table=None) -> Optional[int]:
        t = table or self.table
        r = t.currentRow()
        if r < 0 or t.item(r, 0) is None:
            QMessageBox.information(self, "Chọn một dòng", "Hãy chọn một dòng trong bảng trước.")
            return None
        return int(t.item(r, 0).data(Qt.ItemDataRole.UserRole))

    def _done(self, msg: str = "") -> None:
        self.refresh()
        self.changed.emit()
        if msg:
            QMessageBox.information(self, "Xong", msg)

    def add(self) -> None:
        dlg = UserDialog(self.store, None, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        pw = dlg.password.text()
        shown = ""
        if not pw:
            from ...data.auth import temp_password
            pw = temp_password()
            shown = pw
        try:
            uid = self.auth.create_user(dlg.username.text(), dlg.full_name.text(),
                                        dlg.role.currentData(), pw, dlg.dept.currentData(),
                                        must_change=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Không tạo được", str(exc))
            return
        self.store.audit(self.actor, "tạo tài khoản", self.store.user(uid),
                         dlg.role.currentText())
        self._done(f"Đã tạo tài khoản “{dlg.username.text()}”."
                   + (f"\n\nMật khẩu tạm (chỉ hiện MỘT lần, hãy ghi lại):\n    {shown}"
                      if shown else ""))

    def edit(self) -> None:
        uid = self._selected()
        if uid is None:
            return
        u = self.store.user(uid)
        dlg = UserDialog(self.store, u, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        role = dlg.role.currentData()
        if u["role"] == "admin" and role != "admin" and self.store.count_admins() <= 1:
            QMessageBox.warning(self, "Không đổi được", "Phải còn ít nhất một quản trị viên.")
            return
        self.store.update_user(uid, full_name=dlg.full_name.text().strip() or u["full_name"],
                               role=role, department_id=dlg.dept.currentData())
        self.store.audit(self.actor, "sửa tài khoản", self.store.user(uid))
        self._done()

    def toggle_active(self) -> None:
        uid = self._selected()
        if uid is None:
            return
        u = self.store.user(uid)
        if uid == int(self.actor["id"]):
            QMessageBox.warning(self, "Không được", "Không thể tự khoá tài khoản đang đăng nhập.")
            return
        if u["active"] and u["role"] == "admin" and self.store.count_admins() <= 1:
            QMessageBox.warning(self, "Không được", "Phải còn ít nhất một quản trị viên.")
            return
        self.store.update_user(uid, active=0 if u["active"] else 1)
        self.store.audit(self.actor, "khoá tài khoản" if u["active"] else "mở khoá tài khoản", u)
        self._done()

    def reset_pw(self) -> None:
        uid = self._selected()
        if uid is None:
            return
        u = self.store.user(uid)
        if QMessageBox.question(self, "Đặt lại mật khẩu",
                                f"Đặt lại mật khẩu cho “{u['username']}”?") \
                != QMessageBox.StandardButton.Yes:
            return
        tmp = self.auth.reset_password(uid)
        self.store.audit(self.actor, "đặt lại mật khẩu", u)
        self._done(f"Mật khẩu tạm của “{u['username']}” (chỉ hiện MỘT lần):\n\n    {tmp}\n\n"
                   "Người dùng phải đổi mật khẩu ở lần đăng nhập tiếp theo.")

    def delete(self) -> None:
        uid = self._selected()
        if uid is None:
            return
        u = self.store.user(uid)
        if uid == int(self.actor["id"]):
            QMessageBox.warning(self, "Không được", "Không thể xoá tài khoản đang đăng nhập.")
            return
        if u["role"] == "admin" and self.store.count_admins() <= 1:
            QMessageBox.warning(self, "Không được", "Phải còn ít nhất một quản trị viên.")
            return
        if QMessageBox.warning(
                self, "Xoá vĩnh viễn",
                f"Xoá tài khoản “{u['username']}” ({u['full_name']}) cùng TOÀN BỘ số liệu của "
                "người này?\n\nKhông thể hoàn tác.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel) \
                != QMessageBox.StandardButton.Yes:
            return
        self.store.audit(self.actor, "xoá tài khoản và dữ liệu", u)
        self.store.delete_user(uid)
        self._done()

    def add_dept(self) -> None:
        name, ok = QInputDialog.getText(self, "Thêm phòng ban", "Tên phòng ban:")
        if ok and name.strip():
            self.store.add_department(name)
            self.store.audit(self.actor, "thêm phòng ban", None, name.strip())
            self._done()

    def rename_dept(self) -> None:
        did = self._selected(self.depts)
        if did is None:
            return
        name, ok = QInputDialog.getText(self, "Đổi tên phòng ban", "Tên mới:")
        if ok and name.strip():
            self.store.rename_department(did, name)
            self.store.audit(self.actor, "đổi tên phòng ban", None, name.strip())
            self._done()

    def del_dept(self) -> None:
        did = self._selected(self.depts)
        if did is None:
            return
        if QMessageBox.question(self, "Xoá phòng ban",
                                "Xoá phòng này? Nhân viên trong phòng chuyển thành "
                                "“chưa gán”, số liệu giữ nguyên.") \
                == QMessageBox.StandardButton.Yes:
            self.store.delete_department(did)
            self.store.audit(self.actor, "xoá phòng ban", None, str(did))
            self._done()

    def save_settings(self) -> None:
        self.store.set_setting("retention_days", self.retention.value())
        self.store.set_setting("idle_lock_min", self.idle.value())
        self.store.set_setting("demo_live", "1" if self.demo_live.isChecked() else "0")
        self.store.audit(self.actor, "đổi cấu hình", None,
                         f"giữ {self.retention.value()} ngày · tự khoá {self.idle.value()} phút")
        self._done("Đã lưu cấu hình.")

    def seed_demo(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = demo_seed.seed(self.store)
        finally:
            QApplication.restoreOverrideCursor()
        self.store.audit(self.actor, "tạo lại dữ liệu mẫu", None,
                         f"{res['users']} người · {res['minutes']} phút")
        self._done(f"Đã tạo dữ liệu mẫu: {res['users']} nhân viên, {res['minutes']:,} phút."
                   f"\nMật khẩu các tài khoản mẫu (nv01…nv{len(demo_seed.PEOPLE):02d}): "
                   f"{demo_seed.DEMO_PASSWORD}")

    def delete_demo(self) -> None:
        if QMessageBox.question(self, "Xoá dữ liệu mẫu",
                                "Xoá các tài khoản mẫu (nv01…) cùng toàn bộ số liệu của họ?\n"
                                "Dữ liệu của nhân viên thật giữ nguyên.") \
                == QMessageBox.StandardButton.Yes:
            self.store.delete_demo()
            self.store.audit(self.actor, "xoá dữ liệu mẫu")
            self._done()

    def purge(self) -> None:
        n = self.store.purge_old()
        self.store.audit(self.actor, "xoá dữ liệu quá hạn", None, f"{n} phút")
        self._done(f"Đã xoá {n:,} phút dữ liệu cũ hơn {self.retention.value()} ngày.")


def _short(name: str, limit: int = 12) -> str:
    """Nhãn trục ngắn cho tên phòng dài: 'Chăm sóc khách hàng' -> 'CSKH',
    'Hành chính – Nhân sự' -> 'HCNS' (tên đầy đủ vẫn ở bảng bên cạnh)."""
    if len(name) <= limit:
        return name
    return "".join(w[0].upper() for w in name.replace("–", " ").split() if w[0].isalpha())


# =========================================================================== trang 7
class AuditPage(QWidget):
    def __init__(self, store: Store, parent=None):
        super().__init__(parent)
        self.store = store
        self.table = make_table(["Thời điểm", "Người thực hiện", "Hành động", "Đối tượng",
                                 "Chi tiết"], 4)
        note = QLabel("Ghi lại mọi lần quản trị viên đăng nhập, xem chi tiết, xuất dữ liệu, sửa "
                      "tài khoản và cấu hình. Giữ 365 ngày.")
        note.setObjectName("Faint")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(card(self.table, note, title="NHẬT KÝ TRUY CẬP"), 1)

    def refresh(self) -> None:
        fill_table(self.table, [[
            SortItem(_dt.datetime.fromtimestamp(r["ts"]).strftime("%d/%m/%Y %H:%M:%S"), r["ts"]),
            SortItem(r["actor"] or ""), SortItem(r["action"]), SortItem(r["target"] or ""),
            SortItem(r["detail"] or "")] for r in self.store.audit_rows()])
        self.table.sortItems(0, Qt.SortOrder.DescendingOrder)


# =========================================================================== cửa sổ
class _IdleFilter(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.last = time.time()

    def eventFilter(self, obj, ev) -> bool:
        if ev.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress,
                         QEvent.Type.Wheel, QEvent.Type.MouseMove):
            self.last = time.time()
        return False


class AdminWindow(QMainWindow):
    logout_requested = Signal(str)          # lý do (để màn hình đăng nhập hiển thị)

    PAGES = ["Tổng quan hôm nay", "Nhân viên", "Chi tiết nhân viên", "Phòng ban",
             "Báo cáo", "Tài khoản & cấu hình", "Nhật ký truy cập"]

    def __init__(self, store: Store, auth: Auth, user, parent=None):
        super().__init__(parent)
        self.store = store
        self.auth = auth
        self.user = user
        self._closing_reason = ""
        self.setWindowTitle(f"ViBED-Net · Quản trị — {user['full_name']}")
        self.setStyleSheet(QSS)
        self.resize(1440, 900)
        self._fit()

        # ---- thanh tiêu đề ----
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        title = QLabel("ViBED-Net · Quản lý mức độ tập trung")
        title.setObjectName("AppTitle")
        sub = QLabel("Trang quản trị nhân sự · dữ liệu tổng hợp mỗi phút, không lưu hình ảnh")
        sub.setObjectName("AppSubtitle")
        tb = QVBoxLayout()
        tb.setSpacing(1)
        tb.addWidget(title)
        tb.addWidget(sub)
        who = QLabel(f"👤 {user['full_name']} · quản trị viên")
        who.setObjectName("Muted")
        pw = QPushButton("🔑  Đổi mật khẩu")
        pw.setObjectName("GhostButton")
        pw.clicked.connect(self._change_pw)
        out = QPushButton("⎋  Đăng xuất")
        out.setObjectName("GhostButton")
        out.clicked.connect(lambda: self._logout(""))
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(16, 8, 16, 8)
        hl.addLayout(tb)
        hl.addStretch(1)
        for w in (who, pw, out):
            hl.addWidget(w)

        # ---- điều hướng + trang ----
        self.nav = QListWidget()
        self.nav.setFixedWidth(210)
        self.nav.addItems(self.PAGES)
        self.stack = QStackedWidget()
        self.p_over = OverviewPage(store)
        self.p_emp = EmployeesPage(store)
        self.p_detail = EmployeeDetail(store, actor=user)
        self.p_dept = DepartmentsPage(store)
        self.p_rep = ReportsPage(store, user)
        self.p_acc = AccountsPage(store, auth, user)
        self.p_audit = AuditPage(store)
        for p in (self.p_over, self.p_emp, self.p_detail, self.p_dept, self.p_rep, self.p_acc,
                  self.p_audit):
            self.stack.addWidget(p)
        self.p_over.open_user.connect(self.open_user)
        self.p_emp.open_user.connect(self.open_user)
        self.p_acc.changed.connect(self._data_changed)
        self.nav.currentRowChanged.connect(self._go)

        body = QWidget()
        bl = QHBoxLayout(body)
        bl.setContentsMargins(10, 10, 10, 10)
        bl.setSpacing(10)
        bl.addWidget(self.nav)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(NoteBanner())
        right.addWidget(self.stack, 1)
        bl.addLayout(right, 1)

        central = QWidget()
        central.setObjectName("CentralWidget")
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(bar)
        cl.addWidget(body, 1)
        self.setCentralWidget(central)
        self.status = QLabel("")
        self.status.setObjectName("Faint")
        self.statusBar().addWidget(self.status, 1)

        # ---- mô phỏng trực tiếp + làm mới + tự khoá ----
        self.demo_live = demo_seed.DemoLive(store)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(10_000)
        self._idle = _IdleFilter(self)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self._idle)

        self.store.audit(user, "đăng nhập trang quản trị")
        self._data_changed()
        self.nav.setCurrentRow(0)
        QTimer.singleShot(50, self._tick)

    def _fit(self) -> None:
        try:
            from PySide6.QtGui import QGuiApplication
            g = QGuiApplication.primaryScreen().availableGeometry()
            self.resize(min(self.width(), int(g.width() * 0.96)),
                        min(self.height(), int(g.height() * 0.96)))
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _go(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self._refresh_current()

    def _refresh_current(self) -> None:
        w = self.stack.currentWidget()
        try:
            if w is self.p_detail:
                if self.p_detail._uid is None:
                    self.p_detail.reload_users()
                self.p_detail.refresh()
            elif hasattr(w, "refresh"):
                w.refresh()
        except Exception as exc:
            self.status.setText(f"⚠ Lỗi khi tải dữ liệu: {exc}")

    def _data_changed(self) -> None:
        self.p_emp.reload()
        self.p_rep.reload()
        self.p_detail.reload_users()

    def open_user(self, user_id: int) -> None:
        self.nav.blockSignals(True)
        self.nav.setCurrentRow(2)
        self.nav.blockSignals(False)
        self.stack.setCurrentWidget(self.p_detail)
        self.p_detail.show_user(user_id)

    def _tick(self) -> None:
        if self.store.setting("demo_live") == "1" and self.store.has_demo():
            try:
                self.demo_live.tick()
            except Exception as exc:
                self.status.setText(f"⚠ Dữ liệu mẫu trực tiếp lỗi: {exc}")
        if self.stack.currentWidget() is self.p_over:
            self._refresh_current()
        idle_min = max(1, self.store.setting_int("idle_lock_min"))
        if time.time() - self._idle.last > idle_min * 60:
            self._logout(f"Đã tự đăng xuất sau {idle_min} phút không thao tác.")

    def _change_pw(self) -> None:
        ChangePasswordDialog(self.auth, self.user, forced=False, parent=self).exec()

    def _logout(self, reason: str) -> None:
        self._closing_reason = reason or "logout"
        self.close()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        try:
            self.demo_live.stop()
        except Exception:
            pass
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self._idle)
        try:
            self.store.audit(self.user, "đăng xuất trang quản trị", None,
                             "" if self._closing_reason in ("", "logout") else self._closing_reason)
        except Exception:
            pass
        super().closeEvent(event)
        if self._closing_reason:
            self.logout_requested.emit("" if self._closing_reason == "logout"
                                       else self._closing_reason)
