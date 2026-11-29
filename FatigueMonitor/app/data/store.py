# -*- coding: utf-8 -*-
"""
store.py — Lưu trữ số liệu tập trung / mệt mỏi bằng SQLite (thư viện chuẩn, không cài thêm).
==========================================================================================
Một tệp CSDL duy nhất: `FatigueMonitor/data/fatigue_monitor.db`.

NGUYÊN TẮC DỮ LIỆU (xem README — mục Quyền riêng tư):
  • KHÔNG lưu hình ảnh / video / toạ độ khuôn mặt. Chỉ lưu SỐ TỔNG HỢP mỗi phút.
  • Dữ liệu cũ hơn `retention_days` (mặc định 90) bị xoá tự động khi mở app.
  • Mọi lần quản trị viên xem / xuất dữ liệu của người khác đều ghi vào `audit_log`.

HAI TIẾN TRÌNH CÙNG LÚC: có thể mở app 2 lần trên cùng máy (một cửa sổ nhân viên đang giám
sát, một cửa sổ quản trị) — chế độ WAL + busy_timeout cho phép đọc/ghi đồng thời.

BẢNG
  departments  (id, name)
  users        tài khoản; vai trò 'admin' | 'employee'; mật khẩu chỉ lưu băm PBKDF2
  sessions     phiên giám sát (đăng nhập -> đăng xuất) + nhịp "còn sống" cho trạng thái trực tiếp
  minute_stats MỘT dòng / người / phút: điểm tập trung, mệt mỏi, hiện diện, đếm sự kiện
  events       cảnh báo mệt mỏi, vi ngủ, khuôn mặt không hợp lệ…
  audit_log    nhật ký truy cập của quản trị viên
  settings     cấu hình chung (khoá -> giá trị chuỗi)
"""
from __future__ import annotations

import datetime as _dt
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

SCHEMA_VERSION = 1

STATUS_WORK = "work"        # có mặt, đang làm việc
STATUS_ABSENT = "absent"    # trong phiên nhưng không thấy người thật trước camera
STATUS_BREAK = "break"      # nhân viên bấm "Nghỉ giải lao"
STATUS_LABELS = {STATUS_WORK: "Đang làm", STATUS_ABSENT: "Vắng mặt",
                 STATUS_BREAK: "Nghỉ giải lao"}

ONLINE_TIMEOUT_S = 90.0     # quá thời gian này không có nhịp -> coi là offline

DEFAULT_SETTINGS = {
    "retention_days": "90",
    "work_start": "08:00",
    "work_end": "17:30",
    "idle_lock_min": "30",
    "demo_live": "1",           # mô phỏng trực tiếp cho nhân viên MẪU khi trang quản trị mở
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin','employee')),
    department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    pw_hash TEXT NOT NULL, pw_salt TEXT NOT NULL, pw_iter INTEGER NOT NULL,
    must_change_pw INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    consent_at REAL,
    created_at REAL NOT NULL,
    last_login REAL,
    failed_count INTEGER NOT NULL DEFAULT 0,
    locked_until REAL,
    is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    started_at REAL NOT NULL,
    ended_at REAL,
    last_seen REAL,
    live_status TEXT,
    live_focus REAL,
    live_fatigue REAL,
    source TEXT, host TEXT, end_reason TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id, started_at);
CREATE TABLE IF NOT EXISTS minute_stats (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    ts INTEGER NOT NULL,                 -- đầu phút, giây epoch
    session_id INTEGER,
    status TEXT NOT NULL,
    covered_s REAL NOT NULL DEFAULT 0,   -- số giây có dữ liệu trong phút
    present_s REAL NOT NULL DEFAULT 0,   -- số giây thấy người thật
    focus REAL, attention REAL, alertness REAL, presence REAL,
    fatigue REAL,
    drowsy_class INTEGER, drowsy_p REAL,
    yawns INTEGER NOT NULL DEFAULT 0,
    microsleeps INTEGER NOT NULL DEFAULT 0,
    distracted INTEGER NOT NULL DEFAULT 0,
    alerts INTEGER NOT NULL DEFAULT 0,
    spoof_s REAL NOT NULL DEFAULT 0,
    is_demo INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, ts)
);
CREATE INDEX IF NOT EXISTS ix_minute_ts ON minute_stats(ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id INTEGER,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_events_user ON events(user_id, ts);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    actor_id INTEGER,
    actor TEXT,
    action TEXT NOT NULL,
    target_user_id INTEGER,
    target TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


def day_start(ts: float) -> float:
    d = _dt.datetime.fromtimestamp(ts)
    return _dt.datetime(d.year, d.month, d.day).timestamp()


def date_to_ts(d: _dt.date) -> float:
    return _dt.datetime(d.year, d.month, d.day).timestamp()


class Store:
    """Một kết nối, khoá dùng chung — gọi được từ luồng giao diện và luồng nền."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), timeout=10.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=10000")
            self.conn.executescript(_SCHEMA)
            self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('schema', ?)",
                              (str(SCHEMA_VERSION),))
            for k, v in DEFAULT_SETTINGS.items():
                self.conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)",
                                  (k, v))
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ tiện ích
    def _q(self, sql: str, args: Sequence = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(args)).fetchall()

    def _one(self, sql: str, args: Sequence = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(args)).fetchone()

    def _exec(self, sql: str, args: Sequence = ()) -> int:
        with self._lock:
            cur = self.conn.execute(sql, tuple(args))
            self.conn.commit()
            return cur.lastrowid

    # ------------------------------------------------------------------ cấu hình
    def setting(self, key: str, default: str = "") -> str:
        r = self._one("SELECT value FROM settings WHERE key=?", (key,))
        return r["value"] if r else DEFAULT_SETTINGS.get(key, default)

    def setting_int(self, key: str) -> int:
        try:
            return int(float(self.setting(key)))
        except ValueError:
            return int(DEFAULT_SETTINGS.get(key, "0"))

    def set_setting(self, key: str, value) -> None:
        self._exec("INSERT INTO settings(key, value) VALUES(?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    # ------------------------------------------------------------------ phòng ban
    def departments(self) -> List[sqlite3.Row]:
        return self._q("SELECT d.id, d.name, COUNT(u.id) AS n_users FROM departments d "
                       "LEFT JOIN users u ON u.department_id=d.id AND u.role='employee' "
                       "GROUP BY d.id ORDER BY d.name")

    def add_department(self, name: str) -> int:
        name = name.strip()
        r = self._one("SELECT id FROM departments WHERE name=?", (name,))
        if r:
            return int(r["id"])
        return self._exec("INSERT INTO departments(name) VALUES(?)", (name,))

    def rename_department(self, dept_id: int, name: str) -> None:
        self._exec("UPDATE departments SET name=? WHERE id=?", (name.strip(), dept_id))

    def delete_department(self, dept_id: int) -> None:
        self._exec("DELETE FROM departments WHERE id=?", (dept_id,))

    # ------------------------------------------------------------------ người dùng
    _USER_SELECT = ("SELECT u.*, d.name AS department FROM users u "
                    "LEFT JOIN departments d ON d.id=u.department_id ")

    def users(self, role: Optional[str] = None, include_inactive: bool = True,
              dept_id: Optional[int] = None) -> List[sqlite3.Row]:
        cond, args = [], []
        if role:
            cond.append("u.role=?")
            args.append(role)
        if not include_inactive:
            cond.append("u.active=1")
        if dept_id:
            cond.append("u.department_id=?")
            args.append(dept_id)
        where = ("WHERE " + " AND ".join(cond)) if cond else ""
        return self._q(self._USER_SELECT + where + " ORDER BY u.role, u.full_name", args)

    def user(self, user_id: int) -> Optional[sqlite3.Row]:
        return self._one(self._USER_SELECT + "WHERE u.id=?", (user_id,))

    def user_by_name(self, username: str) -> Optional[sqlite3.Row]:
        return self._one(self._USER_SELECT + "WHERE u.username=?", (username.strip(),))

    def count_admins(self, active_only: bool = True) -> int:
        r = self._one("SELECT COUNT(*) AS n FROM users WHERE role='admin'"
                      + (" AND active=1" if active_only else ""))
        return int(r["n"])

    def create_user(self, username: str, full_name: str, role: str, pw: tuple,
                    department_id: Optional[int] = None, must_change_pw: bool = False,
                    consent_at: Optional[float] = None, is_demo: bool = False) -> int:
        h, salt, it = pw
        return self._exec(
            "INSERT INTO users(username, full_name, role, department_id, pw_hash, pw_salt, "
            "pw_iter, must_change_pw, consent_at, created_at, is_demo) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (username.strip(), full_name.strip(), role, department_id, h, salt, it,
             int(must_change_pw), consent_at, time.time(), int(is_demo)))

    def update_user(self, user_id: int, **fields) -> None:
        allowed = {"full_name", "role", "department_id", "active", "must_change_pw",
                   "consent_at", "last_login", "failed_count", "locked_until", "username"}
        cols = [k for k in fields if k in allowed]
        if not cols:
            return
        self._exec(f"UPDATE users SET {', '.join(c + '=?' for c in cols)} WHERE id=?",
                   [fields[c] for c in cols] + [user_id])

    def set_password(self, user_id: int, pw: tuple, must_change: bool) -> None:
        h, salt, it = pw
        self._exec("UPDATE users SET pw_hash=?, pw_salt=?, pw_iter=?, must_change_pw=?, "
                   "failed_count=0, locked_until=NULL WHERE id=?",
                   (h, salt, it, int(must_change), user_id))

    # ------------------------------------------------------------------ phiên
    def close_stale_sessions(self, user_id: Optional[int] = None) -> None:
        """Phiên chưa đóng mà mất nhịp > ONLINE_TIMEOUT_S (app bị tắt đột ngột) -> đóng lại."""
        now = time.time()
        sql = ("UPDATE sessions SET ended_at=COALESCE(last_seen, started_at), "
               "end_reason='mất kết nối' WHERE ended_at IS NULL "
               "AND COALESCE(last_seen, started_at) < ?")
        args: list = [now - ONLINE_TIMEOUT_S]
        if user_id is not None:
            sql += " AND user_id=?"
            args.append(user_id)
        self._exec(sql, args)

    def start_session(self, user_id: int, source: str = "", host: str = "",
                      is_demo: bool = False, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        return self._exec("INSERT INTO sessions(user_id, started_at, last_seen, live_status, "
                          "source, host, is_demo) VALUES(?,?,?,?,?,?,?)",
                          (user_id, now, now, STATUS_WORK, source, host, int(is_demo)))

    def heartbeat(self, session_id: int, status: str, focus: Optional[float],
                  fatigue: Optional[float], now: Optional[float] = None) -> None:
        self._exec("UPDATE sessions SET last_seen=?, live_status=?, live_focus=?, "
                   "live_fatigue=? WHERE id=?",
                   (time.time() if now is None else now, status, focus, fatigue, session_id))

    def end_session(self, session_id: int, reason: str = "đăng xuất",
                    now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self._exec("UPDATE sessions SET ended_at=?, last_seen=?, end_reason=? "
                   "WHERE id=? AND ended_at IS NULL", (now, now, reason, session_id))

    def sessions(self, user_id: int, t0: float, t1: float) -> List[sqlite3.Row]:
        return self._q("SELECT * FROM sessions WHERE user_id=? AND started_at<? "
                       "AND COALESCE(ended_at, last_seen, started_at)>=? "
                       "ORDER BY started_at DESC", (user_id, t1, t0))

    # ------------------------------------------------------------------ số liệu
    _MIN_COLS = ("user_id", "ts", "session_id", "status", "covered_s", "present_s", "focus",
                 "attention", "alertness", "presence", "fatigue", "drowsy_class", "drowsy_p",
                 "yawns", "microsleeps", "distracted", "alerts", "spoof_s", "is_demo")

    def add_minutes(self, rows: Iterable[dict]) -> int:
        data = [tuple(r.get(c, 0 if c in ("yawns", "microsleeps", "distracted", "alerts",
                                           "spoof_s", "is_demo", "covered_s", "present_s")
                            else None) for c in self._MIN_COLS) for r in rows]
        if not data:
            return 0
        q = (f"INSERT OR REPLACE INTO minute_stats({', '.join(self._MIN_COLS)}) "
             f"VALUES({', '.join('?' * len(self._MIN_COLS))})")
        with self._lock:
            self.conn.executemany(q, data)
            self.conn.commit()
        return len(data)

    def add_events(self, rows: Iterable[dict]) -> None:
        data = [(r["user_id"], r.get("session_id"), r["ts"], r["kind"], r.get("detail", ""),
                 int(r.get("is_demo", 0))) for r in rows]
        if data:
            with self._lock:
                self.conn.executemany("INSERT INTO events(user_id, session_id, ts, kind, detail, "
                                      "is_demo) VALUES(?,?,?,?,?,?)", data)
                self.conn.commit()

    def events(self, user_id: int, t0: float, t1: float, limit: int = 500) -> List[sqlite3.Row]:
        return self._q("SELECT * FROM events WHERE user_id=? AND ts>=? AND ts<? "
                       "ORDER BY ts DESC LIMIT ?", (user_id, t0, t1, limit))

    # Một nơi duy nhất định nghĩa các chỉ số tổng hợp — dùng chung cho mọi bảng/biểu đồ.
    #   focus_avg   : TB điểm tập trung các phút KHÔNG nghỉ giải lao
    #   presence_pct: giây thấy người thật / giây có dữ liệu (không tính lúc nghỉ)
    _AGG = (
        "COUNT(CASE WHEN m.status!='break' THEN 1 END) AS work_min, "
        "COUNT(CASE WHEN m.status='break' THEN 1 END) AS break_min, "
        "AVG(CASE WHEN m.status!='break' THEN m.focus END) AS focus_avg, "
        "AVG(CASE WHEN m.status!='break' THEN m.attention END) AS attention_avg, "
        "AVG(CASE WHEN m.status!='break' THEN m.alertness END) AS alertness_avg, "
        "SUM(CASE WHEN m.status!='break' THEN m.present_s ELSE 0 END) * 1.0 / "
        "  NULLIF(SUM(CASE WHEN m.status!='break' THEN m.covered_s ELSE 0 END), 0) AS presence_pct, "
        "AVG(CASE WHEN m.status!='break' THEN m.fatigue END) AS fatigue_avg, "
        "SUM(m.alerts) AS alerts, SUM(m.microsleeps) AS microsleeps, SUM(m.yawns) AS yawns, "
        "SUM(m.distracted) AS distracted, SUM(m.spoof_s) AS spoof_s, "
        "AVG(CASE WHEN m.status!='break' THEN m.drowsy_p END) AS drowsy_avg "
    )

    def summary_by_user(self, t0: float, t1: float, dept_id: Optional[int] = None,
                        user_id: Optional[int] = None) -> List[sqlite3.Row]:
        cond, args = ["u.role='employee'"], [t0, t1]
        if dept_id:
            cond.append("u.department_id=?")
            args.append(dept_id)
        if user_id:
            cond.append("u.id=?")
            args.append(user_id)
        return self._q(
            "SELECT u.id AS user_id, u.full_name, u.username, u.active, u.is_demo, "
            "d.name AS department, " + self._AGG +
            "FROM users u LEFT JOIN departments d ON d.id=u.department_id "
            "LEFT JOIN minute_stats m ON m.user_id=u.id AND m.ts>=? AND m.ts<? "
            "WHERE " + " AND ".join(cond) + " GROUP BY u.id ORDER BY u.full_name", args)

    def summary_by_department(self, t0: float, t1: float) -> List[sqlite3.Row]:
        return self._q(
            "SELECT COALESCE(d.name, '(chưa gán)') AS department, d.id AS dept_id, "
            "COUNT(DISTINCT u.id) AS n_users, " + self._AGG +
            "FROM users u LEFT JOIN departments d ON d.id=u.department_id "
            "LEFT JOIN minute_stats m ON m.user_id=u.id AND m.ts>=? AND m.ts<? "
            "WHERE u.role='employee' GROUP BY d.id ORDER BY department", (t0, t1))

    def daily(self, t0: float, t1: float, user_id: Optional[int] = None,
              dept_id: Optional[int] = None) -> List[sqlite3.Row]:
        cond, args = ["m.ts>=?", "m.ts<?"], [t0, t1]
        if user_id:
            cond.append("m.user_id=?")
            args.append(user_id)
        if dept_id:
            cond.append("u.department_id=?")
            args.append(dept_id)
        return self._q(
            "SELECT date(m.ts, 'unixepoch', 'localtime') AS day, " + self._AGG +
            "FROM minute_stats m JOIN users u ON u.id=m.user_id "
            "WHERE " + " AND ".join(cond) + " GROUP BY day ORDER BY day", args)

    def daily_by_department(self, t0: float, t1: float) -> List[sqlite3.Row]:
        return self._q(
            "SELECT COALESCE(d.name, '(chưa gán)') AS department, "
            "date(m.ts, 'unixepoch', 'localtime') AS day, "
            "AVG(CASE WHEN m.status!='break' THEN m.focus END) AS focus_avg "
            "FROM minute_stats m JOIN users u ON u.id=m.user_id "
            "LEFT JOIN departments d ON d.id=u.department_id "
            "WHERE m.ts>=? AND m.ts<? AND u.role='employee' "
            "GROUP BY department, day ORDER BY department, day", (t0, t1))

    def hourly(self, t0: float, t1: float, user_id: Optional[int] = None) -> List[sqlite3.Row]:
        cond, args = ["m.ts>=?", "m.ts<?", "m.status!='break'"], [t0, t1]
        if user_id:
            cond.append("m.user_id=?")
            args.append(user_id)
        return self._q(
            "SELECT CAST(strftime('%H', m.ts, 'unixepoch', 'localtime') AS INTEGER) AS hour, "
            "AVG(m.focus) AS focus_avg, AVG(m.fatigue) AS fatigue_avg, COUNT(*) AS n "
            "FROM minute_stats m WHERE " + " AND ".join(cond) +
            " GROUP BY hour ORDER BY hour", args)

    def heatmap(self, t0: float, t1: float, user_id: Optional[int] = None) -> List[sqlite3.Row]:
        """(ngày, giờ) -> điểm tập trung TB — cho bản đồ nhiệt giờ × ngày."""
        cond, args = ["m.ts>=?", "m.ts<?", "m.status!='break'"], [t0, t1]
        if user_id:
            cond.append("m.user_id=?")
            args.append(user_id)
        return self._q(
            "SELECT date(m.ts, 'unixepoch', 'localtime') AS day, "
            "CAST(strftime('%H', m.ts, 'unixepoch', 'localtime') AS INTEGER) AS hour, "
            "AVG(m.focus) AS focus_avg, COUNT(*) AS n "
            "FROM minute_stats m WHERE " + " AND ".join(cond) +
            " GROUP BY day, hour ORDER BY day, hour", args)

    def last_minute_ts(self, user_id: int, since: float = 0.0) -> Optional[int]:
        r = self._one("SELECT MAX(ts) AS t FROM minute_stats WHERE user_id=? AND ts>=?",
                      (user_id, since))
        return int(r["t"]) if r and r["t"] is not None else None

    def minutes(self, user_id: int, t0: float, t1: float) -> List[sqlite3.Row]:
        return self._q("SELECT * FROM minute_stats WHERE user_id=? AND ts>=? AND ts<? "
                       "ORDER BY ts", (user_id, t0, t1))

    def export_rows(self, t0: float, t1: float, user_id: Optional[int] = None,
                    dept_id: Optional[int] = None) -> List[sqlite3.Row]:
        cond, args = ["m.ts>=?", "m.ts<?"], [t0, t1]
        if user_id:
            cond.append("m.user_id=?")
            args.append(user_id)
        if dept_id:
            cond.append("u.department_id=?")
            args.append(dept_id)
        return self._q(
            "SELECT datetime(m.ts, 'unixepoch', 'localtime') AS thoi_diem, u.username, "
            "u.full_name, COALESCE(d.name, '') AS department, m.* "
            "FROM minute_stats m JOIN users u ON u.id=m.user_id "
            "LEFT JOIN departments d ON d.id=u.department_id "
            "WHERE " + " AND ".join(cond) + " ORDER BY u.full_name, m.ts", args)

    # ------------------------------------------------------------------ trực tiếp
    def live_status(self, now: Optional[float] = None) -> Dict[int, dict]:
        """user_id -> {status, focus, fatigue, last_seen, session_id} cho người đang online."""
        now = time.time() if now is None else now
        out: Dict[int, dict] = {}
        for r in self._q("SELECT * FROM sessions WHERE ended_at IS NULL AND last_seen>=? "
                         "ORDER BY last_seen", (now - ONLINE_TIMEOUT_S,)):
            out[int(r["user_id"])] = {"status": r["live_status"] or STATUS_WORK,
                                      "focus": r["live_focus"], "fatigue": r["live_fatigue"],
                                      "last_seen": r["last_seen"], "session_id": r["id"],
                                      "is_demo": bool(r["is_demo"])}
        return out

    # ------------------------------------------------------------------ nhật ký truy cập
    def audit(self, actor: Optional[sqlite3.Row], action: str,
              target: Optional[sqlite3.Row] = None, detail: str = "") -> None:
        self._exec("INSERT INTO audit_log(ts, actor_id, actor, action, target_user_id, target, "
                   "detail) VALUES(?,?,?,?,?,?,?)",
                   (time.time(), actor["id"] if actor else None,
                    actor["username"] if actor else "", action,
                    target["id"] if target else None,
                    target["full_name"] if target else "", detail))

    def audit_rows(self, limit: int = 1000) -> List[sqlite3.Row]:
        return self._q("SELECT * FROM audit_log ORDER BY ts DESC LIMIT ?", (limit,))

    # ------------------------------------------------------------------ bảo trì
    def purge_old(self, now: Optional[float] = None) -> int:
        """Xoá số liệu / sự kiện / phiên cũ hơn `retention_days`. Trả số phút đã xoá."""
        now = time.time() if now is None else now
        days = max(1, self.setting_int("retention_days"))
        cut = now - days * 86400.0
        with self._lock:
            n = self.conn.execute("DELETE FROM minute_stats WHERE ts<?", (cut,)).rowcount
            self.conn.execute("DELETE FROM events WHERE ts<?", (cut,))
            self.conn.execute("DELETE FROM sessions WHERE ended_at IS NOT NULL AND ended_at<?",
                              (cut,))
            self.conn.execute("DELETE FROM audit_log WHERE ts<?", (now - 365 * 86400.0,))
            self.conn.commit()
        return n

    def has_demo(self) -> bool:
        return self._one("SELECT 1 FROM users WHERE is_demo=1 LIMIT 1") is not None

    def delete_demo(self) -> None:
        with self._lock:
            for t in ("minute_stats", "events", "sessions"):
                self.conn.execute(f"DELETE FROM {t} WHERE is_demo=1 OR user_id IN "
                                  "(SELECT id FROM users WHERE is_demo=1)")
            self.conn.execute("DELETE FROM users WHERE is_demo=1")
            self.conn.execute("DELETE FROM departments WHERE id NOT IN "
                              "(SELECT DISTINCT department_id FROM users "
                              "WHERE department_id IS NOT NULL)")
            self.conn.commit()

    def delete_user_data(self, user_id: int) -> None:
        with self._lock:
            for t in ("minute_stats", "events", "sessions"):
                self.conn.execute(f"DELETE FROM {t} WHERE user_id=?", (user_id,))
            self.conn.commit()

    def delete_user(self, user_id: int) -> None:
        self.delete_user_data(user_id)
        self._exec("DELETE FROM users WHERE id=?", (user_id,))
