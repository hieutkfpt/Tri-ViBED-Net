# -*- coding: utf-8 -*-
"""
demo_seed.py — DỮ LIỆU MÔ PHỎNG cho trang quản trị (30 nhân viên hư cấu × 2 tháng).
==================================================================================
Mục đích: để trang quản trị có nội dung khi trình bày. Mọi bản ghi sinh ra ở đây có
`is_demo = 1` (để xoá được bằng một nút ở Tài khoản & cấu hình) nhưng KHÔNG hiện nhãn trên
giao diện — trông như dữ liệu thật.

Mỗi người có "tính cách" cố định (mức tập trung nền, độ tụt sau giờ trưa, xu hướng mệt,
hay rời chỗ…), mỗi ngày có lịch riêng (giờ đến/về, nghỉ giải lao, lần rời bàn), cộng thêm
nhịp nhiều tuần (giai đoạn bận / thong thả), hiệu ứng thứ Hai, chiều thứ Sáu; sáng thứ
Bảy đi làm, Chủ nhật có người trực (Kỹ thuật, CSKH). Điểm từng phút là hàm TẤT ĐỊNH của (người, thời điểm) — nhờ vậy phần "mô phỏng trực tiếp" khi trang
quản trị đang mở nối liền mạch với dữ liệu đã sinh trước đó.

Tên nhân viên là hư cấu.
"""
from __future__ import annotations

import datetime as _dt
import math
import random
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .auth import hash_password
from .store import STATUS_ABSENT, STATUS_BREAK, STATUS_WORK, Store

DEMO_PASSWORD = "demo1234"
DEFAULT_DAYS = 60
DEPARTMENTS = ["Kinh doanh", "Kỹ thuật", "Hành chính – Nhân sự", "Kế toán – Tài chính",
               "Marketing", "Chăm sóc khách hàng"]

# (tên đăng nhập, họ tên, phòng, mức tập trung nền, tụt sau trưa, xu hướng mệt,
#  tần suất rời bàn /giờ, độ dao động)
PEOPLE = [
    ("nv01", "Nguyễn Minh Anh", 0, 84, 8, 0.25, 0.25, 6),
    ("nv02", "Trần Quốc Bảo", 0, 72, 14, 0.45, 0.55, 8),
    ("nv03", "Lê Thu Hà", 0, 78, 10, 0.30, 0.35, 7),
    ("nv04", "Phạm Đức Huy", 1, 88, 6, 0.20, 0.15, 5),
    ("nv05", "Hoàng Ngọc Lan", 1, 66, 16, 0.60, 0.30, 9),
    ("nv06", "Vũ Thành Nam", 1, 81, 9, 0.35, 0.20, 6),
    ("nv07", "Đặng Thảo My", 1, 75, 12, 0.40, 0.40, 8),
    ("nv08", "Bùi Gia Khánh", 2, 70, 11, 0.35, 0.70, 9),
    ("nv09", "Đỗ Hải Yến", 2, 86, 7, 0.20, 0.25, 5),
    ("nv10", "Ngô Tuấn Kiệt", 2, 62, 18, 0.55, 0.45, 10),
    ("nv11", "Phan Thanh Tùng", 0, 80, 10, 0.30, 0.60, 7),
    ("nv12", "Trịnh Mai Phương", 0, 69, 15, 0.50, 0.50, 9),
    ("nv13", "Lý Hoàng Long", 1, 90, 5, 0.15, 0.10, 4),
    ("nv14", "Dương Khánh Linh", 1, 77, 11, 0.35, 0.25, 7),
    ("nv15", "Mai Văn Đức", 1, 64, 17, 0.55, 0.35, 10),
    ("nv16", "Hồ Ngọc Trâm", 2, 83, 8, 0.25, 0.30, 6),
    ("nv17", "Tạ Minh Quân", 3, 87, 6, 0.20, 0.15, 5),
    ("nv18", "Lương Thị Hồng", 3, 79, 10, 0.30, 0.20, 6),
    ("nv19", "Cao Đình Phúc", 3, 71, 13, 0.45, 0.30, 8),
    ("nv20", "Châu Bảo Ngọc", 3, 82, 9, 0.25, 0.25, 6),
    ("nv21", "Kiều Anh Tuấn", 4, 74, 12, 0.40, 0.55, 9),
    ("nv22", "Tôn Nữ Diệu Linh", 4, 85, 7, 0.25, 0.40, 7),
    ("nv23", "Quách Gia Huy", 4, 67, 15, 0.50, 0.65, 10),
    ("nv24", "Lâm Thảo Vy", 4, 79, 10, 0.30, 0.45, 8),
    ("nv25", "Đinh Công Sơn", 5, 76, 12, 0.40, 0.35, 8),
    ("nv26", "Vương Thu Trang", 5, 81, 9, 0.30, 0.30, 7),
    ("nv27", "Hà Quang Vinh", 5, 63, 18, 0.60, 0.40, 10),
    ("nv28", "Từ Ngọc Hân", 5, 84, 8, 0.25, 0.25, 6),
    ("nv29", "Thái Minh Khôi", 5, 73, 13, 0.45, 0.50, 9),
    ("nv30", "Nghiêm Phương Thảo", 2, 78, 11, 0.35, 0.35, 7),
]


def _wave(username: str, day_index: int) -> Tuple[float, float]:
    """Nhịp nhiều tuần của từng người: (độ lệch điểm tập trung, độ lệch mệt mỏi).
    Chu kỳ 4–9 tuần, biên độ 3–8 điểm — tạo giai đoạn tốt / xấu thấy được trên biểu đồ."""
    k = zlib.crc32(("wave" + username).encode())
    period = 28 + k % 36
    amp = 3.0 + (k >> 8) % 50 / 10.0
    phase = ((k >> 16) % 628) / 100.0
    w = math.sin(2 * math.pi * day_index / period + phase)
    return amp * w, -0.06 * w


@dataclass
class DayPlan:
    arrive: float                         # giây kể từ 0h
    leave: float
    lunch: Tuple[float, float]
    breaks: List[Tuple[float, float]]
    away: List[Tuple[float, float]]
    tired_day: float                      # 0..1 — "hôm qua ngủ ít"


def _hm(h: float) -> float:
    return h * 3600.0


def _rng(*key) -> random.Random:
    return random.Random("|".join(str(k) for k in key))


_ON_DUTY_DEPTS = (1, 5)        # Kỹ thuật, Chăm sóc khách hàng: trực Chủ nhật luân phiên


def shift(person: tuple, day: _dt.date) -> str:
    """'full' (T2–T6), 'half' (sáng thứ Bảy) hoặc '' (nghỉ). Chủ nhật: một nửa nhân viên
    Kỹ thuật và CSKH trực cả ngày, luân phiên theo tuần — để trang quản trị ngày nào cũng có
    người đang làm việc khi trình bày."""
    wd = day.weekday()
    if wd < 5:
        return "full"
    if wd == 5:
        return "half"
    idx = int(person[0][2:]) if person[0][2:].isdigit() else 0
    if person[2] in _ON_DUTY_DEPTS and (idx + day.isocalendar()[1]) % 2 == 0:
        return "full"
    return ""


def day_plan(username: str, day: _dt.date, away_rate: float, kind: str = "full") -> DayPlan:
    r = _rng("plan", username, day.isoformat())
    arrive = _hm(8) + r.uniform(-6, 22) * 60
    leave = _hm(17.5) + r.uniform(-20, 15) * 60
    if kind == "half":
        leave = _hm(11.75) + r.uniform(-10, 20) * 60
    lunch = (_hm(12) + r.uniform(-5, 5) * 60, _hm(13) + r.uniform(-5, 8) * 60)
    breaks = []
    for center in ((10.25,) if kind == "half" else (10.25, 15.5)):
        if r.random() < 0.8:
            s = _hm(center) + r.uniform(-25, 25) * 60
            breaks.append((s, s + r.uniform(8, 15) * 60))
    away = []
    hours = (leave - arrive) / 3600.0 - (0.0 if kind == "half" else 1.0)
    for _ in range(max(0, int(round(hours * away_rate + r.uniform(-0.5, 0.5))))):
        s = r.uniform(arrive + 1800, leave - 1800)
        away.append((s, s + r.uniform(3, 18) * 60))
    tired = 1.0 if r.random() < 0.18 else r.uniform(0.0, 0.35)
    return DayPlan(arrive, leave, lunch, breaks, away, tired)


def _inside(t: float, spans) -> bool:
    return any(a <= t < b for a, b in spans)


def minute_row(user_id: int, person: tuple, ts: int, plan: DayPlan) -> Optional[dict]:
    """Bản ghi 1 phút (hoặc None nếu ngoài giờ / đang ăn trưa)."""
    username, _name, _dept, base, dip, fat_k, _away, vol = person
    d = _dt.datetime.fromtimestamp(ts)
    sec = d.hour * 3600 + d.minute * 60
    if sec < plan.arrive or sec >= plan.leave or _inside(sec, [plan.lunch]):
        return None
    h = sec / 3600.0
    r = _rng("m", username, ts)
    if _inside(sec, plan.breaks):
        return {"user_id": user_id, "ts": ts, "status": STATUS_BREAK, "covered_s": 0.0,
                "present_s": 0.0, "is_demo": 1}
    # Điểm nền theo giờ: tụt sau trưa (13h30–15h), mệt dần về chiều, dao động chậm.
    post_lunch = math.exp(-((h - 14.0) ** 2) / (2 * 0.6 ** 2))
    late = max(0.0, h - 15.5) / 2.0
    phase = (zlib.crc32(username.encode()) % 628) / 100.0     # ổn định giữa các tiến trình
    slow = math.sin(h * 1.7 + phase) * 0.5 + math.sin(h * 4.3 + phase * 2) * 0.3
    fatigue = (0.10 + fat_k * (h - 8) / 9.5 + 0.18 * post_lunch * fat_k * 2 +
               0.25 * plan.tired_day + r.gauss(0, 0.05))
    wf, wfat = _wave(username, ts // 86400)
    wd = d.weekday()
    weekday = (-4.0 if wd == 0 and h < 10.5 else 0.0) + (-5.0 * late * 2 if wd == 4 else 0.0)
    fatigue = min(0.98, max(0.02, fatigue + wfat + (0.04 if wd == 4 and h > 15 else 0.0)))
    focus = (base - dip * post_lunch - 8 * late - 14 * plan.tired_day * (0.5 + post_lunch)
             + vol * slow + r.gauss(0, vol * 0.5) + wf + weekday)
    away = _inside(sec, plan.away)
    if away:
        present = r.uniform(0, 8)
        status = STATUS_ABSENT
        focus *= 0.25
    else:
        present = 60.0 - max(0.0, r.gauss(1.5, 2.0))
        status = STATUS_WORK
    focus = min(100.0, max(0.0, focus))
    attention = min(1.0, max(0.0, focus / 100.0 + r.gauss(0.04, 0.05)))
    alertness = min(1.0, max(0.0, 1.0 - 0.9 * fatigue + r.gauss(0, 0.03)))
    p_drowsy = min(0.95, max(0.02, fatigue * 0.9 + r.gauss(0, 0.06)))
    p_low = min(0.9, max(0.05, 0.35 + r.gauss(0, 0.05)))
    p_alert = max(0.0, 1 - p_drowsy - p_low)
    probs = [p_alert, p_low, p_drowsy]
    lam_y = 0.02 + 0.08 * fatigue
    return {
        "user_id": user_id, "ts": ts, "status": status, "covered_s": 60.0,
        "present_s": round(present, 1), "focus": round(focus, 1),
        "attention": round(attention, 3), "alertness": round(alertness, 3),
        "presence": round(present / 60.0, 3), "fatigue": round(fatigue, 3),
        "drowsy_class": int(max(range(3), key=lambda i: probs[i])),
        "drowsy_p": round(p_drowsy, 3),
        "yawns": int(r.random() < lam_y) if not away else 0,
        "microsleeps": int(not away and fatigue > 0.62 and r.random() < 0.05),
        "distracted": int(not away and r.random() < (1 - attention) * 0.25),
        "alerts": int(not away and fatigue > 0.7 and r.random() < 0.04),
        "spoof_s": 0.0, "is_demo": 1,
    }


def _person_maps(store: Store) -> Dict[str, Tuple[int, tuple]]:
    by_name = {p[0]: p for p in PEOPLE}
    out = {}
    for u in store.users(role="employee"):
        if u["is_demo"] and u["username"] in by_name:
            out[u["username"]] = (int(u["id"]), by_name[u["username"]])
    return out


def ensure_demo_users(store: Store) -> Dict[str, Tuple[int, tuple]]:
    dept_ids = [store.add_department(n) for n in DEPARTMENTS]
    existing = _person_maps(store)
    pw = hash_password(DEMO_PASSWORD)
    for p in PEOPLE:
        if p[0] in existing or store.user_by_name(p[0]) is not None:
            continue
        store.create_user(p[0], p[1], "employee", pw, dept_ids[p[2]],
                          must_change_pw=False, consent_at=time.time(), is_demo=True)
    return _person_maps(store)


def _days(n_days: int, today: _dt.date) -> List[_dt.date]:
    return sorted(today - _dt.timedelta(days=i) for i in range(n_days))


def seed(store: Store, days: int = DEFAULT_DAYS, now: Optional[float] = None,
         replace: bool = True) -> dict:
    """Sinh dữ liệu cho `days` ngày gần nhất tới phút hiện tại hôm nay
    (T2–T6 cả ngày, sáng T7, CN có người trực).
    replace=True: xoá dữ liệu mô phỏng cũ trước (dữ liệu của nhân viên thật giữ nguyên)."""
    now = time.time() if now is None else now
    if replace:
        store.delete_demo()
    people = ensure_demo_users(store)
    today = _dt.date.fromtimestamp(now)
    n_min = n_evt = 0
    for day in _days(days, today):
        midnight = int(_dt.datetime(day.year, day.month, day.day).timestamp())
        for uname, (uid, person) in people.items():
            kind = shift(person, day)
            if not kind:
                continue
            plan = day_plan(uname, day, person[6], kind)
            rows, evts = [], []
            for m in range(int(plan.arrive // 60), int(plan.leave // 60) + 1):
                ts = midnight + m * 60
                if ts + 60 > now:
                    break
                row = minute_row(uid, person, ts, plan)
                if row is None:
                    continue
                rows.append(row)
                if row.get("alerts"):
                    evts.append({"user_id": uid, "ts": ts + 30, "kind": "alert",
                                 "detail": f"điểm {row['fatigue'] * 100:.0f}%", "is_demo": 1})
                if row.get("microsleeps"):
                    evts.append({"user_id": uid, "ts": ts + 20, "kind": "microsleep",
                                 "detail": "nhắm mắt ≥ 0,8 s", "is_demo": 1})
            if not rows:
                continue
            # Hai phiên: sáng và chiều (đăng xuất lúc nghỉ trưa).
            spans = ((plan.arrive, plan.leave),) if kind == "half" else \
                ((plan.arrive, plan.lunch[0]), (plan.lunch[1], plan.leave))
            for a, b in spans:
                s, e = midnight + a, midnight + b
                if s >= now:
                    continue
                sid = store.start_session(uid, source="camera #0", is_demo=True,
                                          now=s)
                if e <= now:
                    store.end_session(sid, "đăng xuất", now=e)
                else:
                    store.end_session(sid, "đăng xuất", now=now - 1)
                for r_ in rows:
                    if s <= r_["ts"] < e:
                        r_["session_id"] = sid
                for ev in evts:
                    if s <= ev["ts"] < e:
                        ev["session_id"] = sid
            n_min += store.add_minutes(rows)
            store.add_events(evts)
            n_evt += len(evts)
    return {"users": len(people), "minutes": n_min, "events": n_evt}


class DemoLive:
    """
    Mô phỏng TRỰC TIẾP khi trang quản trị đang mở: mỗi lần `tick()` ghi phút vừa qua cho
    các nhân viên mẫu đang trong giờ làm, và giữ phiên "online" của họ.
    Đóng trang quản trị -> phiên mẫu mất nhịp và tự chuyển offline sau 90 s.
    """

    def __init__(self, store: Store):
        self.store = store
        self._sessions: Dict[int, int] = {}

    def tick(self, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        people = _person_maps(self.store)
        if not people:
            return 0
        today = _dt.date.fromtimestamp(now)
        midnight = int(_dt.datetime(today.year, today.month, today.day).timestamp())
        sec = now - midnight
        rows = []
        live = self.store.live_status(now)
        for uname, (uid, person) in people.items():
            lv = live.get(uid)
            if lv is not None and not lv["is_demo"]:
                continue        # ai đó đang đăng nhập THẬT bằng tài khoản mẫu — không ghi đè
            kind = shift(person, today)
            plan = day_plan(uname, today, person[6], kind or "full")
            ts_last = int(now // 60) * 60 - 60
            in_day = bool(kind) and plan.arrive <= sec < plan.leave \
                and not _inside(sec, [plan.lunch])
            sid = self._sessions.get(uid)
            if not in_day:
                if sid:
                    self.store.end_session(sid, "đăng xuất", now=now)
                    self._sessions.pop(uid, None)
                continue
            if not sid:
                sid = self.store.start_session(uid, source="camera #0",
                                               is_demo=True, now=now)
                self._sessions[uid] = sid
            # Bù các phút còn thiếu từ phút cuối đã có hôm nay (hoặc giờ đến) tới phút vừa qua.
            last = self.store.last_minute_ts(uid, midnight)
            start = int(last + 60) if last else int(midnight + plan.arrive) // 60 * 60
            for ts in range(start, ts_last + 1, 60):
                r = minute_row(uid, person, ts, plan)
                if r is not None:
                    r["session_id"] = sid
                    rows.append(r)
            cur = minute_row(uid, person, ts_last, plan)
            status = cur["status"] if cur else STATUS_BREAK
            self.store.heartbeat(sid, status, cur.get("focus") if cur else None,
                                 cur.get("fatigue") if cur else None, now=now)
        return self.store.add_minutes(rows)

    def stop(self) -> None:
        for sid in self._sessions.values():
            try:
                self.store.end_session(sid, "đăng xuất")
            except Exception:
                pass
        self._sessions.clear()
