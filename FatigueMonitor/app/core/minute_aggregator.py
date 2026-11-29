# -*- coding: utf-8 -*-
"""
minute_aggregator.py — Gộp các cập nhật tức thời (~30/giây) thành MỘT bản ghi mỗi phút.
=========================================================================================
Không phụ thuộc Qt. Luồng giao diện gọi:
    feed(update, now)   mỗi InferenceUpdate
    tick(now, on_break) ~1 lần/giây (kể cả khi đang nghỉ / tạm dừng — để phút nghỉ vẫn có dòng)
    flush(now)          khi dừng phiên
Mỗi hàm trả danh sách bản ghi PHÚT ĐÃ ĐÓNG (dict theo cột của bảng minute_stats) và
danh sách sự kiện cần lưu.

Quy ước một phút:
  status     'break' nếu cả phút (đa số thời gian) đang nghỉ giải lao;
             'absent' nếu thấy người thật < 20 giây; còn lại 'work'
  focus      TB điểm tập trung 0–100 (FocusScorer, chỉ khi đã đủ dữ liệu, không giả mạo)
  fatigue    TB điểm mệt mỏi 0–1 (không tính khung giả mạo)
  drowsy_*   kết luận Buồn ngủ cửa sổ 1 phút tại cuối phút (nếu đã có mức nền)
  yawns / microsleeps / distracted / alerts : đếm sự kiện kết thúc trong phút
Không có gì liên quan tới hình ảnh được giữ lại.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .fatigue import EVENT_ALERT, EVENT_DISTRACTED, EVENT_MICROSLEEP, EVENT_SPOOF, EVENT_YAWN

ABSENT_BELOW_S = 20.0
SAVE_EVENTS = {EVENT_ALERT: "alert", EVENT_MICROSLEEP: "microsleep", EVENT_SPOOF: "spoof"}


@dataclass
class _Acc:
    ts: int
    covered: float = 0.0
    present: float = 0.0
    spoof: float = 0.0
    brk: float = 0.0
    n_focus: int = 0
    s_focus: float = 0.0
    s_att: float = 0.0
    s_alert: float = 0.0
    s_pres: float = 0.0
    n_fat: int = 0
    s_fat: float = 0.0
    drowsy_class: Optional[int] = None
    drowsy_p: Optional[float] = None
    yawns: int = 0
    micro: int = 0
    distracted: int = 0
    alerts: int = 0
    last_focus: Optional[float] = None
    last_fatigue: Optional[float] = None


class MinuteAggregator:
    def __init__(self, user_id: int, session_id: Optional[int] = None):
        self.user_id = user_id
        self.session_id = session_id
        self._acc: Optional[_Acc] = None
        self._last_t: Optional[float] = None
        self.on_break = False
        # trạng thái tức thời cho nhịp "còn sống" (sessions.live_*)
        self.live_focus: Optional[float] = None
        self.live_fatigue: Optional[float] = None
        self.live_present = False

    # ---------------------------------------------------------------- nội bộ
    def _roll(self, now: float) -> List[dict]:
        """Đóng phút cũ nếu `now` đã sang phút mới; trả bản ghi đã đóng."""
        ts = int(now // 60) * 60
        out = []
        if self._acc is not None and self._acc.ts != ts:
            rec = self._finish(self._acc)
            if rec:
                out.append(rec)
            self._acc = None
        if self._acc is None:
            self._acc = _Acc(ts=ts)
        return out

    def _finish(self, a: _Acc) -> Optional[dict]:
        if a.covered + a.brk < 1.0:
            return None
        if a.brk >= a.covered:
            status = "break"
        elif a.present < ABSENT_BELOW_S * min(1.0, a.covered / 60.0):
            status = "absent"
        else:
            status = "work"
        rec = {"user_id": self.user_id, "ts": a.ts, "session_id": self.session_id,
               "status": status, "covered_s": round(a.covered, 1),
               "present_s": round(a.present, 1), "spoof_s": round(a.spoof, 1),
               "yawns": a.yawns, "microsleeps": a.micro, "distracted": a.distracted,
               "alerts": a.alerts, "is_demo": 0}
        if status != "break":
            if a.n_focus:
                rec.update(focus=round(a.s_focus / a.n_focus, 2),
                           attention=round(a.s_att / a.n_focus, 4),
                           alertness=round(a.s_alert / a.n_focus, 4),
                           presence=round(a.s_pres / a.n_focus, 4))
            if a.n_fat:
                rec["fatigue"] = round(a.s_fat / a.n_fat, 4)
            rec["drowsy_class"] = a.drowsy_class
            rec["drowsy_p"] = a.drowsy_p
        return rec

    def _dt(self, now: float) -> float:
        dt = 0.0 if self._last_t is None else min(1.0, max(0.0, now - self._last_t))
        self._last_t = now
        return dt

    # ---------------------------------------------------------------- API
    def feed(self, u, now: Optional[float] = None) -> Tuple[List[dict], List[dict]]:
        """u: InferenceUpdate. Trả (phút đã đóng, sự kiện cần lưu)."""
        now = time.time() if now is None else now
        closed = self._roll(now)
        a = self._acc
        dt = self._dt(now)
        spoof = bool(getattr(u.liveness, "is_spoof", False))
        present = bool(u.metrics.face_found) and not spoof
        self.live_present = present
        if self.on_break:
            a.brk += dt
        else:
            a.covered += dt
            if present:
                a.present += dt
            if spoof:
                a.spoof += dt
        f = u.focus
        if not spoof and getattr(f, "ready", False):
            a.n_focus += 1
            a.s_focus += float(f.score)
            a.s_att += float(f.attention)
            a.s_alert += float(f.alertness)
            a.s_pres += float(f.presence)
            self.live_focus = float(f.score)
        if not spoof:
            a.n_fat += 1
            a.s_fat += float(u.fatigue.score)
            self.live_fatigue = float(u.fatigue.score)
        ds = getattr(u, "drowsy", None)
        if ds is not None and getattr(ds, "minute_hgb", None) is not None \
                and getattr(ds, "phase", "") == "ready" and ds.minute_chunks >= 3:
            p = ds.minute_hgb
            a.drowsy_class = int(max(range(len(p)), key=lambda i: p[i]))
            a.drowsy_p = round(float(p[-1]), 4)
        events = []
        for e in u.events or []:
            if e.kind == EVENT_YAWN:
                a.yawns += 1
            elif e.kind == EVENT_MICROSLEEP:
                a.micro += 1
            elif e.kind == EVENT_DISTRACTED:
                a.distracted += 1
            elif e.kind == EVENT_ALERT:
                a.alerts += 1
            if e.kind in SAVE_EVENTS:
                events.append({"user_id": self.user_id, "session_id": self.session_id,
                               "ts": now, "kind": SAVE_EVENTS[e.kind],
                               "detail": e.detail or ""})
        return closed, events

    def tick(self, now: Optional[float] = None) -> List[dict]:
        """Gọi định kỳ. Khi đang nghỉ (không có cập nhật nào), vẫn tích luỹ thời gian nghỉ."""
        now = time.time() if now is None else now
        closed = self._roll(now)
        if self.on_break:
            self._acc.brk += self._dt(now)
        elif self._last_t is not None and now - self._last_t > 1.0:
            self._last_t = now          # không có cập nhật (tạm dừng / lỗi camera) -> bỏ qua
        return closed

    def flush(self, now: Optional[float] = None) -> List[dict]:
        now = time.time() if now is None else now
        out = []
        if self._acc is not None:
            rec = self._finish(self._acc)
            if rec:
                out.append(rec)
            self._acc = None
        self._last_t = None
        return out

    def set_break(self, on: bool, now: Optional[float] = None) -> List[dict]:
        """Bật/tắt nghỉ giải lao. Đổi trạng thái giữa phút thì phút đó tính theo phần lớn."""
        now = time.time() if now is None else now
        closed = self._roll(now)
        self._dt(now)               # mốc thời gian mới — không cộng khoảng trước đó
        self.on_break = bool(on)
        return closed

    def live_status(self) -> str:
        if self.on_break:
            return "break"
        return "work" if self.live_present else "absent"
