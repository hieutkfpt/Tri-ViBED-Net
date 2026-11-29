# -*- coding: utf-8 -*-
"""
session_log.py — Nhật ký phiên làm việc: đếm sự kiện, lưu chuỗi điểm, xuất file.
=================================================================================
Hai mức dữ liệu, cố ý tách riêng:

  `events`   — danh sách SỰ KIỆN rời rạc (chớp mắt, ngáp, vi ngủ, cảnh báo).
               Nhỏ, giữ hết cả phiên, là thứ người dùng thực sự đọc.

  `samples`  — chuỗi điểm số theo thời gian, lấy mẫu THƯA (mặc định 1 Hz).
               Ở 10 Hz một phiên 8 tiếng sẽ là 288.000 dòng — thưa hoá xuống 1 Hz
               cho 28.800 dòng, vẫn đủ mịn để vẽ biểu đồ và xuất CSV.

Toàn bộ thao tác đều gọi từ LUỒNG UI (nơi tín hiệu Qt đổ về) nên không cần khoá.
Xuất file ghi qua đường `.tmp` rồi `os.replace` — người dùng bấm xuất giữa phiên cũng
không bao giờ nhận được file cắt dở.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from .fatigue import (EVENT_ALERT, EVENT_BLINK, EVENT_DISTRACTED, EVENT_LABELS,
                      EVENT_MICROSLEEP, EVENT_NO_FACE, EVENT_SPOOF, EVENT_YAWN, SessionEvent)

class SessionLogger:
    def __init__(self, sample_period: float = 1.0):
        self.sample_period = float(sample_period)
        self.started_wall: Optional[datetime] = None
        self.started_perf: Optional[float] = None
        self.ended_perf: Optional[float] = None

        self.events: List[SessionEvent] = []
        self.counts: Counter = Counter()
        self.samples: List[dict] = []
        self._last_sample_t: float = -1e9
        self._score_sum = 0.0
        self._score_n = 0
        self._score_max = 0.0
        self._focus_sum = 0.0
        self._focus_n = 0
        self._invalid_s = 0.0
        self._last_add_t: Optional[float] = None

    # ---------------- vòng đời ----------------
    def start(self, now: float) -> None:
        self.started_wall = datetime.now()
        self.started_perf = now
        self.ended_perf = None
        self.events.clear()
        self.counts.clear()
        self.samples.clear()
        self._last_sample_t = -1e9
        self._score_sum = 0.0
        self._score_n = 0
        self._score_max = 0.0
        self._focus_sum = 0.0
        self._focus_n = 0
        self._invalid_s = 0.0
        self._last_add_t = None

    def stop(self, now: float) -> None:
        self.ended_perf = now

    @property
    def running(self) -> bool:
        return self.started_perf is not None and self.ended_perf is None

    def elapsed(self, now: Optional[float] = None) -> float:
        if self.started_perf is None:
            return 0.0
        end = self.ended_perf if self.ended_perf is not None else (
            now if now is not None else time.perf_counter())
        return max(0.0, end - self.started_perf)

    # ---------------- ghi ----------------
    def add_events(self, events: List[SessionEvent]) -> List[SessionEvent]:
        """
        Thêm sự kiện, trả về những sự kiện THỰC SỰ ĐƯỢC GHI (đã lọc trùng).
        Sự kiện `no_face` báo "khuôn mặt trở lại" (có duration) không đếm vào thống kê
        vì nó là điểm KẾT THÚC của một sự kiện đã đếm rồi.
        """
        added = []
        for e in events:
            if e.kind == EVENT_NO_FACE and e.duration > 0:
                self.events.append(e)
                added.append(e)
                continue
            self.events.append(e)
            self.counts[e.kind] += 1
            added.append(e)
        return added

    def add_alert(self, t_rel: float, score: float) -> SessionEvent:
        e = SessionEvent(EVENT_ALERT, t_rel, detail=f"điểm {score * 100:.0f}%")
        self.events.append(e)
        self.counts[EVENT_ALERT] += 1
        return e

    def add_sample(self, now: float, score: float, live, heads: Dict[str, object],
                   focus=None, liveness=None, pose=None, media_time: float = 0.0) -> bool:
        """Trả True nếu mẫu được ghi (đã tới kỳ lấy mẫu)."""
        dt = 0.0 if self._last_add_t is None else max(0.0, min(1.0, now - self._last_add_t))
        self._last_add_t = now
        spoof = bool(liveness is not None and liveness.is_spoof)
        if spoof:
            self._invalid_s += dt
        else:
            self._score_sum += score
            self._score_n += 1
            self._score_max = max(self._score_max, score)
        if focus is not None and focus.ready and not spoof:
            self._focus_sum += focus.score
            self._focus_n += 1

        if (now - self._last_sample_t) < self.sample_period:
            return False
        self._last_sample_t = now

        row = {
            "t": round(self.elapsed(now), 2),
            "fatigue": round(float(score), 4),
            "ear": round(float(live.ear), 4),
            "mar": round(float(live.mar), 4),
            "perclos": round(float(live.perclos), 4),
            "blink_per_min": round(float(live.blink_rate_per_min), 2),
            "gaze": live.gaze_state,
            "face": int(bool(live.face_found)),
        }
        if media_time:
            row["video_t"] = round(float(media_time), 2)
        if liveness is not None:
            row["liveness"] = liveness.state
        if focus is not None:
            row["focus"] = round(float(focus.score), 1) if focus.ready else ""
            row["focus_state"] = focus.state
            row["attention"] = round(float(focus.attention), 3)
            row["alertness"] = round(float(focus.alertness), 3)
            row["presence"] = round(float(focus.presence), 3)
        if pose is not None and getattr(pose, "valid", False):
            row["yaw"] = round(float(pose.yaw), 1)
            row["pitch"] = round(float(pose.pitch), 1)
            row["roll"] = round(float(pose.roll), 1)
        for key, h in heads.items():
            row[f"{key}_pred"] = h.pred_name
            row[f"{key}_conf"] = round(float(h.confidence), 4)
        self.samples.append(row)
        return True

    # ---------------- thống kê ----------------
    def summary(self, now: Optional[float] = None) -> dict:
        el = self.elapsed(now)
        minutes = max(el / 60.0, 1e-6)
        return {
            "bat_dau": self.started_wall.strftime("%Y-%m-%d %H:%M:%S") if self.started_wall else "—",
            "thoi_luong": str(timedelta(seconds=int(el))),
            "thoi_luong_giay": round(el, 1),
            "diem_trung_binh": round(self._score_sum / self._score_n, 4) if self._score_n else 0.0,
            "diem_cao_nhat": round(self._score_max, 4),
            "so_lan_canh_bao": self.counts.get(EVENT_ALERT, 0),
            "so_lan_vi_ngu": self.counts.get(EVENT_MICROSLEEP, 0),
            "so_lan_ngap": self.counts.get(EVENT_YAWN, 0),
            "so_lan_mat_tap_trung": self.counts.get(EVENT_DISTRACTED, 0),
            "so_lan_chop_mat": self.counts.get(EVENT_BLINK, 0),
            "so_lan_mat_khuon_mat": self.counts.get(EVENT_NO_FACE, 0),
            "so_lan_khuon_mat_khong_hop_le": self.counts.get(EVENT_SPOOF, 0),
            "thoi_gian_khong_hop_le_giay": round(self._invalid_s, 1),
            "diem_tap_trung_trung_binh": (round(self._focus_sum / self._focus_n, 1)
                                          if self._focus_n else None),
            "chop_mat_moi_phut": round(self.counts.get(EVENT_BLINK, 0) / minutes, 1),
            "ngap_moi_phut": round(self.counts.get(EVENT_YAWN, 0) / minutes, 2),
        }

    def counters_for_ui(self) -> List[tuple]:
        """[(nhãn, số lần)] theo thứ tự ưu tiên hiển thị."""
        order = [EVENT_ALERT, EVENT_MICROSLEEP, EVENT_YAWN,
                 EVENT_DISTRACTED, EVENT_BLINK, EVENT_NO_FACE]
        return [(EVENT_LABELS[k], int(self.counts.get(k, 0))) for k in order]

    # ---------------- xuất ----------------
    @staticmethod
    def _atomic_write(path: Path, write_fn) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            write_fn(f)
        os.replace(tmp, path)

    def export_csv(self, path: Path | str) -> Path:
        """
        Xuất chuỗi mẫu ra CSV. Dùng BOM (`utf-8-sig`) để Excel bản tiếng Việt mở đúng
        dấu — không có BOM là toàn bộ tiếng Việt thành ký tự lạ.
        """
        path = Path(path)
        if not self.samples:
            raise ValueError("Chưa có dữ liệu nào để xuất. Hãy chạy phiên giám sát trước.")
        cols: List[str] = []
        for row in self.samples:
            for k in row:
                if k not in cols:
                    cols.append(k)

        def w(f):
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            for row in self.samples:
                writer.writerow(row)

        self._atomic_write(path, w)
        return path

    def export_events_csv(self, path: Path | str) -> Path:
        path = Path(path)

        def w(f):
            writer = csv.writer(f)
            writer.writerow(["thoi_diem_giay", "loai", "nhan", "thoi_luong_giay", "chi_tiet"])
            for e in self.events:
                writer.writerow([round(e.t_start, 2), e.kind, e.label,
                                 round(e.duration, 2), e.detail])

        self._atomic_write(path, w)
        return path

    def export_json(self, path: Path | str, extra: Optional[dict] = None) -> Path:
        path = Path(path)
        payload = {
            "tom_tat": self.summary(),
            "su_kien": [asdict(e) | {"nhan": e.label} for e in self.events],
            "chuoi_mau": self.samples,
        }
        if extra:
            payload["thong_tin_he_thong"] = extra

        def w(f):
            json.dump(payload, f, ensure_ascii=False, indent=1)

        self._atomic_write(path, w)
        return path

    def default_basename(self) -> str:
        stamp = (self.started_wall or datetime.now()).strftime("%Y%m%d_%H%M%S")
        return f"phien_giam_sat_{stamp}"
