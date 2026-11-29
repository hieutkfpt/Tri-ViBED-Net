# -*- coding: utf-8 -*-
"""
alerts.py — Quyết định KHI NÀO báo động và phát âm thanh.
==========================================================
Ba cơ chế chống báo động giả, xếp theo thứ tự lọc:

  1. NGƯỠNG (`threshold`)      — điểm mệt mỏi phải vượt mức này.
  2. THỜI GIAN GIỮ (`dwell`)   — phải vượt LIÊN TỤC X giây. Một nhịp nhiễu 0.3 giây
                                  vọt lên 0.9 sẽ bị loại; chỉ trạng thái thật sự kéo dài
                                  mới lọt qua. Đồng hồ giữ bị ĐẶT LẠI ngay khi điểm
                                  tụt xuống dưới ngưỡng.
  3. THỜI GIAN NGHỈ (`cooldown`) — sau một lần báo, im lặng X giây. Không có nó, ở mức
                                  0.76 với ngưỡng 0.75 app sẽ kêu liên tục mỗi khung.

PHÁT ÂM THANH CHẠY Ở LUỒNG RIÊNG: `winsound.Beep` / `afplay` là lời gọi CHẶN (450 ms mỗi tiếng).
Gọi trong luồng UI = giao diện đứng hình gần một giây đúng lúc cần phản ứng nhất.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

IS_WINDOWS = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"
AFPLAY = shutil.which("afplay") if IS_MAC else None

if IS_WINDOWS:
    try:
        import winsound
    except Exception:          # pragma: no cover
        winsound = None
else:
    winsound = None


# ---------------------------------------------------------------------------
# Phát âm thanh
# ---------------------------------------------------------------------------
class Beeper:
    """
    Phát tiếng bíp ở luồng nền. Thứ tự ưu tiên:
      1. `winsound.Beep`  — Windows, không cần file âm thanh, độ trễ gần bằng 0.
      2. `afplay`         — macOS (có sẵn trong hệ điều hành): sinh sóng sin ra tệp WAV
                            tạm một lần cho mỗi (tần số, độ dài), rồi phát bằng afplay.
                            Không cần cài thêm gói nào trên MacBook.
      3. `pygame.mixer`   — đa nền tảng, nếu có cài.
      4. ký tự BEL `\\a`   — phương án cuối, có thể không nghe thấy gì.

    Cờ `_busy` đảm bảo không chồng nhiều tiếng bíp lên nhau khi cảnh báo liên tiếp.
    """

    def __init__(self):
        self._busy = threading.Event()
        self._pygame_ready = False
        self._pygame = None
        self._wav_cache: Dict[Tuple[int, int], str] = {}

    def _wav(self, freq: int, ms: int) -> str:
        """Tệp WAV 16-bit mono cho tiếng bíp — sinh một lần, dùng lại."""
        key = (int(freq), int(ms))
        path = self._wav_cache.get(key)
        if path and os.path.exists(path):
            return path
        import numpy as np
        rate = 44100
        n = int(rate * ms / 1000.0)
        t = np.arange(n, dtype=np.float32) / rate
        w = 0.35 * np.sin(2 * np.pi * freq * t)
        fade = max(1, int(rate * 0.008))
        w[:fade] *= np.linspace(0.0, 1.0, fade)
        w[-fade:] *= np.linspace(1.0, 0.0, fade)
        fd, path = tempfile.mkstemp(prefix=f"fm_beep_{freq}_{ms}_", suffix=".wav")
        os.close(fd)
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes((w * 32767).astype("<i2").tobytes())
        self._wav_cache[key] = path
        return path

    def _ensure_pygame(self) -> bool:
        if self._pygame_ready:
            return self._pygame is not None
        self._pygame_ready = True
        try:
            import numpy as np
            import pygame
            pygame.mixer.pre_init(44100, -16, 1, 512)
            pygame.mixer.init()
            self._pygame = (pygame, np)
            return True
        except Exception:
            self._pygame = None
            return False

    def _play_pygame(self, freq: int, ms: int) -> None:
        pygame, np = self._pygame
        rate = 44100
        n = int(rate * ms / 1000.0)
        t = np.arange(n, dtype=np.float32) / rate
        wave = 0.35 * np.sin(2 * np.pi * freq * t)
        # Bao biên độ tăng/giảm 8 ms để không nghe thấy tiếng "cụp" ở hai đầu.
        fade = max(1, int(rate * 0.008))
        wave[:fade] *= np.linspace(0.0, 1.0, fade)
        wave[-fade:] *= np.linspace(1.0, 0.0, fade)
        snd = pygame.sndarray.make_sound((wave * 32767).astype(np.int16))
        snd.play()
        time.sleep(ms / 1000.0)

    def beep(self, freq: int = 880, ms: int = 450, repeat: int = 2) -> None:
        if self._busy.is_set():
            return
        self._busy.set()

        def worker():
            try:
                for i in range(max(1, repeat)):
                    if winsound is not None:
                        winsound.Beep(int(freq), int(ms))
                    elif AFPLAY:
                        subprocess.run([AFPLAY, self._wav(freq, ms)], timeout=5,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    elif self._ensure_pygame():
                        self._play_pygame(int(freq), int(ms))
                    else:
                        print("\a", end="", flush=True)
                        time.sleep(ms / 1000.0)
                    if i + 1 < repeat:
                        time.sleep(0.12)
            except Exception:
                pass
            finally:
                self._busy.clear()

        threading.Thread(target=worker, daemon=True, name="Beeper").start()

    def close(self) -> None:
        for p in self._wav_cache.values():
            try:
                os.remove(p)
            except OSError:
                pass
        self._wav_cache.clear()
        if self._pygame is not None:
            try:
                self._pygame[0].mixer.quit()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Quản lý cảnh báo
# ---------------------------------------------------------------------------
@dataclass
class AlertStatus:
    active: bool = False            # đang trong trạng thái cảnh báo
    triggered_now: bool = False     # CHỈ True đúng ở lần cập nhật kích hoạt
    dwell_progress: float = 0.0     # 0..1 — đã giữ được bao nhiêu phần thời gian yêu cầu
    seconds_over: float = 0.0
    message: str = ""


class AlertManager:
    def __init__(self, cfg, beeper: Optional[Beeper] = None):
        self.cfg = cfg                       # AlertConfig
        self.beeper = beeper or Beeper()
        self._over_since: Optional[float] = None
        self._last_fired: float = -1e9
        self._active = False
        self.total_alerts = 0

    def reset(self) -> None:
        self._over_since = None
        self._last_fired = -1e9
        self._active = False
        self.total_alerts = 0

    def update(self, score: float, now: float, level_name: str = "") -> AlertStatus:
        cfg = self.cfg
        st = AlertStatus()

        if score >= cfg.threshold:
            if self._over_since is None:
                self._over_since = now
            held = now - self._over_since
            st.seconds_over = held
            st.dwell_progress = min(1.0, held / max(0.1, cfg.dwell_seconds))

            if held >= cfg.dwell_seconds:
                self._active = True
                if (now - self._last_fired) >= cfg.cooldown_seconds:
                    self._last_fired = now
                    self.total_alerts += 1
                    st.triggered_now = True
                    if cfg.sound_enabled:
                        self.beeper.beep(cfg.beep_freq, cfg.beep_ms, cfg.beep_repeat)
        else:
            # Tụt xuống dưới ngưỡng -> xoá sạch đồng hồ giữ VÀ trạng thái cảnh báo.
            self._over_since = None
            self._active = False

        st.active = self._active
        if st.active:
            st.message = (f"⚠ MỨC MỆT MỎI CAO — {int(round(score * 100))}% "
                          f"({level_name}). Hãy nghỉ ngơi.")
        return st

    def close(self) -> None:
        self.beeper.close()
