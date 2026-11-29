# -*- coding: utf-8 -*-
"""
bench_pipeline.py — đo hiệu năng THẬT của FatigueMonitor trên máy này (cho bài báo, mục 7).

Chạy NGUYÊN mã suy luận của app (InferenceWorker.run: MediaPipe + tư thế đầu + chống giả
mạo + PERCLOS + điểm tập trung + đầu Buồn ngủ HGB + đầu Ngáp LSTM + điểm mệt mỏi + cảnh báo),
chỉ khác là KHÔNG có giao diện và khung hình lấy từ một file video quay sẵn, lặp lại cho đủ
thời lượng. Thời gian trong video được giữ đúng 30 khung/giây nên mọi bộ đếm của app
(mức nền 2 phút, đoạn 10 s mỗi 5 s, mẫu Ngáp 15 Hz) chạy y như dùng webcam.

Hai chế độ (chạy cả hai):
  max       đưa khung liên tục, không chờ -> đo thông lượng tối đa (khung/giây) và thời gian
            xử lý từng khung (p50/p95).
  realtime  đưa khung đúng nhịp 30 khung/giây như webcam -> đo % CPU và bộ nhớ khi chạy thật.

KHÔNG ghi gì vào dữ liệu của app: không mở cơ sở dữ liệu, không lưu mức nền
(profiles/ giữ nguyên). Kết quả: logs/bench_<thời điểm>.json và in ra màn hình.

    python tools\\bench_pipeline.py                     (tự tìm một video YawDD)
    python tools\\bench_pipeline.py --video D:\\x.avi --seconds 200
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def cpu_name() -> str:
    if sys.platform.startswith("win"):
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        except Exception:
            pass
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def ram_total_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2 ** 30, 1)
        except Exception:
            pass
    return None


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            if fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return {"working_set_mb": c.WorkingSetSize / 2 ** 20,
                        "peak_working_set_mb": c.PeakWorkingSetSize / 2 ** 20}
        except Exception:
            pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


def find_video() -> str:
    pats = [os.path.join(ROOT, "..", "VibedNet", "ViBED-Net", "dataset_yawndd", "archive", "Mirror", "**", "*.avi"),
            os.path.join(ROOT, "..", "VibedNet", "ViBED-Net", "dataset_yawndd", "archive", "**", "*.avi")]
    for p in pats:
        c = sorted(glob.glob(p, recursive=True))
        c = [x for x in c if "Normal" in os.path.basename(x)] or c
        if c:
            return os.path.normpath(c[0])
    return ""


def load_frames(path, max_frames=1500):
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"không đọc được khung nào từ {path}")
    return frames


def q(v, p):
    return float(np.percentile(np.asarray(v, float), p)) if len(v) else None


class FeedSlot:
    """Thay LatestFrameSlot. Thời gian trong video = index / fps (đúng nhịp webcam)."""

    def __init__(self, frames, n_total, fps, realtime, worker_ref):
        from app.core.camera_worker import FramePacket
        self.FramePacket = FramePacket
        self.frames, self.n_total, self.fps = frames, n_total, fps
        self.realtime = realtime
        self.worker_ref = worker_ref
        self.i = 0
        self.t_start = None
        self.t_get = []
        self.dropped = 0

    def get(self, timeout=0.2):
        now = time.perf_counter()
        if self.t_start is None:
            self.t_start = now
        self.t_get.append(now)
        if self.realtime:
            # giống webcam: lấy khung MỚI NHẤT theo đồng hồ thật; khung lỡ nhịp thì bỏ
            due = int((now - self.t_start) * self.fps)
            if due < self.i:
                time.sleep((self.i - due) / self.fps)
                due = self.i
            self.dropped += max(0, due - self.i)
            self.i = due
        if self.i >= self.n_total:
            self.worker_ref[0].stop()
            return None
        k = self.i
        self.i += 1
        fr = self.frames[k % len(self.frames)]
        return self.FramePacket(frame=fr.copy(), timestamp=k / self.fps, index=k,
                                media_time=k / self.fps, is_live=False)

    def clear(self):
        pass


def run_mode(frames, fps, seconds, realtime):
    from PySide6.QtCore import QCoreApplication
    from app.config import AppConfig, CONFIG_PATH
    from app.core import drowsiness as DR
    from app.core.inference_worker import InferenceWorker
    _ = QCoreApplication.instance() or QCoreApplication(sys.argv)
    DR.DrowsinessEstimator.save_baseline = lambda self, *a, **k: False      # không ghi profiles/
    DR.DrowsinessEstimator.load_baseline_file = lambda self, *a, **k: (None, "bench: không dùng mức nền đã lưu")
    cfg = AppConfig.load(CONFIG_PATH)
    try:
        cfg.alert.sound_enabled = False
    except Exception:
        pass
    ref = [None]
    n_total = int(seconds * fps)
    slot = FeedSlot(frames, n_total, fps, realtime, ref)
    w = InferenceWorker(cfg, slot, source_key="bench:file", source_label="bench")
    ref[0] = w
    ups, errs, ready = [], [], {}
    w.update.connect(lambda u: ups.append((u.extract_ms, u.predict_ms, u.drowsy, u.metrics.face_found,
                                           u.liveness.is_spoof, getattr(u.alert, "triggered_now", False))))
    w.failed.connect(lambda m: errs.append(m))
    w.ready.connect(lambda d: ready.update(d))
    rss0 = rss_mb()
    c0, t0 = time.process_time(), time.perf_counter()
    w.run()                                     # chạy đồng bộ trong luồng này
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    rss1 = rss_mb()
    if errs:
        raise RuntimeError(errs[0])
    tg = np.diff(np.asarray(slot.t_get)) * 1000.0
    ex = [u[0] for u in ups]
    pr = [u[1] for u in ups if u[1] > 0]
    n_frames = len(ups)
    n_minute_verdicts = sum(1 for u in ups if getattr(u[2], "minute_hgb", None) is not None)
    out = {
        "mode": "realtime" if realtime else "max",
        "frames_processed": n_frames,
        "media_seconds": n_total / fps,
        "wall_seconds": wall,
        "throughput_fps": n_frames / wall if wall > 0 else None,
        "cpu_seconds": cpu,
        "cpu_percent_of_one_core": 100.0 * cpu / wall if wall > 0 else None,
        "cpu_percent_of_machine": 100.0 * cpu / wall / (os.cpu_count() or 1) if wall > 0 else None,
        "frame_ms_p50": q(tg, 50), "frame_ms_p95": q(tg, 95),
        "mediapipe_ms_p50": q(ex, 50), "mediapipe_ms_p95": q(ex, 95),
        "heads_ms_p50": q(pr, 50), "heads_ms_p95": q(pr, 95), "n_head_calls": len(pr),
        "face_found_ratio": float(np.mean([u[3] for u in ups])) if ups else None,
        "spoof_ratio": float(np.mean([u[4] for u in ups])) if ups else None,
        "alerts": int(sum(bool(u[5]) for u in ups)),
        "frames_dropped": slot.dropped,
        "rss_mb_before": rss0, "rss_mb_after": rss1,
        "load_seconds": ready.get("load_seconds"),
        "heads": list((ready.get("heads") or {}).keys()),
        "model_errors": ready.get("errors"),
        "frames_with_minute_drowsiness_verdict": n_minute_verdicts,
        "drowsiness_segments": sum(1 for u in ups if getattr(u[2], "new_chunk", False)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--seconds", type=float, default=200.0,
                    help="thời lượng video mô phỏng (> 120 s để đo được cả đầu Buồn ngủ)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--modes", default="max,realtime")
    args = ap.parse_args()
    video = args.video or find_video()
    if not video or not os.path.exists(video):
        print("Không tìm thấy video. Chạy: python tools\\bench_pipeline.py --video <đường dẫn .avi/.mp4>")
        sys.exit(2)
    frames = load_frames(video)
    import cv2
    res = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "ram_gb": ram_total_gb(),
                       "os": platform.platform(), "python": platform.python_version(),
                       "numpy": np.__version__, "opencv": cv2.__version__},
           "video": {"path": video, "frames_loaded": len(frames),
                     "size": [int(frames[0].shape[1]), int(frames[0].shape[0])]},
           "config": {"seconds": args.seconds, "fps": args.fps}}
    try:
        import mediapipe
        res["machine"]["mediapipe"] = mediapipe.__version__
    except Exception:
        pass
    print(f"Máy: {res['machine']['cpu']} · {os.cpu_count()} luồng · RAM {res['machine']['ram_gb']} GB")
    print(f"Video: {video} ({len(frames)} khung, {frames[0].shape[1]}x{frames[0].shape[0]}), "
          f"mô phỏng {args.seconds:.0f} s @ {args.fps:.0f} khung/s")
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        print(f"\n=== chế độ {mode} ===", flush=True)
        r = run_mode(frames, args.fps, args.seconds, realtime=(mode == "realtime"))
        res[mode] = r
        for k, v in r.items():
            print(f"  {k:32s} {v:.3f}" if isinstance(v, float) else f"  {k:32s} {v}")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    out = os.path.join(ROOT, "logs", f"bench_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã lưu {out}")


if __name__ == "__main__":
    main()
