# -*- coding: utf-8 -*-
"""
check_models.py — Kiểm tra thư mục models/ TRƯỚC buổi demo (Windows hoặc macOS).

    python tools/check_models.py                 (Windows)
    .venv-mac/bin/python tools/check_models.py   (macOS)

Kiểm tra:
  1. Đủ tệp, manifest hợp lệ, sai số tự kiểm numpy ↔ sklearn/torch lúc xuất ≤ 1e-4.
  2. Chạy thử từng mô hình trên dữ liệu giả, đo thời gian suy luận trên máy này.
  3. Mô phỏng 3 phút: 2 phút đo mức nền + 1 phút chạy — đầu Buồn ngủ phải ra kết luận.
Không cần camera, không cần PySide6.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.config import MODELS_DIR  # noqa: E402
from app.core.drowsiness import DrowsinessEstimator  # noqa: E402
from app.core.model_zoo import load_app_models, temporal_stats  # noqa: E402


def main() -> int:
    print(f"Python {sys.version.split()[0]} · numpy {np.__version__} · {sys.platform}")
    print(f"Thư mục mô hình: {MODELS_DIR}\n")
    am = load_app_models(MODELS_DIR)
    m = am.manifest or {}
    if m:
        print(f"export_id {m.get('export_id')} · sklearn lúc xuất {m.get('sklearn')} · "
              f"numpy lúc xuất {m.get('numpy')}")
        print("tự kiểm (sai số tuyệt đối lớn nhất):",
              json.dumps(m.get("selfcheck", {}), ensure_ascii=False))
        cv = m.get("drowsy_hgb_cv_rerun")
        if cv:
            print(f"CV lại HGB: đoạn {cv['chunk_acc_mean']:.3f} ± {cv['chunk_acc_std']:.3f} · "
                  f"1 phút {cv['minute_acc_mean']:.3f} · khớp research: {cv['matches_research']}")
        y = m.get("yawn") or {}
        if y:
            print(f"Ngáp: {y.get('checkpoint')} · test fold 0 {y.get('fold0_test_acc')}")
    for k, v in am.errors.items():
        print(f"  ❌ {k}: {v}")
    print()

    rng = np.random.default_rng(0)
    seq = (0.3 + 0.01 * rng.standard_normal((60, 8))).astype(np.float32)
    ok = True
    if am.drowsy_hgb is not None:
        z = rng.standard_normal((1, 80))
        t0 = time.perf_counter()
        for _ in range(20):
            p = am.drowsy_hgb.predict_proba(z)
        print(f"  ✔ HGB Buồn ngủ  : {(time.perf_counter() - t0) / 20 * 1000:.2f} ms · p={np.round(p[0], 3)}")
    else:
        ok = False
    for name, net in (("LSTM Buồn ngủ", am.drowsy_lstm), ("LSTM Ngáp    ", am.yawn)):
        if net is None:
            print(f"  –  {name}: không có")
            continue
        t0 = time.perf_counter()
        for _ in range(20):
            p = net.predict_proba([seq[None].astype(np.float64),
                                   temporal_stats(seq)[None].astype(np.float64)])
        print(f"  ✔ {name}: {(time.perf_counter() - t0) / 20 * 1000:.2f} ms · p={np.round(p[0], 3)}")
    if am.yawn is None:
        ok = False

    if am.has_drowsy:
        est = DrowsinessEstimator(am, calib_seconds=120)
        est.start_calibration()
        t, fps = 0.0, 30.0
        for i in range(int(180 * fps)):
            ear = 0.28 + 0.01 * rng.standard_normal()
            if rng.random() < 0.01:
                ear = 0.08
            ph = np.array([.45, .5, .55, .5, ear, ear, .2, 1.0], np.float32)
            st = est.push(t, ph, True)
            t += 1 / fps
        h = est.head_output()
        print(f"\n  Mô phỏng 3 phút: giai đoạn '{st.phase}', {st.minute_chunks} đoạn trong cửa sổ "
              f"1 phút -> {h.pred_name if h else 'chưa kết luận'}")
        ok = ok and h is not None
    print("\n" + ("SẴN SÀNG DEMO." if ok and not am.errors else "CẦN XỬ LÝ CÁC MỤC ❌ Ở TRÊN."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
