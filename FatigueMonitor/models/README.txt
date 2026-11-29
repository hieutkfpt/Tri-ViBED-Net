Thư mục MÔ HÌNH của app (bản 2026-10 — numpy thuần, dùng chung Windows + macOS).

TẠO BẰNG (trên máy Windows có dữ liệu nghiên cứu):
    VibedNet\ViBED-Net\research_v2\EXPORT_APP_MODELS.bat
Script ghi thẳng vào thư mục này:
    drowsy_hgb.npz     Buồn ngủ — HGB stats-80 hiệu chỉnh theo người (UTA, CV theo người:
                       đoạn 10 s 0,558 · cửa sổ 1 phút 0,580 · cả video 0,643)
    drowsy_lstm.npz    Buồn ngủ — LSTM sinh lý + stats, hiệu chỉnh (đối chiếu: 0,552)
    yawn_lstm.npz      Ngáp — YawDD biến thể F (CV theo người 0,8999 ± 0,0105)
    drowsy_global.npz  thống kê chung để chặn dưới độ lệch chuẩn khi hiệu chỉnh
    manifest.json      nguồn gốc + sai số tự kiểm numpy ↔ sklearn/torch

KIỂM TRA:  python tools/check_models.py

SANG MACBOOK: copy NGUYÊN thư mục FatigueMonitor (kể cả models/) rồi chạy setup_mac.command.

TUỲ CHỌN — chống giả mạo kết cấu:
minifasnet_v2_2.7_80x80.onnx  — mô hình MiniFASNet cho LivenessDetector, tín hiệu ④.
  Thiếu file này app vẫn chạy bằng chớp mắt + cử động cơ mặt + độ sâu 3D.
  Tạo file:
    1. git clone https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
    2. python tools/export_minifasnet_onnx.py --repo <thư mục vừa clone>   (cần torch)
    3. python -m pip install onnxruntime
    4. python tools/check_liveness_model.py      (mặt thật > 0,8 · ảnh < 0,3)
