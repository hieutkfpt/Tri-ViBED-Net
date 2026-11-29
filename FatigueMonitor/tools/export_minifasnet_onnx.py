# -*- coding: utf-8 -*-
"""
export_minifasnet_onnx.py — Chuyển trọng số MiniFASNet (.pth) của Silent-Face-Anti-Spoofing sang ONNX.
=======================================================================================================
App KHÔNG đi kèm trọng số chống giả mạo (giấy phép và dung lượng thuộc về repo gốc). Muốn
bật tín hiệu ④ "kết cấu" của LivenessDetector:

  1. Tải mã nguồn repo gốc (Apache-2.0):
        git clone https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
     Trọng số nằm sẵn trong  resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth
  2. Chạy (từ thư mục FatigueMonitor, cần torch — đã có sẵn):
        python tools/export_minifasnet_onnx.py --repo "D:\\duong\\dan\\Silent-Face-Anti-Spoofing"
  3. Cài onnxruntime (CPU là đủ, mô hình chỉ ~0,4 M tham số):
        python -m pip install onnxruntime
  4. Chạy lại app. Thanh trạng thái báo "MiniFASNet: bật". Kiểm tra nhanh bằng
        python tools/check_liveness_model.py

Script dùng ĐÚNG định nghĩa mạng của repo gốc (import trực tiếp), nạp với strict=True,
rồi so đầu ra PyTorch ↔ ONNX trên cùng một đầu vào để chắc chắn bản xuất không sai.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "models", "minifasnet_v2_2.7_80x80.onnx")


def parse_name(fname: str):
    """'2.7_80x80_MiniFASNetV2.pth' -> (80, 80, 'MiniFASNetV2', 2.7) — giống src/utility.py."""
    info = fname.split("_")[0:-1]
    h, w = info[-1].split("x")
    model_type = fname.split(".pth")[0].split("_")[-1]
    scale = None if info[0] == "org" else float(info[0])
    return int(h), int(w), model_type, scale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="thư mục clone Silent-Face-Anti-Spoofing")
    ap.add_argument("--weights", default="resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth",
                    help="đường dẫn .pth (tương đối theo --repo)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    import numpy as np
    import torch

    repo = os.path.abspath(args.repo)
    wpath = args.weights if os.path.isabs(args.weights) else os.path.join(repo, args.weights)
    if not os.path.isfile(wpath):
        print(f"✗ Không thấy trọng số: {wpath}")
        return 1
    sys.path.insert(0, repo)
    try:
        from src.model_lib.MiniFASNet import (MiniFASNetV1, MiniFASNetV1SE, MiniFASNetV2,
                                              MiniFASNetV2SE)
    except ImportError as exc:
        print(f"✗ Không import được định nghĩa mạng từ repo gốc ({exc}).\n"
              f"  Kiểm tra --repo có trỏ đúng thư mục chứa src/model_lib/MiniFASNet.py không.")
        return 1
    mapping = {"MiniFASNetV1": MiniFASNetV1, "MiniFASNetV2": MiniFASNetV2,
               "MiniFASNetV1SE": MiniFASNetV1SE, "MiniFASNetV2SE": MiniFASNetV2SE}

    h, w, mtype, scale = parse_name(os.path.basename(wpath))
    kernel = ((h + 15) // 16, (w + 15) // 16)             # = src/utility.get_kernel
    model = mapping[mtype](conv6_kernel=kernel)
    sd = torch.load(wpath, map_location="cpu", weights_only=True)
    if next(iter(sd)).startswith("module."):
        sd = OrderedDict((k[7:], v) for k, v in sd.items())
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"✓ Nạp {mtype}  đầu vào {h}×{w}  scale khung mặt {scale}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dummy = torch.rand(1, 3, h, w) * 255.0                 # repo gốc đưa pixel 0..255
    torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["logits"],
                      opset_version=11, dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}})
    print(f"✓ Đã ghi {args.out}")

    with torch.no_grad():
        ref = torch.softmax(model(dummy), dim=1).numpy()
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        z = sess.run(None, {"input": dummy.numpy()})[0]
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        print(f"✓ So khớp PyTorch ↔ ONNX: sai khác lớn nhất {np.abs(p - ref).max():.2e}")
    except ImportError:
        print("! Chưa cài onnxruntime — bỏ qua bước so khớp. Cài: python -m pip install onnxruntime")

    if scale is not None and abs(scale - 2.7) > 1e-6:
        print(f"! Mô hình này dùng scale {scale}: đặt  liveness.texture_scale = {scale}  "
              f"và texture_input_size = {h} trong config.json")
    name = os.path.basename(args.out)
    if name != os.path.basename(DEFAULT_OUT):
        print(f"! Tên file khác mặc định: đặt  liveness.texture_model = \"{name}\"  trong config.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
