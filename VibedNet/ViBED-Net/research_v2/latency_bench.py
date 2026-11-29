# -*- coding: utf-8 -*-
"""
latency_bench.py — đo TRỰC TIẾP chi phí tính toán (GĐ5): số tham số và độ trễ p50/p95.

Thành phần đo (GPU nếu có, và CPU):
  * EfficientNetV2-L (đóng băng, 600x600, AMP) — 1 ảnh và 2 ảnh (bối cảnh + khuôn mặt / mẫu)
  * MediaPipe Face Mesh (refine_landmarks) trên một khung 600x600 thật của UTA
  * vector 8 chiều + stats-80 (numpy)
  * đầu LSTM ba luồng (60x1280, 60x1280, 60x8) và đầu LSTM chỉ sinh lý (60x8)
  * đầu Transformer ba luồng (để so sánh chi phí)

    python latency_bench.py            (mặc định 200 lần GPU / 30 lần CPU sau khởi động)
    python latency_bench.py --smoke
"""
import os
import time
import glob
import argparse
import importlib.util

import numpy as np

from rv2_common import Run, REPO, set_seed

EXTRACTOR_PATH = os.path.join(REPO, "uta_workspace", "optimized_uta_feature_extractor.py")


def stats_ms(ts):
    a = np.asarray(ts) * 1000.0
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean()), "n": int(len(a))}


def bench(fn, iters, warmup, sync=None):
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return stats_ms(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters-gpu", type=int, default=200)
    ap.add_argument("--iters-cpu", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.iters_gpu, args.iters_cpu = 3, 2

    import cv2
    import torch
    import mediapipe as mp
    from uta_cv import build_torch_modules, MODELS
    from physio_features import batch_temporal_stats

    spec = importlib.util.spec_from_file_location("ext", EXTRACTOR_PATH)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    set_seed(0)

    with Run("latency" + ("_SMOKE" if args.smoke else ""), vars(args), __file__,
             extra_files=[EXTRACTOR_PATH]) as run:
        res = {"cpu_threads": torch.get_num_threads()}
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        # khung thật
        vids = sorted(glob.glob(os.path.join(REPO, "dataset_uta", "Validation", "0", "*.mp4")))[:1]
        frame = None
        if vids:
            cap = cv2.VideoCapture(vids[0])
            ok, fr = cap.read()
            cap.release()
            if ok:
                frame = cv2.cvtColor(cv2.resize(fr, (600, 600), interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2RGB)
        if frame is None:
            frame = np.zeros((600, 600, 3), np.uint8)
        res["frame_source"] = vids[0] if vids else "zeros"

        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                             refine_landmarks=True, min_detection_confidence=0.5)
        res["mediapipe_facemesh_cpu"] = bench(lambda: fm.process(frame),
                                              args.iters_gpu, 10)
        eye_seq = np.random.rand(60, 8).astype(np.float32)
        res["stats80_numpy"] = bench(lambda: batch_temporal_stats(eye_seq[None]), 200, 10)

        build = build_torch_modules()
        heads = {"tri_lstm": MODELS["tri"], "physio_lstm": MODELS["physio"],
                 "tri_transformer": MODELS["tri_tf"]}
        for dev in devices:
            device = torch.device(dev)
            sync = torch.cuda.synchronize if dev == "cuda" else None
            iters = args.iters_gpu if dev == "cuda" else args.iters_cpu
            bb = E.build_model(device)
            res["efficientnet_v2_l_params"] = int(sum(p.numel() for p in bb.parameters()))
            x1 = torch.randn(1, 3, 600, 600, device=device)
            x2 = torch.randn(2, 3, 600, 600, device=device)

            def run_bb(x):
                with torch.no_grad(), torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                    bb(x)
            res[f"backbone_1img_{dev}"] = bench(lambda: run_bb(x1), iters, 5, sync)
            res[f"backbone_2img_{dev}"] = bench(lambda: run_bb(x2), iters, 5, sync)
            del bb
            if dev == "cuda":
                torch.cuda.empty_cache()
            for hname, hs in heads.items():
                dims = [1280 if s in ("full", "face") else 8 for s in hs["streams"]]
                m = build(hs, dims).to(device).eval()
                xs = [torch.randn(1, 60, d_, device=device) for d_ in dims]
                res[f"{hname}_params"] = int(sum(p.numel() for p in m.parameters()))

                def run_h():
                    with torch.no_grad():
                        m(xs)
                res[f"{hname}_{dev}"] = bench(run_h, max(iters, 50), 10, sync)
        for k, v in res.items():
            print(f"{k:32s} {v}")
        run.finish(res)


if __name__ == "__main__":
    main()
