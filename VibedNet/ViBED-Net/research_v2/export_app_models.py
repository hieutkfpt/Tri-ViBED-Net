# -*- coding: utf-8 -*-
"""
export_app_models.py — đóng gói các mô hình TỐT NHẤT của research_v2 cho app FatigueMonitor
(Windows + macOS), dưới dạng mảng numpy thuần (.npz) — app KHÔNG cần torch / sklearn.

Đầu ra (mặc định: <my_jupyter_project>/FatigueMonitor/models/):
  drowsy_hgb.npz     HGB 3 lớp trên stats-80 ĐÃ hiệu chỉnh theo người (UTA, nhãn L0)
                     — cấu hình tốt nhất của uta_calib --part shallow (0,558 / 0,580 / 0,643).
  drowsy_lstm.npz    LSTM physio_stats_cal (giao thức nb_lstm) — mô hình sâu tốt nhất (0,552).
  yawn_lstm.npz      YawDD biến thể F_eye_stats_concat (checkpoint seed 42, fold 0 theo người).
  drowsy_global.npz  thống kê chung của các đoạn hiệu chỉnh -> chặn dưới độ lệch chuẩn.
  manifest.json      nguồn gốc + KẾT QUẢ TỰ KIỂM: dự đoán numpy so với sklearn/torch gốc.

Mô hình cuối được huấn luyện trên TOÀN BỘ 48 người (bỏ các đoạn hiệu chỉnh, đúng như lúc
đánh giá). Con số báo cáo vẫn là con số CV theo người của research_v2 — mô hình cuối không
có tập kiểm tra riêng, nên script CHẠY LẠI CV của HGB để chứng minh đường xử lý ở đây
cho ra đúng 0,558 (lệch > 0,01 -> cảnh báo).

    EXPORT_APP_MODELS.bat                     (khuyến nghị — dùng .venv của research)
    python export_app_models.py --out "D:\\...\\FatigueMonitor\\models"
    python export_app_models.py --skip-lstm   (chỉ HGB + Ngáp, ~1 phút, không cần GPU)
"""
import os
import sys
import glob
import json
import time
import argparse
import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rv2_common import Run, REPO, RUNS, set_seed, metrics, aggregate   # noqa: E402
from physio_features import batch_temporal_stats                      # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(REPO)), "FatigueMonitor", "models")
RESEARCH = {
    "drowsy_hgb": {"run": "runs/20261022_200228_uta_calib_shallow", "feature": "stats80_cal",
                   "chunk_acc": "0.558 ± 0.052", "minute_acc": 0.580, "video_acc": 0.643,
                   "majority": 0.344},
    "drowsy_lstm": {"run": "runs/20261022_200414_uta_calib_deep", "model": "physio_stats_cal",
                    "chunk_acc": 0.552, "minute_acc": 0.571, "video_acc": 0.597},
    "yawn": {"run": "runs/20261020_210806_yawdd_subject_deep", "variant": "F_eye_stats_concat",
             "subject_cv_acc": "0.8999 ± 0.0105"},
}


# ---------------------------------------------------------------------------
# Xuất mô hình -> mảng
# ---------------------------------------------------------------------------
def hgb_to_npz(clf, path):
    """Mọi cây của HistGradientBoostingClassifier -> mảng nối liền (xem app/core/model_zoo.py)."""
    feats, thr, L, R, ml, leaf, val, offs, tcls = [], [], [], [], [], [], [], [0], []
    for it in clf._predictors:
        for k, pred in enumerate(it):
            n = pred.nodes
            if "is_categorical" in n.dtype.names and n["is_categorical"].any():
                raise ValueError("HGB có đặc trưng phân loại — không hỗ trợ")
            feats.append(n["feature_idx"])
            thr.append(n["num_threshold"])
            L.append(n["left"])
            R.append(n["right"])
            ml.append(n["missing_go_to_left"])
            leaf.append(n["is_leaf"])
            val.append(n["value"])
            tcls.append(k)
            offs.append(offs[-1] + len(n))
    np.savez(path,
             feature=np.concatenate(feats).astype(np.int32),
             threshold=np.concatenate(thr).astype(np.float64),
             left=np.concatenate(L).astype(np.int32),
             right=np.concatenate(R).astype(np.int32),
             missing_left=np.concatenate(ml).astype(np.uint8),
             is_leaf=np.concatenate(leaf).astype(np.uint8),
             value=np.concatenate(val).astype(np.float64),
             tree_offsets=np.array(offs, np.int64),
             tree_class=np.array(tcls, np.int32),
             baseline=np.asarray(clf._baseline_prediction, np.float64).reshape(-1),
             n_classes=np.int32(len(clf.classes_)),
             n_features=np.int32(clf.n_features_in_))
    assert list(clf.classes_) == list(range(len(clf.classes_))), clf.classes_


def state_dict_to_npz(state, path):
    arrs = {k: v.detach().cpu().float().numpy() for k, v in state.items()}
    np.savez(path, **arrs)
    return sorted(arrs)


def app_model_zoo(app_root):
    """Nạp app/core/model_zoo.py của app (không cần PySide6) để tự kiểm."""
    import importlib.util
    p = os.path.join(app_root, "app", "core", "model_zoo.py")
    spec = importlib.util.spec_from_file_location("fm_model_zoo", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fm_model_zoo"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Dữ liệu UTA (chỉ luồng sinh lý — không nạp full/face 1280 chiều vào RAM)
# ---------------------------------------------------------------------------
def load_uta(smoke):
    if smoke:
        rng = np.random.default_rng(0)
        n = 48 * 12
        subj = np.repeat(np.arange(1, 49), 12)
        L0 = np.tile(np.repeat([0, 1, 2], 4), 48)
        eye = (rng.random((n, 60, 8)) * 0.1 + 0.25 - 0.03 * L0[:, None, None]).astype(np.float32)
        chunk = np.tile(np.arange(4), n // 4)
        return {"subject": subj, "L0": L0, "chunk": chunk, "eye": eye,
                "stats": batch_temporal_stats(eye)}
    from uta_build import read_index, out_dir
    od = out_dir(False)
    idx = read_index(od)
    ok = idx["feat_ok"] == 1
    rows = np.where(ok)[0]
    d = {k: idx[k][ok] for k in ("subject", "L0", "sample_id", "chunk")}
    # giống hệt uta_cv.load_data: eye.npy lấy theo VỊ TRÍ dòng của index.csv
    d["eye"] = np.ascontiguousarray(np.load(os.path.join(od, "eye.npy"), mmap_mode="r")[rows],
                                    dtype=np.float32)
    d["stats"] = batch_temporal_stats(d["eye"])
    print(f"UTA: {len(rows)} đoạn, {len(np.unique(d['subject']))} người, "
          f"nhãn L0 {np.bincount(d['L0']).tolist()}", flush=True)
    return d


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-lstm", action="store_true", help="bỏ LSTM buồn ngủ (cần GPU ~5 phút)")
    ap.add_argument("--skip-cv", action="store_true", help="bỏ bước chạy lại CV của HGB")
    ap.add_argument("--yawn-ckpt", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    app_root = os.path.dirname(out)
    if not os.path.isfile(os.path.join(app_root, "app", "core", "model_zoo.py")):
        sys.exit(f"Không thấy app FatigueMonitor tại {app_root} — truyền --out <FatigueMonitor>\\models")
    os.makedirs(out, exist_ok=True)
    MZ = app_model_zoo(app_root)

    import uta_calib as C
    from sklearn.ensemble import HistGradientBoostingClassifier
    import sklearn

    cfg = {"out": out, "skip_lstm": args.skip_lstm, "smoke": args.smoke}
    with Run("export_app_models" + ("_SMOKE" if args.smoke else ""), cfg, __file__,
             extra_files=[os.path.join(HERE, "uta_calib.py"), os.path.join(HERE, "uta_cv.py")]) as run:
        export_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        manifest = {"export_id": export_id, "created": export_id, "run_dir": run.dir,
                    "numpy": np.__version__, "sklearn": sklearn.__version__,
                    "research": RESEARCH, "selfcheck": {}}

        # ================= UTA: buồn ngủ =================
        d = load_uta(args.smoke)
        subj, y = d["subject"], d["L0"]
        cal = C.calib_mask(d)
        print(f"đoạn hiệu chỉnh: {int(cal.sum())} (1/3 đầu video Tỉnh táo mỗi người)", flush=True)

        stats = d["stats"].astype(np.float32)
        g_mu_s, g_sd_s = np.nanmean(stats[cal], 0), np.nanstd(stats[cal], 0)
        g = d["eye"][cal].reshape(-1, 8).astype(np.float32)
        g_mu_e, g_sd_e = g.mean(0), g.std(0)
        np.savez(os.path.join(out, "drowsy_global.npz"), mu_stats=g_mu_s, sd_stats=g_sd_s,
                 mu_eye=g_mu_e, sd_eye=g_sd_e, n_calib_chunks=np.int32(cal.sum()))

        X = C.subject_zscore(stats, subj, cal)              # = stats80_cal của research

        # --- (a) chạy lại CV của HGB để chứng minh đường xử lý khớp research ---
        if not args.skip_cv:
            import uta_cv as U
            folds = C.folds_without_calib(d, cal)
            accs, mins = [], []
            for fi, f in enumerate(folds):
                tr, te = f["train"], f["test"]
                m = HistGradientBoostingClassifier(random_state=42).fit(X[tr], y[tr])
                pr = m.predict_proba(X[te])
                lv = C.evaluate_levels(d, te, pr, y)
                accs.append(lv["chunk"]["acc"])
                mins.append(lv["minute"]["acc"])
                print(f"  CV fold {fi}: đoạn {accs[-1]:.3f} · 1 phút {mins[-1]:.3f}", flush=True)
            cv = {"chunk_acc_mean": float(np.mean(accs)), "chunk_acc_std": float(np.std(accs)),
                  "minute_acc_mean": float(np.mean(mins))}
            cv["matches_research"] = bool(abs(cv["chunk_acc_mean"] - 0.558) <= 0.01) or args.smoke
            print(f"CV HGB stats80_cal: {cv['chunk_acc_mean']:.3f} ± {cv['chunk_acc_std']:.3f} "
                  f"(research 0,558 ± 0,052) -> {'KHỚP' if cv['matches_research'] else 'LỆCH!'}",
                  flush=True)
            manifest["drowsy_hgb_cv_rerun"] = cv

        # --- (b) HGB cuối: mọi đoạn không phải hiệu chỉnh ---
        trn = np.where(~cal)[0]
        hgb = HistGradientBoostingClassifier(random_state=42).fit(X[trn], y[trn])
        p_hgb = os.path.join(out, "drowsy_hgb.npz")
        hgb_to_npz(hgb, p_hgb)
        chk = np.random.default_rng(0).choice(len(X), size=min(3000, len(X)), replace=False)
        err = float(np.abs(MZ.HGBPredictor(p_hgb).predict_proba(X[chk])
                           - hgb.predict_proba(X[chk])).max())
        manifest["selfcheck"]["drowsy_hgb"] = err
        manifest["drowsy_hgb"] = {"n_train": int(len(trn)), "n_iter": int(hgb.n_iter_),
                                  "classes": ["Alert", "Low Vigilance", "Drowsy"]}
        print(f"HGB cuối: {len(trn)} đoạn, {hgb.n_iter_} vòng · sai số numpy/sklearn {err:.2e}",
              flush=True)

        # --- (c) LSTM physio_stats_cal ---
        if not args.skip_lstm:
            import torch
            import uta_cv as U
            from sklearn.model_selection import StratifiedGroupKFold
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            seq = C.calibrate_sequences({"eye": d["eye"], "subject": subj}, cal)["eye"]
            D = {"eye": seq, "stats": X, "L0": y}
            sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            a, b = next(sg.split(trn, y[trn], groups=subj[trn]))
            fold = {"train": trn[a], "val": trn[b], "test": trn[b]}
            t0 = time.time()
            _, probs, info, state = U.train_unit(D, fold, "physio_stats", "nb_lstm", "L0", 42,
                                                 device, U.build_torch_modules(),
                                                 1 if args.smoke else None, return_probs=True)
            p_l = os.path.join(out, "drowsy_lstm.npz")
            keys = state_dict_to_npz(state, p_l)
            net = MZ.MultiStreamNet(p_l, ["eye", "stats"])
            vi = fold["val"][:1024]
            # So trên CPU fp32: cuDNN trên GPU có thể dùng TF32 (sai số ~1e-3, không phải lỗi).
            ref_m = U.build_torch_modules()(U.MODELS["physio_stats"], [8, 80])
            ref_m.load_state_dict({k: v.cpu() for k, v in state.items()})
            ref_m.eval()
            with torch.no_grad():
                ref = torch.softmax(ref_m([torch.from_numpy(np.asarray(seq[vi], np.float32)),
                                           torch.from_numpy(X[vi].astype(np.float32))]), 1).numpy()
            mine = net.predict_proba([np.asarray(seq[vi], np.float64), X[vi].astype(np.float64)])
            err = float(np.abs(mine - ref).max())
            manifest["selfcheck_gpu_vs_cpu_lstm"] = float(np.abs(ref - probs[:len(vi)]).max())
            manifest["selfcheck"]["drowsy_lstm"] = err
            vacc = float((probs.argmax(1) == y[fold["val"]]).mean())
            manifest["drowsy_lstm"] = {"n_train": int(len(fold["train"])),
                                       "n_val": int(len(fold["val"])), "val_acc": vacc,
                                       "info": info, "keys": keys, "sec": round(time.time() - t0, 1)}
            print(f"LSTM cuối: val {vacc:.3f} (người chưa thấy) · sai số numpy/torch {err:.2e}",
                  flush=True)

        # ================= YawDD: ngáp =================
        if not args.smoke:
            import torch
            import yawdd_data as YD
            import yawdd_deep as YDp
            Y = YDp.load_ablation_module()
            ck = args.yawn_ckpt
            if ck is None:
                cands = sorted(glob.glob(os.path.join(RUNS, "*_yawdd_subject_deep",
                                                      "ckpt_F_eye_stats_concat_seed42.pt")))
                ck = cands[-1] if cands else None
            meta = YD.load_meta()
            eye_y = YD.load_stream("eye")
            stats_y = batch_temporal_stats(eye_y)
            fold0 = YD.subject_folds(meta)[0]
            if ck is None:
                print("Không thấy checkpoint F -> huấn luyện lại (fold 0 theo người, seed 42)…",
                      flush=True)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                src = YDp.ArraySource(meta)
                Y.load = src.load
                src.fold = fold0
                Y._RAW_CACHE.clear()
                _, _, info, state, dims = YDp.train_eval(Y, ["eye", "stats"], [64, 64], "concat",
                                                         0.0, 0.0, 42, device, Y.EPOCHS)
                ck_desc = "huấn luyện lại trong lần xuất này"
            else:
                obj = torch.load(ck, map_location="cpu")
                state, dims = obj["state_dict"], obj["dims"]
                assert obj["streams"] == ["eye", "stats"] and obj["hiddens"] == [64, 64], obj
                ck_desc = os.path.relpath(ck, HERE)
            model = Y.ConcatMultiStream(Y.build_encoders(["eye", "stats"], dims, [64, 64]),
                                        [64, 64], Y.NUM_CLASSES)
            model.load_state_dict(state)
            model.eval()
            p_y = os.path.join(out, "yawn_lstm.npz")
            keys = state_dict_to_npz(state, p_y)
            te = fold0["test"]
            with torch.no_grad():
                ref = torch.softmax(model([torch.from_numpy(eye_y[te]),
                                           torch.from_numpy(stats_y[te])]), 1).numpy()
            mine = MZ.MultiStreamNet(p_y, ["eye", "stats"]).predict_proba(
                [eye_y[te].astype(np.float64), stats_y[te].astype(np.float64)])
            err = float(np.abs(mine - ref).max())
            acc = float((ref.argmax(1) == meta["labels"][te]).mean())
            manifest["selfcheck"]["yawn"] = err
            manifest["yawn"] = {"checkpoint": ck_desc, "fold0_test_acc": acc,
                                "fold0_test_subjects": sorted(set(meta["subjects"][te].tolist())),
                                "keys": keys,
                                "note": f"YawDD biến thể F · CV theo người 0,8999 ± 0,0105 · "
                                        f"checkpoint này: {acc:.3f} trên người chưa thấy (fold 0)"}
            print(f"Ngáp: {ck_desc} · test fold 0 {acc:.3f} · sai số numpy/torch {err:.2e}",
                  flush=True)

        manifest["drowsy"] = {"note": "HGB stats-80 hiệu chỉnh theo người · CV theo người: "
                                      "đoạn 10 s 0,558 · 1 phút 0,580 · cả video 0,643 "
                                      "(đa số 0,344)"}
        bad = {k: v for k, v in manifest["selfcheck"].items() if not v <= 1e-4}
        manifest["ok"] = not bad
        with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        run.save_json("manifest.json", manifest)
        run.finish({"selfcheck": manifest["selfcheck"], "ok": manifest["ok"],
                    "cv": manifest.get("drowsy_hgb_cv_rerun")})
        print("\n" + ("XONG — app sẵn sàng." if not bad else f"LỖI TỰ KIỂM: {bad}"))
        print(f"Đã ghi vào: {out}")
        return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
