# -*- coding: utf-8 -*-
"""
shallow_baselines.py — mô hình cơ sở NÔNG trên thống kê sinh lý (chỉ cần numpy + sklearn).

Báo cáo các mốc nông trên CÙNG phép chia với mô hình sâu, kèm mean ± std.

    python shallow_baselines.py --dataset yawdd  --protocol orig
    python shallow_baselines.py --dataset yawdd  --protocol subject
    python shallow_baselines.py --dataset daisee --protocol subject

Đặc trưng:
    stats80 : physio_features.batch_temporal_stats (8 chiều x 5 thống kê x {tín hiệu, đạo hàm})
    mar5    : 5 thống kê (mean,std,min,max,p90) của riêng MAR (chiều 6)
Mô hình: majority, LogReg (chuẩn hoá), LogReg class_weight=balanced, HistGradientBoosting.
Mọi mô hình chỉ fit trên TRAIN (val không dùng) để cùng điều kiện với mô hình sâu.
"""
import os
import argparse

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from rv2_common import Run, metrics, aggregate, load_pickle, REPO
from physio_features import batch_temporal_stats

MAR_DIM = 6
MAR5_IDX = [MAR_DIM + 8 * s for s in range(5)]       # mean,std,min,max,p90 của MAR


def models(seed):
    return {
        "logreg_mar5": ("mar5", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
        "logreg_stats80": ("stats80", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
        "logreg_bal_stats80": ("stats80", make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))),
        "hgb_stats80": ("stats80", HistGradientBoostingClassifier(random_state=seed)),
    }


def load_dataset(name, protocol):
    if name == "yawdd":
        import yawdd_data as D
        meta = D.load_meta()
        eye = D.load_stream("eye")
        folds = D.get_folds(meta, protocol)
        return eye, meta["labels"], [str(c) for c in meta["chunk_ids"]], folds, D.NUM_CLASSES
    if name == "daisee":
        fr = os.path.join(REPO, "daisee_frames")
        sp = load_pickle(os.path.join(fr, "subject_split.pkl"))
        eye = np.asarray(load_pickle(os.path.join(fr, "daisee_eye_all.pkl")), dtype=np.float32)
        y = np.asarray(sp["labels"], dtype=int)
        if protocol != "subject":
            raise ValueError("DAiSEE: chỉ dùng phép chia theo người (subject_split.pkl)")
        folds = [{"train": np.asarray(sp["train"]), "val": np.asarray(sp["val"]),
                  "test": np.asarray(sp["test"])}]
        subj = np.asarray(sp["subjects"])
        for f in folds:
            assert not (set(subj[f["train"]]) & set(subj[f["test"]]))
        return eye, y, list(sp["clip_ids"]), folds, int(sp["n_classes"])
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["yawdd", "daisee"], required=True)
    ap.add_argument("--protocol", choices=["orig", "subject"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024, 1, 2])
    args = ap.parse_args()

    with Run(f"{args.dataset}_{args.protocol}_shallow", vars(args), __file__,
             extra_files=[os.path.join(REPO, "physio_features.py")]) as run:
        eye, y, ids, folds, K = load_dataset(args.dataset, args.protocol)
        feats = {"stats80": batch_temporal_stats(eye)}
        feats["mar5"] = feats["stats80"][:, MAR5_IDX]
        print(f"N={len(y)}  K={K}  folds={len(folds)}  phân bố lớp={np.bincount(y).tolist()}")

        results = {}
        per_fold = {}
        for fi, f in enumerate(folds):
            tr, te = f["train"], f["test"]
            print(f"\n--- fold {fi}: train={len(tr)} val={len(f['val'])} test={len(te)} ---")
            maj = np.bincount(y[tr], minlength=K).argmax()
            per_fold.setdefault("majority", []).append(metrics(y[te], np.full(len(te), maj), K))
            for seed in args.seeds:
                for mname, (fk, mdl) in models(seed).items():
                    # mô hình tất định (LogReg) chỉ cần chạy 1 seed
                    if mname.startswith("logreg") and seed != args.seeds[0]:
                        continue
                    mdl.fit(feats[fk][tr], y[tr])
                    p = mdl.predict(feats[fk][te])
                    m = metrics(y[te], p, K)
                    per_fold.setdefault(mname, []).append(m)
                    if seed == args.seeds[0]:
                        run.save_preds(f"preds_{mname}_fold{fi}.csv", [ids[i] for i in te],
                                       {"y_true": y[te], "y_pred": p})
                    print(f"  {mname:20s} seed={seed:<5d} acc={m['acc']:.4f} "
                          f"macroF1={m['macro_f1']:.4f} balAcc={m['balanced_acc']:.4f}")
        for mname, lst in per_fold.items():
            results[mname] = {"summary": aggregate(lst), "runs": lst}
        print("\n=== TỔNG HỢP (mean ± std qua fold x seed) ===")
        for mname, r in results.items():
            s = r["summary"]
            print(f"{mname:20s} acc={s['acc']['mean']:.4f}±{s['acc']['std']:.4f} "
                  f"macroF1={s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f} "
                  f"balAcc={s['balanced_acc']['mean']:.4f}±{s['balanced_acc']['std']:.4f}")
        run.finish({"dataset": args.dataset, "protocol": args.protocol, "results": results})


if __name__ == "__main__":
    main()
