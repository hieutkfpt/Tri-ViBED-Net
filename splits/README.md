# Fold assignments

All splits are by **subject**: no person appears in more than one of train / validation /
test within a fold.

| File | Rows | Columns |
|---|---|---|
| `yawdd_folds.csv` | 2,773 windows, 90 subjects | `window_id` (`<video>#w<k>`: k-th 4-s window, 2-s stride), `video`, `subject`, `label`, then one column per partition and fold |
| `uta_folds.csv` | 8,777 clips, 48 participants | `clip_path` (10-s clip cut by `uta-data-preprocess.ipynb`), `subject`, `chunk` (index of the clip in its video), `label`, `calibration_clip`, then one column per partition and fold |
| `daisee_split.csv` | 7,919 clips, 101 subjects | `clip_id`, `subject` (first six digits of the clip id), `label`, `role` |

Fold columns are named `rep<seed>_fold<k>` (seeds 42, 7 and 2024; folds 0–4) and contain
`train`, `val` or `test`. In UTA-RLDD, `calib` marks the first third of each participant's
alert video, which is used only for the per-subject baseline and never for training or
testing.

`idx` is the row index used in the prediction files (`preds_*.csv`, column `id`) of
`research_v2/runs/`. `verification.json` records, for every partition and fold, whether the
test set in this file is identical to the test set stored in the predictions of run
`20261125_224056_p0_fusion`, and the scikit-learn version that produced the folds.
