# Where each result comes from

All folders are under `VibedNet/ViBED-Net/research_v2/runs/`. Stage names refer to
`research_v2/run_paper.py`. "3 × 5" means three subject-disjoint partitions (seeds 42, 7,
2024) times five folds; "first partition" means seed 42 only.

| Paper item | Run folder(s) | Main file(s) | Stage |
|---|---|---|---|
| Model-selection rule (fixed before any comparison) | `20261125_223712_p0_rule` | `metrics.json` | `p0_rule` |
| YawDD results table, upper block (3 × 5) | `20261125_224056_p0_fusion`, `20261125_224439_p0_gated` | `fusion_yawdd.json`, `gated.json`, `preds_yawdd_*.csv` | `p0_fusion`, `p0_gated` |
| YawDD results table, lower block: deep models (first partition) | `20261020_210806_yawdd_subject_deep` | `metrics.json` | `yawdd_subject` |
| YawDD results table, lower block: logistic regression rows | `20261020_205840_yawdd_subject_shallow` | `metrics.json` | `shallow` |
| UTA-RLDD results table, upper block (3 × 5; clip, 1-min and video level) | `20261125_224056_p0_fusion`, `20261125_224439_p0_gated` | `fusion_uta.json`, `gated.json`, `preds_uta_*.csv` | `p0_fusion`, `p0_gated` |
| UTA-RLDD results table, lower blocks (first partition) | `20261022_200414_uta_calib_deep`, `20261022_200228_uta_calib_shallow` | `metrics.json` | `uta_calib_deep`, `uta_calib_shallow` |
| Paired comparisons (Wilcoxon, Nadeau–Bengio), Friedman/Nemenyi, critical-difference figure | `20261125_231949_p0_stats` | `stats.json`, `selection_result.json`, `cd_*.pdf` | `p0_stats` |
| Figure: accuracy by stream configuration | as the two results tables | — | — |
| DAiSEE table: Tri-ViBED-Net, HGB, majority, bootstrap intervals | `20261129_112151_p1_daisee` | `daisee_anchored.json` | `p1_daisee` |
| DAiSEE table: DaiseeNet, threshold adjustment | `20261108_194828_bcn_daisee_net`, `20261108_194704_bcn_daisee_shallow` | `metrics.json`, `daiseenet_probs.npz` | `bcn_daisee_net`, `bcn_daisee_shallow` |
| DAiSEE table: logistic regression rows | `20261020_205900_daisee_subject_shallow`, `20261108_194704_bcn_daisee_shallow` | `metrics.json` | `shallow`, `bcn_daisee_shallow` |
| DaiseeNet training (before the run logging existed) | `../provenance/daisee_finetune.log`, `daisee_finetune_history.json` | — | Step 0 |
| Published-results table: three-stream LSTM with random clip-level folds (0.993) and the same pipeline with subject-disjoint folds (0.333) | `20261021_200253_uta_cv_chunk`, `20261021_064925_uta_cv_main` | `metrics.json` | `uta_cv_chunk`, `uta_cv_main` |
| Identity probe table | `20261125_223844_p0_identity` | `metrics.json` | `p0_identity` |
| Component ablation table | `20261129_094440_p1_ablate` | `ablate_yawdd.json`, `ablate_uta.json` | `p1_ablate` |
| Frozen gate weights (Proposition 1, experiment with fixed α) | `20261129_095336_p1_alpha` | `metrics.json` | `p1_alpha` |
| Learned gate weights | `20261125_224439_p0_gated` | `gated.json` | `p0_gated` |
| Figure: macro-F1 under simulated degradations | `20261123_115118_robust_report` (+ `robust_setup`, `robust_train`, `robust_daisee`, `robust_yawdd`) | `log.txt`, `../robust_work/report/` | `robust_*` |
| Anchored fusion under degradations | `20261129_095144_p1_robust` | `metrics.json` | `p1_robust` |
| Latency, parameters and FLOPs table | `20261021_100426_latency`, `20261129_094424_p1_cost` | `metrics.json` | `latency`, `p1_cost` |
| FatigueMonitor throughput, CPU and memory | `20261129_085337_app_bench_workstation` | `bench_*.json` | `FatigueMonitor/BENCH_APP.bat` |
| FatigueMonitor footprint and store scaling | `20261128_113300_app_bench_container`, `20261129_094424_p1_cost` | `*.json` | — |
| Models shipped in `FatigueMonitor/models/` | `20261025_162100_export_app_models` | `metrics.json`, `manifest.json` | `export_app_models` |
| UTA-RLDD clip index and features | `20261020_212425_uta_build_manifest` … `20261021_064817_uta_build_verify`, `20261022_154755_uta_series` | `log.txt`, `metrics.json` | `uta_*` |

Figures are drawn by `VibedNet/ViBED-Net/paper_figures/make_figures.py` from the values in
the folders above.
