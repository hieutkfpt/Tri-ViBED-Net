# FatigueMonitor

Desktop application built on the physiological path of Tri-ViBED-Net (the deployed form
with `w = 0`). It reads a webcam or a video file, computes eight facial signals per frame
with MediaPipe Face Mesh, and reports drowsiness, yawning and a 0–100 focus score in real
time. It runs on a CPU and uses only NumPy for inference (no PyTorch at run time).

The interface is in Vietnamese.

## What it stores

No image, video or landmark is written to disk. For each employee and minute the local
SQLite database keeps only aggregated scores and event counts (see the per-minute record
table in the paper). The manager pages aggregate over hours, days and teams; every manager
page states that the scores are trend indicators and must not be used to evaluate or
discipline individuals.

## Run

Windows (Python 3.10 recommended):

```
py -3.10 -m pip install -r requirements.txt
run_windows.bat
```

macOS: `setup_mac.command`, then `run_mac.command` (see `HUONG_DAN_MAC.md`).

| Script | Purpose |
|---|---|
| `run_windows.bat` | start the application (picks a Python that has the packages) |
| `SEED_DEMO.bat` | create a **synthetic** company (30 fictional employees, 60 days) for the manager pages; `python tools/seed_demo.py --delete` removes it |
| `RESET_ADMIN.bat` | reset the manager (admin) password; data are kept |
| `BENCH_APP.bat` | headless benchmark: frame rate, CPU and memory on a recorded video |
| `tools/check_models.py` | check the exported models: files, NumPy-vs-research export error, a simulated 3-minute run |

`config.json` holds the default settings (camera, thresholds, alert behaviour). Set
`camera.file_path` to replay a recorded video instead of a webcam.

## Models

`models/` contains the NumPy exports of the research models (drowsiness: gradient
boosting on stats-80 with per-subject alert calibration; yawning: LSTM on the eight
signals plus stats-80). They are produced by `research_v2/export_app_models.py`; their
provenance is in `manifest.json` and in run `20261025_162100_export_app_models`.

The optional MiniFASNet texture anti-spoofing model is third-party and not included; see
`models/README.txt`. Without it, liveness is checked by blinking, facial motion and 3-D
depth cues.

## Limitations

For a new user the drowsiness verdict matches the true state for about 58% of the minutes
(three classes), so single minutes are not meaningful. The application has been tested
with recorded videos and synthetic data only; any use with employees requires their
written consent and approval by an ethics committee or data-protection officer.
