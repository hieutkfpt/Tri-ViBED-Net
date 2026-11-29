# FatigueMonitor benchmarks on a cloud virtual machine (2026-11-28)

Machine: Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical CPUs (cloud virtual machine), Python 3.13, SQLite 3.53.

- `bench_container.json` — NumPy heads of FatigueMonitor (models/ exported 20261025_162119):
  stats-80 0.11 ms, HGB drowsiness 7.6 ms (p95 8.8), yawning LSTM 0.74 ms (p95 0.82) per call;
  dashboard queries on the synthetic demo database (10 employees, 49,583 minute records, 5.98 MB).
- `bench_store_100x92.json` — store scaling: 100 synthetic employees x 92 calendar days
  (3,237,161 minute records, 394 MB, 122 B/record) and dashboard query times (1 / 14 / 90 days).
- Scripts: `bench_heads_container.py`, `bench_store.py` (run against a copy of `FatigueMonitor/` placed at `/tmp/fm`).
