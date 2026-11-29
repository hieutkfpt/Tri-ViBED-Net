# -*- coding: utf-8 -*-
"""
run_paper.py - run, in order, every experiment whose results are reported in the paper.

Each stage writes research_v2/runs/<timestamp>_<name>/ (config, log, metrics, predictions,
copies of the scripts). A finished stage leaves _stages_paper/<stage>.done and is skipped
when the script is started again, so the run can be interrupted and resumed.

    python run_paper.py                    # everything (about 40-50 h on one RTX 4060)
    python run_paper.py --only p0_fusion   # one stage
    python run_paper.py --from p0_rule     # from a stage onwards
    python run_paper.py --list

Prerequisites (see README.md, "Reproducing the paper"): datasets in place, YawDD features,
DAiSEE eye features + frames + subject split, and the fine-tuned DaiseeNet checkpoint.
"""
import os
import sys
import glob
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ST = os.path.join(HERE, "_stages_paper")
RUNS = os.path.join(HERE, "runs")

STAGES = [
    # --- UTA-RLDD: rebuild clip index, landmarks and deep features from the raw clips (~9 h)
    ("uta_manifest", [["uta_build.py", "manifest"]]),
    ("uta_extract", "PARALLEL"),                       # rules (CPU) in parallel with features (GPU)
    ("uta_merge", [["uta_build.py", "merge"], ["uta_build.py", "verify"]]),
    ("uta_series", [["uta_series.py", "--workers", "6"]]),   # full-frame-rate eye/mouth series
    # --- baselines and models from the first partition (rows marked with a dagger)
    ("shallow", [["shallow_baselines.py", "--dataset", "yawdd", "--protocol", "subject"],
                 ["shallow_baselines.py", "--dataset", "daisee", "--protocol", "subject"]]),
    # --- control: the same three-stream LSTM with subject-disjoint vs random clip-level folds
    ("uta_cv_main", "UTA:main"),
    ("uta_cv_chunk", "UTA:chunk"),
    ("yawdd_subject", [["yawdd_deep.py", "--protocol", "subject"]]),
    ("uta_calib_shallow", [["uta_calib.py", "--part", "shallow"]]),
    ("uta_calib_deep", "CALIB:deep"),
    ("latency", [["latency_bench.py"]]),
    # --- DAiSEE: threshold adjustment, DaiseeNet probabilities
    ("bcn_daisee_shallow", [["bao_cao_nhanh.py", "--part", "daisee_shallow"]]),
    ("bcn_daisee_net", [["bao_cao_nhanh.py", "--part", "daisee_net"]]),
    # --- models shipped with FatigueMonitor
    ("export_app_models", [["export_app_models.py"]]),
    # --- robustness to degraded input (~19 h)
    ("robust_setup", [["robust_case.py", "setup"]]),
    ("robust_train", [["robust_case.py", "train"]]),
    ("robust_daisee", [["robust_case.py", "daisee"]]),
    ("robust_yawdd", [["robust_case.py", "yawdd"]]),
    ("robust_report", [["robust_case.py", "report"]]),
    # --- main experiments: selection rule is written BEFORE any comparison is computed
    ("p0_rule", [["paper_p0.py", "--part", "rule"]]),
    ("p0_identity", [["paper_p0.py", "--part", "identity"]]),
    ("p0_fusion", [["paper_p0.py", "--part", "fusion"]]),
    ("p0_gated", [["paper_p0.py", "--part", "gated"]]),
    ("p0_stats", [["paper_p0.py", "--part", "stats"]]),
    ("p1_cost", [["paper_p1.py", "--part", "cost"]]),
    ("p1_ablate", [["paper_p1.py", "--part", "ablate"]]),
    ("p1_robust", [["paper_p1.py", "--part", "robust"]]),
    ("p1_alpha", [["paper_p1.py", "--part", "alpha"]]),
    ("p1_daisee", [["paper_p1.py", "--part", "daisee"]]),
]


def run_cmd(args, log):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    print(f"  $ python {' '.join(args)}", flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ python {' '.join(args)}  [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
        fh.flush()
        p = subprocess.run([PY] + args, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return p.returncode


def run_parallel(log):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    la, lb = log.replace(".log", "_rules.log"), log.replace(".log", "_features.log")
    print("  $ python uta_build.py rules --workers 6   (parallel)", flush=True)
    print("  $ python uta_build.py features", flush=True)
    with open(la, "a", encoding="utf-8") as fa, open(lb, "a", encoding="utf-8") as fb:
        pa = subprocess.Popen([PY, "uta_build.py", "rules", "--workers", "6"], cwd=HERE,
                              stdout=fa, stderr=subprocess.STDOUT, env=env)
        pb = subprocess.Popen([PY, "uta_build.py", "features"], cwd=HERE,
                              stdout=fb, stderr=subprocess.STDOUT, env=env)
        ra, rb = pa.wait(), pb.wait()
    return ra or rb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for name, _ in STAGES:
            print(name)
        return
    os.makedirs(ST, exist_ok=True)
    active = args.start is None
    for name, cmds in STAGES:
        if args.start and name == args.start:
            active = True
        if not active or (args.only and name != args.only):
            continue
        done = os.path.join(ST, f"{name}.done")
        if os.path.exists(done) and not args.only:
            print(f"[skip] {name} (done)")
            continue
        log = os.path.join(ST, f"{name}.log")
        t0 = time.time()
        print(f"\n[{time.strftime('%H:%M:%S')}] === {name} ===", flush=True)
        if cmds == "PARALLEL":
            rc = run_parallel(log)
        elif isinstance(cmds, str) and cmds.startswith("UTA:"):
            grid = cmds.split(":")[1]
            cands = sorted(d for d in glob.glob(os.path.join(RUNS, f"*_uta_cv_{grid}"))
                           if not os.path.exists(os.path.join(d, "metrics.json")))
            rc = run_cmd(["uta_cv.py", "--grid", grid] + (["--resume", cands[-1]] if cands else []), log)
        elif isinstance(cmds, str) and cmds.startswith("CALIB:"):
            part = cmds.split(":")[1]
            cands = sorted(d for d in glob.glob(os.path.join(RUNS, f"*_uta_calib_{part}"))
                           if not os.path.exists(os.path.join(d, "metrics.json")))
            rc = run_cmd(["uta_calib.py", "--part", part] + (["--resume", cands[-1]] if cands else []), log)
        else:
            rc = 0
            for c in cmds:
                rc = run_cmd(c, log)
                if rc:
                    break
        if rc:
            print(f"Stage {name} FAILED (exit code {rc}). See {log}", flush=True)
            sys.exit(rc)
        with open(done, "w") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ({(time.time() - t0) / 60:.1f} min)\n")
        print(f"  {name} finished after {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
