# -*- coding: utf-8 -*-
"""
clean_uta_labels.py
===================
Clean and re-label UTA RLDD 10-second video chunks using MediaPipe Face Mesh
physiological heuristics.

PROBLEM
-------
The raw 10s chunks inherit the macro-label (0=Alert, 1=Low Vigilance, 2=Drowsy)
of their parent 10-minute video. This creates "Noisy Labels": a 10s chunk in the
"Drowsy" folder may show a fully alert face, and a chunk in "Alert" may show a
yawn or closed eyes. Training on these mislabeled chunks degrades the model.

SOLUTION
--------
Process every chunk frame-by-frame with MediaPipe Face Mesh and compute three
physiological proxy metrics:

  1. PERCLOS  : % of frames where EAR (Eye Aspect Ratio) < 0.22  -> eyes closed
  2. Yawning  : max MAR (Mouth Aspect Ratio) across the clip     -> open/yawn mouth
  3. Head nod : variance of the 2D head-pitch proxy
                (Nose->Chin distance) / (Forehead->Nose distance)

Then apply a relabeling filter and COPY only the correctly-labeled chunks into a
new directory ../dataset_uta_cleaned/, preserving the original Train/Validation
(and Test if present) split structure. Original folders are NEVER modified.

THRESHOLDS (documented rationale)
---------------------------------
  EAR_THRESHOLD    = 0.22   Standard drowsiness cutoff. Closed eye when the
                            vertical/horizontal eye aspect ratio drops below
                            this. (Classic PERCLOS literature: ~0.2-0.25.)
  PERCLOS_LOW      = 0.05   If a "drowsy"/"low" chunk has <5% closed frames it
                            is very unlikely to be genuinely drowsy.
  PERCLOS_HIGH     = 0.15   If an "alert" chunk has >15% closed frames it is
                            not genuinely alert.
  MAR_YAWN_MAX     = 0.60   Max MAR value above which a frame is scored as a
                            yawn (wide open mouth). Computed on the full clip.
  MAR_YAWN_MEAN    = 0.50   If the MEAN MAR of a "drowsy"/"low" chunk stays
                            below this, no sustained yawning is present.
  PITCH_VAR_STABLE = 0.002  Variance of the head-pitch proxy below this is
                            considered "completely stable" (no nodding).
                            This is a normalized ratio, so the threshold is
                            small in absolute terms.

RELABELING RULES
----------------
  A. FAKE DROWSY / FAKE LOW -> ALERT
       Original label in {1,2}  AND
         PERCLOS < 5%           AND
         max MAR  < 0.50        AND
         pitch variance < stable threshold
       => genuinely alert face, incorrectly tagged as drowsy/low.
       Copy chunk to class 0 (Alert).

  B. FAKE ALERT -> DROWSY / LOW
       Original label == 0  AND
         ( max MAR > 0.60                       # clear yawn  => strong drowsiness
           OR PERCLOS > 15% )                   # eyes closed often
       => if a clear yawn is present, treat as Drowsy (2) -- yawning is the
          strongest single drowsiness cue. Otherwise (only high PERCLOS, no
          yawn) treat as Low Vigilance (1).
       Copy chunk to class 1 or 2 accordingly.

  C. OTHERWISE
       Keep the original label and copy the chunk unchanged.

NOTE ON SPLITS
--------------
The UTA pipeline in this repo only exposes Train/Validation
(Train/0,1,2 and Validation/0,1,2). There is NO Test folder today. The script
scans the actual folders present under ../dataset_uta/ so that if a Test split
is added later it is handled automatically.

AUTHOR    : (adapted for the ViBED-Net / UTA thesis project)
DATE      : 2026-09-03
"""

import os
import sys
import shutil
import argparse
import multiprocessing
from collections import Counter

import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Working directory is the repo root (VibedNet/ViBED-Net). The dataset lives
# INSIDE the repo root: dataset_uta/ and the cleaned output dataset_uta_cleaned/
# are siblings of the repo root directory (i.e. directly under ViBED-Net).
REPO_ROOT   = os.path.dirname(os.path.abspath(__file__))
UTA_ROOT    = os.path.join(REPO_ROOT, "dataset_uta")
CLEAN_ROOT  = os.path.join(REPO_ROOT, "dataset_uta_cleaned")

# ---------------------------------------------------------------------------
# Heuristic thresholds (rationale in the module docstring above)
# ---------------------------------------------------------------------------
EAR_THRESHOLD    = 0.22    # eye "closed" when EAR < this
MAR_YAWN_MAX     = 0.60    # single-frame max MAR marks a yawn
MAR_YAWN_MEAN    = 0.50    # mean MAR below this => no sustained yawning
PERCLOS_LOW      = 0.05    # <5% closed frames => not drowsy
PERCLOS_HIGH     = 0.15    # >15% closed frames => not alert
PITCH_VAR_STABLE = 0.002   # head-pitch proxy variance below this => stable

# Frames to sample. Each chunk is ~10s; process all frames but cap to bound
# runtime on large corpora (~8.7k chunks total). Downsampling to every frame
# is safe for PERCLOS/EAR/MAR (they are per-frame ratios) but slows things.
# Use 0 to process every frame.
MAX_FRAMES       = 300     # ~10s @ 30fps -> entire chunk; adjust if needed

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh: landmark indices (canonical 468-point topology)
# ---------------------------------------------------------------------------
# Eyes -- each eye described by 6 landmarks.
RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # outer->outer vertical/horizontal ring
LEFT_EYE  = [362, 385, 387, 263, 373, 380]

# Mouth -- inner ring used for Mouth Aspect Ratio (standard MAR landmarks).
#   13  = centre of the upper lip  (inner ring, top)
#   14  = centre of the lower lip  (inner ring, bottom)
#   78  = left  mouth corner       (inner ring)
#   308 = right mouth corner       (inner ring)
MAR_TOP    = 13    # upper lip centre
MAR_BOTTOM = 14    # lower lip centre
MAR_LEFT   = 78    # left mouth corner
MAR_RIGHT  = 308   # right mouth corner

# Head-pitch proxy landmarks.
NOSE_TIP     = 1    # tip of the nose
CHIN         = 152  # chin (lower face extreme)
FOREHEAD_TOP = 10   # upper forehead (approx top of the face)

# ---------------------------------------------------------------------------
def compute_ear(landmarks, img_w, img_h):
    """
    Eye Aspect Ratio (EAR) for one eye.

    EAR = ||p2 - p6|| / (||p1 - p3|| + ||p4 - p5||)

    Vertical distances (between the two horizontal landmarks) over the two
    horizontal distances. EAR ~ constant when open, drops sharply when closed.
    Averaged over both eyes.
    """
    def dist(pts):
        return np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])

    def eye_ear(idx_list):
        pts = np.array([[landmarks[i].x * img_w, landmarks[i].y * img_h]
                        for i in idx_list])
        # vertical distances: p1-p5, p2-p4 ; horizontal: p0-p3
        vertical1 = dist([pts[1], pts[5]])
        vertical2 = dist([pts[2], pts[4]])
        horizontal = dist([pts[0], pts[3]])
        if horizontal == 0:
            return 0.0
        return (vertical1 + vertical2) / (2.0 * horizontal)

    return (eye_ear(RIGHT_EYE) + eye_ear(LEFT_EYE)) / 2.0


def compute_mar(landmarks, img_w, img_h):
    """
    Mouth Aspect Ratio (MAR). Same geometric idea as EAR but for the mouth.
    A yawn opens the mouth widely -> vertical opening grows -> MAR rises.

    MAR = |upper_lip_centre - lower_lip_centre| / |left_corner - right_corner|

    Vertical distance (lip separation) over horizontal distance (mouth width).
    During a yawn the vertical distance grows while the width stays roughly
    constant, so MAR increases sharply (typically >0.6).
    """
    def pt(i):
        return np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])

    vertical   = np.hypot(*(pt(MAR_BOTTOM) - pt(MAR_TOP)))
    horizontal = np.hypot(*(pt(MAR_RIGHT) - pt(MAR_LEFT)))
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def compute_pitch_proxy(landmarks, img_w, img_h):
    """
    Head-pitch proxy ratio (dimensionless).

    ratio = dist(nose->chin) / dist(forehead->nose)

    When the head tilts down (nodding forward) the nose-to-chin vertical
    projection compresses relative to forehead-to-nose, changing the ratio.
    The VARIANCE of this ratio over the clip is the nod/nodding-strength
    proxy used by the filter. A stable head has near-constant ratio (low var).
    """
    def pt(i):
        return np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])

    nose_to_chin = np.hypot(*(pt(CHIN) - pt(NOSE_TIP)))
    fore_to_nose = np.hypot(*(pt(NOSE_TIP) - pt(FOREHEAD_TOP)))
    if fore_to_nose == 0:
        return 1.0
    return nose_to_chin / fore_to_nose


def analyze_chunk(video_path, progress_cb=None):
    """
    Run MediaPipe Face Mesh over a video chunk and return the aggregated
    physiological metrics.

    Returns a dict:
      {
        "ear_list"        : [float,...],   # EAR per sampled frame
        "mar_list"        : [float,...],   # MAR per sampled frame
        "pitch_list"      : [float,...],   # pitch proxy per sampled frame
        "frames_processed": int,           # how many frames had a detected face
      }
    A chunk with zero detected faces returns None (caller decides the label).
    """
    mp_face_mesh = mp.solutions.face_mesh

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0

    ear_list, mar_list, pitch_list = [], [], []
    frames_seen = 0

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,          # driver cockpit: expect one primary face
        refine_landmarks=True,    # needed for iris/eye landmarks (468 topology)
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_seen += 1

            if MAX_FRAMES and frames_seen > MAX_FRAMES:
                break

            # MediaPipe expects RGB. cv2 reads BGR.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                ear_list.append(compute_ear(lm, width, height))
                mar_list.append(compute_mar(lm, width, height))
                pitch_list.append(compute_pitch_proxy(lm, width, height))

            if progress_cb:
                progress_cb()

    cap.release()

    if not ear_list:
        return None  # no face ever detected -> cannot judge, keep original label

    return {
        "ear_list": ear_list,
        "mar_list": mar_list,
        "pitch_list": pitch_list,
        "frames_processed": len(ear_list),
    }


def decide_label(original_label, metrics):
    """
    Apply the relabeling filter.

    original_label : int in {0,1,2}
    metrics        : dict from analyze_chunk() (already non-None)

    Returns the (possibly unchanged) target class as int.
    """
    ear = np.asarray(metrics["ear_list"])
    mar = np.asarray(metrics["mar_list"])
    pitch = np.asarray(metrics["pitch_list"])

    perclos    = float(np.mean(ear < EAR_THRESHOLD))   # fraction of closed frames
    max_mar    = float(np.max(mar))
    pitch_var  = float(np.var(pitch))                   # head-nod strength proxy

    # ---- Rule A: fake drowsy / fake low -> alert --------------------------
    if original_label in (1, 2):
        if (perclos < PERCLOS_LOW
                and max_mar < MAR_YAWN_MEAN
                and pitch_var < PITCH_VAR_STABLE):
            return 0  # genuinely alert face, mislabeled as drowsy/low

    # ---- Rule B: fake alert -> drowsy/low ---------------------------------
    if original_label == 0:
        if max_mar > MAR_YAWN_MAX:
            return 2  # clear yawn => strongest drowsiness cue
        if perclos > PERCLOS_HIGH:
            return 1  # high eye-closure without yawn => low vigilance

    # ---- Rule C: otherwise keep original label ----------------------------
    return original_label


def _process_one(args):
    """
    Top-level worker for one video chunk (must be picklable for Pool).
    Runs MediaPipe in its own process, decides the corrected label, copies the
    file to the cleaned output, and returns a stats record.

    args : tuple (src_path, out_split_dir, orig_cls)
    Returns dict {orig, new, moved} or None if the file could not be read.
    """
    src_path, out_split_dir, orig_cls = args

    try:
        metrics = analyze_chunk(src_path)
    except Exception as exc:  # never crash the whole run on a corrupt video
        print(f"  ! error {os.path.basename(src_path)}: {exc}", file=sys.stderr)
        metrics = None

    if metrics is None:
        new_cls = orig_cls  # no face / unreadable -> keep original label
    else:
        new_cls = decide_label(orig_cls, metrics)

    # Copy the chunk into the corrected class folder.
    out_dir = os.path.join(out_split_dir, str(new_cls))
    os.makedirs(out_dir, exist_ok=True)
    try:
        shutil.copy2(src_path, os.path.join(out_dir, os.path.basename(src_path)))
    except Exception as exc:
        print(f"  ! copy failed {os.path.basename(src_path)}: {exc}", file=sys.stderr)
        return None

    return {"orig": orig_cls, "new": new_cls}


def process_split(split_dir, out_split_dir, split_name, workers=4, global_pbar=None):
    """
    Process one split folder (e.g. dataset_uta/Train) containing class 0/1/2.
    Copies each chunk into the cleaned output with the corrected label,
    processing multiple videos in parallel (one MediaPipe per worker process).

    Returns a per-class stats dict and a Counter of relabel transitions.
    """
    stats = {}            # {original_class: {"in": n, "kept": n, "moved": ...}}
    transitions = Counter()  # "2->0", "1->0", "0->2", "0->1", etc.

    # Build the full list of (src, out_dir, orig_cls) tasks for this split.
    tasks = []
    for class_name in sorted(os.listdir(split_dir)):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        orig_cls = int(class_name)
        stats[orig_cls] = {"in": 0, "kept": 0, "moved": {}}
        for f in os.listdir(class_dir):
            p = os.path.join(class_dir, f)
            if os.path.isfile(p) and f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                tasks.append((p, out_split_dir, orig_cls))

    # Process in parallel.
    with multiprocessing.Pool(processes=workers) as pool:
        for res in tqdm(pool.imap_unordered(_process_one, tasks),
                        total=len(tasks),
                        desc=f"{split_name}",
                        unit="chunk",
                        file=sys.stdout):
            if res is None:
                continue
            orig_cls = res["orig"]
            new_cls = res["new"]

            stats[orig_cls]["in"] += 1
            if new_cls == orig_cls:
                stats[orig_cls]["kept"] += 1
            else:
                stats[orig_cls]["moved"].setdefault(new_cls, 0)
                stats[orig_cls]["moved"][new_cls] += 1
                transitions[f"{orig_cls}->{new_cls}"] += 1

            if global_pbar is not None:
                global_pbar.update(1)

    return stats, transitions


def main():
    parser = argparse.ArgumentParser(
        description="Clean & re-label UTA RLDD video chunks with MediaPipe heuristics.")
    parser.add_argument("--source", default=UTA_ROOT,
                        help="Source dataset root (default: ../dataset_uta)")
    parser.add_argument("--output", default=CLEAN_ROOT,
                        help="Cleaned output root (default: ../dataset_uta_cleaned)")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Force CPU for MediaPipe (else uses CUDA if available)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Number of parallel worker processes (default: min(4, n_cores))")
    args = parser.parse_args()

    src_root = args.source
    out_root = args.output

    if not os.path.isdir(src_root):
        sys.exit(f"Source directory not found: {src_root}")

    print(f"Source dataset : {src_root}")
    print(f"Cleaned output : {out_root}")

    # Discover splits present (Train/Validation/Test ...). Fall back to any
    # subdir that itself contains class folders 0/1/2.
    splits = []
    for name in sorted(os.listdir(src_root)):
        p = os.path.join(src_root, name)
        if os.path.isdir(p) and not name.startswith("."):
            classes = [d for d in os.listdir(p)
                       if os.path.isdir(os.path.join(p, d)) and d in ("0", "1", "2")]
            if classes:
                splits.append((name, p, classes))

    if not splits:
        sys.exit(f"No Train/Validation/Test splits found under {src_root}")

    # Estimate total chunk count for the global progress bar.
    total = 0
    for _, split_path, classes in splits:
        for c in classes:
            cp = os.path.join(split_path, c)
            total += sum(1 for f in os.listdir(cp)
                         if os.path.isfile(os.path.join(cp, f))
                         and f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")))
    print(f"Total chunks to process : {total}")

    grand_stats = {}
    grand_trans = Counter()

    with tqdm(total=total, desc="TOTAL", unit="chunk", file=sys.stdout) as global_pbar:
        for split_name, split_path, classes in splits:
            out_split = os.path.join(out_root, split_name)
            os.makedirs(out_split, exist_ok=True)
            st, tr = process_split(split_path, out_split, split_name,
                                   workers=args.workers, global_pbar=global_pbar)
            grand_stats[split_name] = st
            grand_trans.update(tr)

    # ---- Report ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("RELABELING REPORT")
    print("=" * 70)
    for split_name, st in grand_stats.items():
        print(f"\n--- Split: {split_name} ---")
        for cls in sorted(st.keys()):
            s = st[cls]
            moved_parts = ", ".join(f"{k}: {v}" for k, v in s["moved"].items()) or "none"
            print(f"  class {cls}: in={s['in']}, kept={s['kept']}, "
                  f"relabeled -> {moved_parts}")

    print("\n--- Total transitions ---")
    if grand_trans:
        for k, v in grand_trans.most_common():
            print(f"  {k}: {v}")
    else:
        print("  (no chunk was relabeled)")

    print(f"\nDone. Cleaned dataset written to: {out_root}")


if __name__ == "__main__":
    main()