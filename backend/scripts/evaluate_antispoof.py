"""Evaluate anti-spoofing on captured frames and choose the liveness threshold.

Read-only: the database is never modified.

Steps:
  1. Read datasets/antispoof/annotations.csv (written by
     capture_antispoof_dataset.py).
  2. For every frame, load the 480px JPEG q=92 the app receives and run the
     app pipeline: YuNet detect -> largest face -> dlib 128-d encoding ->
     squared L2 distance to the user's stored encoding <= 0.36 (face_match).
  3. Run the two ONNX anti-spoofing models on the same largest face box and
     record real_score (mean class-1 softmax probability) and the original
     argmax decision.
  4. Choose the liveness threshold on the calibration split only, with the
     fixed rule: lowest real-user frame rejection subject to pooled
     liveness-only attack frame acceptance <= 5%. Missing score (no face)
     counts as rejected. The 5% limit is applied to the raw liveness scores,
     NOT to liveness AND face match.
  5. Report frame-level and attempt-level results for every decision mode,
     separately for print, phone_photo, phone_video, all_attacks and real,
     on both splits. An attack attempt succeeds if ANY of its frames is
     accepted; a real attempt is rejected only if ALL its frames are rejected.

Outputs:
  results/antispoof_frames.csv   per-frame scores and decisions
  results/antispoof_eval.csv     frame and attempt rates per split/mode/group

Usage (from backend/):
    python scripts/evaluate_antispoof.py
    python scripts/evaluate_antispoof.py --user-id 1
"""

import argparse
import csv
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (BACKEND_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import numpy as np

import antispoof
from core import box_area, detect_faces, encode_faces
from database import get_all_users

DATASET_ROOT = os.path.join(BACKEND_DIR, "datasets", "antispoof")
RESULTS_DIR = os.path.join(BACKEND_DIR, "results")
MATCH_THRESHOLD = 0.36  # squared L2, same as app.py
MAX_ATTACK_ACCEPT = 0.05


def sq_l2(a, b):
    return float(np.sum((np.asarray(a, dtype="float64") -
                         np.asarray(b, dtype="float64")) ** 2))


def load_annotations(csv_path):
    if not os.path.exists(csv_path):
        print(f"No annotations at {csv_path}. Capture a dataset first.")
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate_frames(rows, dataset_root, user_encodings, model,
                    match_threshold):
    frames = []
    for row in rows:
        path = os.path.join(dataset_root, row["frontend_path"])
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"skipping missing frame {path}")
            continue
        locations = detect_faces(bgr)
        face_match = False
        real_score = None
        default_accept = False
        default_label = ""
        distance = ""
        if locations:
            box = max(locations, key=box_area)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            encodings = encode_faces(rgb, [box])
            if encodings:
                distance_val = min(sq_l2(encodings[0], e)
                                   for e in user_encodings)
                distance = f"{distance_val:.4f}"
                face_match = distance_val <= match_threshold
            score = model.predict(bgr, box)
            real_score = score["real_score"]
            default_accept = score["default_accept"]
            default_label = score["default_label"]
        frames.append({
            "attempt_id": row["attempt_id"],
            "split": row["split"],
            "label": row["label"],
            "attack_type": row["attack_type"],
            "person": row.get("person", ""),
            "notes": row.get("notes", ""),
            "frontend_path": row["frontend_path"],
            "faces": len(locations),
            "face_match": face_match,
            "distance": distance,
            "real_score": real_score,
            "default_label": default_label,
            "default_accept": default_accept,
        })
    return frames


def frame_csv_row(frame):
    return {
        **frame,
        "real_score": "" if frame["real_score"] is None
        else f"{frame['real_score']:.6f}",
    }


def print_summary(rows, split):
    print(f"\n=== Split: {split} ===")
    for row in rows:
        print(f"  {row['mode']:30s} {row['group']:12s} "
              f"frames {row['accepted_frames']:3d}/{row['frames']:3d} "
              f"({row['frame_accept_rate']:.2f})  "
              f"attempts {row['accepted_attempts']:2d}/{row['attempts']:2d} "
              f"({row['attempt_accept_rate']:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=None)
    parser.add_argument("--dataset", default=DATASET_ROOT)
    parser.add_argument("--csv", default=None,
                        help="annotations CSV (default <dataset>/annotations.csv)")
    parser.add_argument("--match-threshold", type=float, default=MATCH_THRESHOLD)
    parser.add_argument("--max-attack-accept", type=float,
                        default=MAX_ATTACK_ACCEPT)
    args = parser.parse_args()

    csv_path = args.csv or os.path.join(args.dataset, "annotations.csv")
    users = get_all_users()
    if not users:
        print("No users in the database.")
        return 1
    if args.user_id is not None:
        users = [u for u in users if u["id"] == args.user_id]
        if not users:
            print(f"User id {args.user_id} not found.")
            return 1
    elif len(users) > 1:
        print("Multiple users in the database; pass --user-id.")
        return 1
    user = users[0]
    print(f"User id {user['id']} (stored encoding from database)")

    annotations = load_annotations(csv_path)
    if not annotations:
        return 1
    splits = sorted({r["split"] for r in annotations})
    print(f"Loaded {len(annotations)} frames from {csv_path}; "
          f"splits: {', '.join(splits)}")

    model = antispoof.AntiSpoofModel()
    frames = evaluate_frames(annotations, args.dataset, [user["encoding"]],
                             model, args.match_threshold)

    calib = [f for f in frames if f["split"] == "calibration"]
    if not calib:
        print("No calibration frames; threshold cannot be chosen.")
        return 1

    calib_real = [f["real_score"] for f in calib if f["label"] == "real"]
    calib_attacks = {}
    for f in calib:
        if f["label"] == "attack":
            calib_attacks.setdefault(f["attack_type"], []).append(
                f["real_score"])
    chosen = antispoof.select_threshold(
        calib_real, calib_attacks, args.max_attack_accept)
    threshold = chosen["threshold"]

    print("\n=== Calibration threshold (liveness-only, pooled attack frames) ===")
    print(f"  threshold = {threshold:.6f}")
    print(f"  real frames rejected: {chosen['real_rejected']}/"
          f"{chosen['real_total']} "
          f"({chosen['real_reject_rate']:.4f})")
    print(f"  attack frames accepted: {chosen['attack_accepted']}/"
          f"{chosen['attack_total']} "
          f"({chosen['attack_frame_accept']:.4f})")
    for name, rate in chosen["per_type_attack_accept"].items():
        print(f"    {name:12s} frame accept rate at threshold: {rate:.4f}")
    calib_argmax = [f for f in calib if f["label"] == "attack"
                    and f["default_accept"]]
    print(f"  model default argmax: attack frames accepted "
          f"{len(calib_argmax)}/{chosen['attack_total']} "
          f"({len(calib_argmax) / chosen['attack_total'] if chosen['attack_total'] else 0:.4f})")

    eval_rows = []
    for split in splits:
        split_frames = [f for f in frames if f["split"] == split]
        for mode in antispoof.DECISION_MODES:
            eval_rows.extend(antispoof.summarize_frames(
                split_frames, mode, threshold, split))
    for split in splits:
        print_summary([r for r in eval_rows if r["split"] == split], split)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    frames_path = os.path.join(RESULTS_DIR, "antispoof_frames.csv")
    with open(frames_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(frame_csv_row(frames[0]).keys()))
        writer.writeheader()
        writer.writerows(frame_csv_row(fr) for fr in frames)
    print(f"\nWrote {frames_path}")

    eval_path = os.path.join(RESULTS_DIR, "antispoof_eval.csv")
    with open(eval_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)
    print(f"Wrote {eval_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
