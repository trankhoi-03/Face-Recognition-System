"""Compare enrollment strategies at the current 0.36 squared-L2 threshold.

Read-only: the database is never modified.

Strategies:
  (a) stored_db      : the encoding currently stored in the database
  (b) one_frontal    : one frontal frame from the enrollment session
  (c) five_poses_min : 5 frames with different poses; distance is the minimum
                       over the 5 enrollment encodings

Enrollment frames are taken from the enrollment session (default
datasets/detection_eval). They are excluded from every test set, so no frame
used for enrollment is ever tested.

Test sets:
  - session 1 (datasets/detection_eval), excluding enrollment frames
  - session 2 (datasets/session2) if present; capture it with:
        python scripts/capture_detection_dataset.py --all --out datasets/session2
    on a different day or with a different lighting setup.

Impostor check: LFW faces (different people) from datasets/public_faces/lfw
(downloaded with scripts/download_lfw_faces.py) are compared against each
strategy; these are non-match distances.

Frames are converted to the frontend format (480px JPEG q=92) before detection
and encoding, matching what the app receives.

Results:
  results/enrollment_strategy_comparison.csv
  results/enrollment_strategy_impostors.csv

Usage:
    python scripts/compare_enrollment_strategies.py
    python scripts/compare_enrollment_strategies.py --user-id <id>
"""

import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from core import box_area, detect_faces, encode_faces
from database import get_all_users

ENROLL_DIR = os.path.join("datasets", "detection_eval")
SESSION2_DIR = os.path.join("datasets", "session2")
LFW_DIR = os.path.join("datasets", "public_faces", "lfw")
RESULTS_DIR = "results"
FRONTEND_WIDTH = 480
FRONTEND_JPEG_QUALITY = 92
THRESHOLD = 0.36
CONDITIONS = ["frontal", "left", "right", "up", "down", "backlit", "glasses"]
POSE_CONDITIONS = ["frontal", "left", "right", "up", "down"]


def to_frontend_jpeg(native_bgr):
    h, w = native_bgr.shape[:2]
    out_h = int(round(h * FRONTEND_WIDTH / w))
    resized = cv2.resize(native_bgr, (FRONTEND_WIDTH, out_h),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized,
                           [cv2.IMWRITE_JPEG_QUALITY, FRONTEND_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def list_frames(condition_dir):
    if not os.path.isdir(condition_dir):
        return []
    names = sorted(n for n in os.listdir(condition_dir)
                   if n.lower().endswith((".jpg", ".jpeg", ".png")))
    return [os.path.join(condition_dir, n) for n in names]


def sq_l2(a, b):
    return float(np.sum((np.asarray(a, dtype="float64") -
                         np.asarray(b, dtype="float64")) ** 2))


def encode_frame(path, frontend_format=True):
    """Return (encoding, locations) using YuNet + largest face, or None."""
    native = cv2.imread(path)
    if native is None:
        return None
    bgr = to_frontend_jpeg(native) if frontend_format else native
    locations = detect_faces(bgr)
    if not locations:
        return None
    largest = max(locations, key=box_area)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    encodings = encode_faces(rgb, [largest])
    if not encodings:
        return None
    return encodings[0], locations


def choose_frontal_frame(enroll_dir):
    """Pick the frontal frame with the largest detected face."""
    best = None
    for path in list_frames(os.path.join(enroll_dir, "frontal")):
        res = encode_frame(path)
        if res is None:
            continue
        enc, locations = res
        if len(locations) != 1:
            continue
        area = box_area(locations[0])
        if best is None or area > best[0]:
            best = (area, path, enc)
    return None if best is None else (best[1], best[2])


def choose_pose_frames(enroll_dir):
    """Pick one frame per pose condition (first with exactly one face)."""
    chosen = []
    for cond in POSE_CONDITIONS:
        for path in list_frames(os.path.join(enroll_dir, cond)):
            res = encode_frame(path)
            if res is None:
                continue
            enc, locations = res
            if len(locations) != 1:
                continue
            chosen.append((cond, path, enc))
            break
    return chosen


def evaluate_strategy(test_dir, test_label, enroll_encodings, excluded, threshold):
    rows = []
    for cond in CONDITIONS:
        frames = [p for p in list_frames(os.path.join(test_dir, cond))
                  if os.path.abspath(p) not in excluded]
        distances = []
        matched = 0
        for path in frames:
            res = encode_frame(path)
            if res is None:
                continue
            enc, _ = res
            distance = min(sq_l2(enc, e) for e in enroll_encodings)
            distances.append(distance)
            if distance <= threshold:
                matched += 1
        n = len(frames)
        detected = len(distances)
        rows.append({
            "test_set": test_label,
            "condition": cond,
            "frames": n,
            "detected": detected,
            "matched": matched,
            "match_rate_detected": (f"{matched / detected:.4f}"
                                    if detected else ""),
            "match_rate_total": f"{matched / n:.4f}" if n else "",
            "median_distance": (f"{statistics.median(distances):.4f}"
                                if distances else ""),
            "min_distance": f"{min(distances):.4f}" if distances else "",
            "max_distance": f"{max(distances):.4f}" if distances else "",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=None)
    parser.add_argument("--enroll-dir", default=ENROLL_DIR)
    parser.add_argument("--session2-dir", default=SESSION2_DIR)
    parser.add_argument("--lfw-dir", default=LFW_DIR)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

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

    stored_enc = user["encoding"]

    frontal = choose_frontal_frame(args.enroll_dir)
    if frontal is None:
        print("No frontal frame with exactly one face for strategy (b).")
        return 1
    frontal_path, frontal_enc = frontal

    poses = choose_pose_frames(args.enroll_dir)
    if len(poses) < len(POSE_CONDITIONS):
        print(f"Only found {len(poses)}/{len(POSE_CONDITIONS)} pose frames "
              "for strategy (c).")
        return 1

    print(f"\nEnrollment (b) one frontal frame: {frontal_path}")
    print("Enrollment (c) 5 pose frames:")
    for cond, path, _ in poses:
        print(f"  {cond:8s} {path}")

    enroll_frames = {os.path.abspath(frontal_path)}
    enroll_frames.update(os.path.abspath(p) for _, p, _ in poses)

    strategies = [
        ("stored_db", [stored_enc]),
        ("one_frontal", [frontal_enc]),
        ("five_poses_min", [enc for _, _, enc in poses]),
    ]

    test_sets = [("session1_excl_enroll", args.enroll_dir)]
    if os.path.isdir(args.session2_dir) and any(
            list_frames(os.path.join(args.session2_dir, c)) for c in CONDITIONS):
        test_sets.append(("session2", args.session2_dir))
    else:
        print(f"\nSession 2 not found at {args.session2_dir}.")
        print("Capture it on a different day / lighting setup with:")
        print(f"  python scripts/capture_detection_dataset.py --all "
              f"--out {args.session2_dir} --count 10")

    all_rows = []
    for test_label, test_dir in test_sets:
        print(f"\n=== Test set: {test_label} ({test_dir}) ===")
        for strategy_name, enroll_encs in strategies:
            rows = evaluate_strategy(test_dir, test_label, enroll_encs,
                                     enroll_frames, args.threshold)
            for r in rows:
                r["strategy"] = strategy_name
            all_rows.extend(rows)
            print(f"\n-- {strategy_name} --")
            for r in rows:
                rate = (f"{float(r['match_rate_detected']):.2f}"
                        if r["match_rate_detected"] else "n/a")
                print(f"  {r['condition']:8s} frames={r['frames']:2d} "
                      f"detected={r['detected']:2d} matched={r['matched']:2d} "
                      f"rate(detected)={rate} "
                      f"median_dist={r['median_distance'] or 'n/a'}")
            total_det = sum(r["detected"] for r in rows)
            total_match = sum(r["matched"] for r in rows)
            if total_det:
                print(f"  TOTAL detected={total_det} matched={total_match} "
                      f"rate(detected)={total_match / total_det:.2f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fieldnames = ["test_set", "strategy", "condition", "frames", "detected",
                  "matched", "match_rate_detected", "match_rate_total",
                  "median_distance", "min_distance", "max_distance"]
    comparison_path = os.path.join(RESULTS_DIR,
                                   "enrollment_strategy_comparison.csv")
    with open(comparison_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nWrote {comparison_path}")

    # Impostor distances on LFW faces (different people)
    impostor_rows = []
    if os.path.isdir(args.lfw_dir):
        lfw_frames = list_frames(args.lfw_dir)
        print(f"\n=== LFW impostors ({len(lfw_frames)} images) ===")
        per_strategy = {name: [] for name, _ in strategies}
        for path in lfw_frames:
            res = encode_frame(path, frontend_format=False)
            if res is None:
                print(f"  skipped (no face): {os.path.basename(path)}")
                continue
            enc, _ = res
            for strategy_name, enroll_encs in strategies:
                distance = min(sq_l2(enc, e) for e in enroll_encs)
                per_strategy[strategy_name].append(distance)
                impostor_rows.append({
                    "identity": os.path.basename(path),
                    "strategy": strategy_name,
                    "distance": f"{distance:.4f}",
                    "accepted_at_0_36": distance <= args.threshold,
                })
        for strategy_name, _ in strategies:
            dists = per_strategy[strategy_name]
            if not dists:
                continue
            accepts = sum(1 for d in dists if d <= args.threshold)
            print(f"  {strategy_name:15s} n={len(dists)} "
                  f"min={min(dists):.4f} median={statistics.median(dists):.4f} "
                  f"max={max(dists):.4f} accepted<={args.threshold}: "
                  f"{accepts}/{len(dists)}")
        impostor_path = os.path.join(RESULTS_DIR,
                                     "enrollment_strategy_impostors.csv")
        if impostor_rows:
            with open(impostor_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(impostor_rows[0].keys()))
                writer.writeheader()
                writer.writerows(impostor_rows)
            print(f"Wrote {impostor_path}")
    else:
        print(f"\nNo LFW directory at {args.lfw_dir}; "
              "run scripts/download_lfw_faces.py first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
