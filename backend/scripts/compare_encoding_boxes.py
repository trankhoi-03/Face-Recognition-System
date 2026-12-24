"""Compare face encodings built from old HOG boxes vs new YuNet boxes.

Old database encodings were created from HOG boxes
(face_recognition.face_locations, upsample=2). The app now uses YuNet boxes
(core.detect_faces). This script measures on the same captured frames:

  1. Same-frame distance between the HOG-box encoding and the YuNet-box
     encoding (how much the box change alone moves the encoding).
  2. Distance from each encoding stored in the database (old HOG-era) to the
     per-frame HOG-box encoding and to the per-frame YuNet-box encoding,
     and how many frames fall under the 0.36 squared-L2 threshold.

Frames are converted to the frontend format (480px JPEG q=92) first, exactly
like the app receives them. Read-only: the database is never modified.

Results are written to results/encoding_box_comparison.csv (gitignored).

Usage:
    python scripts/compare_encoding_boxes.py
    python scripts/compare_encoding_boxes.py --data datasets/detection_eval
"""

import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import face_recognition
import numpy as np

from core import detect_faces, encode_faces
from database import get_all_users

DATA_ROOT = os.path.join("datasets", "detection_eval")
RESULTS_DIR = "results"
CONDITIONS = ["frontal", "left", "right", "up", "down", "backlit", "glasses"]
FRONTEND_WIDTH = 480
FRONTEND_JPEG_QUALITY = 92
THRESHOLD_SQ_L2 = 0.36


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_ROOT)
    args = parser.parse_args()

    users = get_all_users()
    if not users:
        print("No users in the database; nothing to compare against.")
        return 1

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    same_frame_dists = []
    hog_rates = []
    yunet_rates = []

    for user in users:
        db_enc = user["encoding"]
        hog_dists = []
        yunet_dists = []
        for cond in CONDITIONS:
            for path in list_frames(os.path.join(args.data, cond)):
                native = cv2.imread(path)
                if native is None:
                    continue
                bgr = to_frontend_jpeg(native)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                hog_locs = face_recognition.face_locations(
                    rgb, number_of_times_to_upsample=2, model="hog")
                yunet_locs = detect_faces(bgr)

                hog_enc = (encode_faces(rgb, [hog_locs[0]])[0]
                           if hog_locs else None)
                yunet_enc = (encode_faces(rgb, [yunet_locs[0]])[0]
                             if yunet_locs else None)

                same_frame = None
                if hog_enc is not None and yunet_enc is not None:
                    same_frame = sq_l2(hog_enc, yunet_enc)
                    same_frame_dists.append(same_frame)

                hog_db = sq_l2(db_enc, hog_enc) if hog_enc is not None else None
                yunet_db = sq_l2(db_enc, yunet_enc) if yunet_enc is not None else None
                if hog_db is not None:
                    hog_dists.append(hog_db)
                if yunet_db is not None:
                    yunet_dists.append(yunet_db)

                rows.append({
                    "user_id": user["id"],
                    "condition": cond,
                    "frame": os.path.basename(path),
                    "hog_found": hog_enc is not None,
                    "yunet_found": yunet_enc is not None,
                    "same_frame_hog_vs_yunet": (f"{same_frame:.4f}"
                                                if same_frame is not None else ""),
                    "db_vs_hog": f"{hog_db:.4f}" if hog_db is not None else "",
                    "db_vs_yunet": f"{yunet_db:.4f}" if yunet_db is not None else "",
                })

        total = len(CONDITIONS) * 10
        hog_rates.append((user["id"], len(hog_dists), total))
        yunet_rates.append((user["id"], len(yunet_dists), total))
        print(f"\nUser {user['id']} ({user['name']}):")
        print(f"  HOG-box frames encoded: {len(hog_dists)}/{total}")
        print(f"  YuNet-box frames encoded: {len(yunet_dists)}/{total}")
        if hog_dists:
            under = sum(1 for d in hog_dists if d <= THRESHOLD_SQ_L2)
            print(f"  DB vs HOG-box:   median={statistics.median(hog_dists):.4f} "
                  f"min={min(hog_dists):.4f} max={max(hog_dists):.4f} "
                  f"<= {THRESHOLD_SQ_L2}: {under}/{len(hog_dists)}")
        if yunet_dists:
            under = sum(1 for d in yunet_dists if d <= THRESHOLD_SQ_L2)
            print(f"  DB vs YuNet-box: median={statistics.median(yunet_dists):.4f} "
                  f"min={min(yunet_dists):.4f} max={max(yunet_dists):.4f} "
                  f"<= {THRESHOLD_SQ_L2}: {under}/{len(yunet_dists)}")

    if same_frame_dists:
        under = sum(1 for d in same_frame_dists if d <= THRESHOLD_SQ_L2)
        print(f"\nSame-frame HOG-box vs YuNet-box encoding (n={len(same_frame_dists)}):")
        print(f"  median={statistics.median(same_frame_dists):.4f} "
              f"min={min(same_frame_dists):.4f} max={max(same_frame_dists):.4f}")
        print(f"  <= {THRESHOLD_SQ_L2}: {under}/{len(same_frame_dists)}")

    csv_path = os.path.join(RESULTS_DIR, "encoding_box_comparison.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
