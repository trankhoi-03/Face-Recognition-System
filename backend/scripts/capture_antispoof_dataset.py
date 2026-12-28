"""Capture webcam frames for anti-spoofing evaluation.

Each attempt is one presentation lasting ~15 s (like a person standing in
front of the kiosk) and is sampled 5 times every 3 s (the kiosk polls
/mark_attendance every 3 s). Every sample is saved twice:
  - native camera frame as lossless PNG  (datasets/antispoof/native/<attempt>/)
  - the derived 480px-wide JPEG q=92 that the frontend sends
    (datasets/antispoof/frontend/<attempt>/)

All frame rows are appended to datasets/antispoof/annotations.csv, with the
attempt_id repeated on every frame of the same presentation.

Usage (from backend/):
    # real user, calibration and test sessions
    python scripts/capture_antispoof_dataset.py --split calibration --attack-type real --attempts 3
    python scripts/capture_antispoof_dataset.py --split test --attack-type real --attempts 3

    # attacks: show the enrolled user's photo/video to the camera
    python scripts/capture_antispoof_dataset.py --split calibration --attack-type print --attempts 3
    python scripts/capture_antispoof_dataset.py --split calibration --attack-type phone_photo --attempts 3
    python scripts/capture_antispoof_dataset.py --split calibration --attack-type phone_video --attempts 3
    # repeat the same commands with --split test

Keys in the preview window:
    SPACE  start one attempt (3 s countdown, then 5 frames at 0,3,6,9,12 s)
    q/ESC  quit
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (BACKEND_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2

from frontend_format import encode_frontend_jpeg

OUTPUT_ROOT = os.path.join(BACKEND_DIR, "datasets", "antispoof")
CSV_NAME = "annotations.csv"
SPLITS = ["calibration", "test"]
ATTACK_TYPES = ["real", "print", "phone_photo", "phone_video"]
INTERVAL_S = 3.0
FRAMES_PER_ATTEMPT = 5  # samples at 0, 3, 6, 9, 12 s -> ~15 s presentation
COUNTDOWN_S = 3.0

INSTRUCTIONS = {
    "real": "Sit in front of the camera yourself, face visible, natural pose.",
    "print": "Hold a printed photo of the enrolled user in front of the camera.",
    "phone_photo": "Show a photo of the enrolled user on the phone screen.",
    "phone_video": "Play a video of the enrolled user on the phone screen.",
}

FIELDNAMES = [
    "attempt_id", "split", "label", "attack_type", "person", "notes",
    "frame_index", "elapsed_s", "captured_at",
    "native_width", "native_height", "native_path", "frontend_path",
]


def append_rows(csv_path, rows):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def draw_overlay(frame, lines):
    preview = frame.copy()
    for i, line in enumerate(lines):
        cv2.putText(preview, line, (10, 25 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return preview


def capture_attempt(cam, split, attack_type, person, notes, attempt_index,
                    out_root, interval, csv_path):
    label = "real" if attack_type == "real" else "attack"
    started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    attempt_id = f"{split}_{attack_type}_{attempt_index:02d}_{started_at}"
    native_dir = os.path.join(out_root, "native", attempt_id)
    frontend_dir = os.path.join(out_root, "frontend", attempt_id)
    os.makedirs(native_dir, exist_ok=True)
    os.makedirs(frontend_dir, exist_ok=True)

    # Countdown before the first sample
    countdown_end = time.time() + COUNTDOWN_S
    while True:
        ok, frame = cam.read()
        if not ok:
            print("ERROR: failed to read frame")
            return False
        remaining = countdown_end - time.time()
        if remaining <= 0:
            break
        preview = draw_overlay(frame, [
            f"{attempt_id}",
            f"Get ready: {remaining:.1f}s",
            "q/ESC=quit",
        ])
        cv2.imshow("capture", preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return None

    rows = []
    start = time.time()
    for frame_index in range(FRAMES_PER_ATTEMPT):
        target = start + frame_index * interval
        while True:
            ok, frame = cam.read()
            if not ok:
                print("ERROR: failed to read frame")
                return False
            remaining = target - time.time()
            if remaining <= 0:
                break
            preview = draw_overlay(frame, [
                f"{attempt_id}",
                f"Sampling {frame_index}/{FRAMES_PER_ATTEMPT} in {remaining:.1f}s",
                "q/ESC=quit",
            ])
            cv2.imshow("capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return None

        elapsed_s = time.time() - start
        native_path = os.path.join(native_dir, f"frame_{frame_index:02d}.png")
        frontend_path = os.path.join(frontend_dir,
                                     f"frame_{frame_index:02d}.jpg")
        ok_enc, buf = cv2.imencode(".png", frame)
        if not ok_enc:
            print("ERROR: PNG encode failed")
            return False
        with open(native_path, "wb") as f:
            f.write(buf.tobytes())
        with open(frontend_path, "wb") as f:
            f.write(encode_frontend_jpeg(frame))

        rows.append({
            "attempt_id": attempt_id,
            "split": split,
            "label": label,
            "attack_type": attack_type,
            "person": person,
            "notes": notes,
            "frame_index": frame_index,
            "elapsed_s": f"{elapsed_s:.2f}",
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "native_width": frame.shape[1],
            "native_height": frame.shape[0],
            "native_path": os.path.relpath(native_path, out_root),
            "frontend_path": os.path.relpath(frontend_path, out_root),
        })
        print(f"  frame {frame_index}: t={elapsed_s:.1f}s -> {frontend_path}")

    append_rows(csv_path, rows)
    print(f"Saved attempt {attempt_id} ({len(rows)} frames)")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--attack-type", required=True, choices=ATTACK_TYPES)
    parser.add_argument("--attempts", type=int, default=3,
                        help="number of attempts to capture (default 3)")
    parser.add_argument("--person", default="user",
                        help="label for the person presented (default user)")
    parser.add_argument("--notes", default="",
                        help="free text saved with every frame (lighting, device)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--out", default=OUTPUT_ROOT)
    parser.add_argument("--interval", type=float, default=INTERVAL_S,
                        help=f"seconds between samples (default {INTERVAL_S})")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, CSV_NAME)

    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        print("ERROR: cannot open camera", args.camera)
        return 1

    print(f"\nSplit: {args.split} | type: {args.attack_type} | "
          f"attempts: {args.attempts}")
    print(f"Instructions: {INSTRUCTIONS[args.attack_type]}")
    print(f"Each attempt: {COUNTDOWN_S:.0f}s countdown, then "
          f"{FRAMES_PER_ATTEMPT} frames every {args.interval}s.")
    print("Press SPACE to start an attempt, q/ESC to quit.")

    captured = 0
    quit_now = False
    while captured < args.attempts and not quit_now:
        ok, frame = cam.read()
        if not ok:
            print("ERROR: failed to read frame")
            break
        preview = draw_overlay(frame, [
            f"{args.split} / {args.attack_type}  {captured}/{args.attempts}",
            INSTRUCTIONS[args.attack_type],
            "SPACE=start attempt  q/ESC=quit",
        ])
        cv2.imshow("capture", preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            quit_now = True
            break
        if key == 32:  # SPACE
            result = capture_attempt(
                cam, args.split, args.attack_type, args.person, args.notes,
                captured + 1, args.out, args.interval, csv_path)
            if result is None:
                quit_now = True
                break
            if not result:
                break
            captured += 1

    cam.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {captured}/{args.attempts} attempts saved. CSV: {csv_path}")
    return 0 if captured == args.attempts else 1


if __name__ == "__main__":
    sys.exit(main())
