"""Capture labelled webcam frames for face-detector evaluation.

Frames are saved at the camera's native resolution (640x480 on this setup) as
lossless PNG, so the benchmark can derive the exact 480px-wide JPEG (q=92)
that the frontend sends (react-webcam draws the video onto a 480px-wide
canvas and exports JPEG at quality 0.92).

Usage (one condition at a time, 10 frames each):
    python scripts/capture_detection_dataset.py --condition frontal --count 10
    python scripts/capture_detection_dataset.py --condition left --count 10
    ...
    python scripts/capture_detection_dataset.py --condition empty --count 10

Or all conditions in one run, e.g. for a second session on another day:
    python scripts/capture_detection_dataset.py --condition all \
        --out datasets/session2 --count 10

Keys in the preview window:
    SPACE  save the current frame
    a      start auto-capture (at least 1s between saved frames)
    q/ESC  quit
"""

import argparse
import os
import sys
import time

import cv2

OUTPUT_ROOT = os.path.join("datasets", "detection_eval")
MIN_AUTO_INTERVAL = 1.0      # seconds; gives time to vary pose

CONDITIONS = [
    "frontal",
    "left",
    "right",
    "up",
    "down",
    "backlit",
    "glasses",
    "empty",
]

INSTRUCTIONS = {
    "frontal": "Look straight at the camera.",
    "left": "Turn your head to your left (~30-45 degrees).",
    "right": "Turn your head to your right (~30-45 degrees).",
    "up": "Tilt your head up.",
    "down": "Tilt your head down.",
    "backlit": "Put a bright light/window behind you.",
    "glasses": "Wear glasses.",
    "empty": "No person in front of the camera (empty background).",
}


def capture_condition(cam, condition, count, interval, out_root):
    condition_dir = os.path.join(out_root, condition)
    os.makedirs(condition_dir, exist_ok=True)

    print(f"\nCondition: {condition} -- {INSTRUCTIONS[condition]}")
    print(f"Target: {count} frames. SPACE=save, a=auto, q=quit.")
    print("Press SPACE or 'a' to continue, q/ESC to stop.")

    saved = 0
    auto = False
    next_auto = 0.0
    while saved < count:
        ok, frame = cam.read()
        if not ok:
            print("ERROR: failed to read frame")
            break

        # save the native camera resolution, no resizing
        preview = frame.copy()
        cv2.putText(preview, f"{condition} {saved}/{count}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(preview, "SPACE=save  a=auto  q=quit",
                    (10, preview.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        if auto:
            cv2.putText(preview, "AUTO",
                        (preview.shape[1] - 80, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        cv2.imshow("capture", preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cam.release()
            cv2.destroyAllWindows()
            print(f"Stopped. {saved} frames in {condition_dir}")
            return None

        save_now = key == 32  # SPACE
        if key == ord("a"):
            auto = not auto
            next_auto = time.time()
            print(f"auto-capture {'ON' if auto else 'OFF'}")
        if auto and time.time() >= next_auto:
            save_now = True
            next_auto = time.time() + interval

        if save_now:
            path = os.path.join(condition_dir, f"{condition}_{saved:03d}.png")
            ok_enc, buf = cv2.imencode(".png", frame)
            if not ok_enc:
                print("ERROR: PNG encode failed")
                continue
            with open(path, "wb") as f:
                f.write(buf.tobytes())
            saved += 1
            print(f"saved {path} ({frame.shape[1]}x{frame.shape[0]})")

    print(f"Done. {saved} frames in {condition_dir}")
    if saved < count:
        print(f"WARNING: only {saved}/{count} frames captured")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True,
                        choices=CONDITIONS + ["all"])
    parser.add_argument("--count", type=int, default=10,
                        help="frames to capture for each condition (default 10)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--out", default=OUTPUT_ROOT)
    parser.add_argument("--interval", type=float, default=1.2,
                        help="seconds between auto-captured frames "
                             f"(minimum {MIN_AUTO_INTERVAL}s, default 1.2)")
    args = parser.parse_args()
    args.interval = max(args.interval, MIN_AUTO_INTERVAL)

    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        print("ERROR: cannot open camera", args.camera)
        return 1

    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    complete = True
    for condition in conditions:
        saved = capture_condition(cam, condition, args.count, args.interval,
                                  args.out)
        if saved is None:
            return 1
        if saved < args.count:
            complete = False

    cam.release()
    cv2.destroyAllWindows()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
