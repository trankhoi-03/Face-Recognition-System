"""Measure HOG detection rate and time as the frame width changes.

Captured frames are native 640px-wide PNGs. This script re-runs HOG
(upsample=1 and 2) on the captured frames resized to several widths up to the
native 640 (480 = frontend width, 640 = native), to see whether frame size
drives detection failures.

Usage:
    python scripts/benchmark_resolution.py
Results: results/resolution_benchmark.csv (gitignored).
"""

import csv
import os
import statistics
import sys
import time

import cv2

DATA_ROOT = os.path.join("datasets", "detection_eval")
RESULTS_DIR = "results"
WIDTHS = [480, 640]
CONDITIONS = ["frontal", "left", "right", "up", "down", "backlit",
              "glasses", "empty"]
EMPTY_CONDITION = "empty"


def main():
    import face_recognition  # lazy import

    def detect(bgr, upsample):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return face_recognition.face_locations(
            rgb, number_of_times_to_upsample=upsample, model="hog")

    rows = []
    for width in WIDTHS:
        for upsample in (1, 2):
            for cond in CONDITIONS:
                folder = os.path.join(DATA_ROOT, cond)
                if not os.path.isdir(folder):
                    continue
                names = sorted(n for n in os.listdir(folder)
                               if n.lower().endswith((".jpg", ".jpeg", ".png")))
                if not names:
                    continue
                hits = 0
                times = []
                boxes = []
                is_empty = cond == EMPTY_CONDITION
                for n in names:
                    img = cv2.imread(os.path.join(folder, n))
                    if img is None:
                        continue
                    h = int(round(img.shape[0] * width / img.shape[1]))
                    resized = cv2.resize(img, (width, h),
                                         interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", resized,
                                           [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        continue
                    resized = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    t0 = time.perf_counter()
                    locs = detect(resized, upsample)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    if locs:
                        hits += 1
                        top, right, bottom, left = locs[0]
                        boxes.append(bottom - top)

                rate = hits / len(times) if times else 0.0
                false_rate = rate if is_empty else 0.0
                p50 = statistics.median(times) if times else 0.0
                p95 = (sorted(times)[int(round(0.95 * (len(times) - 1)))]
                       if times else 0.0)
                median_box = statistics.median(boxes) if boxes else 0
                label = ("false_detect_rate=" if is_empty else "rate=")
                print(f"w={width:4d} u={upsample} {cond:8s} "
                      f"{label}{rate:.2f} ({hits}/{len(times)}) "
                      f"p50={p50:.0f}ms p95={p95:.0f}ms "
                      f"median_face_px={median_box}")
                rows.append({
                    "width": width,
                    "upsample": upsample,
                    "condition": cond,
                    "frames": len(times),
                    "hits": hits,
                    "detection_rate": f"{rate:.4f}",
                    "false_detection_rate": f"{false_rate:.4f}",
                    "p50_ms": f"{p50:.2f}",
                    "p95_ms": f"{p95:.2f}",
                    "median_face_px": median_box,
                })

    if not rows:
        print(f"ERROR: no frames under {DATA_ROOT}")
        return 2
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "resolution_benchmark.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
