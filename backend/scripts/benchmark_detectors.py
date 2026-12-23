"""Benchmark face detectors on the labelled webcam frames.

Input frames are native-resolution PNGs from capture_detection_dataset.py.
Before detection each frame is converted to the exact format the frontend
sends: resized to 480px width and encoded as JPEG quality 92.

Compares:
  - HOG upsample=1        (dlib / face_recognition)
  - HOG upsample=2        (what app.py uses today)
  - dlib CNN              (face_recognition model="cnn")
  - OpenCV YuNet          (ONNX, CPU)

For every detector it reports, per capture condition:
  - detection rate (frames with >=1 face / total frames)
  - median and p95 time per frame (ms)
  - for the "empty" condition (no person): false detection rate
    (frames where a face was detected / total empty frames)

Frames where a face was not found (or, for "empty", frames where a face WAS
falsely detected) are copied to datasets/detection_eval_failures/<detector>/.

Results are written to results/detection_benchmark.csv (gitignored).

Usage:
    python scripts/benchmark_detectors.py
    python scripts/benchmark_detectors.py --detectors hog1,hog2,yunet
    python scripts/benchmark_detectors.py --detectors cnn --max-frames 5

Note: the dlib CNN on CPU is very slow (tens of seconds per frame on some
machines); use --max-frames for a quick look.
"""

import argparse
import csv
import os
import shutil
import statistics
import sys
import time

import cv2

DATA_ROOT = os.path.join("datasets", "detection_eval")
FAILURE_ROOT = os.path.join("datasets", "detection_eval_failures")
RESULTS_DIR = "results"
YUNET_MODEL = os.path.join("models", "face_detection_yunet_2023mar.onnx")
FRONTEND_WIDTH = 480         # matches react-webcam canvas width
FRONTEND_JPEG_QUALITY = 92   # matches react-webcam default screenshotQuality

ALL_DETECTORS = ["hog1", "hog2", "cnn", "yunet"]
CONDITIONS = ["frontal", "left", "right", "up", "down", "backlit",
              "glasses", "empty"]
EMPTY_CONDITION = "empty"


def to_frontend_jpeg(native_bgr):
    """Resize to 480px width and encode/decode as JPEG q=92 like the frontend."""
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


class Detector:
    name = "base"

    def detect(self, bgr):
        raise NotImplementedError


class HogDetector(Detector):
    def __init__(self, upsample):
        self.upsample = upsample
        self.name = f"hog_u{upsample}"
        import face_recognition  # imported lazily: slow to import
        self._fr = face_recognition

    def detect(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        locs = self._fr.face_locations(
            rgb, number_of_times_to_upsample=self.upsample, model="hog")
        return locs


class CnnDetector(Detector):
    name = "dlib_cnn"

    def __init__(self):
        import face_recognition
        self._fr = face_recognition

    def detect(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        locs = self._fr.face_locations(rgb, model="cnn")
        return locs


class YunetDetector(Detector):
    name = "yunet"

    def __init__(self):
        if not os.path.exists(YUNET_MODEL):
            raise FileNotFoundError(
                f"{YUNET_MODEL} missing; run scripts/download_yunet.py first")
        self._det = cv2.FaceDetectorYN.create(
            YUNET_MODEL, "", (320, 320), score_threshold=0.6,
            nms_threshold=0.3, top_k=5000)

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        if faces is None:
            return []
        # faces: Nx15 [x, y, w, h, landmarks..., score]; keep boxes with score>=0.6
        return [tuple(map(int, f[:4])) for f in faces]


def build_detector(key):
    if key == "hog1":
        return HogDetector(1)
    if key == "hog2":
        return HogDetector(2)
    if key == "cnn":
        return CnnDetector()
    if key == "yunet":
        return YunetDetector()
    raise ValueError(f"unknown detector {key}")


def warmup(detector, frames):
    if frames:
        try:
            detector.detect(to_frontend_jpeg(cv2.imread(frames[0])))
        except Exception as e:  # noqa: BLE001 - surface detector problems
            print(f"  warmup failed for {detector.name}: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detectors", default=",".join(ALL_DETECTORS),
                        help="comma-separated subset of " + ",".join(ALL_DETECTORS))
    parser.add_argument("--data", default=DATA_ROOT)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="limit frames per condition (0 = all)")
    args = parser.parse_args()

    detector_keys = [d.strip() for d in args.detectors.split(",") if d.strip()]
    for k in detector_keys:
        if k not in ALL_DETECTORS:
            print(f"ERROR: unknown detector {k}")
            return 2

    present = {}
    for cond in CONDITIONS:
        frames = list_frames(os.path.join(args.data, cond))
        if args.max_frames:
            frames = frames[: args.max_frames]
        present[cond] = frames
    total = sum(len(v) for v in present.values())
    if total == 0:
        print(f"ERROR: no frames under {args.data}. "
              f"Run scripts/capture_detection_dataset.py first.")
        return 2
    for cond, frames in present.items():
        print(f"{cond}: {len(frames)} frames")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    all_frames = [f for v in present.values() for f in v]

    for key in detector_keys:
        try:
            detector = build_detector(key)
        except Exception as e:  # noqa: BLE001 - e.g. missing YuNet model
            print(f"\n=== {key}: skipped ({e}) ===")
            continue
        print(f"\n=== {detector.name} ===")
        try:
            warmup(detector, all_frames)
        except Exception:
            continue

        fail_dir_root = os.path.join(FAILURE_ROOT, detector.name)
        for cond in CONDITIONS:
            frames = present[cond]
            if not frames:
                continue
            hits = 0
            times = []
            fails = []
            is_empty = cond == EMPTY_CONDITION
            for path in frames:
                native = cv2.imread(path)
                if native is None:
                    print(f"  cannot read {path}")
                    continue
                bgr = to_frontend_jpeg(native)
                t0 = time.perf_counter()
                faces = detector.detect(bgr)
                dt = (time.perf_counter() - t0) * 1000.0
                times.append(dt)
                if faces:
                    hits += 1
                    if is_empty:
                        # false detection on a frame with no person
                        fails.append(path)
                else:
                    if not is_empty:
                        fails.append(path)

            n = len(times)
            rate = hits / n if n else 0.0
            times_sorted = sorted(times)
            p50 = statistics.median(times_sorted) if times_sorted else 0.0
            p95 = (times_sorted[int(round(0.95 * (len(times_sorted) - 1)))]
                   if times_sorted else 0.0)
            if is_empty:
                false_rate = rate
                print(f"  {cond:8s} false_detect_rate={false_rate:.2f} "
                      f"({hits}/{n}) p50={p50:.1f}ms p95={p95:.1f}ms")
            else:
                false_rate = 0.0
                print(f"  {cond:8s} rate={rate:.2f} ({hits}/{n}) "
                      f"p50={p50:.1f}ms p95={p95:.1f}ms")

            # keep up to 3 failed/false frames per detector/condition for inspection
            if fails:
                out_dir = os.path.join(fail_dir_root, cond)
                os.makedirs(out_dir, exist_ok=True)
                for src in fails[:3]:
                    shutil.copy2(src, os.path.join(out_dir, os.path.basename(src)))

            rows.append({
                "detector": detector.name,
                "condition": cond,
                "frames": n,
                "hits": hits,
                "detection_rate": f"{rate:.4f}",
                "false_detection_rate": f"{false_rate:.4f}",
                "p50_ms": f"{p50:.2f}",
                "p95_ms": f"{p95:.2f}",
            })

    csv_path = os.path.join(RESULTS_DIR, "detection_benchmark.csv")
    if not rows:
        print("\nNo results collected (all detectors skipped?); CSV not written.")
        return 1
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {csv_path}")
    print(f"Failed frames saved under {FAILURE_ROOT}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
