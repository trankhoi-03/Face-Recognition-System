"""Compare face embedding pipelines on the standard LFW verification pairs protocol.

Read-only for the app and the database. No application code is changed.

Pipelines
  (a) dlib_hog     : dlib HOG detector (face_recognition, upsample=2) -> largest box
                     -> dlib 128-d encoding (face_recognition.face_encodings)
  (b) dlib_yunet   : OpenCV YuNet detector (core.detect_faces) -> largest box
                     -> dlib 128-d encoding (core.encode_faces)  [current app]
  (c) sface_yunet  : OpenCV YuNet detector with 5 landmarks -> largest face
                     -> OpenCV SFace alignCrop + feature (128-d)
                     model: models/face_recognition_sface_2021dec.onnx
                     (OpenCV Zoo, Apache-2.0). Download: python scripts/download_sface.py

Data: datasets/public_faces/lfw_pairs (scripts/download_lfw_pairs.py)
  pairs.csv: canonical LFW pairs, 10 folds x (300 same + 300 different) = 6000 pairs
  validation = folds 1-5 (3000 pairs), test = folds 6-10 (3000 pairs)
  The folds are identity-disjoint (no identity appears in both halves).

Distances
  dlib pipelines: squared L2 (same as FAISS IndexFlatL2 and the app)
  SFace: 1 - cosine similarity (accept if distance <= threshold)

Pair handling
  If either image has no detected face, the pair is treated as rejected
  (same as the app returning no_face). So a same pair without a face counts
  as a false reject; a different pair without a face counts as a correct
  rejection. Denominators are always all pairs in the split.

Threshold
  Chosen on validation pairs only: the largest threshold (4-decimal grid)
  with FAR_validation <= target (default 1%). FAR_validation here uses only
  validation different pairs where both faces were detected (no-face pairs
  can never be accepted). Reported on test pairs untouched.

Session frames (preliminary)
  datasets/detection_eval, 7 conditions x 10 frames = 70 frames; the 6
  enrollment frames are excluded (64 genuine frames, same as
  scripts/sweep_thresholds.py). Frames are converted to the frontend format
  (480px JPEG q92) first. Enrollment encodings are recomputed per pipeline
  from the same 6 enrollment frames; the stored DB encoding is only compared
  for the dlib pipelines (same embedding space). One session only, so these
  numbers are preliminary.

Timing
  Single-process, after warmup, on the first 50 unique LFW images (median and
  p95 per face: detect ms, encode ms, total ms) and on the session frames.
  Bulk extraction wall time with parallel workers is recorded separately.

Outputs (gitignored):
  results/lfw_pairs_summary.csv
  results/lfw_pairs_distances.csv
  results/lfw_pairs_session_preliminary.csv
  results/lfw_pairs_timing.csv
  results/lfw_pairs_extraction_time.csv
  results/lfw_pairs_cache/<pipeline>.npz   (embeddings, resume cache)

Usage:
    python scripts/compare_embedding_pipelines.py
    python scripts/compare_embedding_pipelines.py --pipelines dlib_hog,dlib_yunet
    python scripts/compare_embedding_pipelines.py --pipelines sface_yunet
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, BACKEND_DIR)

import cv2
import face_recognition
import numpy as np

import compare_enrollment_strategies as ces
import core
from database import get_all_users

PAIRS_CSV_NAME = "pairs.csv"
RESULTS_DIR = "results"
CACHE_DIR = os.path.join(RESULTS_DIR, "lfw_pairs_cache")
SFACE_MODEL_PATH = os.path.join(
    core.BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
VALIDATION_FOLDS = {1, 2, 3, 4, 5}
PIPELINES = ["dlib_hog", "dlib_yunet", "sface_yunet"]
DISTANCE_METRIC = {
    "dlib_hog": "squared_l2",
    "dlib_yunet": "squared_l2",
    "sface_yunet": "one_minus_cosine",
}
# Reference operating point (not tuned on LFW):
# dlib pipelines: current app threshold; SFace: OpenCV default cosine 0.363
REFERENCE_THRESHOLD = {
    "dlib_hog": 0.36,
    "dlib_yunet": 0.36,
    "sface_yunet": 1.0 - 0.363,
}
STRATEGY_ORDER = ["stored_db", "one_frontal", "five_poses_min"]

SUMMARY_FIELDS = [
    "pipeline", "distance_metric", "target_far_validation", "threshold",
    "validation_far", "validation_frr", "validation_far_detected",
    "validation_frr_detected",
    "validation_same_pairs", "validation_diff_pairs",
    "validation_same_both_detected", "validation_diff_both_detected",
    "validation_same_no_face", "validation_diff_no_face",
    "test_far", "test_frr", "test_far_detected", "test_frr_detected",
    "test_false_accepts", "test_false_rejects",
    "test_same_pairs", "test_diff_pairs",
    "test_same_both_detected", "test_diff_both_detected",
    "test_same_no_face", "test_diff_no_face",
    "reference_threshold", "reference_test_far", "reference_test_frr",
]
DISTANCE_FIELDS = [
    "pipeline", "pair_id", "fold_id", "split", "is_same", "image_a", "image_b",
    "detected_a", "detected_b", "distance", "threshold", "accepted",
]
SESSION_FIELDS = [
    "pipeline", "strategy", "threshold", "frames", "detected", "rejected",
    "frr_preliminary", "frr_preliminary_detected", "median_distance",
    "min_distance", "max_distance", "note",
]
TIMING_FIELDS = [
    "pipeline", "dataset", "images", "detected",
    "median_detect_ms", "p95_detect_ms",
    "median_encode_ms", "p95_encode_ms",
    "median_total_ms", "p95_total_ms",
]
EXTRACTION_FIELDS = [
    "pipeline", "workers", "images_processed", "wall_seconds",
    "effective_s_per_image",
]


def _largest_box(boxes):
    return max(boxes, key=core.box_area)


class DlibHogPipeline:
    name = "dlib_hog"

    def embed(self, bgr):
        """Return (embedding or None, n_faces, detect_s, encode_s)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        locs = face_recognition.face_locations(
            rgb, number_of_times_to_upsample=2, model="hog")
        t1 = time.perf_counter()
        enc = None
        if locs:
            largest = _largest_box(locs)
            try:
                encs = face_recognition.face_encodings(
                    rgb, known_face_locations=[largest])
            except Exception:  # noqa: BLE001 - landmarks can fail on a box
                encs = []
            if encs:
                enc = np.asarray(encs[0], dtype="float32")
        t2 = time.perf_counter()
        return enc, len(locs), t1 - t0, t2 - t1


class DlibYunetPipeline:
    name = "dlib_yunet"

    def embed(self, bgr):
        t0 = time.perf_counter()
        locs = core.detect_faces(bgr)
        t1 = time.perf_counter()
        enc = None
        if locs:
            largest = _largest_box(locs)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                encs = core.encode_faces(rgb, [largest])
            except Exception:  # noqa: BLE001 - landmarks can fail on a box
                encs = []
            if encs:
                enc = np.asarray(encs[0], dtype="float32")
        t2 = time.perf_counter()
        return enc, len(locs), t1 - t0, t2 - t1


class SFaceYunetPipeline:
    name = "sface_yunet"

    def __init__(self):
        if not os.path.exists(SFACE_MODEL_PATH):
            raise FileNotFoundError(
                f"SFace model not found at {SFACE_MODEL_PATH}. "
                "Run: python scripts/download_sface.py")
        # Same YuNet settings as core.get_detector, but keep the raw Nx15 rows
        # because alignCrop needs the 5 landmarks.
        self._det = cv2.FaceDetectorYN.create(
            core.YUNET_MODEL_PATH, "", (320, 320),
            score_threshold=core.YUNET_SCORE_THRESHOLD,
            nms_threshold=core.YUNET_NMS_THRESHOLD,
            top_k=5000)
        self._rec = cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")

    def embed(self, bgr):
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        t1 = time.perf_counter()
        enc = None
        n_faces = 0 if faces is None else len(faces)
        if n_faces:
            face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            aligned = self._rec.alignCrop(bgr, face)
            feat = self._rec.feature(aligned)
            enc = np.asarray(feat, dtype="float32").ravel()
        t2 = time.perf_counter()
        return enc, n_faces, t1 - t0, t2 - t1


def build_pipeline(name):
    if name == "dlib_hog":
        return DlibHogPipeline()
    if name == "dlib_yunet":
        return DlibYunetPipeline()
    if name == "sface_yunet":
        return SFaceYunetPipeline()
    raise ValueError(f"unknown pipeline: {name}")


def pair_distance(pipeline, a, b):
    """Distance between two embeddings, or None if either is missing."""
    if a is None or b is None:
        return None
    a64 = np.asarray(a, dtype="float64")
    b64 = np.asarray(b, dtype="float64")
    if DISTANCE_METRIC[pipeline] == "squared_l2":
        return float(np.sum((a64 - b64) ** 2))
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 or nb == 0.0:
        return None
    return 1.0 - float(np.dot(a64, b64) / (na * nb))


# --- extraction workers and cache -------------------------------------------

_WORKER_PIPELINE = None


def _init_worker(pipeline_name):
    global _WORKER_PIPELINE
    _WORKER_PIPELINE = build_pipeline(pipeline_name)


def _worker_embed(path):
    try:
        bgr = cv2.imread(path)
        if bgr is None:
            return None, 0, "cannot read image"
        enc, n_faces, _, _ = _WORKER_PIPELINE.embed(bgr)
        return enc, n_faces, None
    except Exception as e:  # noqa: BLE001 - report and keep going
        return None, 0, f"{type(e).__name__}: {e}"


def cache_path(pipeline):
    return os.path.join(CACHE_DIR, f"{pipeline}.npz")


def load_cache(pipeline):
    """Return {rel_path: (found, n_faces, embedding or None)}."""
    p = cache_path(pipeline)
    if not os.path.exists(p):
        return {}
    data = np.load(p, allow_pickle=False)
    cache = {}
    for i, rel in enumerate(data["paths"]):
        found = bool(data["found"][i])
        emb = data["embeddings"][i].astype("float32") if found else None
        cache[str(rel)] = (found, int(data["n_faces"][i]), emb)
    return cache


def save_cache(pipeline, cache):
    os.makedirs(CACHE_DIR, exist_ok=True)
    paths = sorted(cache.keys())
    n = len(paths)
    emb = np.zeros((n, 128), dtype="float32")
    found = np.zeros(n, dtype=bool)
    nfaces = np.zeros(n, dtype="int32")
    for i, rel in enumerate(paths):
        f, nf, e = cache[rel]
        found[i] = f
        nfaces[i] = nf
        if f and e is not None:
            emb[i] = e
    tmp = cache_path(pipeline) + ".tmp.npz"
    np.savez(tmp, paths=np.array(paths), found=found, n_faces=nfaces,
             embeddings=emb)
    os.replace(tmp, cache_path(pipeline))


def format_duration(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def extract_all(pipeline, rel_paths, pairs_dir, workers, checkpoint_every=100):
    """Embed all images, reusing the cache. Returns (cache, wall_s, processed)."""
    cache = load_cache(pipeline)
    todo = [r for r in rel_paths if r not in cache]
    total = len(todo)
    print(f"[{pipeline}] cached {len(cache)}, to process {total}", flush=True)
    if not todo:
        return cache, 0.0, 0

    def progress(i, t0):
        elapsed = time.perf_counter() - t0
        per_img = elapsed / i
        eta = per_img * (total - i)
        print(f"  [{pipeline}] {i}/{total} ({i / total:.0%}) "
              f"elapsed {format_duration(elapsed)} "
              f"ETA {format_duration(eta)} "
              f"({per_img:.3f} s/image)", flush=True)

    errors = []
    t0 = time.perf_counter()
    if workers <= 1:
        pipe = build_pipeline(pipeline)
        for i, rel in enumerate(todo, 1):
            try:
                bgr = cv2.imread(os.path.join(pairs_dir, rel))
                if bgr is None:
                    enc, n_faces, err = None, 0, "cannot read image"
                else:
                    enc, n_faces, _, _ = pipe.embed(bgr)
                    err = None
            except Exception as e:  # noqa: BLE001 - report and keep going
                enc, n_faces, err = None, 0, f"{type(e).__name__}: {e}"
            if err:
                errors.append((rel, err))
            elif enc is None:
                cache[rel] = (False, n_faces, None)
            else:
                cache[rel] = (True, n_faces, np.asarray(enc, dtype="float32"))
            if i % checkpoint_every == 0:
                save_cache(pipeline, cache)
                progress(i, t0)
    else:
        full_paths = [os.path.join(pairs_dir, r) for r in todo]
        with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker,
                initargs=(pipeline,)) as ex:
            results = ex.map(_worker_embed, full_paths, chunksize=8)
            for i, (rel, res) in enumerate(zip(todo, results), 1):
                enc, n_faces, err = res
                if err:
                    errors.append((rel, err))
                elif enc is None:
                    cache[rel] = (False, n_faces, None)
                else:
                    cache[rel] = (True, n_faces,
                                  np.asarray(enc, dtype="float32"))
                if i % checkpoint_every == 0:
                    save_cache(pipeline, cache)
                    progress(i, t0)
    wall = time.perf_counter() - t0
    save_cache(pipeline, cache)
    progress(total, t0)
    if errors:
        print(f"[{pipeline}] {len(errors)} extraction errors (not cached):")
        for rel, err in errors[:5]:
            print(f"  {rel}: {err}")
    return cache, wall, total


# --- LFW pairs evaluation ---------------------------------------------------

def load_pairs(pairs_csv):
    with open(pairs_csv, newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    for p in pairs:
        fold = int(p["fold_id"])
        p["fold"] = fold
        p["same"] = p["is_same"] == "1"
        p["split"] = "validation" if fold in VALIDATION_FOLDS else "test"
    return pairs


def unique_images(pairs):
    rel_paths = []
    seen = set()
    for p in pairs:
        for key in ("image_a_path", "image_b_path"):
            rel = p[key]
            if rel not in seen:
                seen.add(rel)
                rel_paths.append(rel)
    return rel_paths


def choose_threshold(diff_dists, target_far=0.01, decimals=4):
    """Largest threshold on a 1e-4 grid with FAR <= target.

    diff_dists contains one entry per different pair in validation; None means
    an image had no face (no-face pairs are reported separately and excluded
    from the FAR denominator). The number of allowed false accepts is
    floor(target_far * number of pairs with both faces detected).
    """
    accepted = sorted(d for d in diff_dists if d is not None)
    n = len(accepted)
    allowed = int(math.floor(target_far * n))
    if not accepted:
        return None
    boundary = accepted[min(allowed, len(accepted) - 1)]
    scale = 10 ** decimals
    t = math.floor(boundary * scale + 1e-9) / scale

    def count_le(x):
        return sum(1 for d in accepted if d <= x)

    while count_le(t) > allowed and t > 0:
        t = round(t - 1.0 / scale, decimals)
    return round(max(t, 0.0), decimals)


def metrics(same_dists, diff_dists, threshold):
    n_same = len(same_dists)
    n_diff = len(diff_dists)
    same_det = [d for d in same_dists if d is not None]
    diff_det = [d for d in diff_dists if d is not None]
    false_rejects = sum(1 for d in same_dists
                        if d is None or d > threshold)
    false_rejects_det = sum(1 for d in same_det if d > threshold)
    false_accepts = sum(1 for d in diff_dists
                        if d is not None and d <= threshold)
    return {
        "n_same": n_same,
        "n_diff": n_diff,
        "same_both_detected": len(same_det),
        "diff_both_detected": len(diff_det),
        "same_no_face": n_same - len(same_det),
        "diff_no_face": n_diff - len(diff_det),
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "frr": false_rejects / n_same if n_same else float("nan"),
        "far": false_accepts / n_diff if n_diff else float("nan"),
        "frr_detected": (false_rejects_det / len(same_det)
                         if same_det else float("nan")),
        "far_detected": (false_accepts / len(diff_det)
                         if diff_det else float("nan")),
    }


def pair_rows(pairs, cache, pipeline):
    rows = []
    for p in pairs:
        a = cache.get(p["image_a_path"])
        b = cache.get(p["image_b_path"])
        if a is None or b is None:
            rows.append({
                "cached": False, "pair_id": p["pair_id"],
                "fold_id": p["fold"], "split": p["split"], "same": p["same"],
                "image_a": p["image_a"], "image_b": p["image_b"],
                "detected_a": False, "detected_b": False, "distance": None,
            })
            continue
        d = pair_distance(pipeline, a[2], b[2])
        rows.append({
            "cached": True, "pair_id": p["pair_id"], "fold_id": p["fold"],
            "split": p["split"], "same": p["same"],
            "image_a": p["image_a"], "image_b": p["image_b"],
            "detected_a": a[0], "detected_b": b[0], "distance": d,
        })
    return rows


# --- timing -----------------------------------------------------------------

def p95(values):
    s = sorted(values)
    if not s:
        return float("nan")
    return s[int(round(0.95 * (len(s) - 1)))]


def timing_row(pipeline, dataset, images, detected, det_ms, enc_ms, total_ms):
    return {
        "pipeline": pipeline,
        "dataset": dataset,
        "images": images,
        "detected": detected,
        "median_detect_ms": f"{statistics.median(det_ms):.1f}" if det_ms else "",
        "p95_detect_ms": f"{p95(det_ms):.1f}" if det_ms else "",
        "median_encode_ms": f"{statistics.median(enc_ms):.1f}" if enc_ms else "",
        "p95_encode_ms": f"{p95(enc_ms):.1f}" if enc_ms else "",
        "median_total_ms": f"{statistics.median(total_ms):.1f}" if total_ms else "",
        "p95_total_ms": f"{p95(total_ms):.1f}" if total_ms else "",
    }


def measure_timing(pipeline, rel_paths, pairs_dir, sample_n):
    pipe = build_pipeline(pipeline)
    sample = rel_paths[:sample_n]
    if not sample:
        return []
    first = cv2.imread(os.path.join(pairs_dir, sample[0]))
    if first is not None:
        pipe.embed(first)  # warmup, not measured
    det_ms, enc_ms, total_ms = [], [], []
    detected = 0
    for rel in sample:
        bgr = cv2.imread(os.path.join(pairs_dir, rel))
        if bgr is None:
            continue
        enc, _, det_s, enc_s = pipe.embed(bgr)
        det_ms.append(det_s * 1000.0)
        if enc is not None:
            detected += 1
            enc_ms.append(enc_s * 1000.0)
            total_ms.append((det_s + enc_s) * 1000.0)
        else:
            total_ms.append(det_s * 1000.0)
    return [timing_row(pipeline, "lfw_pairs", len(det_ms), detected,
                       det_ms, enc_ms, total_ms)]


# --- session frames (preliminary) -------------------------------------------

def canonical_enrollment(enroll_dir):
    """Same 6 enrollment frames as scripts/sweep_thresholds.py (YuNet-based)."""
    frontal = ces.choose_frontal_frame(enroll_dir)
    poses = ces.choose_pose_frames(enroll_dir)
    if frontal is None or len(poses) < len(ces.POSE_CONDITIONS):
        return None, [], set()
    frontal_path = frontal[0]
    pose_paths = [p for _, p, _ in poses]
    enroll_abs = {os.path.abspath(frontal_path)}
    enroll_abs.update(os.path.abspath(p) for p in pose_paths)
    return frontal_path, pose_paths, enroll_abs


def load_stored_encoding(user_id):
    try:
        users = get_all_users()
    except Exception as e:  # noqa: BLE001 - DB may be unavailable
        print(f"Database unavailable ({e}); stored_db strategy skipped.")
        return None
    if not users:
        print("No users in the database; stored_db strategy skipped.")
        return None
    if user_id is not None:
        users = [u for u in users if u["id"] == user_id]
        if not users:
            print(f"User id {user_id} not found; stored_db strategy skipped.")
            return None
    elif len(users) > 1:
        print("Multiple users in the database; pass --user-id to use "
              "stored_db. Skipped.")
        return None
    print(f"stored_db: user id {users[0]['id']} (encoding from database)")
    return users[0]["encoding"]


def session_evaluation(pipeline, threshold, enroll_dir, frontal_path,
                       pose_paths, enroll_abs, stored_enc):
    pipe = build_pipeline(pipeline)

    def embed_path(path):
        native = cv2.imread(path)
        if native is None:
            return None, 0, 0.0, 0.0
        bgr = ces.to_frontend_jpeg(native)
        return pipe.embed(bgr)

    # warmup
    warm_paths = [frontal_path] + pose_paths
    if warm_paths:
        embed_path(warm_paths[0])

    enc_frontal, _, _, _ = embed_path(frontal_path)
    pose_encs = []
    pose_detected = 0
    for p in pose_paths:
        e, _, _, _ = embed_path(p)
        pose_encs.append(e)
        if e is not None:
            pose_detected += 1

    strategies = []
    is_dlib = DISTANCE_METRIC[pipeline] == "squared_l2"
    if is_dlib and stored_enc is not None:
        strategies.append((
            "stored_db", [np.asarray(stored_enc, dtype="float32")],
            "stored DB encoding (dlib model, created by the old HOG pipeline); "
            "query encoded with this pipeline"))
    if enc_frontal is not None:
        strategies.append((
            "one_frontal", [enc_frontal],
            "canonical frontal enrollment frame, encoded with this pipeline"))
    if pose_detected == len(pose_paths):
        strategies.append((
            "five_poses_min", pose_encs,
            "5 canonical pose enrollment frames, encoded with this pipeline; "
            "min distance"))

    frames = []
    for cond in ces.CONDITIONS:
        for path in ces.list_frames(os.path.join(enroll_dir, cond)):
            if os.path.abspath(path) in enroll_abs:
                continue
            frames.append((cond, path))

    det_ms, enc_ms, total_ms = [], [], []
    detected = 0
    results = []
    for cond, path in frames:
        enc, _, det_s, enc_s = embed_path(path)
        det_ms.append(det_s * 1000.0)
        if enc is not None:
            detected += 1
            enc_ms.append(enc_s * 1000.0)
            total_ms.append((det_s + enc_s) * 1000.0)
        else:
            total_ms.append(det_s * 1000.0)
        dists = {}
        for name, encs, _ in strategies:
            if enc is None:
                dists[name] = None
            else:
                ds = [pair_distance(pipeline, enc, e) for e in encs]
                ds = [d for d in ds if d is not None]
                dists[name] = min(ds) if ds else None
        results.append((cond, dists))

    rows = []
    n_frames = len(results)
    for name, _, note in strategies:
        frame_dists = [d[name] for _, d in results]
        n_det = sum(1 for d in frame_dists if d is not None)
        rejected = sum(1 for d in frame_dists
                       if d is None or d > threshold)
        rejected_det = sum(1 for d in frame_dists
                           if d is not None and d > threshold)
        valid = [d for d in frame_dists if d is not None]
        rows.append({
            "pipeline": pipeline,
            "strategy": name,
            "threshold": f"{threshold:.4f}",
            "frames": n_frames,
            "detected": n_det,
            "rejected": rejected,
            "frr_preliminary": (f"{rejected / n_frames:.4f}"
                                if n_frames else ""),
            "frr_preliminary_detected": (f"{rejected_det / n_det:.4f}"
                                         if n_det else ""),
            "median_distance": (f"{statistics.median(valid):.4f}"
                                if valid else ""),
            "min_distance": f"{min(valid):.4f}" if valid else "",
            "max_distance": f"{max(valid):.4f}" if valid else "",
            "note": note,
        })
    trow = timing_row(pipeline, "session1_frames", n_frames, detected,
                      det_ms, enc_ms, total_ms)
    return rows, trow


# --- CSV output -------------------------------------------------------------

def write_merged_csv(path, new_rows, pipelines_run, fieldnames, sort_key):
    existing = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f)
                        if r.get("pipeline") not in pipelines_run]
    rows = existing + list(new_rows)
    rows.sort(key=sort_key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def pipe_index(row):
    p = row.get("pipeline", "")
    return PIPELINES.index(p) if p in PIPELINES else len(PIPELINES)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipelines", default=",".join(PIPELINES))
    parser.add_argument("--pairs-dir",
                        default=os.path.join("datasets", "public_faces",
                                             "lfw_pairs"))
    parser.add_argument("--enroll-dir", default=ces.ENROLL_DIR)
    parser.add_argument("--workers", type=int, default=2,
                        help="parallel extraction workers (default 2; each "
                             "dlib worker uses ~180 MB)")
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--timing-sample", type=int, default=50)
    parser.add_argument("--max-pairs", type=int, default=0,
                        help="use only the first N pairs (0 = all; smoke tests)")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-session", action="store_true")
    parser.add_argument("--user-id", type=int, default=None)
    args = parser.parse_args()

    pipeline_names = [p.strip() for p in args.pipelines.split(",")
                      if p.strip()]
    for name in pipeline_names:
        if name not in PIPELINES:
            print(f"ERROR: unknown pipeline {name} "
                  f"(choose from {', '.join(PIPELINES)})")
            return 2

    pairs_csv = os.path.join(args.pairs_dir, PAIRS_CSV_NAME)
    if not os.path.exists(pairs_csv):
        print(f"ERROR: {pairs_csv} not found. "
              "Run: python scripts/download_lfw_pairs.py")
        return 2
    pairs = load_pairs(pairs_csv)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    rel_paths = unique_images(pairs)
    missing_files = [r for r in rel_paths
                     if not os.path.exists(os.path.join(args.pairs_dir, r))]
    if missing_files:
        print(f"ERROR: {len(missing_files)} image files missing "
              f"(first: {missing_files[0]}). "
              "Run: python scripts/download_lfw_pairs.py")
        return 2
    n_val = sum(1 for p in pairs if p["split"] == "validation")
    n_test = sum(1 for p in pairs if p["split"] == "test")
    print(f"LFW pairs: {len(pairs)} total ({n_val} validation folds 1-5, "
          f"{n_test} test folds 6-10); {len(rel_paths)} unique images")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary_rows, distance_rows, session_rows = [], [], []
    timing_rows, extraction_rows = [], []
    thresholds = {}
    written = []

    for name in pipeline_names:
        try:
            build_pipeline(name)
        except FileNotFoundError as e:
            print(f"\n=== {name}: skipped ({e}) ===")
            continue
        print(f"\n=== {name} ({DISTANCE_METRIC[name]}) ===")

        if not args.skip_timing:
            n_sample = min(args.timing_sample, len(rel_paths))
            print(f"Timing on first {n_sample} LFW images (single process)...")
            timing_rows.extend(
                measure_timing(name, rel_paths, args.pairs_dir, n_sample))

        if args.skip_extract:
            cache = load_cache(name)
            wall = 0.0
            todo = 0
        else:
            cache, wall, todo = extract_all(
                name, rel_paths, args.pairs_dir, args.workers)
            if todo:
                extraction_rows.append({
                    "pipeline": name,
                    "workers": args.workers,
                    "images_processed": todo,
                    "wall_seconds": f"{wall:.1f}",
                    "effective_s_per_image": f"{wall / todo:.3f}",
                })

        cached_ok = sum(1 for r in rel_paths if r in cache)
        print(f"[{name}] cache has {cached_ok}/{len(rel_paths)} images")
        rows = pair_rows(pairs, cache, name)
        uncached = sum(1 for r in rows if not r["cached"])
        if uncached:
            print(f"[{name}] {uncached} pairs excluded (image not in cache)")
        val_same = [r["distance"] for r in rows
                    if r["cached"] and r["split"] == "validation" and r["same"]]
        val_diff = [r["distance"] for r in rows
                    if r["cached"] and r["split"] == "validation"
                    and not r["same"]]
        test_same = [r["distance"] for r in rows
                     if r["cached"] and r["split"] == "test" and r["same"]]
        test_diff = [r["distance"] for r in rows
                     if r["cached"] and r["split"] == "test" and not r["same"]]

        threshold = choose_threshold(val_diff, args.target_far)
        if threshold is None:
            print(f"[{name}] cannot choose threshold "
                  "(no validation impostor pairs with embeddings)")
            continue
        thresholds[name] = threshold
        val = metrics(val_same, val_diff, threshold)
        test = metrics(test_same, test_diff, threshold)
        ref_t = REFERENCE_THRESHOLD[name]
        ref_test = metrics(test_same, test_diff, ref_t)

        summary_rows.append({
            "pipeline": name,
            "distance_metric": DISTANCE_METRIC[name],
            "target_far_validation": f"{args.target_far:.4f}",
            "threshold": f"{threshold:.4f}",
            "validation_far": f"{val['far']:.4f}",
            "validation_frr": f"{val['frr']:.4f}",
            "validation_far_detected": f"{val['far_detected']:.4f}",
            "validation_frr_detected": f"{val['frr_detected']:.4f}",
            "validation_same_pairs": val["n_same"],
            "validation_diff_pairs": val["n_diff"],
            "validation_same_both_detected": val["same_both_detected"],
            "validation_diff_both_detected": val["diff_both_detected"],
            "validation_same_no_face": val["same_no_face"],
            "validation_diff_no_face": val["diff_no_face"],
            "test_far": f"{test['far']:.4f}",
            "test_frr": f"{test['frr']:.4f}",
            "test_far_detected": f"{test['far_detected']:.4f}",
            "test_frr_detected": f"{test['frr_detected']:.4f}",
            "test_false_accepts": test["false_accepts"],
            "test_false_rejects": test["false_rejects"],
            "test_same_pairs": test["n_same"],
            "test_diff_pairs": test["n_diff"],
            "test_same_both_detected": test["same_both_detected"],
            "test_diff_both_detected": test["diff_both_detected"],
            "test_same_no_face": test["same_no_face"],
            "test_diff_no_face": test["diff_no_face"],
            "reference_threshold": f"{ref_t:.4f}",
            "reference_test_far": f"{ref_test['far']:.4f}",
            "reference_test_frr": f"{ref_test['frr']:.4f}",
        })

        for r in rows:
            if not r["cached"]:
                continue
            d = r["distance"]
            accepted = d is not None and d <= threshold
            distance_rows.append({
                "pipeline": name,
                "pair_id": r["pair_id"],
                "fold_id": r["fold_id"],
                "split": r["split"],
                "is_same": "1" if r["same"] else "0",
                "image_a": r["image_a"],
                "image_b": r["image_b"],
                "detected_a": int(r["detected_a"]),
                "detected_b": int(r["detected_b"]),
                "distance": f"{d:.6f}" if d is not None else "",
                "threshold": f"{threshold:.4f}",
                "accepted": int(accepted),
            })

        print(f"  Chosen threshold (FAR_val <= {args.target_far:.2%}): "
              f"{threshold:.4f}")
        print(f"  Validation: FAR={val['far']:.4f} "
              f"({val['false_accepts']}/{val['n_diff']}) "
              f"FRR={val['frr']:.4f} "
              f"({val['false_rejects']}/{val['n_same']}) "
              f"same_both_detected={val['same_both_detected']}/{val['n_same']} "
              f"diff_both_detected={val['diff_both_detected']}/{val['n_diff']}")
        print(f"  Test:       FAR={test['far']:.4f} "
              f"({test['false_accepts']}/{test['n_diff']}) "
              f"FRR={test['frr']:.4f} "
              f"({test['false_rejects']}/{test['n_same']}) "
              f"same_both_detected={test['same_both_detected']}/{test['n_same']} "
              f"diff_both_detected={test['diff_both_detected']}/{test['n_diff']}")
        print(f"  Test (both faces detected only): FAR={test['far_detected']:.4f} "
              f"FRR={test['frr_detected']:.4f}")
        print(f"  Test no-face pairs: same={test['same_no_face']}/{test['n_same']} "
              f"different={test['diff_no_face']}/{test['n_diff']} "
              "(counted as rejected in FRR/FAR above)")
        print(f"  Reference at {ref_t:.3f}: test FAR={ref_test['far']:.4f} "
              f"FRR={ref_test['frr']:.4f}")
        written.append(name)

    if written:
        write_merged_csv(
            os.path.join(RESULTS_DIR, "lfw_pairs_summary.csv"),
            summary_rows, written, SUMMARY_FIELDS,
            lambda r: (pipe_index(r),))
        write_merged_csv(
            os.path.join(RESULTS_DIR, "lfw_pairs_distances.csv"),
            distance_rows, written, DISTANCE_FIELDS,
            lambda r: (pipe_index(r), int(r["pair_id"])))
        print(f"\nWrote {os.path.join(RESULTS_DIR, 'lfw_pairs_summary.csv')}")
        print(f"Wrote {os.path.join(RESULTS_DIR, 'lfw_pairs_distances.csv')}")

    if not args.skip_session and written:
        frontal_path, pose_paths, enroll_abs = canonical_enrollment(
            args.enroll_dir)
        if frontal_path is None:
            print("\nSession frames: canonical enrollment frames not found; "
                  "skipping preliminary session evaluation.")
        else:
            print(f"\n=== Session frames (preliminary, one session) ===")
            print(f"Enrollment frames: {frontal_path} + {len(pose_paths)} poses")
            stored_enc = load_stored_encoding(args.user_id)
            for name in written:
                rows, trow = session_evaluation(
                    name, thresholds[name], args.enroll_dir, frontal_path,
                    pose_paths, enroll_abs, stored_enc)
                session_rows.extend(rows)
                timing_rows.append(trow)
                print(f"\n-- {name} at threshold {thresholds[name]:.4f} --")
                for r in rows:
                    print(f"  {r['strategy']:15s} detected={r['detected']}/"
                          f"{r['frames']} rejected={r['rejected']} "
                          f"FRR_pre={r['frr_preliminary']} "
                          f"FRR_pre_detected={r['frr_preliminary_detected']} "
                          f"median={r['median_distance'] or 'n/a'}")
            write_merged_csv(
                os.path.join(RESULTS_DIR,
                             "lfw_pairs_session_preliminary.csv"),
                session_rows, written, SESSION_FIELDS,
                lambda r: (pipe_index(r),
                           STRATEGY_ORDER.index(r["strategy"])
                           if r["strategy"] in STRATEGY_ORDER else 99))
            print(f"\nWrote "
                  f"{os.path.join(RESULTS_DIR, 'lfw_pairs_session_preliminary.csv')}")

    if timing_rows:
        write_merged_csv(
            os.path.join(RESULTS_DIR, "lfw_pairs_timing.csv"),
            timing_rows, written, TIMING_FIELDS,
            lambda r: (pipe_index(r), r.get("dataset", "")))
        print(f"Wrote {os.path.join(RESULTS_DIR, 'lfw_pairs_timing.csv')}")
    if written:
        # Also written when no extraction happened (all cached), so stale rows
        # for the pipelines being run (e.g. from smoke tests) are dropped.
        write_merged_csv(
            os.path.join(RESULTS_DIR, "lfw_pairs_extraction_time.csv"),
            extraction_rows, written, EXTRACTION_FIELDS,
            lambda r: (pipe_index(r),))
        if extraction_rows:
            print(f"Wrote "
                  f"{os.path.join(RESULTS_DIR, 'lfw_pairs_extraction_time.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
