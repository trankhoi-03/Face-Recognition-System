from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
import time
import hmac
import threading
import faiss
from dotenv import load_dotenv

from database import save_user, get_all_users, mark_attendance_in_db
from core import detect_faces, box_area, encode_faces
from antispoof import AntiSpoofModel

load_dotenv()

USERS_CACHE = []
LAST_ATTENDANCE = {}
# Guards FAISS index, USERS_CACHE and LAST_ATTENDANCE. Held while a snapshot is
# built and while the cooldown check + DB write run, so concurrent requests
# cannot see a half-built index or log the same user twice.
STATE_LOCK = threading.Lock()
COOLDOWN_TIME = 60
MATCH_THRESHOLD = 0.36
LIVENESS_THRESHOLD_DEFAULT = 0.918449

_antispoof_model = None
_antispoof_model_lock = threading.Lock()

# Off by default. Set ATTENDANCE_DEBUG_SAVE=1 in backend/.env to save each
# /mark_attendance frame with detected boxes into a gitignored folder.
DEBUG_SAVE_ENABLED = os.getenv("ATTENDANCE_DEBUG_SAVE", "").strip().lower() in (
    "1", "true", "yes", "on")
DEBUG_SAVE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "attendance_debug")

VECTOR_DIMENSION = 128
faiss_index = faiss.IndexFlatL2(VECTOR_DIMENSION)
user_id_map = []


def _parse_bool(value):
    return value.strip().lower() in ("1", "true", "yes", "on")


def is_debug_enabled():
    return _parse_bool(os.getenv("FLASK_DEBUG", ""))


def _max_upload_bytes():
    raw = os.getenv("MAX_UPLOAD_MB", "").strip()
    try:
        mb = float(raw) if raw else 5.0
    except ValueError:
        mb = 5.0
    if mb <= 0:
        mb = 5.0
    return int(mb * 1024 * 1024)


def _cors_origins():
    return [o.strip() for o in os.getenv("CORS_ORIGIN", "").split(",") if o.strip()]


def _liveness_threshold():
    raw = os.getenv("LIVENESS_THRESHOLD", "").strip()
    try:
        value = float(raw) if raw else LIVENESS_THRESHOLD_DEFAULT
    except ValueError:
        return LIVENESS_THRESHOLD_DEFAULT
    if not 0.0 <= value <= 1.0:
        return LIVENESS_THRESHOLD_DEFAULT
    return value


LIVENESS_THRESHOLD = _liveness_threshold()


def get_antispoof_model():
    """Return the shared anti-spoofing model, or None if it cannot be loaded.

    Callers must fail closed when this returns None: no attendance may be
    logged without a liveness check.
    """
    global _antispoof_model
    if _antispoof_model is None:
        with _antispoof_model_lock:
            if _antispoof_model is None:
                try:
                    _antispoof_model = AntiSpoofModel()
                except Exception as e:
                    print(f"Anti-spoofing model unavailable: {e}")
                    return None
    return _antispoof_model


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = _max_upload_bytes()
CORS(app, origins=_cors_origins())


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Image too large"}), 413

def build_faiss_index(users_from_db):
    """Build a fresh FAISS index and swap it in atomically.

    Callers must hold STATE_LOCK. The new index is fully built before the
    globals are replaced, so readers never see a reset or partial index.
    """
    global faiss_index, user_id_map, USERS_CACHE
    new_index = faiss.IndexFlatL2(VECTOR_DIMENSION)
    new_user_id_map = []
    users = list(users_from_db or [])
    if users:
        encodings_matrix = np.array(
            [user['encoding'] for user in users]).astype('float32')
        new_index.add(encodings_matrix)
        new_user_id_map = [user['id'] for user in users]
    faiss_index = new_index
    user_id_map = new_user_id_map
    USERS_CACHE = users
    print(f">>> Loaded {faiss_index.ntotal} vectors into FAISS.")


def ensure_index_loaded():
    """Lazy-load users from the DB on the first request (thread-safe)."""
    with STATE_LOCK:
        if faiss_index.ntotal == 0:
            build_faiss_index(get_all_users())


def _rebuild_index_from_db():
    with STATE_LOCK:
        build_faiss_index(get_all_users())


def take_snapshot():
    """Return a consistent (faiss_index, users_cache) pair under the lock."""
    with STATE_LOCK:
        return faiss_index, USERS_CACHE


def read_image_from_request(file_storage):
    try:
        # 1. Read the raw bytes from the upload
        in_memory_file = file_storage.read()
        
        # 2. Convert bytes to numpy array (uint8)
        nparr = np.frombuffer(in_memory_file, np.uint8)
        
        # 3. Decode into an image using OpenCV (BGR, as YuNet expects)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        return img
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def save_debug_frame(bgr_img, locations, chosen_location, match_info, result):
    """Save the attendance frame with detected boxes drawn (debug only).

    Returns the saved file name, or None on failure. Never raises.
    """
    try:
        os.makedirs(DEBUG_SAVE_DIR, exist_ok=True)
        canvas = bgr_img.copy()
        for loc in locations:
            t, r, b, l = loc
            if loc == chosen_location:
                cv2.rectangle(canvas, (l, t), (r, b), (0, 255, 0), 2)
            else:
                cv2.rectangle(canvas, (l, t), (r, b), (0, 165, 255), 1)
        if match_info is not None:
            text = (f"faces={match_info['faces']} box={match_info['box']} "
                    f"dist={match_info['distance']} "
                    f"score={match_info.get('real_score', 'n/a')} "
                    f"user={match_info['matched_user_id']} "
                    f"{result}")
            cv2.putText(canvas, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 3)
            cv2.putText(canvas, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 255), 1)
        else:
            cv2.putText(canvas, f"faces={len(locations)} {result}", (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(canvas, f"faces={len(locations)} {result}", (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        now = time.time()
        name = "{}_{}_{}.jpg".format(
            time.strftime("%Y%m%d_%H%M%S", time.localtime(now)),
            int((now % 1) * 1000), result)
        path = os.path.join(DEBUG_SAVE_DIR, name)
        ok = cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            print(f"Could not write debug frame: {path}")
            return None
        return name
    except Exception as e:
        print(f"Debug frame save failed: {e}")
        return None


def _admin_key_ok(provided):
    """Check the admin key against ADMIN_KEY from .env.

    Returns None when ADMIN_KEY is not configured (caller must fail closed),
    True when the provided key matches, False otherwise.
    """
    expected = os.getenv("ADMIN_KEY", "").strip()
    if not expected:
        return None
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"),
                               expected.encode("utf-8"))


@app.route('/register', methods=['POST'])
def register():
    # 0. Require the admin key (typed by the admin in the Register form)
    key_ok = _admin_key_ok(request.form.get('admin_key', ''))
    if key_ok is None:
        return jsonify({"error": "Registration is disabled: ADMIN_KEY is not set"}), 503
    if not key_ok:
        return jsonify({"error": "Invalid admin key"}), 401

    # 1. Check if data exists
    if 'image' not in request.files or 'name' not in request.form:
        return jsonify({"error": "Missing image or name"}), 400

    name = request.form['name']
    file = request.files['image']

    print(f"--- Registration Request for: {name} ---")

    # 2. Process Image
    img_bgr = read_image_from_request(file)
    if img_bgr is None:
        return jsonify({"error": "Invalid image format"}), 400

    # 3. Detect faces with YuNet (shared with /mark_attendance)
    try:
        locations = detect_faces(img_bgr)
    except FileNotFoundError as e:
        print(f"Detector error: {e}")
        return jsonify({"error": "Face detector model not available"}), 500

    if len(locations) == 0:
        return jsonify({"error": "No face detected! Please upload a clear photo."}), 400
    if len(locations) > 1:
        return jsonify({"error": "Multiple faces detected! Please make sure only one person is in the frame."}), 400

    # 4. Generate Encoding
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    encodings = encode_faces(img_rgb, locations)

    if len(encodings) == 0:
        return jsonify({"error": "No face detected! Please upload a clear photo."}), 400

    # 5. Save to Database
    encoding = encodings[0]
    success = save_user(name, encoding)

    if success:
        _rebuild_index_from_db()
        return jsonify({"message": f"User {name} registered successfully!"}), 200
    else:
        return jsonify({"error": "Database error"}), 500

@app.route('/mark_attendance', methods=['POST'])
def attendance():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']

    # 1. Process Input Image (Webcam Snapshot)
    unknown_img_bgr = read_image_from_request(file)
    if unknown_img_bgr is None:
        return jsonify({"error": "Could not process image"}), 400

    img_h, img_w = unknown_img_bgr.shape[:2]

    # 2. Find face in snapshot with YuNet (shared with /register)
    try:
        locations = detect_faces(unknown_img_bgr)
    except FileNotFoundError as e:
        print(f"Detector error: {e}")
        return jsonify({"status": "error", "message": "Face detector model not available"}), 500

    if len(locations) == 0:
        print(f">>> Attendance: faces=0 box=n/a ratio=n/a distance=n/a "
              f"threshold={MATCH_THRESHOLD:.2f} real_score=n/a "
              f"liveness_threshold={LIVENESS_THRESHOLD:.6f} "
              f"matched_user_id=None result=no_face")
        if DEBUG_SAVE_ENABLED:
            save_debug_frame(unknown_img_bgr, [], None, None, "no_face")
        return jsonify({"status": "no_face", "message": "No face detected"}), 200

    # Use the largest face when several people are in frame
    largest_location = max(locations, key=box_area)
    top, right, bottom, left = largest_location
    box_w, box_h = right - left, bottom - top
    box_ratio = box_area(largest_location) / float(img_w * img_h)

    # Liveness check on the same received frame and face box. If the model is
    # missing, fail closed: no attendance may be logged without this check.
    antispoof_model = get_antispoof_model()
    if antispoof_model is None:
        return jsonify({"status": "error",
                        "message": "Anti-spoofing model not available"}), 500
    liveness = antispoof_model.predict(unknown_img_bgr, largest_location)
    real_score = float(liveness["real_score"])
    liveness_ok = real_score >= LIVENESS_THRESHOLD

    unknown_img_rgb = cv2.cvtColor(unknown_img_bgr, cv2.COLOR_BGR2RGB)
    unknown_encodings = encode_faces(unknown_img_rgb, [largest_location])
    if len(unknown_encodings) == 0:
        print(f">>> Attendance: faces={len(locations)} box={box_w}x{box_h} "
              f"ratio={box_ratio:.2f} real_score={real_score:.4f} "
              f"liveness_threshold={LIVENESS_THRESHOLD:.6f} "
              f"-> no_encoding (no_face)")
        if DEBUG_SAVE_ENABLED:
            save_debug_frame(unknown_img_bgr, locations, largest_location,
                             None, "no_encoding")
        return jsonify({"status": "no_face", "message": "No face detected"}), 200

    unknown_encoding = unknown_encodings[0]

    # 3. Use FAISS to find faster instead of looping through all users.
    # Load from DB on the first request, then read one consistent snapshot so
    # the index and the user list always match.
    ensure_index_loaded()
    index, users = take_snapshot()

    detected_user = None
    distance = None

    if index.ntotal > 0:
        query_vector = np.array([unknown_encoding]).astype('float32')

        # Find a close match (k=1)
        k = 1
        distances, indices = index.search(query_vector, k)

        # Extract the L2 distance (squared) and the index of the matched user
        distance = float(distances[0][0])
        matched_idx = int(indices[0][0])

        if distance <= MATCH_THRESHOLD and matched_idx != -1:
            detected_user = users[matched_idx]

    match_info = {
        "faces": len(locations),
        "box": f"{box_w}x{box_h}",
        "box_ratio": f"{box_ratio:.2f}",
        "distance": "n/a" if distance is None else f"{distance:.4f}",
        "threshold": f"{MATCH_THRESHOLD:.2f}",
        "real_score": f"{real_score:.4f}",
        "liveness_threshold": f"{LIVENESS_THRESHOLD:.6f}",
        "matched_user_id": detected_user["id"] if detected_user else None,
    }
    if not liveness_ok:
        match_info["result"] = "spoof"
    elif detected_user:
        match_info["result"] = "success"
    elif distance is None:
        match_info["result"] = "no_users"
    else:
        match_info["result"] = "unknown"

    if DEBUG_SAVE_ENABLED:
        match_info["debug_image"] = save_debug_frame(
            unknown_img_bgr, locations, largest_location, match_info,
            match_info["result"])

    print(">>> Attendance: faces={faces} box={box} ratio={box_ratio} "
          "distance={distance} threshold={threshold} "
          "real_score={real_score} "
          "liveness_threshold={liveness_threshold} "
          "matched_user_id={matched_user_id} result={result}".format(**match_info))

    # 4. Handle Result
    if not liveness_ok:
        return jsonify({
            "status": "spoof",
            "message": "Spoof detected",
            "real_score": round(real_score, 4)
        }), 200
    if detected_user:
        user_id = detected_user['id']
        # Check the cooldown and write the attendance under the same lock, so
        # two simultaneous requests for the same user log only once.
        with STATE_LOCK:
            current_time = time.time()
            last = LAST_ATTENDANCE.get(user_id)
            if last is None or (current_time - last > COOLDOWN_TIME):
                if not mark_attendance_in_db(user_id):
                    return jsonify({"status": "error", "message": "Could not save attendance"}), 500
                LAST_ATTENDANCE[user_id] = current_time
                print(f">>> Saved attendance to DB for User ID: {user_id}")
            else:
                print(f">>> Skipped DB write. User {user_id} is in cooldown.")

        return jsonify({
            "status": "success",
            "user": detected_user['name'],
            "user_id": user_id,
            "real_score": round(real_score, 4)
        }), 200
    else:
        return jsonify({"status": "unknown", "message": "Face not recognized",
                        "real_score": round(real_score, 4)}), 200

if __name__ == '__main__':
    app.run(debug=is_debug_enabled(), port=5000)