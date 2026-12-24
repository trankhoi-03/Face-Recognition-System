import os
import threading

import cv2
import face_recognition
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YUNET_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
YUNET_SCORE_THRESHOLD = 0.6
YUNET_NMS_THRESHOLD = 0.3

_detector = None
_detector_lock = threading.Lock()


def get_detector():
    """Create the shared YuNet detector on first use."""
    global _detector
    if _detector is None:
        if not os.path.exists(YUNET_MODEL_PATH):
            raise FileNotFoundError(
                f"YuNet model not found at {YUNET_MODEL_PATH}. "
                "Run: python scripts/download_yunet.py"
            )
        _detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL_PATH,
            "",
            (320, 320),
            score_threshold=YUNET_SCORE_THRESHOLD,
            nms_threshold=YUNET_NMS_THRESHOLD,
            top_k=5000,
        )
    return _detector


def detect_faces(bgr_img):
    """Detect faces with YuNet and return (top, right, bottom, left) boxes.

    YuNet returns (x, y, w, h); face_recognition expects (top, right, bottom,
    left). Boxes are clipped to the image bounds.
    """
    detector = get_detector()
    h, w = bgr_img.shape[:2]
    with _detector_lock:
        detector.setInputSize((w, h))
        _, faces = detector.detect(bgr_img)
    if faces is None:
        return []

    boxes = []
    for face in faces:
        x, y, fw, fh = face[:4]
        left = max(0, int(round(x)))
        top = max(0, int(round(y)))
        right = min(w, int(round(x + fw)))
        bottom = min(h, int(round(y + fh)))
        if right <= left or bottom <= top:
            continue
        boxes.append((top, right, bottom, left))
    return boxes


def box_area(box):
    top, right, bottom, left = box
    return (bottom - top) * (right - left)


def encode_faces(rgb_img, locations):
    """Compute 128-d encodings for the given (top, right, bottom, left) boxes."""
    return face_recognition.face_encodings(rgb_img, known_face_locations=locations)


def get_face_encoding(image_path):
    """
    Loads an image, converts it to standard RGB, and returns the face encoding.
    """
    try:
        # 1. Load image using OpenCV
        img = cv2.imread(image_path)

        if img is None:
            print(f"CRITICAL ERROR: Could not read file at {image_path}. Check if file exists.")
            return None

        # 2. Detect faces (YuNet works on BGR)
        locations = detect_faces(img)

        if locations:
            # 3. Encode in RGB (face_recognition standard)
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return encode_faces(rgb_img, [locations[0]])[0]
        else:
            print(f"Warning: No face found in {image_path}")
            return None

    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None


def check_match(known_encoding, unknown_encoding, tolerance=0.5):
    if known_encoding is None or unknown_encoding is None:
        return False

    distances = face_recognition.face_distance([known_encoding], unknown_encoding)
    print(f">>> Sai số khuôn mặt (Distance): {distances[0]}")

    matches = face_recognition.compare_faces([known_encoding], unknown_encoding, tolerance=tolerance)
    return matches[0]
