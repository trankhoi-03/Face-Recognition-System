"""The exact image format the frontend sends to /mark_attendance.

react-webcam draws the video onto a 480px-wide canvas and exports JPEG at
quality 0.92. The backend receives that 480px JPEG, so evaluation scripts
derive it from the saved native frames.
"""

import cv2
import numpy as np

FRONTEND_WIDTH = 480         # matches react-webcam canvas width
FRONTEND_JPEG_QUALITY = 92   # matches react-webcam default screenshotQuality


def encode_frontend_jpeg(native_bgr):
    """Resize to 480px width (INTER_AREA) and encode as JPEG q=92 bytes."""
    h, w = native_bgr.shape[:2]
    out_h = int(round(h * FRONTEND_WIDTH / w))
    resized = cv2.resize(native_bgr, (FRONTEND_WIDTH, out_h),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized,
                           [cv2.IMWRITE_JPEG_QUALITY, FRONTEND_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def to_frontend_jpeg(native_bgr):
    """Return the decoded 480px JPEG (BGR) as the app receives it."""
    data = encode_frontend_jpeg(native_bgr)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
