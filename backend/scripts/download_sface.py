"""Download the OpenCV SFace face recognition ONNX model for the pipeline comparison.

The model is written to backend/models/ (gitignored) and is not committed.
Source: OpenCV Zoo, face_recognition_sface_2021dec.onnx.
License: Apache-2.0 (models/face_recognition_sface/LICENSE in opencv_zoo).
"""

import os
import sys
import urllib.request

MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/"
             "models/face_recognition_sface/face_recognition_sface_2021dec.onnx")
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "models", "face_recognition_sface_2021dec.onnx")


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.exists(DEST):
        print(f"already present: {DEST} ({os.path.getsize(DEST)} bytes)")
        return 0
    print(f"downloading {MODEL_URL}")
    urllib.request.urlretrieve(MODEL_URL, DEST)
    print(f"saved {DEST} ({os.path.getsize(DEST)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
