import importlib
import io
import os
import sys

import numpy as np
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def reload_app(monkeypatch, **env):
    """Reload backend/app.py with the given environment variables.

    Every test gets a fresh module so module-level config and in-memory state
    (FAISS index, user cache, cooldown timestamps) start clean.
    """
    defaults = {
        "ADMIN_KEY": "test-admin-key",
        "CORS_ORIGIN": "http://localhost:5173",
        "FLASK_DEBUG": "0",
        "MAX_UPLOAD_MB": "5",
    }
    defaults.update(env)
    for key, value in defaults.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    import app as app_mod
    return importlib.reload(app_mod)


@pytest.fixture
def app_module(monkeypatch):
    return reload_app(monkeypatch)


class FakeAntiSpoofModel:
    """Stand-in for AntiSpoofModel that returns a fixed real_score."""

    def __init__(self, real_score=0.99):
        self.real_score = real_score
        self.calls = []

    def predict(self, bgr, box):
        self.calls.append((bgr.shape, box))
        return {
            "real_score": float(self.real_score),
            "prob_print": 0.0,
            "prob_real": float(self.real_score),
            "prob_screen": 0.0,
            "per_model": {},
            "default_label": 1 if self.real_score >= 0.5 else 0,
            "default_accept": self.real_score >= 0.5,
        }


@pytest.fixture
def fake_image_pipeline(monkeypatch):
    """Patch image decoding, detection, encoding and liveness.

    No real image or ONNX model is needed. The fake liveness model returns
    real_score=0.99 by default, so /mark_attendance passes the default
    threshold unless a test passes a lower real_score or its own model.
    """

    def apply(app_mod, encoding=None, locations=None, real_score=0.99,
              model=None):
        if encoding is None:
            encoding = np.full(128, 0.1, dtype=np.float64)
        if locations is None:
            locations = [(10, 50, 50, 10)]
        if model is None:
            model = FakeAntiSpoofModel(real_score)
        monkeypatch.setattr(
            app_mod, "read_image_from_request",
            lambda file_storage: np.zeros((100, 100, 3), dtype=np.uint8))
        monkeypatch.setattr(app_mod, "detect_faces", lambda img: locations)
        monkeypatch.setattr(app_mod, "encode_faces",
                            lambda rgb, locs: [encoding.copy()])
        monkeypatch.setattr(app_mod, "get_antispoof_model", lambda: model)
        return encoding

    return apply


def image_upload(data=None):
    data = dict(data or {})
    data["image"] = (io.BytesIO(b"fake-jpeg-bytes"), "frame.jpg")
    return data
