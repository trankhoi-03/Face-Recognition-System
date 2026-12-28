import numpy as np
import pytest

from conftest import FakeAntiSpoofModel, image_upload, reload_app


def _user(uid, name, value):
    return {"id": uid, "name": name,
            "encoding": np.full(128, value, dtype=np.float64)}


def _post_attendance(app):
    client = app.app.test_client()
    return client.post("/mark_attendance", data=image_upload(),
                       content_type="multipart/form-data")


def test_liveness_threshold_default(monkeypatch):
    app = reload_app(monkeypatch, LIVENESS_THRESHOLD=None)
    assert app.LIVENESS_THRESHOLD == 0.918449
    app = reload_app(monkeypatch, LIVENESS_THRESHOLD="")
    assert app.LIVENESS_THRESHOLD == 0.918449


def test_liveness_threshold_read_from_env(monkeypatch):
    app = reload_app(monkeypatch, LIVENESS_THRESHOLD="0.85")
    assert app.LIVENESS_THRESHOLD == 0.85


@pytest.mark.parametrize("raw", ["abc", "-0.1", "1.5", "nan"])
def test_liveness_threshold_invalid_falls_back_to_default(monkeypatch, raw):
    app = reload_app(monkeypatch, LIVENESS_THRESHOLD=raw)
    # "nan" parses as float but fails the 0..1 range check
    assert app.LIVENESS_THRESHOLD == 0.918449


def test_attendance_success_when_liveness_and_face_match_pass(
        app_module, monkeypatch, fake_image_pipeline, capsys):
    app = app_module
    model = FakeAntiSpoofModel(real_score=0.95)
    fake_image_pipeline(app, encoding=np.full(128, 0.1), model=model)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    r = _post_attendance(app)
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "success"
    assert body["user_id"] == 7
    assert body["real_score"] == 0.95
    assert logged == [7]

    out = capsys.readouterr().out
    assert "real_score=0.9500" in out
    assert "result=success" in out


def test_attendance_spoof_does_not_log_attendance(
        app_module, monkeypatch, fake_image_pipeline, capsys):
    app = app_module
    model = FakeAntiSpoofModel(real_score=0.5)
    fake_image_pipeline(app, encoding=np.full(128, 0.1), model=model)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    r = _post_attendance(app)
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "spoof"
    assert body["real_score"] == 0.5
    assert logged == []
    assert 7 not in app.LAST_ATTENDANCE

    out = capsys.readouterr().out
    assert "real_score=0.5000" in out
    assert "result=spoof" in out


def test_attendance_spoof_takes_precedence_over_unknown_face(
        app_module, monkeypatch, fake_image_pipeline):
    # Liveness fails and the face is not in the DB: still reported as spoof,
    # never as unknown, and nothing is logged.
    app = app_module
    model = FakeAntiSpoofModel(real_score=0.1)
    fake_image_pipeline(app, encoding=np.full(128, 0.9), model=model)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    body = _post_attendance(app).get_json()
    assert body["status"] == "spoof"
    assert logged == []


def test_attendance_unknown_when_liveness_passes_but_face_does_not_match(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    fake_image_pipeline(app, encoding=np.full(128, 0.9),
                        real_score=0.99)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    body = _post_attendance(app).get_json()
    assert body["status"] == "unknown"
    assert logged == []


def test_attendance_liveness_threshold_boundary(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    app.LIVENESS_THRESHOLD = 0.9
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    # Exactly at the threshold passes (real_score >= threshold).
    fake_image_pipeline(app, encoding=np.full(128, 0.1), real_score=0.9)
    assert _post_attendance(app).get_json()["status"] == "success"
    assert logged == [7]

    # Just below the threshold is spoof.
    app.LAST_ATTENDANCE.clear()
    fake_image_pipeline(app, encoding=np.full(128, 0.1), real_score=0.899999)
    assert _post_attendance(app).get_json()["status"] == "spoof"
    assert logged == [7]


def test_attendance_fails_closed_when_model_missing(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    fake_image_pipeline(app, encoding=np.full(128, 0.1))
    monkeypatch.setattr(app, "get_antispoof_model", lambda: None)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    r = _post_attendance(app)
    assert r.status_code == 500
    body = r.get_json()
    assert body["status"] == "error"
    assert "model" in body["message"].lower()
    assert logged == []
    assert 7 not in app.LAST_ATTENDANCE


def test_get_antispoof_model_returns_none_when_model_files_missing(
        app_module, monkeypatch):
    app = app_module

    def boom(*args, **kwargs):
        raise FileNotFoundError("model files missing")

    monkeypatch.setattr(app, "AntiSpoofModel", boom)
    assert app.get_antispoof_model() is None
    # Still None on later calls (nothing cached from the failed load).
    assert app.get_antispoof_model() is None


def test_liveness_uses_same_frame_and_largest_face_box(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    locations = [(10, 50, 50, 10), (5, 80, 45, 20)]
    model = FakeAntiSpoofModel(real_score=0.99)
    fake_image_pipeline(app, locations=locations, encoding=np.full(128, 0.1),
                        model=model)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    monkeypatch.setattr(app, "mark_attendance_in_db", lambda uid: True)

    _post_attendance(app)
    assert len(model.calls) == 1
    shape, box = model.calls[0]
    # Frame passed to the liveness model is the decoded request frame
    # (100x100x3 BGR, from fake_image_pipeline).
    assert shape == (100, 100, 3)
    # Largest box by area: (5, 80, 45, 20) is 40x60=2400 vs 40x40=1600.
    assert box == (5, 80, 45, 20)


def test_no_face_returns_no_face_without_running_liveness(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    model = FakeAntiSpoofModel(real_score=0.99)
    fake_image_pipeline(app, locations=[], model=model)
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    body = _post_attendance(app).get_json()
    assert body["status"] == "no_face"
    assert model.calls == []
    assert logged == []


def test_register_does_not_run_liveness(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    model = FakeAntiSpoofModel(real_score=0.0)
    fake_image_pipeline(app, encoding=np.full(128, 0.1), model=model)
    users = [_user(1, "A", 0.1)]
    monkeypatch.setattr(app, "get_all_users", lambda: list(users))
    monkeypatch.setattr(app, "save_user",
                        lambda name, enc: users.append(_user(2, "B", 0.2)) or True)

    client = app.app.test_client()
    r = client.post("/register", data=image_upload({
        "name": "B", "admin_key": "test-admin-key"}),
        content_type="multipart/form-data")
    assert r.status_code == 200
    assert model.calls == []
