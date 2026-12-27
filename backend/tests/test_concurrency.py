import threading
import time

import numpy as np

from conftest import image_upload


def _user(uid, name, value):
    return {"id": uid, "name": name,
            "encoding": np.full(128, value, dtype=np.float64)}


def _run_concurrent(func, count):
    results = [None] * count
    errors = []

    def worker(i):
        try:
            results[i] = func(i)
        except Exception as e:  # pragma: no cover - surfaces in assertion below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    return results


def test_build_faiss_index_swaps_atomically(app_module):
    app = app_module
    users = [_user(1, "A", 0.1), _user(2, "B", 0.2)]
    app.build_faiss_index(users)
    index, cache = app.take_snapshot()
    assert index.ntotal == 2
    assert app.user_id_map == [1, 2]
    assert [u["id"] for u in cache] == [1, 2]

    # Rebuilding replaces the globals; the old index object is untouched.
    app.build_faiss_index([_user(3, "C", 0.3)])
    index2, cache2 = app.take_snapshot()
    assert index2 is not index
    assert index.ntotal == 2
    assert index2.ntotal == 1
    assert [u["id"] for u in cache2] == [3]


def test_ensure_index_loaded_only_loads_once(app_module, monkeypatch):
    app = app_module
    calls = []
    monkeypatch.setattr(app, "get_all_users",
                        lambda: calls.append(1) or [_user(1, "A", 0.1)])

    results = _run_concurrent(lambda i: app.ensure_index_loaded(), 10)
    assert results == [None] * 10
    assert len(calls) == 1
    assert app.take_snapshot()[0].ntotal == 1


def test_attendance_concurrent_requests_log_once(app_module, monkeypatch,
                                                 fake_image_pipeline):
    app = app_module
    encoding = fake_image_pipeline(app, encoding=np.full(128, 0.1))
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    logged = []
    log_lock = threading.Lock()

    def fake_mark(user_id):
        time.sleep(0.05)
        with log_lock:
            logged.append(user_id)
        return True

    monkeypatch.setattr(app, "mark_attendance_in_db", fake_mark)

    client = app.app.test_client()
    results = _run_concurrent(
        lambda i: client.post("/mark_attendance", data=image_upload(),
                              content_type="multipart/form-data"),
        8)

    assert logged == [7]
    assert all(r.status_code == 200 for r in results)
    assert all(r.get_json()["status"] == "success" for r in results)
    assert all(r.get_json()["user_id"] == 7 for r in results)
    assert encoding is not None


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def time(self):
        return self.now


def test_attendance_cooldown_boundary_uses_mocked_clock(app_module, monkeypatch,
                                                       fake_image_pipeline):
    app = app_module
    fake_image_pipeline(app, encoding=np.full(128, 0.1))
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    monkeypatch.setattr(app, "COOLDOWN_TIME", 60)
    clock = FakeClock()
    monkeypatch.setattr(app, "time", clock)
    logged = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: logged.append(uid) or True)

    client = app.app.test_client()

    def post():
        return client.post("/mark_attendance", data=image_upload(),
                           content_type="multipart/form-data")

    # First request logs and starts the cooldown at t = 1000.
    assert post().status_code == 200
    assert logged == [7]

    # Exactly at the boundary (elapsed == COOLDOWN_TIME) it is still in cooldown.
    clock.now = 1060.0
    assert post().status_code == 200
    assert logged == [7]

    # Just before expiry.
    clock.now = 1059.999
    assert post().status_code == 200
    assert logged == [7]

    # Just after expiry: logs again and restarts the cooldown at t = 1060.001.
    clock.now = 1060.001
    assert post().status_code == 200
    assert logged == [7, 7]

    # The cooldown restarted from the second log.
    clock.now = 1119.999
    assert post().status_code == 200
    assert logged == [7, 7]

    clock.now = 1120.002
    assert post().status_code == 200
    assert logged == [7, 7, 7]


def test_attendance_does_not_update_cooldown_when_db_write_fails(
        app_module, monkeypatch, fake_image_pipeline):
    app = app_module
    fake_image_pipeline(app, encoding=np.full(128, 0.1))
    monkeypatch.setattr(app, "get_all_users", lambda: [_user(7, "Khoi", 0.1)])
    calls = []
    monkeypatch.setattr(app, "mark_attendance_in_db",
                        lambda uid: calls.append(uid) and False)

    client = app.app.test_client()
    r = client.post("/mark_attendance", data=image_upload(),
                    content_type="multipart/form-data")
    assert r.status_code == 500
    assert calls == [7]
    assert 7 not in app.LAST_ATTENDANCE


def test_register_rebuilds_index_under_lock(app_module, monkeypatch,
                                            fake_image_pipeline):
    app = app_module
    fake_image_pipeline(app, encoding=np.full(128, 0.1))
    users = [_user(1, "A", 0.1)]
    monkeypatch.setattr(app, "get_all_users", lambda: list(users))
    monkeypatch.setattr(app, "save_user",
                        lambda name, enc: users.append(_user(2, "B", 0.2)) or True)

    client = app.app.test_client()
    r = client.post("/register", data=image_upload({
        "name": "B", "admin_key": "test-admin-key"}),
        content_type="multipart/form-data")
    assert r.status_code == 200
    index, cache = app.take_snapshot()
    assert index.ntotal == 2
    assert [u["id"] for u in cache] == [1, 2]
