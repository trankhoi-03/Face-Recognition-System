from conftest import reload_app


def test_cors_allows_configured_origin(monkeypatch):
    app_mod = reload_app(monkeypatch, CORS_ORIGIN="http://localhost:5173")
    client = app_mod.app.test_client()

    resp = client.get("/mark_attendance",
                      headers={"Origin": "http://localhost:5173"})
    assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"


def test_cors_rejects_other_origin(monkeypatch):
    app_mod = reload_app(monkeypatch, CORS_ORIGIN="http://localhost:5173")
    client = app_mod.app.test_client()

    resp = client.get("/mark_attendance",
                      headers={"Origin": "http://evil.example"})
    assert resp.headers.get("Access-Control-Allow-Origin") is None


def test_cors_disabled_when_origin_unset(monkeypatch):
    app_mod = reload_app(monkeypatch, CORS_ORIGIN="")
    client = app_mod.app.test_client()

    resp = client.get("/mark_attendance",
                      headers={"Origin": "http://localhost:5173"})
    assert resp.headers.get("Access-Control-Allow-Origin") is None


def test_debug_off_by_default(monkeypatch):
    app_mod = reload_app(monkeypatch, FLASK_DEBUG="")
    assert app_mod.app.debug is False
    assert app_mod.is_debug_enabled() is False


def test_debug_can_be_enabled_from_env(monkeypatch):
    app_mod = reload_app(monkeypatch, FLASK_DEBUG="1")
    assert app_mod.is_debug_enabled() is True


def test_upload_limit_default_5mb(monkeypatch):
    app_mod = reload_app(monkeypatch, MAX_UPLOAD_MB="")
    assert app_mod.app.config["MAX_CONTENT_LENGTH"] == 5 * 1024 * 1024


def test_upload_limit_read_from_env(monkeypatch):
    app_mod = reload_app(monkeypatch, MAX_UPLOAD_MB="2")
    assert app_mod.app.config["MAX_CONTENT_LENGTH"] == 2 * 1024 * 1024


def test_oversized_upload_returns_413_json(monkeypatch):
    app_mod = reload_app(monkeypatch, MAX_UPLOAD_MB="1")
    client = app_mod.app.test_client()

    big = b"x" * (1024 * 1024 + 1024)
    resp = client.post("/mark_attendance",
                       data={"image": (io_bytes(big), "big.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 413
    assert "error" in resp.get_json()


def io_bytes(data):
    import io
    return io.BytesIO(data)
