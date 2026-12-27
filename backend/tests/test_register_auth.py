from conftest import image_upload, reload_app


def register(client, **form):
    return client.post(
        "/register",
        data=image_upload({"name": "Alice", **form}),
        content_type="multipart/form-data",
    )


def test_register_fails_closed_when_admin_key_unset(monkeypatch, fake_image_pipeline):
    from conftest import reload_app
    app_mod = reload_app(monkeypatch, ADMIN_KEY="")
    fake_image_pipeline(app_mod)
    client = app_mod.app.test_client()

    resp = register(client, admin_key="anything")
    assert resp.status_code == 503
    assert "ADMIN_KEY" in resp.get_json()["error"]


def test_register_fails_closed_when_admin_key_whitespace(monkeypatch, fake_image_pipeline):
    app_mod = reload_app(monkeypatch, ADMIN_KEY="   ")
    fake_image_pipeline(app_mod)
    client = app_mod.app.test_client()

    assert register(client, admin_key="   ").status_code == 503


def test_register_rejects_missing_admin_key(app_module, fake_image_pipeline):
    fake_image_pipeline(app_module)
    saved = []
    app_module.save_user = lambda name, enc: saved.append(name) or True
    app_module.get_all_users = lambda: []
    client = app_module.app.test_client()

    resp = register(client)
    assert resp.status_code == 401
    assert saved == []


def test_register_rejects_wrong_admin_key(app_module, fake_image_pipeline):
    fake_image_pipeline(app_module)
    saved = []
    app_module.save_user = lambda name, enc: saved.append(name) or True
    client = app_module.app.test_client()

    resp = register(client, admin_key="wrong-key")
    assert resp.status_code == 401
    assert saved == []


def test_register_accepts_correct_admin_key(app_module, fake_image_pipeline):
    fake_image_pipeline(app_module)
    saved = []
    app_module.save_user = lambda name, enc: saved.append(name) or True
    app_module.get_all_users = lambda: []
    client = app_module.app.test_client()

    resp = register(client, admin_key="test-admin-key")
    assert resp.status_code == 200
    assert saved == ["Alice"]


def test_register_key_check_handles_non_ascii_input(app_module, fake_image_pipeline):
    fake_image_pipeline(app_module)
    client = app_module.app.test_client()

    resp = register(client, admin_key="kh\u00f3a-sai")
    assert resp.status_code == 401


def test_register_auth_checked_before_image_processing(app_module, monkeypatch):
    called = []
    monkeypatch.setattr(app_module, "read_image_from_request",
                        lambda f: called.append(True))
    client = app_module.app.test_client()

    resp = client.post("/register", data={"name": "Alice"},
                       content_type="multipart/form-data")
    assert resp.status_code == 401
    assert called == []
