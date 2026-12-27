import importlib
import os
import pickle
import sys

import numpy as np
import pytest

import database


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._result = []

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        if sql.startswith("SELECT"):
            self._result = list(self.conn.rows)
        elif sql.startswith("UPDATE"):
            blob, row_id = params
            for row in self.conn.rows:
                if row[0] == row_id:
                    row[2] = blob

    def fetchall(self):
        return list(self._result)

    def close(self):
        pass


class FakeConn:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []
        self.committed = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        pass


@pytest.fixture
def fake_db(monkeypatch):
    state = {"rows": [], "conn": None}

    def connect():
        conn = FakeConn(state["rows"])
        state["conn"] = conn
        return conn

    monkeypatch.setattr(database, "get_db_connection", connect)
    return state


def test_encode_decode_roundtrip():
    enc = np.linspace(0, 1, 128, dtype=np.float64)
    blob = database.encode_encoding(enc)
    assert isinstance(blob, bytes)
    assert len(blob) == 1024
    out = database.decode_encoding(blob)
    assert out.dtype == np.float64
    assert out.shape == (128,)
    np.testing.assert_array_equal(out, enc)


def test_encode_rejects_wrong_length():
    with pytest.raises(ValueError):
        database.encode_encoding(np.zeros(127, dtype=np.float64))
    with pytest.raises(ValueError):
        database.encode_encoding(np.zeros((2, 128), dtype=np.float64))


def test_decode_rejects_pickle_blob():
    blob = pickle.dumps(np.zeros(128, dtype=np.float64))
    with pytest.raises(ValueError):
        database.decode_encoding(blob)


def test_decode_rejects_wrong_byte_length():
    with pytest.raises(ValueError):
        database.decode_encoding(b"\x00" * 1023)
    with pytest.raises(ValueError):
        database.decode_encoding(b"\x00" * 1032)


def test_save_user_stores_raw_float64_bytes(fake_db):
    enc = np.arange(128, dtype=np.float64)
    assert database.save_user("Alice", enc) is True
    sql, params = fake_db["conn"].executed[-1]
    assert sql.startswith("INSERT INTO users")
    assert params[1] == enc.astype(np.float64).tobytes()
    assert len(params[1]) == 1024


def test_get_all_users_reads_raw_bytes(fake_db):
    enc = np.arange(128, dtype=np.float64)
    fake_db["rows"] = [(2, "Khoi", database.encode_encoding(enc))]
    users = database.get_all_users()
    assert len(users) == 1
    assert users[0]["id"] == 2
    np.testing.assert_array_equal(users[0]["encoding"], enc)


def test_get_all_users_skips_legacy_pickle_rows(fake_db, capsys):
    enc = np.arange(128, dtype=np.float64)
    fake_db["rows"] = [
        (1, "Old", pickle.dumps(enc)),
        (2, "Khoi", database.encode_encoding(enc)),
    ]
    users = database.get_all_users()
    assert [u["id"] for u in users] == [2]
    assert "migrate_encodings_to_raw" in capsys.readouterr().out


def test_migration_dry_run_reports_without_writing(fake_db):
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import migrate_encodings_to_raw as mig
    enc = np.arange(128, dtype=np.float64)
    raw = database.encode_encoding(enc)
    fake_db["rows"] = [
        (1, "Old", pickle.dumps(enc)),
        (2, "Khoi", raw),
        (3, "Broken", b"not-an-encoding"),
    ]
    rc = mig.main(["--dry-run"])
    assert rc == 0
    assert fake_db["rows"][0][2] != raw
    assert fake_db["conn"] is not None
    assert not any(sql.startswith("UPDATE") for sql, _ in fake_db["conn"].executed)


def test_migration_apply_converts_pickle_rows(fake_db):
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import migrate_encodings_to_raw as mig
    enc = np.arange(128, dtype=np.float64)
    raw = database.encode_encoding(enc)
    fake_db["rows"] = [
        [1, "Old", pickle.dumps(enc)],
        [2, "Khoi", raw],
        [3, "Broken", b"not-an-encoding"],
    ]
    rc = mig.main(["--apply"])
    assert rc == 0
    assert fake_db["rows"][0][2] == raw
    assert fake_db["rows"][1][2] == raw
    assert fake_db["rows"][2][2] == b"not-an-encoding"
    assert fake_db["conn"].committed is True
    # Running again is a no-op for already-migrated rows.
    fake_db["conn"].executed.clear()
    assert mig.main(["--apply"]) == 0
    assert not any(sql.startswith("UPDATE") for sql, _ in fake_db["conn"].executed)
