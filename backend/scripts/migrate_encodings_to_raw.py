"""Migrate users.face_encoding from pickle to raw float64 bytes (128-d = 1024 bytes).

Dry run by default: reads every row and reports what would change, without
writing anything. Pass --apply to write the converted rows in one transaction.

Rows that already contain raw float64 bytes are skipped. Rows that are neither
raw nor a valid pickled 128-d numpy array are reported and left untouched.
The legacy pickle is loaded with a restricted unpickler that only allows the
numpy array reconstruction classes.

Usage (from backend/):
    python scripts/migrate_encodings_to_raw.py --dry-run
    python scripts/migrate_encodings_to_raw.py --apply
"""

import argparse
import io
import os
import pickle
import sys

import numpy as np

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

import database

_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"disallowed global {module}.{name}")
        return super().find_class(module, name)


def _load_legacy_encoding(data):
    obj = _RestrictedUnpickler(io.BytesIO(data)).load()
    return np.asarray(obj, dtype=np.float64)


def classify(blob):
    """Return ('raw', None), ('pickle', array), or ('invalid', reason)."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return "invalid", "not binary data"
    data = bytes(blob)
    if len(data) == database.ENCODING_BYTES:
        try:
            database.decode_encoding(data)
            return "raw", None
        except ValueError:
            pass
    if data[:1] == b"\x80":
        try:
            arr = _load_legacy_encoding(data)
        except Exception as e:  # noqa: BLE001 - report any bad pickle
            return "invalid", f"bad pickle: {e}"
        if arr.shape != (database.ENCODING_DIM,):
            return "invalid", f"pickle shape {arr.shape}"
        return "pickle", arr
    return "invalid", f"unexpected {len(data)} bytes"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true",
                       help="report only; write nothing (default)")
    group.add_argument("--apply", action="store_true",
                       help="write converted encodings to the database")
    args = parser.parse_args(argv)
    apply = args.apply

    conn = database.get_db_connection()
    if conn is None:
        print("Could not connect to the database.")
        return 1

    cursor = conn.cursor()
    cursor.execute("SELECT id, name, face_encoding FROM users")
    rows = cursor.fetchall()

    counts = {"raw": 0, "pickle": 0, "invalid": 0}
    to_update = []
    for user_id, name, blob in rows:
        kind, info = classify(blob)
        counts[kind] += 1
        if kind == "pickle":
            to_update.append((user_id, name, info))
        elif kind == "invalid":
            print(f"  SKIP user id {user_id} ({name}): {info}")

    print(f"Total users: {len(rows)}")
    print(f"  already raw float64 : {counts['raw']}")
    print(f"  pickle (to convert) : {counts['pickle']}")
    print(f"  invalid (left as is): {counts['invalid']}")

    if not apply:
        print("Dry run: nothing was written. Re-run with --apply to migrate.")
        cursor.close()
        conn.close()
        return 0

    try:
        for user_id, name, arr in to_update:
            cursor.execute(
                "UPDATE users SET face_encoding = %s WHERE id = %s",
                (database.encode_encoding(arr), user_id))
            print(f"  Converted user id {user_id} ({name})")
        conn.commit()
        print(f"Migrated {len(to_update)} row(s).")
    except Exception as e:  # noqa: BLE001 - roll back on any DB error
        conn.rollback()
        print(f"Migration failed, rolled back: {e}")
        return 1
    finally:
        cursor.close()
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
