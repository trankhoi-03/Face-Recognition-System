import os
import mysql.connector
import numpy as np
from dotenv import load_dotenv

load_dotenv()

ENCODING_DIM = 128
ENCODING_BYTES = ENCODING_DIM * 8  # float64

DB_CONFIG = {
    'host': os.getenv("DB_HOST"),
    'user': os.getenv("DB_USER"),
    'password': os.getenv("DB_PASSWORD"),
    'database': os.getenv("DB_NAME"),
}


def encode_encoding(face_encoding):
    """Convert a 128-d encoding to raw float64 bytes (1024 bytes)."""
    arr = np.asarray(face_encoding, dtype=np.float64)
    if arr.shape != (ENCODING_DIM,):
        raise ValueError(
            f"Expected a ({ENCODING_DIM},) encoding, got shape {arr.shape}")
    return arr.tobytes()


def decode_encoding(blob):
    """Decode raw float64 bytes back to a 128-d numpy array."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("Encoding is not binary data")
    data = bytes(blob)
    if len(data) != ENCODING_BYTES:
        raise ValueError(
            f"Encoding has {len(data)} bytes, expected {ENCODING_BYTES} "
            "(raw float64 128-d). If this row was stored as a pickle, run "
            "python scripts/migrate_encodings_to_raw.py --apply")
    return np.frombuffer(data, dtype=np.float64).copy()


def get_db_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as err:
        print(f"Error connecting to DB: {err}")
        return None


def save_user(name, face_encoding):
    # Save a user's name and their 128-d face encoding to the database
    encoding_blob = encode_encoding(face_encoding)

    conn = get_db_connection()
    if conn is None:
        return False

    cursor = conn.cursor()

    sql = "INSERT INTO users (name, face_encoding) VALUES (%s, %s)"
    val = (name, encoding_blob)

    try:
        cursor.execute(sql, val)
        conn.commit()
        print(f"User '{name}' saved successfully")
        return True
    except Exception as e:
        print(f"Error saving user: {e}")
        return False
    finally:
        cursor.close()
        conn.close()


def get_all_users():
    # Retrieves all users and converts their raw encoding bytes back to numpy arrays.
    conn = get_db_connection()
    if conn is None:
        return []

    cursor = conn.cursor()
    cursor.execute("SELECT id, name, face_encoding FROM users")
    rows = cursor.fetchall()

    users = []
    for row in rows:
        user_id = row[0]
        name = row[1]
        try:
            encoding = decode_encoding(row[2])
        except ValueError as e:
            print(f"Skipping user id {user_id}: {e}")
            continue
        users.append({
            "id": user_id,
            "name": name,
            "encoding": encoding
        })
    cursor.close()
    conn.close()
    return users


def mark_attendance_in_db(user_id):
    # Inserts a record into the attendance_logs table
    conn = get_db_connection()
    if conn is None:
        return False

    cursor = conn.cursor()

    sql = "INSERT INTO attendance_logs (user_id) VALUES (%s)"
    val = (user_id,)

    try:
        cursor.execute(sql, val)
        conn.commit()
        print(f"Attendance logged for User ID: {user_id}")
        return True
    except Exception as e:
        print(f"Error logging attendance: {e}")
        return False
    finally:
        cursor.close()
        conn.close()
