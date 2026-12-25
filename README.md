# Face Recognition Attendance System

A webcam-based attendance kiosk: a Flask backend detects and recognizes faces
(face_recognition/dlib + FAISS + MySQL), and a React + Vite frontend captures
webcam frames and shows registration and attendance status.

## Architecture

```
+----------------------+        HTTP (multipart image)        +---------------------------+
|  React + Vite (web)  | ------------------------------------> |  Flask API (backend)      |
|  - Register.jsx      |                                       |  - POST /register         |
|  - Attendance.jsx    | <------------------------------------ |  - POST /mark_attendance  |
+----------------------+          JSON status response         +-------------+-------------+
                                                                             |
                                      +--------------------------------------+-------------------+
                                      |                                      |                   |
                                      v                                      v                   v
                             +----------------+                   +------------------+   +--------------+
                             | core / dlib    |                   | FAISS IndexFlatL2|   | MySQL        |
                             | face detect &  |                   | in-memory index  |   | users        |
                             | 128-d encoding |                   | of user encodings|   | attendance_  |
                             +----------------+                   +------------------+   | logs         |
                                                                                       +--------------+
```

Flow:
- `POST /register`: decode image -> detect face -> compute 128-d encoding -> insert into `users` -> reload user cache and rebuild the FAISS index.
- `POST /mark_attendance`: decode image -> detect face -> encode -> nearest neighbour in FAISS -> if squared L2 distance <= threshold, log attendance (with a per-user cooldown).

## Repository layout

```
backend/    Flask app, face logic, database helpers, requirements
frontend/   React + Vite UI (Attendance kiosk, Register form)
docs/       Screenshots and other documentation assets
```

## Prerequisites

- Python 3.12 (Windows)
- Node.js (for the frontend)
- MySQL server with a database created for this app

## Backend setup (Windows, Python 3.12)

Create and activate a virtual environment from `backend/`:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
pip install --no-deps face-recognition==1.3.0
```

Why two commands?
- `dlib-bin==20.0.1.post1` provides a prebuilt `dlib` binary for Windows/Python 3.12, so no C++ toolchain is needed. It ships the `dlib` Python module under a different distribution name.
- `face-recognition` declares a dependency on `dlib`, which would try to build from source on Windows. Installing it with `--no-deps` skips that build; its other dependencies (`face_recognition_models`, `numpy`, `Pillow`, `Click`) are already pinned in `requirements.txt`.
- Because the installed distribution is named `dlib-bin` while `face-recognition` metadata requires `dlib`, `pip check` will report `face-recognition ... requires dlib, which is not installed`. This is expected: the `dlib` module is importable at runtime (provided by `dlib-bin`). Do not `pip install dlib` to silence it on Windows.

Database:
1. Create a database and apply `backend/schema.sql` (see the file for the exact table definitions).
2. Copy `backend/.env.example` to `backend/.env` and fill in `DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`.

Face detector model (YuNet):
The backend detects faces with OpenCV YuNet (`cv2.FaceDetectorYN`), which needs
an ONNX model file that is not committed to git. From `backend/`:

```powershell
.\venv\Scripts\python.exe scripts\download_yunet.py
```

This downloads `face_detection_yunet_2023mar.onnx` (Apache-2.0, from OpenCV Zoo)
to `backend/models/face_detection_yunet_2023mar.onnx`. Without this file,
`/register` and `/mark_attendance` return an error saying the face detector
model is not available.

Run the backend:

```powershell
cd backend
.\venv\Scripts\python.exe app.py
```

The API listens on `http://127.0.0.1:5000`.

## Frontend setup

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL in a browser and allow webcam access. The frontend currently
posts to `http://127.0.0.1:5000`.

## API

### `POST /register`

Multipart form data:
- `name`: user's full name
- `image`: JPEG/PNG image containing one face

Responses:
- `200 {"message": "User <name> registered successfully!"}`
- `400 {"error": "Missing image or name" | "Invalid image format" | "No face detected! Please upload a clear photo." | "Multiple faces detected! Please make sure only one person is in the frame."}`
- `500 {"error": "Database error" | "Face detector model not available"}`

### `POST /mark_attendance`

Multipart form data:
- `image`: webcam snapshot (JPEG)

Responses:
- `200 {"status": "success", "user": "<name>", "user_id": <id>}`
- `200 {"status": "no_face", "message": "No face detected"}`
- `200 {"status": "unknown", "message": "Face not recognized"}`
- `400 {"error": "No image uploaded" | "Could not process image"}`
- `500 {"status": "error", "message": "Could not save attendance" | "Face detector model not available"}`

Notes:
- Attendance is logged at most once per user per cooldown window (60 seconds).
- A successful recognition response is returned even when the user is still in
  cooldown (the insert is skipped, not reported as an error).
- Face detection uses OpenCV YuNet in `core.detect_faces`, shared by both
  endpoints. Registration requires exactly one face; attendance uses the
  largest detected face if several people are in frame.
- Every `/mark_attendance` call logs one line to the server console:
  `>>> Attendance: faces=<n> box=<w>x<h> ratio=<box area / frame area> distance=<squared L2 or n/a> threshold=0.36 matched_user_id=<id or None> result=<success|unknown|no_users|no_face|no_encoding>`.
  `faces` is the number of YuNet detections in the frame; `box` is the chosen
  (largest) box in the received image.
- Debug frames (off by default): set `ATTENDANCE_DEBUG_SAVE=1` in `backend/.env`
  and restart the backend. Each attendance frame is saved as JPEG into
  `backend/results/attendance_debug/` (gitignored) with all detected boxes
  drawn (chosen box green, others orange) and a text line with the log values.
  Leave the flag unset in normal use; the folder then stays empty.

## Manual test scripts

`backend/test_db.py`, `backend/test_api.py`, and `backend/test_core.py` are
manual scripts, not automated tests.

Warning: `test_db.py` inserts a user into the real `users` table, and
`test_api.py` registers a user and marks attendance in the real database. Only
run them against a development database.

## Limitations

- The `/register` endpoint is currently unauthenticated.
- CORS is open to all origins.
- Flask debug mode is enabled in `app.py`.
- Face encodings are stored as pickled NumPy arrays.
- The FAISS index and user cache live in process memory and are rebuilt from
  the database on demand.
- Recognition threshold and cooldown are hard-coded constants.
- No anti-spoofing: printed photos or phone screens can be presented to the camera.

## Demo screenshots

Placeholder — add captures to `docs/screenshots/`:

- `docs/screenshots/register.png` — registration page
- `docs/screenshots/attendance-success.png` — recognized user
- `docs/screenshots/attendance-unknown.png` — unknown face
