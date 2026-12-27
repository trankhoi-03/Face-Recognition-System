# Face Recognition Attendance System

A webcam-based attendance kiosk: a Flask backend detects faces with OpenCV
YuNet and computes 128-d face encodings with dlib (face_recognition), then
matches them with FAISS against users stored in MySQL. A React + Vite frontend
captures webcam frames and shows registration and attendance status.

## Highlights

- Face detection: on webcam frames of one person (session 1, 70 frames with a
  person + 10 empty frames, `datasets/detection_eval`), YuNet detects a face
  in 67/70 frames (95.7%) vs 12/70 (17.1%) for the old HOG upsample=2
  detector, at 12.85 ms vs 521.04 ms median per frame.
- Verification: dlib + YuNet at threshold 0.36 gives FAR 0.53% (8/1500) and
  FRR 2.87% (43/1500) on the LFW test half (3000 pairs: 1500 same + 1500
  different); against the author's own enrolled face, 18/600 (3.0%) LFW
  identities were falsely accepted at 0.36.
- Session recognition: the stored encoding matches 43/70 (61.4%) webcam frames
  of the single enrolled person in session 2 at threshold 0.36
  (`datasets/session2`, 70 frames).
- Anti-spoofing is not implemented: a printed photo or phone screen can be
  presented to the camera.

See [Evaluation](#evaluation) for datasets, sample sizes, thresholds and the
scripts to rerun.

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
                             | core           |                   | FAISS IndexFlatL2|   | MySQL        |
                             | YuNet detect   |                   | in-memory index  |   | users        |
                             | dlib encoding  |                   | of user encodings|   | attendance_  |
                             +----------------+                   +------------------+   | logs         |
                                                                                       +--------------+
```

Flow:
- `POST /register`: decode image -> detect face (YuNet) -> compute 128-d encoding (dlib) -> insert into `users` -> reload user cache and rebuild the FAISS index.
- `POST /mark_attendance`: decode image -> detect face (YuNet) -> compute 128-d encoding (dlib) -> nearest neighbour in FAISS -> if squared L2 distance <= threshold, log attendance (with a per-user cooldown).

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
   Also set `ADMIN_KEY` (required by `/register`; if unset, registration is
   disabled and returns 503), and optionally `CORS_ORIGIN` (comma-separated
   allowed browser origins; unset means no CORS headers), `FLASK_DEBUG`
   (off by default) and `MAX_UPLOAD_MB` (default 5).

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
- `admin_key`: value of `ADMIN_KEY` from `backend/.env`, typed by the admin in
  the Register form (never bundled into the frontend)

Responses:
- `200 {"message": "User <name> registered successfully!"}`
- `400 {"error": "Missing image or name" | "Invalid image format" | "No face detected! Please upload a clear photo." | "Multiple faces detected! Please make sure only one person is in the frame."}`
- `401 {"error": "Invalid admin key"}`
- `413 {"error": "Image too large"}`
- `500 {"error": "Database error" | "Face detector model not available"}`
- `503 {"error": "Registration is disabled: ADMIN_KEY is not set"}`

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
- Face encodings are stored as raw float64 bytes (128 floats = 1024 bytes),
  not pickles. Existing databases that still hold pickled encodings can be
  migrated from `backend/`:
  ```powershell
  .\venv\Scripts\python.exe scripts\migrate_encodings_to_raw.py            # dry run (default)
  .\venv\Scripts\python.exe scripts\migrate_encodings_to_raw.py --apply    # write changes
  ```
  The script is idempotent: already-converted rows are skipped, and rows it
  cannot decode are reported and left untouched.
- Debug frames (off by default): set `ATTENDANCE_DEBUG_SAVE=1` in `backend/.env`
  and restart the backend. Each attendance frame is saved as JPEG into
  `backend/results/attendance_debug/` (gitignored) with all detected boxes
  drawn (chosen box green, others orange) and a text line with the log values.
  Leave the flag unset in normal use; the folder then stays empty.

## Automated tests

```powershell
cd backend
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest
```

`backend/pytest.ini` sets `testpaths = tests`, so pytest only collects
`backend/tests/` and never the manual `test_*.py` scripts at the backend root.
The tests mock the database and the image pipeline; they do not touch MySQL or
real images.

## Manual test scripts

`backend/test_db.py`, `backend/test_api.py`, and `backend/test_core.py` are
manual scripts, not automated tests. `test_api.py` reads `ADMIN_KEY` from
`backend/.env` and sends it as `admin_key`.

Warning: `test_db.py` inserts a user into the real `users` table, and
`test_api.py` registers a user and marks attendance in the real database. Only
run them against a development database.

## Evaluation

Every number below comes from a script in `backend/scripts/` and is stored in
`backend/results/` (gitignored). Run commands from `backend/`. The datasets
(`backend/datasets/`) are local captures and are gitignored too. LFW is a
research-only dataset.

### Face detection: HOG vs YuNet

- Script: `python scripts/benchmark_detectors.py`
- Data: `datasets/detection_eval` (session 1), 7 conditions x 10 frames with a
  person + 10 empty frames = 80 frames, converted to frontend format
  (480px JPEG q92). No threshold (detection only).

| Detector | Frames with a face detected (of 70) | False detections (of 10 empty) | p50 ms per frame (range over conditions) |
|---|---|---|---|
| HOG, upsample=1 | 11 (15.7%) | 0 | 73.01–140.96 |
| HOG, upsample=2 (old app) | 12 (17.1%) | 0 | 483.54–529.53 |
| YuNet (current app) | 67 (95.7%) | 0 | 11.44–14.78 |

YuNet per condition: frontal, left, right, up, glasses 10/10; backlit 9/10;
down 8/10. dlib CNN (`results/detection_benchmark_cnn.csv`) was run on 3
frames per condition only: 19/21 detected, p50 16–24 s per frame, not usable
for a webcam kiosk.

### Embedding pipelines on LFW verification pairs

- Script: `python scripts/compare_embedding_pipelines.py` (data:
  `scripts/download_lfw_pairs.py`; SFace model: `scripts/download_sface.py`,
  Apache-2.0)
- Data: canonical LFW pairs, 6000 pairs = 3000 validation (folds 1–5) + 3000
  test (folds 6–10); each half is 1500 same + 1500 different, identity-disjoint.
  Threshold is chosen on validation for FAR <= 1% (different pairs where both
  faces were detected), then reported on the untouched test half. Pairs where
  either image has no detected face count as rejected.

| Pipeline | Distance | Threshold | Val FAR / FRR | Test FAR / FRR | Test same / diff pairs with no face |
|---|---|---|---|---|---|
| dlib + HOG box | squared L2 | 0.3942 | 0.93% / 2.67% | 1.00% (15/1500) / 2.20% (33/1500) | 9 / 11 (of 1500 each) |
| dlib + YuNet box (current app) | squared L2 | 0.3947 | 1.00% / 1.53% | 1.20% (18/1500) / 2.07% (31/1500) | 0 / 0 |
| SFace + YuNet | 1 − cosine | 0.7096 | 1.00% / 1.47% | 1.20% (18/1500) / 1.80% (27/1500) | 0 / 0 |

At the app's reference thresholds (CSV columns `reference_*`; 0.36 squared L2
for dlib, 0.637 for SFace) the test half gives:

| Pipeline | Reference threshold | Test FAR | Test FRR |
|---|---|---|---|
| dlib + HOG box | 0.36 | 0.47% (7/1489) | 2.67% (40/1500) |
| dlib + YuNet box | 0.36 | 0.53% (8/1500) | 2.87% (43/1500) |
| SFace + YuNet | 0.637 | 0.13% (2/1500) | 2.47% (37/1500) |

Timing, single process after warmup (`results/lfw_pairs_timing.csv`): first 50
unique LFW images and the 64 session 1 frames, median total per face —
dlib+HOG 438.8 ms / 294.8 ms (only 10/64 session frames detected), dlib+YuNet
310.2 ms / 321.7 ms, SFace+YuNet 17.7 ms / 18.1 ms. Bulk extraction with 2
workers (`results/lfw_pairs_extraction_time.csv`): dlib+YuNet 0.185 s/image,
SFace+YuNet 0.016 s/image.

### Session results (current registration, user id 2)

- Script: `python scripts/compare_enrollment_strategies.py --user-id 2 --threshold 0.36`
- Pipeline: YuNet + dlib (current app), threshold 0.36 squared L2, frontend
  format (480px JPEG q92).
- Enrollment: 6 frames from session 1 (`datasets/detection_eval`), excluded
  from every test set.
- Test sets: session 1 excluding enrollment, 64 frames (61 detected); session
  2 (`datasets/session2`, captured in a separate session), 70 frames (70
  detected).

| Strategy | Session 1 matched / detected | Session 2 matched / detected |
|---|---|---|
| stored_db (encoding in DB) | 34/61 (55.7%) | 43/70 (61.4%) |
| one_frontal | 38/61 (62.3%) | 46/70 (65.7%) |
| five_poses_min | 61/61 (100%) | 64/70 (91.4%) |

Session 2 per condition for stored_db: frontal 10/10, left 8/10, right 3/10,
up 5/10, down 5/10, backlit 5/10, glasses 7/10.

Impostor check (same script): 600 LFW images, one per identity, different
people from the enrolled user, compared against the stored encoding and the
two enrollment strategies. Accepted at 0.36: stored_db 18/600 (3.0%),
one_frontal 18/600 (3.0%), five_poses_min 58/600 (9.7%).

The LFW-pairs script also reports session 1 frames at its LFW-tuned thresholds
(`results/lfw_pairs_session_preliminary.csv`, 64 frames): dlib+YuNet
stored_db FRR 51.56%, one_frontal 35.94%, five_poses_min 4.69% (threshold
0.3947); SFace one_frontal 42.19%, five_poses_min 15.62% (threshold 0.7096).
The `dlib_yunet / stored_db` row there was computed against the previous
registration (user id 1), which has since been replaced. The older
`results/threshold_sweep*.csv` and `results/encoding_box_comparison.csv` also
came from that replaced registration and have not been rerun.

### Why YuNet + dlib at threshold 0.36 was kept

- Detection: YuNet finds a face in 95.7% of webcam frames vs 17.1% for HOG
  upsample=2, and is ~40x faster per frame (12.85 ms vs 521.04 ms median).
  With HOG most frames return `no_face` before matching is even attempted.
- Threshold 0.36: on LFW test pairs dlib+YuNet gives FAR 0.53% (8/1500) and
  FRR 2.87% (43/1500). That 0.53% is an average over the LFW pairs population,
  not a guarantee for a particular enrolled person: against the author's own
  enrolled encoding, 18/600 (3.0%) LFW identities were falsely accepted at
  0.36 (see below). Raising the threshold to 0.3947 (the 1%-FAR point on
  validation) more than doubles test FAR to 1.20% (18/1500). The session data
  (56–61% match rate for the stored encoding) suggests more recall could help,
  but the threshold is kept conservative to limit false accepts.
- SFace: faster (~18 ms vs ~310 ms per face) and similar on LFW (test FAR
  1.20% / FRR 1.80% at its own threshold), but its 128-d embeddings are not
  compatible with the stored dlib encodings, so switching means re-registering
  every user. Deferred; dlib is kept for now.
- Enrollment: five_poses_min raises session match rate to 100% / 91.4% but
  accepts 58/600 (9.7%) LFW impostors at 0.36, so the single stored encoding
  is kept.

### False-accept risk grows with enrolled users

FAR is not one fixed number: the 0.53% (8/1500) from LFW test pairs is an
average over many identities, while the per-person impostor check against the
author's stored encoding accepted 18/600 (3.0%) LFW identities at the same
0.36 threshold. Both are measured on LFW images, not webcam frames.

The app compares a frame against every enrolled user, so a per-comparison FAR
`p` gives roughly `1 - (1 - p)^N` chance that one impostor frame matches
someone when N users are enrolled. The table below is a **rough extrapolation**:
it assumes every user has the same per-comparison rate and that comparisons
are independent, neither of which is verified with only one enrolled user.

| Per-comparison rate (source) | N = 10 | N = 100 |
|---|---|---|
| 0.53% — LFW test pairs at 0.36 (8/1500, population average) | ~5.2% | ~41.2% |
| 3.0% — LFW impostors vs the stored encoding at 0.36 (18/600, one person) | ~26.3% | ~95.2% |
| 9.7% — LFW impostors vs five_poses_min at 0.36 (58/600, one person) | ~63.8% | ~99.996% |

The per-person numbers are not the system's risk; they multiply with the
number of enrolled users. The 3.0% row is the closest measured estimate for
this account, but it comes from a single enrolled person and a single
enrollment.

## Limitations

- The admin key is a shared static secret with no rotation or per-admin
  accounts; it is sent in the request body, so it relies on HTTPS in production.
- There is no rate limiting or lockout on `/register`.
- The FAISS index and user cache live in process memory and are rebuilt from
  the database on demand. They are consistent within one process (guarded by a
  lock), but not shared across multiple worker processes.
- Recognition threshold and cooldown are hard-coded constants.
- No anti-spoofing: printed photos or phone screens can be presented to the
  camera. The evaluation above does not test spoofing at all.
- Session results come from a single person (the author), one webcam, and one
  room: session 1 (70 frames, 64 after excluding enrollment) and session 2
  (70 frames, captured in a separate session). There is no demographic, camera,
  or lighting diversity, and each condition has only 8–10 frames.
- Session FRR is preliminary; a threshold change of a few points is within
  sample noise at these sizes.
- The LFW evaluation uses 6000 pairs (3000 test) of celebrity faces and
  research-only data; it does not represent webcam kiosk conditions. The
  impostor check uses 600 LFW images (one per identity) against a single
  enrolled user, not a full open-set test.
- `results/threshold_sweep*.csv` and `results/encoding_box_comparison.csv`
  were produced against the previous registration (user id 1), which has
  since been replaced; they have not been rerun. The `dlib_yunet / stored_db`
  row in `results/lfw_pairs_session_preliminary.csv` also used the old stored
  encoding.
- FAR depends on the enrolled person: the LFW pairs FAR at 0.36 is 0.53%
  (8/1500) averaged over pairs, but the author's stored encoding accepted
  18/600 (3.0%) LFW impostor identities. The multi-user risk table is a rough
  extrapolation from one enrolled user, not a measured system FAR.
- Timings are single-machine CPU measurements and vary with machine load; the
  timing run covers 50 LFW images and 64 session 1 frames, not the full sets.

## Demo screenshots

Placeholder — add captures to `docs/screenshots/`:

- `docs/screenshots/register.png` — registration page
- `docs/screenshots/attendance-success.png` — recognized user
- `docs/screenshots/attendance-unknown.png` — unknown face
