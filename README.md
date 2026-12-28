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
- Anti-spoofing (liveness): two Silent-Face-Anti-Spoofing ONNX models
  (MiniFASNetV2 + MiniFASNetV1SE, Apache-2.0) run on the same frame and face
  box in `/mark_attendance`. At threshold 0.918449 (selected on calibration),
  on the untouched test split (30 real frames, 90 attack frames: print, phone
  photo, phone video): real frames accepted 30/30 (6/6 attempts), attack
  frames accepted 0/90 (0/18 attempts). Without the liveness check (face match
  only), 87/90 attack frames (18/18 attempts) were accepted. One person, one
  webcam: see [Anti-spoofing](#anti-spoofing-liveness) and
  [Limitations](#limitations).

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
                             | antispoof      |                                      |   +--------------+
                             | 2 ONNX models  |
                             | real_score     |
                             +----------------+
```

Flow:
- `POST /register`: decode image -> detect face (YuNet) -> compute 128-d encoding (dlib) -> insert into `users` -> reload user cache and rebuild the FAISS index.
- `POST /mark_attendance`: decode image -> detect face (YuNet) -> pick largest box -> liveness score on that box (`antispoof`, same received frame) -> compute 128-d encoding (dlib) -> nearest neighbour in FAISS. Attendance is logged only if the liveness check (`real_score >= LIVENESS_THRESHOLD`) AND the face match (squared L2 distance <= threshold) both pass, with a per-user cooldown. If the liveness model is missing, the endpoint fails closed (HTTP 500, nothing logged).

## Repository layout

```
backend/    Flask app, face logic, database helpers, requirements
backend/antispoof.py   shared liveness logic (crop, preprocessing, ONNX scoring)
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
   (off by default), `MAX_UPLOAD_MB` (default 5) and `LIVENESS_THRESHOLD`
   (default 0.918449, the threshold selected on the calibration split; see
   [Anti-spoofing](#anti-spoofing-liveness)).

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

Anti-spoofing models (liveness):
`/mark_attendance` runs two ONNX models from
[Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
(Apache-2.0; ONNX conversion by
[QingHeYang/Silent-Face-Anti-Spoofing-onnx](https://github.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx)).
The files are not committed to git. From `backend/`:

```powershell
.\venv\Scripts\python.exe scripts\download_antispoof_model.py
```

This downloads two files to `backend/models/antispoof/`, pinned to exact source
commits and verified on download against the pinned size, GitHub git-blob SHA-1
and SHA-256:

| File | Source repo / commit | Size (bytes) | SHA-256 |
|---|---|---|---|
| `2.7_80x80_MiniFASNetV2.onnx` | `QingHeYang/Silent-Face-Anti-Spoofing-onnx` @ `584d4421d7ac42c59e640796f46e886b0095367a` | 1744126 | `0cbe5caec95c31de9d2ef845cb85407d76aecd1b6a2c0e343f7d35306bfbccb8` |
| `4_0_0_80x80_MiniFASNetV1SE.onnx` | `QingHeYang/Silent-Face-Anti-Spoofing-onnx` @ `584d4421d7ac42c59e640796f46e886b0095367a` | 1743294 | `a25886a85cdcfa2c4ea23edb71de35f250c17827b4cadd253a972b28c80fdf1e` |

If either file is missing or fails to load, `/mark_attendance` fails closed:
it returns HTTP 500 `{"status": "error", "message": "Anti-spoofing model not available"}`
and logs no attendance. `--with-pytorch` additionally downloads the original
PyTorch weights/source (pinned to `minivision-ai/Silent-Face-Anti-Spoofing` @
`b6d5f04ad78778917853b25c778acef6d5626d15`) for the ONNX parity check; it is
not needed to run the app.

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
- `200 {"status": "success", "user": "<name>", "user_id": <id>, "real_score": <0..1>}`
- `200 {"status": "spoof", "message": "Spoof detected", "real_score": <0..1>}`
- `200 {"status": "no_face", "message": "No face detected"}`
- `200 {"status": "unknown", "message": "Face not recognized", "real_score": <0..1>}`
- `400 {"error": "No image uploaded" | "Could not process image"}`
- `500 {"status": "error", "message": "Could not save attendance" | "Face detector model not available" | "Anti-spoofing model not available"}`
- `413 {"error": "Image too large"}`

Notes:
- Attendance is logged only when both the liveness check and the face match
  pass: `real_score >= LIVENESS_THRESHOLD` (default 0.918449, read from
  `backend/.env`) AND the squared L2 distance to the matched user is
  <= `MATCH_THRESHOLD` (0.36). Liveness is evaluated on the same received frame
  and the same (largest) face box as face matching.
- `spoof` is returned whenever a face is detected but `real_score` is below
  the liveness threshold, even if the face would not match any enrolled user.
  `unknown` means liveness passed but the face did not match.
- If the anti-spoofing model cannot be loaded, the endpoint fails closed
  (HTTP 500, nothing is logged to attendance).
- Attendance is logged at most once per user per cooldown window (60 seconds).
- A successful recognition response is returned even when the user is still in
  cooldown (the insert is skipped, not reported as an error).
- Face detection uses OpenCV YuNet in `core.detect_faces`, shared by both
  endpoints. Registration requires exactly one face; attendance uses the
  largest detected face if several people are in frame. `/register` does not
  run the liveness check.
- Every `/mark_attendance` call logs one line to the server console:
  `>>> Attendance: faces=<n> box=<w>x<h> ratio=<box area / frame area> distance=<squared L2 or n/a> threshold=0.36 real_score=<0..1 or n/a> liveness_threshold=<threshold> matched_user_id=<id or None> result=<success|spoof|unknown|no_users|no_face|no_encoding>`.
  `faces` is the number of YuNet detections in the frame; `box` is the chosen
  (largest) box in the received image; `real_score` is the mean class-1
  softmax probability of the two anti-spoofing models.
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
The tests mock the database, the image pipeline and the anti-spoofing model;
they do not touch MySQL, real images or the ONNX model files.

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

### Anti-spoofing (liveness)

- Model: two ONNX models from Silent-Face-Anti-Spoofing (MiniFASNetV2 at
  scale 2.7 and MiniFASNetV1SE at scale 4.0, Apache-2.0), run on the same
  largest face box as face matching. `real_score` is the mean class-1 (real)
  softmax probability of the two models.
- Code: shared logic in `backend/antispoof.py`; `/mark_attendance` uses it
  directly. Evaluation: `python scripts/evaluate_antispoof.py` (read-only).
- Data: `datasets/antispoof` (local capture, gitignored), 240 frames in 48
  attempts, all from one person (the author) and one webcam. Each attempt is a
  ~15 s presentation sampled 5 times every 3 s (like the kiosk polling
  `/mark_attendance` every 3 s). Frames are the 480px JPEG q=92 the frontend
  sends, evaluated through the app pipeline (YuNet -> largest face -> dlib
  encoding -> face match at 0.36). Split:

  | Split | Real | Print | Phone photo | Phone video | Total |
  |---|---|---|---|---|---|
  | calibration | 30 frames / 6 attempts | 30 / 6 | 30 / 6 | 30 / 6 | 120 frames / 24 attempts |
  | test | 30 frames / 6 attempts | 30 / 6 | 30 / 6 | 30 / 6 | 120 frames / 24 attempts |

- Threshold selection: on the calibration split only, among thresholds with
  pooled liveness-only attack frame acceptance <= 5%, choose the one with the
  lowest real-user frame rejection (raw liveness score, not combined with face
  match). Selected threshold: **0.918449** (`LIVENESS_THRESHOLD` default).
  Missing score (no face) counts as rejected.
- Attempt-level rule: an attack attempt succeeds if ANY of its 5 frames is
  accepted; a real attempt is rejected only if ALL 5 frames are rejected.
- Parity: `python scripts/check_antispoof_parity.py` compares the ONNX models
  with the original PyTorch weights on 31 crops per model (faces from
  `datasets/detection_eval` plus synthetic inputs): max logit difference
  7.4e-6 (MiniFASNetV2) and 8.9e-6 (MiniFASNetV1SE), argmax agreement 31/31
  for both. (`results/antispoof_parity.csv`.)

Test split (`results/antispoof_eval.csv`), frames accepted / attempts accepted:

| Decision | Real | Print | Phone photo | Phone video | All attacks |
|---|---|---|---|---|---|
| Before: face match only (no liveness) | 30/30 frames, 6/6 attempts | 29/30, 6/6 | 29/30, 6/6 | 29/30, 6/6 | 87/90 frames, 18/18 attempts |
| App: face match AND `real_score >= 0.918449` | 30/30, 6/6 | 0/30, 0/6 | 0/30, 0/6 | 0/30, 0/6 | 0/90, 0/18 |
| Model default argmax AND face match | 30/30, 6/6 | 2/30, 2/6 | 0/30, 0/6 | 0/30, 0/6 | 2/90, 2/18 |

Calibration split (used to choose the threshold, not an independent estimate):

| Decision | Real | Print | Phone photo | Phone video | All attacks |
|---|---|---|---|---|---|
| Before: face match only | 30/30 frames, 6/6 attempts | 30/30, 6/6 | 28/30, 6/6 | 26/30, 6/6 | 84/90 frames, 18/18 attempts |
| Face match AND `real_score >= 0.918449` | 30/30, 6/6 | 0/30, 0/6 | 0/30, 0/6 | 0/30, 0/6 | 0/90, 0/18 |
| Model default argmax AND face match | 30/30, 6/6 | 7/30, 4/6 | 0/30, 0/6 | 0/30, 0/6 | 7/90, 4/18 |

The model's default argmax decision accepts some printed-photo frames
(2/30 on test, 7/30 on calibration), which is why the threshold rule above
was used instead.

## Limitations

- The admin key is a shared static secret with no rotation or per-admin
  accounts; it is sent in the request body, so it relies on HTTPS in production.
- There is no rate limiting or lockout on `/register`.
- The FAISS index and user cache live in process memory and are rebuilt from
  the database on demand. They are consistent within one process (guarded by a
  lock), but not shared across multiple worker processes.
- Recognition threshold and cooldown are hard-coded constants.
- Anti-spoofing limitations: the liveness model is a 2D image classifier
  (print / real / screen), not depth or motion detection. The evaluation uses
  only one person (the author), one webcam and one room, with 6 attempts
  (30 frames) per condition per split; print, phone photo and phone video
  attacks were captured by the author under normal indoor lighting. It has not
  been tested on other people, cameras, lighting, glasses/masks, high-quality
  screens, angled or moving phones, replay video, or 3D masks. A real user
  holding a photo or screen in front of their own face is not covered by the
  captured data. The threshold was selected on 30 real frames from the same
  person, so it may reject real users on unseen conditions. Model files are
  not committed; if they are missing `/mark_attendance` returns HTTP 500 and
  logs no attendance (fail closed).
- The liveness check runs on the single largest face box; other faces in the
  frame are ignored.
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
- `docs/screenshots/attendance-spoof.png` — spoof detected
