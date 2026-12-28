"""Shared anti-spoofing logic for the Silent-Face-Anti-Spoofing ONNX models.

The preprocessing and cropping copy the original project
(minivision-ai/Silent-Face-Anti-Spoofing, Apache-2.0) so the ONNX models see
exactly the input they were trained on:
  - face box in (top, right, bottom, left) form is converted to (x, y, w, h)
  - two crops per face: scale 2.7 for MiniFASNetV2 and scale 4.0 for
    MiniFASNetV1SE, both resized to 80x80
  - input is BGR float32 in 0..255 (NOT divided by 255), NCHW
  - ONNX outputs are raw logits; softmax is applied here
  - the two softmax outputs are summed (mean class-1 probability is the
    "real" score); the original argmax decision is class 1 == real

Pure functions (no model, no onnxruntime import) are at the top so tests can
run without onnxruntime installed.
"""

import os

import cv2
import numpy as np

INPUT_SIZE = 80

# name -> crop scale, matching the original parse_model_name() scales
MODELS = [
    ("2.7_80x80_MiniFASNetV2.onnx", 2.7),
    ("4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0),
]

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BACKEND_DIR, "models", "antispoof")


def _get_new_box(src_w, src_h, bbox, scale):
    """Expand the (x, y, w, h) box by scale, clamped to the image.

    Same arithmetic as CropImage._get_new_box in the original project.
    """
    x, y, box_w, box_h = bbox
    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))

    new_width = box_w * scale
    new_height = box_h * scale
    center_x, center_y = box_w / 2 + x, box_h / 2 + y

    left_top_x = center_x - new_width / 2
    left_top_y = center_y - new_height / 2
    right_bottom_x = center_x + new_width / 2
    right_bottom_y = center_y + new_height / 2

    if left_top_x < 0:
        right_bottom_x -= left_top_x
        left_top_x = 0
    if left_top_y < 0:
        right_bottom_y -= left_top_y
        left_top_y = 0
    if right_bottom_x > src_w - 1:
        left_top_x -= right_bottom_x - src_w + 1
        right_bottom_x = src_w - 1
    if right_bottom_y > src_h - 1:
        left_top_y -= right_bottom_y - src_h + 1
        right_bottom_y = src_h - 1
    return (int(left_top_x), int(left_top_y),
            int(right_bottom_x), int(right_bottom_y))


def crop_patch(img, bbox, scale, out_w=INPUT_SIZE, out_h=INPUT_SIZE):
    """Crop the scaled face box from a BGR image and resize to 80x80."""
    src_h, src_w = img.shape[:2]
    left, top, right, bottom = _get_new_box(src_w, src_h, bbox, scale)
    patch = img[top: bottom + 1, left: right + 1]
    return cv2.resize(patch, (out_w, out_h))


def box_to_xywh(box):
    """Convert a (top, right, bottom, left) box to [x, y, w, h]."""
    top, right, bottom, left = box
    return [left, top, right - left, bottom - top]


def to_model_input(patch):
    """BGR uint8 HWC patch -> float32 1x3x80x80, values 0..255 (no /255)."""
    chw = patch.transpose((2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)[np.newaxis, ...]


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def _score_accept(score, threshold):
    """A frame passes the liveness threshold if it has a score >= threshold."""
    return score is not None and score >= threshold


def _accept_rate(scores, threshold):
    if not scores:
        return 0.0
    return sum(1 for s in scores if _score_accept(s, threshold)) / len(scores)


def select_threshold(real_scores, attacks_by_type, max_attack_accept=0.05):
    """Choose the liveness threshold on calibration frames only.

    Rule: among thresholds where attack frame acceptance is <= 5%, pick the
    one with the lowest real-user rejection rate (a real frame with score
    below the threshold, or with no detected face, is rejected). Ties: lower
    attack acceptance, then the lower threshold (more margin for real users
    while still inside the attack budget).
    """
    real = list(real_scores)
    attacks = [s for scores in attacks_by_type.values() for s in scores]
    candidates = {0.0}
    for s in real + attacks:
        if s is not None:
            candidates.add(float(s))
    candidates.add(max(candidates) + 1.0)  # always rejects everything

    best = None
    for t in sorted(candidates):
        real_rejected = sum(1 for s in real if not _score_accept(s, t))
        real_reject_rate = real_rejected / len(real) if real else 0.0
        attack_accept = _accept_rate(attacks, t)
        if attack_accept > max_attack_accept + 1e-12:
            continue
        key = (real_reject_rate, attack_accept, t)
        if best is None or key < best[0]:
            best = (key, t, real_rejected, attack_accept)

    _, threshold, real_rejected, attack_accept = best
    accepted = sum(1 for s in attacks if _score_accept(s, threshold))
    return {
        "threshold": threshold,
        "real_reject_rate": (real_rejected / len(real)) if real else 0.0,
        "real_rejected": real_rejected,
        "real_total": len(real),
        "attack_frame_accept": attack_accept,
        "attack_accepted": accepted,
        "attack_total": len(attacks),
        "per_type_attack_accept": {
            name: _accept_rate(scores, threshold)
            for name, scores in attacks_by_type.items()
        },
    }


DECISION_MODES = [
    "before_face_match_only",
    "after_face_match_and_threshold",
    "after_face_match_and_argmax",
    "liveness_threshold_only",
    "liveness_argmax_only",
]


def frame_decision(frame, mode, threshold):
    """Return True if the frame would be accepted under the given mode."""
    if mode == "before_face_match_only":
        return bool(frame["face_match"])
    if mode == "liveness_threshold_only":
        return _score_accept(frame["real_score"], threshold)
    if mode == "liveness_argmax_only":
        return bool(frame["default_accept"])
    if mode == "after_face_match_and_threshold":
        return (bool(frame["face_match"])
                and _score_accept(frame["real_score"], threshold))
    if mode == "after_face_match_and_argmax":
        return bool(frame["face_match"]) and bool(frame["default_accept"])
    raise ValueError(f"unknown decision mode: {mode}")


ATTACK_GROUPS = ["print", "phone_photo", "phone_video"]


def summarize_frames(frames, mode, threshold, split):
    """Frame-level and attempt-level accept/reject counts per group.

    An attack attempt succeeds if ANY of its frames is accepted.
    A real attempt is rejected only if ALL of its frames are rejected.
    """
    groups = [g for g in ATTACK_GROUPS
              if any(f["attack_type"] == g for f in frames)]
    groups += ["real", "all_attacks"]

    rows = []
    for group in groups:
        if group == "real":
            members = [f for f in frames if f["label"] == "real"]
        elif group == "all_attacks":
            members = [f for f in frames if f["label"] == "attack"]
        else:
            members = [f for f in frames if f["attack_type"] == group]
        if not members:
            continue

        accepted = sum(1 for f in members if frame_decision(f, mode, threshold))
        attempts = {}
        for f in members:
            attempts.setdefault(f["attempt_id"], []).append(
                frame_decision(f, mode, threshold))
        accepted_attempts = sum(1 for decisions in attempts.values()
                                if any(decisions))

        n_frames = len(members)
        n_attempts = len(attempts)
        rows.append({
            "split": split,
            "mode": mode,
            "threshold": threshold,
            "group": group,
            "frames": n_frames,
            "accepted_frames": accepted,
            "rejected_frames": n_frames - accepted,
            "frame_accept_rate": accepted / n_frames,
            "frame_reject_rate": (n_frames - accepted) / n_frames,
            "attempts": n_attempts,
            "accepted_attempts": accepted_attempts,
            "rejected_attempts": n_attempts - accepted_attempts,
            "attempt_accept_rate": accepted_attempts / n_attempts,
            "attempt_reject_rate": (n_attempts - accepted_attempts) / n_attempts,
        })
    return rows


class AntiSpoofModel:
    """Runs the two ONNX MiniFASNet models on a face box."""

    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort  # imported lazily: not needed for unit tests

        self.sessions = []
        for name, scale in MODELS:
            path = os.path.join(model_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{path} missing; run scripts/download_antispoof_model.py")
            session = ort.InferenceSession(
                path, providers=["CPUExecutionProvider"])
            self.sessions.append((name, scale, session))

    def predict(self, bgr, box):
        """Score a (top, right, bottom, left) face box on a BGR image.

        Returns per-model probabilities and the combined decision:
        real_score = mean class-1 probability of the two models;
        default_accept = original argmax(sum of softmax) == class 1 (real).
        """
        bbox = box_to_xywh(box)
        combined = np.zeros(3, dtype=np.float64)
        per_model = {}
        for name, scale, session in self.sessions:
            patch = crop_patch(bgr, bbox, scale, INPUT_SIZE, INPUT_SIZE)
            x = to_model_input(patch)
            logits = session.run(None, {"input": x})[0][0]
            probs = softmax(logits)
            per_model[name] = probs
            combined += probs

        label = int(np.argmax(combined))
        return {
            "real_score": float(combined[1] / len(self.sessions)),
            "prob_print": float(combined[0] / len(self.sessions)),
            "prob_real": float(combined[1] / len(self.sessions)),
            "prob_screen": float(combined[2] / len(self.sessions)),
            "per_model": {name: [float(p) for p in probs]
                          for name, probs in per_model.items()},
            "default_label": label,
            "default_accept": label == 1,
        }
