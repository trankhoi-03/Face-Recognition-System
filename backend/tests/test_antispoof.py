import os
import sys

import cv2
import numpy as np
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BACKEND_DIR, "scripts")
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import antispoof


def test_get_new_box_matches_original_crop_logic():
    # Same numbers as Silent-Face-Anti-Spoofing CropImage._get_new_box.
    assert antispoof._get_new_box(480, 360, [100, 80, 100, 100], 2.7) == (
        15, 0, 285, 270)


def test_get_new_box_clamps_scale_to_image():
    assert antispoof._get_new_box(100, 100, [0, 0, 100, 100], 4.0) == (
        0, 0, 99, 99)


def test_get_new_box_clamps_right_and_bottom_edges():
    assert antispoof._get_new_box(100, 100, [80, 80, 20, 20], 2.0) == (
        59, 59, 99, 99)


def test_crop_patch_resizes_to_80x80():
    img = np.zeros((360, 480, 3), dtype=np.uint8)
    img[:, :, 0] = 10
    img[:, :, 1] = 20
    img[:, :, 2] = 30
    patch = antispoof.crop_patch(img, [100, 80, 100, 100], 2.7, 80, 80)
    assert patch.shape == (80, 80, 3)
    assert patch[0, 0].tolist() == [10, 20, 30]


def test_to_model_input_is_bgr_float_0_255_nchw():
    patch = np.zeros((80, 80, 3), dtype=np.uint8)
    patch[0, 0] = [10, 20, 30]  # OpenCV channel order: B, G, R
    x = antispoof.to_model_input(patch)
    assert x.shape == (1, 3, 80, 80)
    assert x.dtype == np.float32
    assert x[0, :, 0, 0].tolist() == [10.0, 20.0, 30.0]
    assert x.max() == 30.0  # not divided by 255


def test_softmax_normalizes_logits():
    p = antispoof.softmax(np.array([-2.0, 3.0, -1.0]))
    assert p.shape == (3,)
    assert np.isclose(p.sum(), 1.0)
    assert int(np.argmax(p)) == 1


def test_box_to_xywh_converts_top_right_bottom_left():
    assert antispoof.box_to_xywh((10, 110, 80, 20)) == [20, 10, 90, 70]


def test_select_threshold_uses_full_5_percent_attack_budget():
    real = [0.9, 0.8, 0.7, 0.6]
    attacks = {"print": [0.2] * 19 + [0.7]}
    chosen = antispoof.select_threshold(real, attacks)
    # T=0.6 accepts all real frames and exactly 1/20 = 5% of attack frames.
    assert chosen["threshold"] == pytest.approx(0.6)
    assert chosen["real_reject_rate"] == pytest.approx(0.0)
    assert chosen["attack_frame_accept"] == pytest.approx(1 / 20)


def test_select_threshold_rejects_attack_over_budget():
    real = [0.9, 0.8, 0.7, 0.6]
    attacks = {"print": [0.2] * 18 + [0.65] * 2}
    chosen = antispoof.select_threshold(real, attacks)
    # T=0.6 would accept 2/20 = 10% of attack frames; T=0.7 rejects them
    # and rejects only the 0.6 real frame.
    assert chosen["threshold"] == pytest.approx(0.7)
    assert chosen["real_reject_rate"] == pytest.approx(1 / 4)
    assert chosen["attack_frame_accept"] == pytest.approx(0.0)


def test_select_threshold_tie_break_prefers_lower_threshold():
    real = [0.9, 0.8]
    attacks = {"print": [0.1] * 20}
    chosen = antispoof.select_threshold(real, attacks)
    # T=0.8 and T=0.9 both have 0 real rejections and 0 attack acceptances;
    # the lower threshold leaves more margin for real users.
    assert chosen["threshold"] == pytest.approx(0.8)


def test_select_threshold_pools_all_attack_types():
    real = [0.95, 0.65, 0.5]
    attacks = {
        "print": [0.1] * 20,
        "phone_photo": [0.65] * 2 + [0.1] * 18,
    }
    chosen = antispoof.select_threshold(real, attacks)
    # T=0.5 accepts all 3 real frames and 2/40 = 5% of attack frames.
    assert chosen["threshold"] == pytest.approx(0.5)
    assert chosen["attack_frame_accept"] == pytest.approx(2 / 40)
    assert chosen["real_reject_rate"] == pytest.approx(0.0)
    assert chosen["per_type_attack_accept"]["print"] == pytest.approx(0.0)
    assert chosen["per_type_attack_accept"]["phone_photo"] == pytest.approx(0.1)


def test_select_threshold_counts_missing_scores_as_rejected():
    real = [0.9, None]  # one real frame had no detected face
    attacks = {"print": [0.1, None]}
    chosen = antispoof.select_threshold(real, attacks)
    assert chosen["threshold"] == pytest.approx(0.9)
    assert chosen["real_reject_rate"] == pytest.approx(0.5)
    assert chosen["attack_frame_accept"] == pytest.approx(0.0)


def test_select_threshold_limit_is_liveness_only_not_face_match():
    # Attack frames that fail face match still count toward the 5% budget:
    # select_threshold only receives the raw liveness scores, so a high
    # real_score on a non-matching attack frame must raise the threshold.
    frames = [
        {"attempt_id": "a1", "label": "attack", "attack_type": "print",
         "face_match": False, "real_score": 0.9, "default_accept": True},
        {"attempt_id": "a1", "label": "attack", "attack_type": "print",
         "face_match": False, "real_score": 0.9, "default_accept": True},
    ] + [
        {"attempt_id": "a2", "label": "attack", "attack_type": "print",
         "face_match": False, "real_score": 0.1, "default_accept": False}
        for _ in range(18)
    ] + [
        {"attempt_id": "r1", "label": "real", "attack_type": "none",
         "face_match": True, "real_score": 0.95, "default_accept": True},
    ]
    attack_scores = {"print": [f["real_score"] for f in frames
                               if f["label"] == "attack"]}
    real_scores = [f["real_score"] for f in frames if f["label"] == "real"]
    chosen = antispoof.select_threshold(real_scores, attack_scores)
    # If the 5% limit were applied after face match, these attack frames would
    # all fail it and T=0.8 would be picked. Because the limit is liveness-only,
    # T=0.8 accepts 2/20 = 10% of attack frames and is over budget; T=0.95
    # rejects every attack frame and keeps the real frame.
    assert chosen["threshold"] == pytest.approx(0.95)
    assert chosen["attack_frame_accept"] == pytest.approx(0.0)
    assert chosen["real_reject_rate"] == pytest.approx(0.0)


def test_summarize_frames_reports_frame_and_attempt_levels_per_type():
    frames = [
        {"attempt_id": "a1", "label": "attack", "attack_type": "print",
         "face_match": True, "real_score": 0.9, "default_accept": True},
        {"attempt_id": "a1", "label": "attack", "attack_type": "print",
         "face_match": False, "real_score": 0.1, "default_accept": False},
        {"attempt_id": "a2", "label": "attack", "attack_type": "print",
         "face_match": True, "real_score": 0.2, "default_accept": False},
        {"attempt_id": "a3", "label": "attack",
         "attack_type": "phone_video",
         "face_match": True, "real_score": 0.95, "default_accept": True},
        {"attempt_id": "r1", "label": "real", "attack_type": "none",
         "face_match": True, "real_score": 0.95, "default_accept": True},
        {"attempt_id": "r1", "label": "real", "attack_type": "none",
         "face_match": True, "real_score": 0.3, "default_accept": False},
    ]
    rows = antispoof.summarize_frames(
        frames, "after_face_match_and_threshold", 0.8, "test")
    by_group = {r["group"]: r for r in rows}

    assert by_group["print"]["frames"] == 3
    assert by_group["print"]["accepted_frames"] == 1
    assert by_group["print"]["attempts"] == 2
    assert by_group["print"]["accepted_attempts"] == 1  # a1 has one accepted frame

    assert by_group["phone_video"]["attempts"] == 1
    assert by_group["phone_video"]["accepted_attempts"] == 1

    assert by_group["real"]["frames"] == 2
    assert by_group["real"]["rejected_frames"] == 1
    assert by_group["real"]["attempts"] == 1
    assert by_group["real"]["rejected_attempts"] == 0  # r1 has one accepted frame

    assert by_group["all_attacks"]["attempts"] == 3
    assert by_group["all_attacks"]["accepted_attempts"] == 2


def test_frame_decision_modes():
    frame = {"face_match": True, "real_score": 0.7, "default_accept": False}
    assert antispoof.frame_decision(frame, "before_face_match_only", 0.8) is True
    assert antispoof.frame_decision(
        frame, "liveness_threshold_only", 0.8) is False
    assert antispoof.frame_decision(
        frame, "after_face_match_and_threshold", 0.8) is False
    assert antispoof.frame_decision(
        frame, "after_face_match_and_threshold", 0.7) is True
    assert antispoof.frame_decision(
        frame, "liveness_argmax_only", 0.8) is False


def test_frontend_jpeg_is_480_wide_and_roundtrips():
    import frontend_format

    native = np.zeros((360, 640, 3), dtype=np.uint8)
    data = frontend_format.encode_frontend_jpeg(native)
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (270, 480, 3)
    assert frontend_format.to_frontend_jpeg(native).shape == (270, 480, 3)
