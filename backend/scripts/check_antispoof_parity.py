"""Check that the ONNX MiniFASNet models match the original PyTorch weights.

For the same 80x80 crops (same crop code as antispoof.py), run both the ONNX
session and the PyTorch model from the pinned minivision-ai source and compare:
  - raw logits (max absolute difference)
  - softmax probabilities (max absolute difference)
  - argmax class agreement

Crops come from faces detected with YuNet in datasets/detection_eval (the
frontend 480px JPEG, matching what the app sees) plus a few synthetic
gradient/noise crops so non-face inputs are covered too.

Requires torch (only for this check) and onnxruntime:
    python scripts/check_antispoof_parity.py

Writes results/antispoof_parity.csv.
"""

import argparse
import csv
import importlib.util
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (BACKEND_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import numpy as np

import antispoof
import frontend_format
from core import box_area, detect_faces

TORCH_DIR = os.path.join(BACKEND_DIR, "models", "antispoof_pytorch")
RESULTS_DIR = os.path.join(BACKEND_DIR, "results")
DATASET_DIR = os.path.join(BACKEND_DIR, "datasets", "detection_eval")
MAX_ALLOWED_DIFF = 1e-4


def load_torch_module(name, filename):
    path = os.path.join(TORCH_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} missing; run scripts/download_antispoof_model.py "
            "--with-pytorch")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_torch_models():
    import torch

    minifasnet = load_torch_module("minifasnet_orig", "MiniFASNet.py")
    utility = load_torch_module("antispoof_utility_orig", "utility.py")
    models = {}
    for onnx_name, _scale in antispoof.MODELS:
        pth_name = onnx_name.replace(".onnx", ".pth")
        h, w, model_type, _ = utility.parse_model_name(pth_name)
        state = torch.load(os.path.join(TORCH_DIR, pth_name),
                           map_location="cpu", weights_only=True)
        state = {(k[len("module."):] if k.startswith("module.") else k): v
                 for k, v in state.items()}
        model = getattr(minifasnet, model_type)(
            conv6_kernel=utility.get_kernel(h, w))
        model.load_state_dict(state)
        model.eval()
        models[onnx_name] = model
    return torch, models


def collect_crops(max_frames):
    """Return a list of (label, patch) 80x80 BGR uint8 crops per scale."""
    import glob

    paths = sorted(glob.glob(os.path.join(DATASET_DIR, "*", "*.png")))
    crops = []
    for path in paths[:max_frames]:
        native = cv2.imread(path)
        if native is None:
            continue
        bgr = frontend_format.to_frontend_jpeg(native)
        locations = detect_faces(bgr)
        if not locations:
            continue
        box = max(locations, key=box_area)
        bbox = antispoof.box_to_xywh(box)
        for onnx_name, scale in antispoof.MODELS:
            patch = antispoof.crop_patch(bgr, bbox, scale,
                                         antispoof.INPUT_SIZE,
                                         antispoof.INPUT_SIZE)
            crops.append((f"{os.path.basename(path)}@{scale}", onnx_name, patch))

    rng = np.random.default_rng(0)
    for idx in range(4):
        patch = np.zeros((80, 80, 3), dtype=np.uint8)
        patch[:, :, 0] = np.linspace(0, 255, 80, dtype=np.uint8)[None, :]
        patch[:, :, 1] = np.linspace(255, 0, 80, dtype=np.uint8)[:, None]
        patch[:, :, 2] = (idx * 60) % 256
        patch = np.clip(patch.astype(np.int16) + rng.integers(-20, 21, patch.shape),
                        0, 255).astype(np.uint8)
        for onnx_name, _scale in antispoof.MODELS:
            crops.append((f"synthetic_{idx}", onnx_name, patch))
    return crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames", type=int, default=40)
    args = parser.parse_args()

    torch, torch_models = build_torch_models()
    import onnxruntime as ort

    sessions = {}
    for onnx_name, _scale in antispoof.MODELS:
        path = os.path.join(antispoof.MODEL_DIR, onnx_name)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing; run scripts/download_antispoof_model.py")
        sessions[onnx_name] = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"])

    crops = collect_crops(args.max_frames)
    if not crops:
        print("No crops collected.")
        return 1

    rows = []
    for label, onnx_name, patch in crops:
        x = antispoof.to_model_input(patch)
        onnx_logits = sessions[onnx_name].run(None, {"input": x})[0][0]
        onnx_probs = antispoof.softmax(onnx_logits)

        with torch.no_grad():
            torch_logits = torch_models[onnx_name](
                torch.from_numpy(x)).numpy()[0]
        torch_probs = antispoof.softmax(torch_logits)

        rows.append({
            "crop": label,
            "model": onnx_name,
            "logits_max_abs_diff": float(np.max(np.abs(onnx_logits - torch_logits))),
            "probs_max_abs_diff": float(np.max(np.abs(onnx_probs - torch_probs))),
            "onnx_argmax": int(np.argmax(onnx_logits)),
            "torch_argmax": int(np.argmax(torch_logits)),
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "antispoof_parity.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Compared {len(rows)} crops ({len(rows) // 2} inputs x 2 models)")
    for onnx_name, _ in antispoof.MODELS:
        model_rows = [r for r in rows if r["model"] == onnx_name]
        max_logit = max(r["logits_max_abs_diff"] for r in model_rows)
        max_prob = max(r["probs_max_abs_diff"] for r in model_rows)
        agree = sum(r["onnx_argmax"] == r["torch_argmax"] for r in model_rows)
        print(f"  {onnx_name}: n={len(model_rows)} "
              f"max_logit_diff={max_logit:.6g} max_prob_diff={max_prob:.6g} "
              f"argmax_agree={agree}/{len(model_rows)}")
    worst = max(max(r["logits_max_abs_diff"], r["probs_max_abs_diff"])
                for r in rows)
    print(f"Worst difference over all crops: {worst:.6g}")
    print(f"Wrote {out_path}")
    return 0 if worst <= MAX_ALLOWED_DIFF else 1


if __name__ == "__main__":
    sys.exit(main())
