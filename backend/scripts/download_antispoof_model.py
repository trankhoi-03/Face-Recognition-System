"""Download the Silent-Face-Anti-Spoofing models (ONNX + original PyTorch).

Pinned to exact source commits. Every file is checked against its pinned size
and GitHub git-blob SHA-1 (the checksum GitHub reports for the file at that
commit); the ONNX files also have a pinned SHA-256. Files are written to
backend/models/ (gitignored) and are not committed.

Sources:
  ONNX conversion: QingHeYang/Silent-Face-Anti-Spoofing-onnx
                   commit 584d4421d7ac42c59e640796f46e886b0095367a
  Original PyTorch: minivision-ai/Silent-Face-Anti-Spoofing
                   commit b6d5f04ad78778917853b25c778acef6d5626d15
Both repos are Apache-2.0.

Usage (from backend/):
    python scripts/download_antispoof_model.py
    python scripts/download_antispoof_model.py --with-pytorch   # for the parity check
"""

import argparse
import hashlib
import os
import sys
import urllib.request

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_DIR = os.path.join(BACKEND_DIR, "models", "antispoof")
TORCH_DIR = os.path.join(BACKEND_DIR, "models", "antispoof_pytorch")

ONNX_COMMIT = "584d4421d7ac42c59e640796f46e886b0095367a"
TORCH_COMMIT = "b6d5f04ad78778917853b25c778acef6d5626d15"

ONNX_BASE = ("https://raw.githubusercontent.com/QingHeYang/"
             f"Silent-Face-Anti-Spoofing-onnx/{ONNX_COMMIT}/onnx/")
TORCH_BASE = ("https://raw.githubusercontent.com/minivision-ai/"
              f"Silent-Face-Anti-Spoofing/{TORCH_COMMIT}/")

# name -> (relative URL, size, git blob sha1, sha256 or None, destination dir)
ONNX_FILES = {
    "2.7_80x80_MiniFASNetV2.onnx": (
        "2.7_80x80_MiniFASNetV2.onnx",
        1744126,
        "298096938aea527d6477d03a75de446df5cbcf75",
        "0cbe5caec95c31de9d2ef845cb85407d76aecd1b6a2c0e343f7d35306bfbccb8",
        ONNX_DIR),
    "4_0_0_80x80_MiniFASNetV1SE.onnx": (
        "4_0_0_80x80_MiniFASNetV1SE.onnx",
        1743294,
        "69f1a09d7c076f72fd29c96a81ee88e0fba70134",
        "a25886a85cdcfa2c4ea23edb71de35f250c17827b4cadd253a972b28c80fdf1e",
        ONNX_DIR),
}

TORCH_FILES = {
    "2.7_80x80_MiniFASNetV2.pth": (
        "resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth",
        1849453,
        "47c4af2023fb072c0f5b0e0ade4824053a0558e1",
        None, TORCH_DIR),
    "4_0_0_80x80_MiniFASNetV1SE.pth": (
        "resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth",
        1856130,
        "55a25b316ef33ced3925687007a31a5e306990db",
        None, TORCH_DIR),
    "MiniFASNet.py": (
        "src/model_lib/MiniFASNet.py",
        12487,
        "548f77346020bcbdb5d2bcff362a10d0bb338104",
        None, TORCH_DIR),
    "utility.py": (
        "src/utility.py",
        990,
        "561549854eb19d32209e1713d67066b8ac1025e2",
        None, TORCH_DIR),
    "generate_patches.py": (
        "src/generate_patches.py",
        1858,
        "0056269458c06c302d8d627ac31e6999500fb7b2",
        None, TORCH_DIR),
}


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected_size, expected_blob, expected_sha256):
    """Return None if the file matches the pinned checksums, else a reason."""
    data = open(path, "rb").read()
    if len(data) != expected_size:
        return f"size {len(data)} != pinned {expected_size}"
    blob = git_blob_sha1(data)
    if blob != expected_blob:
        return f"git blob sha1 {blob} != pinned {expected_blob}"
    if expected_sha256 is not None:
        sha = hashlib.sha256(data).hexdigest()
        if sha != expected_sha256:
            return f"sha256 {sha} != pinned {expected_sha256}"
    return None


def fetch(name, url, expected_size, expected_blob, expected_sha256, dest_dir):
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest):
        problem = verify(dest, expected_size, expected_blob, expected_sha256)
        if problem is not None:
            print(f"MISMATCH {name}: {problem}")
            return False
        print(f"already present and verified: {name} "
              f"({expected_size} bytes, blob {expected_blob})")
        return True
    os.makedirs(dest_dir, exist_ok=True)
    print(f"downloading {url}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:  # noqa: BLE001 - report and fail cleanly
        print(f"ERROR downloading {name}: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False
    problem = verify(dest, expected_size, expected_blob, expected_sha256)
    if problem is not None:
        print(f"MISMATCH {name}: {problem}")
        os.remove(dest)
        return False
    print(f"saved {name} ({expected_size} bytes, blob {expected_blob}, "
          f"sha256 {sha256_of(dest)})")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-pytorch", action="store_true",
                        help="also download the original PyTorch weights and "
                             "source for the ONNX parity check")
    args = parser.parse_args()

    ok = True
    for name, (rel, size, blob, sha, dest_dir) in ONNX_FILES.items():
        ok = fetch(name, ONNX_BASE + rel, size, blob, sha, dest_dir) and ok
    if args.with_pytorch:
        for name, (rel, size, blob, sha, dest_dir) in TORCH_FILES.items():
            ok = fetch(name, TORCH_BASE + rel, size, blob, sha, dest_dir) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
