"""Download a few different people's faces from LFW (public dataset) for
impostor-distance checks.

Uses the Hugging Face datasets-server over the LFW mirror
Pranav12392/lfw (Labeled Faces in the Wild, 13233 images, 250x250 JPEG).
Only one image per identity is downloaded, into datasets/public_faces/lfw/
(gitignored). A manifest.json records identity, filename and dataset source.

Usage:
    python scripts/download_lfw_faces.py
    python scripts/download_lfw_faces.py --identities Colin_Powell,Serena_Williams
"""

import argparse
import json
import os
import time
import urllib.parse
import urllib.request

DATASET = "Pranav12392/lfw"
OUT_DIR = os.path.join("datasets", "public_faces", "lfw")
DEFAULT_IDENTITIES = [
    "Colin_Powell",
    "Serena_Williams",
    "George_W_Bush",
    "Tony_Blair",
    "Donald_Rumsfeld",
    "Gerhard_Schroeder",
    "Ariel_Sharon",
    "Hugo_Chavez",
    "Jacques_Chirac",
    "Junichiro_Koizumi",
]


def http_get(url, timeout=30, retries=4):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - transient 503 from datasets-server
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last_err}")


def fetch_first_row(identity):
    params = {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "where": f"\"filename\" LIKE '{identity}%'",
        "offset": "0",
        "length": "1",
    }
    url = ("https://datasets-server.huggingface.co/filter?"
           + urllib.parse.urlencode(params))
    data = json.loads(http_get(url).decode("utf-8"))
    rows = data.get("rows", [])
    if not rows:
        return None
    row = rows[0]["row"]
    return row["filename"], row["image"]["src"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", default=",".join(DEFAULT_IDENTITIES))
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    identities = [x.strip() for x in args.identities.split(",") if x.strip()]
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = []
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    have = {m["identity"] for m in manifest}

    for identity in identities:
        if identity in have:
            print(f"already have {identity}")
            continue
        try:
            found = fetch_first_row(identity)
        except Exception as e:  # noqa: BLE001
            print(f"{identity}: lookup failed: {e}")
            continue
        if found is None:
            print(f"{identity}: no image found")
            continue
        filename, src = found
        try:
            img_bytes = http_get(src)
        except Exception as e:  # noqa: BLE001
            print(f"{identity}: download failed: {e}")
            continue
        dest = os.path.join(args.out, filename)
        with open(dest, "wb") as f:
            f.write(img_bytes)
        manifest.append({
            "identity": identity,
            "filename": filename,
            "dataset": DATASET,
            "bytes": len(img_bytes),
        })
        print(f"saved {dest} ({len(img_bytes)} bytes)")
        time.sleep(1.0)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(manifest)} identities in {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
