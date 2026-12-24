"""Download one image per identity from LFW (public dataset) for impostor checks.

Uses the Hugging Face datasets-server over the LFW mirror
Pranav12392/lfw (Labeled Faces in the Wild, 13233 images, 250x250 JPEG).
Only one image per identity is downloaded, into datasets/public_faces/lfw/
(gitignored). A manifest.json records identity, filename and dataset source.

Usage:
    python scripts/download_lfw_faces.py
    python scripts/download_lfw_faces.py --identities 600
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
PAGE_SIZE = 100


def http_get(url, timeout=40, retries=5):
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


def identity_of(filename):
    return "_".join(filename[:-4].split("_")[:-1])


def fetch_rows(offset, length):
    params = {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "offset": str(offset),
        "length": str(length),
    }
    url = ("https://datasets-server.huggingface.co/rows?"
           + urllib.parse.urlencode(params))
    return json.loads(http_get(url).decode("utf-8"))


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


def load_manifest(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_manifest(path, manifest):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities",
                        help="comma-separated identity names, or an integer "
                             "count of identities to download "
                             "(default: 600 identities)")
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    target_count = 600
    explicit = None
    if args.identities:
        if args.identities.isdigit():
            target_count = int(args.identities)
        else:
            explicit = [x.strip() for x in args.identities.split(",") if x.strip()]

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = load_manifest(manifest_path)
    have = {m["identity"] for m in manifest}

    if explicit is not None:
        for identity in explicit:
            if identity in have:
                print(f"already have {identity}")
                continue
            try:
                found = fetch_first_row(identity)
                if found is None:
                    print(f"{identity}: no image found")
                    continue
                filename, src = found
                img_bytes = http_get(src)
                with open(os.path.join(args.out, filename), "wb") as f:
                    f.write(img_bytes)
                manifest.append({"identity": identity, "filename": filename,
                                 "dataset": DATASET, "bytes": len(img_bytes)})
                have.add(identity)
                print(f"saved {filename} ({len(img_bytes)} bytes)")
            except Exception as e:  # noqa: BLE001
                print(f"{identity}: failed: {e}")
            time.sleep(0.5)
    else:
        # Page through the dataset rows, taking the first image of each new
        # identity, until we have the requested number of identities.
        offset = 0
        total_rows = None
        while len(manifest) < target_count and (total_rows is None or offset < total_rows):
            try:
                page = fetch_rows(offset, PAGE_SIZE)
            except Exception as e:  # noqa: BLE001
                print(f"row page at offset {offset} failed: {e}")
                break
            total_rows = page.get("num_rows_total", 0)
            rows = page.get("rows", [])
            if not rows:
                break
            for r in rows:
                row = r["row"]
                filename = row["filename"]
                identity = identity_of(filename)
                if identity in have:
                    continue
                if len(manifest) >= target_count:
                    break
                try:
                    img_bytes = http_get(row["image"]["src"])
                except Exception as e:  # noqa: BLE001
                    print(f"{filename}: download failed: {e}")
                    continue
                with open(os.path.join(args.out, filename), "wb") as f:
                    f.write(img_bytes)
                manifest.append({"identity": identity, "filename": filename,
                                 "dataset": DATASET, "bytes": len(img_bytes)})
                have.add(identity)
                if len(manifest) % 50 == 0:
                    print(f"downloaded {len(manifest)} identities "
                          f"(offset {offset + r['row_idx']})")
                    save_manifest(manifest_path, manifest)
                time.sleep(0.1)
            offset += PAGE_SIZE
            save_manifest(manifest_path, manifest)
            print(f"page offset={offset} total_rows={total_rows} "
                  f"identities={len(manifest)}")

    save_manifest(manifest_path, manifest)
    print(f"{len(manifest)} identities in {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
