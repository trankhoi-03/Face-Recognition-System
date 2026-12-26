"""Download the LFW standard verification pairs and the images they reference.

Source: Hugging Face mirror marcelohaps/lfw, which packages the canonical
10-fold LFW pairs (6000 pairs: 300 same + 300 different per fold) together
with the original images. The pairs are the same as the official
pairs.txt; the mirror also gives each image's path.

Output (gitignored):
  datasets/public_faces/lfw_pairs/pairs.csv
  datasets/public_faces/lfw_pairs/images/<shard>/<file>.jpg

Usage:
    python scripts/download_lfw_pairs.py
    python scripts/download_lfw_pairs.py --folds 1,2,3,4,5   (subset)
"""

import argparse
import csv
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/"
PAIRS_URL = BASE_URL + "pairs.csv"
IMAGE_URL = BASE_URL + "train/"
OUT_DIR = os.path.join("datasets", "public_faces", "lfw_pairs")


def http_get(url, timeout=40, retries=5):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - transient network errors
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last_err}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", default="",
                        help="comma-separated fold ids to download (default all)")
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--max-images", type=int, default=0,
                        help="stop after this many images (0 = all)")
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel download workers (default 8)")
    args = parser.parse_args()

    folds = {int(x) for x in args.folds.split(",") if x.strip()} if args.folds else None
    os.makedirs(args.out, exist_ok=True)

    pairs_path = os.path.join(args.out, "pairs.csv")
    if os.path.exists(pairs_path) and os.path.getsize(pairs_path) > 0:
        print(f"pairs.csv already present: {pairs_path}")
        raw = open(pairs_path, "rb").read()
    else:
        print(f"downloading {PAIRS_URL}")
        raw = http_get(PAIRS_URL)
        with open(pairs_path, "wb") as f:
            f.write(raw)
        print(f"saved {pairs_path} ({len(raw)} bytes)")

    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    if folds is not None:
        rows = [r for r in rows if int(r["fold_id"]) in folds]
    print(f"{len(rows)} pairs selected")

    needed = set()
    for r in rows:
        needed.add(r["image_a_path"])
        needed.add(r["image_b_path"])
    print(f"{len(needed)} unique images needed")

    def fetch(rel):
        sub = rel.split("/", 1)[1] if rel.startswith("images/") else rel
        dest = os.path.join(args.out, "images", sub)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return "skipped"
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            data = http_get(IMAGE_URL + rel)
        except Exception as e:  # noqa: BLE001
            return f"failed {rel}: {e}"
        with open(dest, "wb") as f:
            f.write(data)
        return "done"

    todo = sorted(needed)
    done = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(fetch, todo), 1):
            if res == "done":
                done += 1
            elif res == "skipped":
                skipped += 1
            else:
                failed += 1
                print(f"  {res}")
            if done and done % 500 == 0 and res == "done":
                print(f"  downloaded {done} (skipped {skipped}, failed {failed})")
            if args.max_images and done >= args.max_images:
                break
    print(f"downloaded {done}, already had {skipped}, failed {failed}, "
          f"total needed {len(needed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
