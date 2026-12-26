"""Sweep the squared-L2 match threshold from 0.20 to 0.40 per enrollment strategy.

Read-only: the database is never modified.

Strategies (same as scripts/compare_enrollment_strategies.py):
  (a) stored_db      : the encoding currently stored in the database
  (b) one_frontal    : one frontal frame from the enrollment session
  (c) five_poses_min : 5 pose frames; distance is the minimum over the 5

Genuine frames: session 1 (datasets/detection_eval) excluding every frame used
for enrollment. All of them come from one session, so the false reject rate
(FRR) is PRELIMINARY only. A frame where no face is detected counts as a
reject (it would return no_face in the app); FRR among detected frames is also
reported.

Impostors: one LFW image per identity (datasets/public_faces/lfw, 600
identities). Identities are sorted, shuffled with a fixed seed (42), and split
in half: first half = validation, second half = test. The threshold is chosen
on the validation half only; the test half is reported untouched.

Threshold selection on validation: maximize Youden's J = (1 - FRR) - FAR_val,
where FRR is preliminary (one session). Ties: lower FAR_val, then higher
threshold.

Results:
  results/threshold_sweep.csv          full sweep per strategy
  results/threshold_sweep_summary.csv  chosen threshold per strategy
  results/threshold_sweep_lfw.csv      per-identity impostor distances + split

Usage:
    python scripts/sweep_thresholds.py
    python scripts/sweep_thresholds.py --user-id <id>
"""

import argparse
import csv
import os
import random
import statistics
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import compare_enrollment_strategies as ces
from database import get_all_users

RESULTS_DIR = ces.RESULTS_DIR
SWEEP_START = 0.20
SWEEP_END = 0.40
SWEEP_STEP = 0.01
SPLIT_SEED = 42


def thresholds():
    n = int(round((SWEEP_END - SWEEP_START) / SWEEP_STEP))
    return [round(SWEEP_START + i * SWEEP_STEP, 2) for i in range(n + 1)]


def rate(count, total):
    return count / total if total else float("nan")


def pick_threshold(sweep_rows):
    """Maximize Youden's J on validation; tie-break lower FAR_val, higher t."""
    best = None
    for r in sweep_rows:
        j = (1.0 - r["frr_preliminary"]) - r["far_validation"]
        key = (round(j, 12), -r["far_validation"], r["threshold"])
        if best is None or key > best[0]:
            best = (key, r)
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=None)
    parser.add_argument("--enroll-dir", default=ces.ENROLL_DIR)
    parser.add_argument("--lfw-dir", default=ces.LFW_DIR)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    users = get_all_users()
    if not users:
        print("No users in the database.")
        return 1
    if args.user_id is not None:
        users = [u for u in users if u["id"] == args.user_id]
        if not users:
            print(f"User id {args.user_id} not found.")
            return 1
    elif len(users) > 1:
        print("Multiple users in the database; pass --user-id.")
        return 1
    user = users[0]
    print(f"User id {user['id']} (stored encoding from database)")

    stored_enc = user["encoding"]

    frontal = ces.choose_frontal_frame(args.enroll_dir)
    if frontal is None:
        print("No frontal frame with exactly one face for strategy (b).")
        return 1
    frontal_path, frontal_enc = frontal

    poses = ces.choose_pose_frames(args.enroll_dir)
    if len(poses) < len(ces.POSE_CONDITIONS):
        print(f"Only found {len(poses)}/{len(ces.POSE_CONDITIONS)} pose frames "
              "for strategy (c).")
        return 1

    enroll_frames = {os.path.abspath(frontal_path)}
    enroll_frames.update(os.path.abspath(p) for _, p, _ in poses)

    strategies = [
        ("stored_db", [stored_enc]),
        ("one_frontal", [frontal_enc]),
        ("five_poses_min", [enc for _, _, enc in poses]),
    ]

    # Genuine distances (session 1, excluding enrollment frames). Encode once.
    genuine = []
    for cond in ces.CONDITIONS:
        for path in ces.list_frames(os.path.join(args.enroll_dir, cond)):
            if os.path.abspath(path) in enroll_frames:
                continue
            res = ces.encode_frame(path)
            dists = {}
            if res is not None:
                enc, _ = res
                for name, encs in strategies:
                    dists[name] = min(ces.sq_l2(enc, e) for e in encs)
            genuine.append((cond, dists))
    n_genuine = len(genuine)
    n_detected = sum(1 for _, d in genuine if d)
    print(f"\nGenuine frames (session 1, excl. enrollment): {n_genuine}, "
          f"detected: {n_detected} (preliminary: one session only)")

    # LFW impostors: encode once, split identities into validation/test.
    lfw_frames = ces.list_frames(args.lfw_dir)
    if not lfw_frames:
        print(f"No LFW images at {args.lfw_dir}; "
              "run scripts/download_lfw_faces.py first.")
        return 1
    identities = sorted(os.path.basename(p) for p in lfw_frames)
    rng = random.Random(args.seed)
    rng.shuffle(identities)
    half = len(identities) // 2
    split_of = {}
    for i, ident in enumerate(identities):
        split_of[ident] = "validation" if i < half else "test"

    lfw_rows = []
    impostor_dists = {"validation": {n: [] for n, _ in strategies},
                      "test": {n: [] for n, _ in strategies}}
    print(f"\nEncoding {len(identities)} LFW identities...")
    for idx, ident in enumerate(identities, 1):
        path = os.path.join(args.lfw_dir, ident)
        res = ces.encode_frame(path, frontend_format=False)
        split = split_of[ident]
        row = {"identity": ident, "split": split}
        if res is None:
            print(f"  skipped (no face): {ident}")
            row["detected"] = 0
        else:
            enc, _ = res
            row["detected"] = 1
            for name, encs in strategies:
                d = min(ces.sq_l2(enc, e) for e in encs)
                row[f"distance_{name}"] = f"{d:.4f}"
                impostor_dists[split][name].append(d)
        lfw_rows.append(row)
        if idx % 50 == 0:
            print(f"  {idx}/{len(identities)}")

    n_val = sum(1 for r in lfw_rows if r["split"] == "validation" and r["detected"])
    n_test = sum(1 for r in lfw_rows if r["split"] == "test" and r["detected"])
    print(f"LFW detected: validation={n_val}, test={n_test}")

    sweep_rows = []
    summary_rows = []
    for name, _ in strategies:
        val = impostor_dists["validation"][name]
        test = impostor_dists["test"][name]
        per_strategy = []
        for t in thresholds():
            frr_total = rate(sum(1 for _, d in genuine
                                 if not d or d[name] > t), n_genuine)
            frr_det = rate(sum(1 for _, d in genuine
                               if d and d[name] > t), n_detected)
            far_val = rate(sum(1 for d in val if d <= t), len(val))
            far_test = rate(sum(1 for d in test if d <= t), len(test))
            row = {
                "strategy": name,
                "threshold": f"{t:.2f}",
                "frr_preliminary": f"{frr_total:.4f}",
                "frr_preliminary_detected": f"{frr_det:.4f}",
                "far_validation": f"{far_val:.4f}",
                "far_test": f"{far_test:.4f}",
                "false_rejects": sum(1 for _, d in genuine
                                     if not d or d[name] > t),
                "false_accepts_validation": sum(1 for d in val if d <= t),
                "false_accepts_test": sum(1 for d in test if d <= t),
                "n_genuine": n_genuine,
                "n_validation": len(val),
                "n_test": len(test),
            }
            sweep_rows.append(row)
            per_strategy.append({
                "threshold": t,
                "frr_preliminary": frr_total,
                "far_validation": far_val,
                "far_test": far_test,
                "row": row,
            })
        chosen = pick_threshold(per_strategy)
        j = (1.0 - chosen["frr_preliminary"]) - chosen["far_validation"]
        summary_rows.append({
            "strategy": name,
            "chosen_threshold": f"{chosen['threshold']:.2f}",
            "youden_j_validation": f"{j:.4f}",
            "frr_preliminary": f"{chosen['frr_preliminary']:.4f}",
            "far_validation": f"{chosen['far_validation']:.4f}",
            "far_test": f"{chosen['far_test']:.4f}",
            "false_rejects": chosen["row"]["false_rejects"],
            "false_accepts_validation": chosen["row"]["false_accepts_validation"],
            "false_accepts_test": chosen["row"]["false_accepts_test"],
            "n_genuine": n_genuine,
            "n_validation": len(val),
            "n_test": len(test),
            "note": "FRR is preliminary (one session)",
        })

        print(f"\n=== {name} ===")
        print(f"  {'thr':>5} {'FRR_pre':>8} {'FAR_val':>8} {'FAR_test':>8}")
        for r in per_strategy:
            marker = "  <- chosen on validation" if r is chosen else ""
            print(f"  {r['threshold']:5.2f} "
                  f"{r['frr_preliminary']:8.3f} "
                  f"{r['far_validation']:8.3f} "
                  f"{r['far_test']:8.3f}{marker}")
        print(f"  Chosen threshold: {chosen['threshold']:.2f} "
              f"(J={j:.3f}, FRR_prelim={chosen['frr_preliminary']:.3f}, "
              f"FAR_val={chosen['far_validation']:.3f}, "
              f"FAR_test={chosen['far_test']:.3f})")
        print(f"  Genuine distances: "
              f"min={min(d[name] for _, d in genuine if d):.4f} "
              f"median={statistics.median(d[name] for _, d in genuine if d):.4f} "
              f"max={max(d[name] for _, d in genuine if d):.4f}")
        print(f"  Impostor distances: val min={min(val):.4f}, "
              f"test min={min(test):.4f}, "
              f"test median={statistics.median(test):.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    sweep_path = os.path.join(RESULTS_DIR, "threshold_sweep.csv")
    with open(sweep_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"\nWrote {sweep_path}")

    summary_path = os.path.join(RESULTS_DIR, "threshold_sweep_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote {summary_path}")

    lfw_path = os.path.join(RESULTS_DIR, "threshold_sweep_lfw.csv")
    lfw_fields = ["identity", "split", "detected"] + [
        f"distance_{name}" for name, _ in strategies]
    with open(lfw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=lfw_fields, restval="")
        writer.writeheader()
        writer.writerows(lfw_rows)
    print(f"Wrote {lfw_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
