"""
validate_rep_counter.py — Measure rep-counting accuracy against ground truth.
=============================================================================

The per-exercise angle thresholds in ``perception/rep_counter.py`` were
tuned by hand on pilot footage.  Nothing in the repository measured what
they actually achieve, which meant "counts repetitions" was an assertion
rather than a result.  This script turns it into a number.

Ground-truth format
───────────────────
A CSV with one row per video::

    video_path,exercise,true_reps
    datasets/videos/eval/squat_01.mp4,squat,10
    datasets/videos/eval/curl_03.mp4,barbell biceps curl,12

Counting reps by hand for ~30 clips is an afternoon of work and is the
single cheapest way to turn this component from a claim into evidence.

Metrics reported
────────────────
    MAE            mean absolute error in reps
    MAPE           mean absolute percentage error
    Exact-match    fraction of clips counted exactly right
    Within-1       fraction within +/- 1 rep (the tolerance a user notices)
    Bias           mean signed error — separates systematic over- or
                   under-counting from random error. A system that
                   over-counts by 2 every time is a threshold bug; one
                   that scatters +/- 2 is a noise problem. MAE alone
                   cannot tell them apart.

Run:
    python scripts/validate_rep_counter.py --ground-truth datasets/rep_gt.csv
    python scripts/validate_rep_counter.py --ground-truth gt.csv --sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results" / "rep_counter"


def count_video(video_path: Path, exercise: str, tracker) -> Tuple[int, int]:
    """Run one clip through the tracker. Returns ``(reps, frames_with_pose)``."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")

    tracker.reset()
    frames_with_pose = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            _, telemetry = tracker.process_frame(
                frame, tracking_active=True, locked_exercise=exercise,
            )
            if telemetry is not None:
                frames_with_pose += 1
    finally:
        cap.release()

    return tracker.rep_state.rep_count, frames_with_pose


def load_ground_truth(path: Path) -> List[dict]:
    if not path.is_file():
        print(f"[ERROR] Ground-truth CSV not found: {path}", file=sys.stderr)
        print(
            "\n  Create one with columns: video_path,exercise,true_reps\n"
            "  Count the reps by hand — that manual pass is what makes the\n"
            "  resulting number evidence rather than an assumption.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    rows = []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            missing = {"video_path", "exercise", "true_reps"} - set(row)
            if missing:
                print(f"[ERROR] CSV missing column(s): {missing}", file=sys.stderr)
                sys.exit(1)
            rows.append({
                "video_path": row["video_path"].strip(),
                "exercise": row["exercise"].strip(),
                "true_reps": int(row["true_reps"]),
            })
    return rows


def summarise(records: List[dict]) -> dict:
    """Aggregate errors. Bias is reported separately from magnitude."""
    ok = [r for r in records if r.get("error") is None]
    if not ok:
        return {"n": 0}

    errs = [r["predicted"] - r["true_reps"] for r in ok]
    abs_errs = [abs(e) for e in errs]
    pcts = [abs(e) / r["true_reps"] * 100 for e, r in zip(errs, ok) if r["true_reps"]]

    return {
        "n": len(ok),
        "n_failed": len(records) - len(ok),
        "mae": round(sum(abs_errs) / len(abs_errs), 3),
        "mape": round(sum(pcts) / len(pcts), 2) if pcts else None,
        "bias": round(sum(errs) / len(errs), 3),
        "exact_match_pct": round(100 * sum(e == 0 for e in errs) / len(errs), 1),
        "within_1_pct": round(100 * sum(a <= 1 for a in abs_errs) / len(abs_errs), 1),
        "within_2_pct": round(100 * sum(a <= 2 for a in abs_errs) / len(abs_errs), 1),
        "max_abs_error": max(abs_errs),
        "total_true_reps": sum(r["true_reps"] for r in ok),
        "total_predicted": sum(r["predicted"] for r in ok),
    }


def by_exercise(records: List[dict]) -> Dict[str, dict]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        groups[r["exercise"]].append(r)
    return {ex: summarise(rs) for ex, rs in sorted(groups.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate rep counting accuracy")
    ap.add_argument("--ground-truth", required=True)
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--sweep", action="store_true",
                    help="Sweep the fatigue ratio to show its sensitivity")
    args = ap.parse_args()

    gt = load_ground_truth(Path(args.ground_truth))
    print(f"Ground truth: {len(gt)} clips\n")

    from vision_engine import PoseTracker

    tracker = PoseTracker()
    records: List[dict] = []

    for i, row in enumerate(gt, 1):
        vp = Path(row["video_path"])
        if not vp.is_absolute():
            vp = PROJECT_ROOT / vp

        rec = dict(row, predicted=0, frames=0, error=None)
        try:
            pred, frames = count_video(vp, row["exercise"], tracker)
            rec["predicted"] = pred
            rec["frames"] = frames
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"

        records.append(rec)
        delta = rec["predicted"] - rec["true_reps"]
        status = "ERR" if rec["error"] else f"{delta:+d}"
        print(f"  [{i:>3}/{len(gt)}] {vp.name:<34} {row['exercise']:<22} "
              f"true={row['true_reps']:>3}  pred={rec['predicted']:>3}  {status}")

    overall = summarise(records)
    per_ex = by_exercise(records)

    print("\n── Overall " + "─" * 50)
    if overall["n"] == 0:
        print("  No clips processed successfully.")
        sys.exit(1)

    print(f"  clips            : {overall['n']} ({overall['n_failed']} failed)")
    print(f"  MAE              : {overall['mae']} reps")
    print(f"  MAPE             : {overall['mape']}%")
    print(f"  bias             : {overall['bias']:+.3f} reps "
          f"({'over' if overall['bias'] > 0 else 'under'}-counting)")
    print(f"  exact match      : {overall['exact_match_pct']}%")
    print(f"  within +/-1      : {overall['within_1_pct']}%")
    print(f"  worst error      : {overall['max_abs_error']} reps")

    print("\n── Per exercise " + "─" * 45)
    print(f"  {'exercise':<24} {'n':>3} {'MAE':>7} {'bias':>7} {'exact':>7} {'±1':>7}")
    for ex, m in per_ex.items():
        if m["n"]:
            print(f"  {ex:<24} {m['n']:>3} {m['mae']:>7.2f} {m['bias']:>+7.2f} "
                  f"{m['exact_match_pct']:>6.1f}% {m['within_1_pct']:>6.1f}%")

    results = {"overall": overall, "by_exercise": per_ex, "records": records}

    # -- fatigue-threshold sensitivity ---------------------------------
    if args.sweep:
        from perception.rep_counter import RepCounter
        from utils.biomech import velocity_loss_from_duration_ratio

        print("\n── Fatigue-ratio sensitivity " + "─" * 32)
        print("  (how many reps would be flagged at each threshold)")
        print(f"  {'ratio':>7} {'vel loss':>9} {'flagged':>8}")
        sweep = {}
        for ratio in (1.2, 1.3, 1.4, 1.5, 1.6, 1.75, 2.0):
            flagged = 0
            total = 0
            for rec in records:
                durations = rec.get("rep_durations") or []
                if len(durations) <= 5:
                    continue
                base = sum(durations[:5]) / 5
                for d in durations[5:]:
                    total += 1
                    flagged += int(d > ratio * base)
            loss = velocity_loss_from_duration_ratio(ratio) * 100
            pct = round(100 * flagged / total, 1) if total else None
            sweep[str(ratio)] = {"velocity_loss_pct": round(loss, 1),
                                 "flagged_pct": pct}
            print(f"  {ratio:>7.2f} {loss:>8.1f}% "
                  f"{(f'{pct}%' if pct is not None else 'n/a'):>8}")
        results["fatigue_sweep"] = sweep
        if not any(v["flagged_pct"] is not None for v in sweep.values()):
            print("\n  No per-rep durations were recorded, so the sweep is "
                  "empty.\n  Extend count_video() to collect RepEvent "
                  "durations to enable it.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
