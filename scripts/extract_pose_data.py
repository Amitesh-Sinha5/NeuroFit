"""
extract_pose_data.py — Video-to-CSV pose extractor.
====================================================

Walks ``datasets/videos/raw_data/**/<exercise_name>/*.mp4``, runs every
frame through MediaPipe BlazePose, and writes the 33 world landmarks
(99 features) to ``datasets/pose_dataset.csv``.

WHY THERE IS A ``video_id`` COLUMN
──────────────────────────────────
Frames from one video are near-duplicates of each other.  If the
train/validation split is drawn at random over *frames*, almost every
validation frame has a near-identical twin in training, and the reported
accuracy measures memorisation rather than generalisation — it will read
in the high 90s regardless of whether the model learned anything.

``video_id`` (and ``subject_id`` where derivable) lets the trainer split
by *group*, so no frame of a validation video is ever seen in training.
This is the single most important correctness property of the whole
classification pipeline, and it is enforced in
``train_action_classifier.py`` rather than left to the caller.

Optional subject grouping
─────────────────────────
Video-disjoint is the minimum.  If several clips show the *same person*,
video-disjoint splitting still leaks subject identity (body proportions,
clothing, camera setup), and the honest split is subject-disjoint.  Name
files ``<subject>__<clip>.mp4`` and this script will populate a real
``subject_id``; otherwise ``subject_id`` falls back to ``video_id`` and
the trainer prints a warning saying so.

Run:
    python scripts/extract_pose_data.py
    python scripts/extract_pose_data.py --limit-frames-per-video 300
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = PROJECT_ROOT / "datasets" / "videos" / "raw_data"
OUTPUT_CSV = PROJECT_ROOT / "datasets" / "pose_dataset.csv"

NUM_LANDMARKS = 33
NUM_FEATURES = NUM_LANDMARKS * 3

FEATURE_COLS = [
    f"lm{i}_{axis}"
    for i in range(NUM_LANDMARKS)
    for axis in ("x", "y", "z")
]
#: Visibility is kept as metadata, not as a feature: it is a tracker
#: confidence signal, and letting the classifier condition on it lets it
#: learn "this dataset's squat clips are blurry" instead of the movement.
META_COLS = ["video_id", "subject_id", "frame_idx", "mean_visibility"]
HEADER = FEATURE_COLS + META_COLS + ["label"]

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def collect_videos(root: Path) -> list[tuple[Path, str]]:
    """Find every video under *root*; label = direct parent folder name."""
    if not root.is_dir():
        print(f"[ERROR] Video directory not found: {root}", file=sys.stderr)
        sys.exit(1)

    pairs: list[tuple[Path, str]] = []
    for vf in sorted(root.rglob("*")):
        if vf.suffix.lower() in VIDEO_SUFFIXES and vf.is_file():
            pairs.append((vf, vf.parent.name))
    return pairs


def video_identity(path: Path, root: Path) -> tuple[str, str, bool]:
    """Return ``(video_id, subject_id, subject_is_real)``.

    ``video_id`` is the path relative to the dataset root, so two clips
    called ``video1.mp4`` in different exercise folders never collide.
    """
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    video_id = str(rel.with_suffix(""))

    stem = path.stem
    if "__" in stem:
        return video_id, stem.split("__", 1)[0], True
    return video_id, video_id, False


def count_total_frames(videos: list[tuple[Path, str]], cap_per_video: int) -> int:
    total = 0
    for vpath, _ in videos:
        cap = cv2.VideoCapture(str(vpath))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        total += min(n, cap_per_video) if cap_per_video else n
    return total


def extract(
    videos: list[tuple[Path, str]],
    out_path: Path,
    root: Path,
    cap_per_video: int = 0,
    stride: int = 1,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = count_total_frames(videos, cap_per_video)

    mp_pose = mp.solutions.pose
    any_real_subject = False

    with (
        open(out_path, "w", newline="") as fh,
        mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose,
    ):
        writer = csv.writer(fh)
        writer.writerow(HEADER)

        pbar = tqdm(total=total_frames, desc="Extracting poses", unit="frame")
        rows_written = 0
        skipped = 0

        for vpath, label in videos:
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                tqdm.write(f"[WARN] Cannot open {vpath}")
                continue

            video_id, subject_id, real_subject = video_identity(vpath, root)
            any_real_subject |= real_subject

            frame_idx = 0
            kept_this_video = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                if cap_per_video and kept_this_video >= cap_per_video:
                    break
                if stride > 1 and (frame_idx - 1) % stride:
                    continue

                pbar.update(1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)

                if not result.pose_world_landmarks:
                    skipped += 1
                    continue

                lms = result.pose_world_landmarks.landmark
                row: list[float | str] = []
                for lm in lms:
                    row.extend([lm.x, lm.y, lm.z])

                mean_vis = sum(getattr(lm, "visibility", 0.0) for lm in lms) / len(lms)
                row.extend([video_id, subject_id, frame_idx, round(mean_vis, 4)])
                row.append(label)

                writer.writerow(row)
                rows_written += 1
                kept_this_video += 1

            cap.release()

        pbar.close()

    print(f"\nDone. {rows_written:,} frames extracted, {skipped:,} skipped (no pose).")
    print(f"Output: {out_path}")
    if not any_real_subject:
        print(
            "\n[NOTE] No filename contained '__', so subject_id == video_id.\n"
            "       Splits will be VIDEO-disjoint but not SUBJECT-disjoint.\n"
            "       If one person appears in several clips, accuracy will\n"
            "       still be optimistic. Rename as <subject>__<clip>.mp4 to\n"
            "       enable subject-disjoint evaluation."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract BlazePose features to CSV")
    ap.add_argument("--video-dir", default=str(VIDEO_DIR))
    ap.add_argument("--out", default=str(OUTPUT_CSV))
    ap.add_argument("--limit-frames-per-video", type=int, default=0,
                    help="Cap frames kept per clip (balances long vs short clips)")
    ap.add_argument("--stride", type=int, default=1,
                    help="Keep every Nth frame (adjacent frames are redundant)")
    args = ap.parse_args()

    root = Path(args.video_dir)
    print(f"Scanning {root} for exercise videos...")
    videos = collect_videos(root)
    if not videos:
        print("[ERROR] No video files found.", file=sys.stderr)
        sys.exit(1)

    labels = sorted({lbl for _, lbl in videos})
    print(f"Found {len(videos)} videos across {len(labels)} exercises: {labels}")
    extract(videos, Path(args.out), root,
            args.limit_frames_per_video, args.stride)


if __name__ == "__main__":
    main()
