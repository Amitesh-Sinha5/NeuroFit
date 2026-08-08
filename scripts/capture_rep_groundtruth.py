"""
capture_rep_groundtruth.py — Record sets and label them with true rep counts.
==============================================================================

Produces the ground-truth data that ``validate_rep_counter.py`` consumes,
using nothing but a webcam and an honest count.

Why record rather than score live
─────────────────────────────────
The live counter's number is not the measurement — it is the thing being
measured.  Writing the clip to disk means the same set can be re-scored
after any threshold change, and a reviewer (or you, in six months) can
watch the footage and check the label.  A number that scrolled past in a
terminal is not evidence.

Protocol
────────
    python scripts/capture_rep_groundtruth.py --exercise bicep_curl --reps 10

  1. Stand back so hips and both elbows are in frame.
  2. Press SPACE to arm, then perform the set at a normal tempo.
  3. Press Q when the set is finished.
  4. Enter how many reps you ACTUALLY did.

Enter the true count from memory of the set, not from the on-screen
counter.  The overlay shows the system's count during recording, which
is exactly the anchoring risk this warning exists to flag — if you find
yourself unsure, re-watch the clip before answering.

Repeat for several sets, varying tempo and adding a few deliberately
sloppy or partial reps: a counter that only works on textbook form has
not been validated for the case that matters.

Output
──────
    datasets/rep_validation/<exercise>_<n>.mp4
    datasets/rep_gt.csv           (video_path,exercise,true_reps,notes)

Then:
    python scripts/validate_rep_counter.py --ground-truth datasets/rep_gt.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "datasets" / "rep_validation"
GT_CSV = PROJECT_ROOT / "datasets" / "rep_gt.csv"

BANNER = "\033[1m\033[96m"
OK = "\033[92m"
WARN = "\033[93m"
RESET = "\033[0m"


def next_index(exercise: str) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(OUT_DIR.glob(f"{exercise}_*.mp4"))
    return len(existing) + 1


def append_gt(video_path: Path, exercise: str, true_reps: int,
              predicted: int, notes: str) -> None:
    GT_CSV.parent.mkdir(parents=True, exist_ok=True)
    is_new = not GT_CSV.is_file()
    with GT_CSV.open("a", newline="") as fh:
        w = csv.writer(fh)
        if is_new:
            w.writerow(["video_path", "exercise", "true_reps",
                        "predicted_at_capture", "notes", "captured_at"])
        w.writerow([
            str(video_path.relative_to(PROJECT_ROOT)), exercise, true_reps,
            predicted, notes, datetime.now().isoformat(timespec="seconds"),
        ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture rep-counting ground truth")
    ap.add_argument("--exercise", default="bicep_curl",
                    help="Rep-config key, e.g. bicep_curl, squat, pushup")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--notes", default="", help="e.g. 'fast tempo, 2 partials'")
    ap.add_argument("--countdown", type=int, default=5,
                    help="Seconds before recording auto-starts")
    ap.add_argument("--duration", type=int, default=60,
                    help="Seconds to record before auto-stopping")
    ap.add_argument("--no-record", action="store_true",
                    help="Live only — do not write the clip to disk. Still "
                         "prompts for the true count, so the set still yields "
                         "a data point; it just cannot be re-scored later.")
    args = ap.parse_args()

    import cv2
    from vision_engine import PoseTracker
    from perception.rep_counter import resolve_rep_config

    rep_key, cfg = resolve_rep_config(args.exercise)
    print(f"\n{BANNER}Exercise: {args.exercise}  ->  rep config '{rep_key}'{RESET}")
    print(f"  tracking {cfg['primary_angles']}  "
          f"contracted<={cfg['contracted']}  extended>={cfg['extended']}\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. On macOS, grant camera access to "
              "your terminal in System Settings > Privacy & Security > Camera.",
              file=sys.stderr)
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    idx = next_index(args.exercise)
    out_path = OUT_DIR / f"{args.exercise}_{idx:02d}.mp4"
    writer = None if args.no_record else cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h),
    )

    tracker = PoseTracker()
    tracker.reset()

    print(f"{WARN}SPACE = start recording   Q = finish set{RESET}")
    print("Stand back until hips and both elbows are visible.\n")

    # Control flow deliberately does NOT depend on cv2.waitKey: on macOS
    # the OpenCV window frequently never takes keyboard focus, so SPACE/Q
    # are silently dropped and the session ends with nothing captured.
    # Wall-clock timing always works. Keys are still honoured as a bonus.
    import time as _time

    armed = False
    frames = 0
    t_start = _time.monotonic()
    t_armed = 0.0
    print(f"{WARN}Auto-starts in {args.countdown}s, records for "
          f"{args.duration}s.{RESET}")
    print(f"{WARN}Ctrl+C in this terminal stops early.{RESET}\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("  [WARN] camera read failed; stopping.")
                break

            now = _time.monotonic()
            if not armed and (now - t_start) >= args.countdown:
                armed = True
                t_armed = now
                tracker.reset()
                print(f"{OK}>>> GO — recording {args.duration}s{RESET}")
            if armed and (now - t_armed) >= args.duration:
                print(f"{OK}>>> Time up{RESET}")
                break

            if armed:
                # Write the RAW frame — annotations must not be baked into
                # the archive, or re-scoring later would see the overlay.
                if writer is not None:
                    writer.write(frame)
                frames += 1

            annotated, telemetry = tracker.process_frame(
                frame, tracking_active=armed, locked_exercise=rep_key,
            )

            reps = tracker.rep_state.rep_count
            phase = tracker.rep_state.phase.name
            colour = (0, 220, 0) if armed else (0, 165, 255)
            if armed:
                left = max(0, args.duration - int(now - t_armed))
                label = f"REC {left:>3}s   reps={reps}   {phase}"
            else:
                label = f"STARTING IN {max(0, args.countdown - int(now - t_start))}"
            cv2.putText(annotated, label, (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
            if telemetry:
                ang = telemetry["angles_deg"]
                shown = {k: ang[k] for k in cfg["primary_angles"] if k in ang}
                cv2.putText(annotated,
                            "  ".join(f"{k.split('_')[-1]}={v:.0f}"
                                      for k, v in shown.items()),
                            (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Neuro-Fit — rep ground truth capture", annotated)
            # Bonus only — the timer above is the real control path.
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not armed:
                armed, t_armed = True, now
                tracker.reset()
                print(f"{OK}>>> GO (space){RESET}")
            elif key in (ord("q"), 27):
                print("  stopped by key")
                break
    except KeyboardInterrupt:
        print("\n  stopped (Ctrl+C)")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    predicted = tracker.rep_state.rep_count

    if not armed or frames == 0:
        print("\nNo set captured — nothing to score.")
        out_path.unlink(missing_ok=True)
        return

    print(f"\n{BANNER}Set finished{RESET}")
    print(f"  recorded : {frames} frames -> {out_path.name}")
    print(f"  system counted : {predicted}")
    print(f"\n{WARN}Enter the number of reps you ACTUALLY performed.{RESET}")
    print("  Answer from the set itself, not from the number above — that")
    print("  figure is what is being tested, so letting it guide the label")
    print("  would make the validation circular. Re-watch the clip if unsure.")

    try:
        true_reps = int(input("\n  true reps: ").strip())
    except (ValueError, EOFError, KeyboardInterrupt):
        print("\nNo label given — clip kept, not added to ground truth.")
        print(f"  Add manually to {GT_CSV} when you know the count.")
        return

    notes = args.notes or input("  notes (optional): ").strip()
    if writer is None:
        print(f"\n  true={true_reps}  predicted={predicted}  "
              f"(live only — not saved)")
        err = predicted - true_reps
        print("  " + ("exact" if err == 0 else f"off by {err:+d}"))
        return
    append_gt(out_path, args.exercise, true_reps, predicted, notes)

    err = predicted - true_reps
    verdict = OK + "exact" + RESET if err == 0 else f"{WARN}off by {err:+d}{RESET}"
    print(f"\n  true={true_reps}  predicted={predicted}  -> {verdict}")
    print(f"  appended to {GT_CSV}")
    print(f"\n  More sets: re-run this command.")
    print(f"  Score them: python scripts/validate_rep_counter.py "
          f"--ground-truth {GT_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
