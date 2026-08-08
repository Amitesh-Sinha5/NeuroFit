"""
live_coach.py — Live coaching: see it, hear it, be told what to fix.
=====================================================================

    python scripts/live_coach.py --exercise bicep_curl

What it does
────────────
  * Counts reps live and speaks the count.
  * Highlights the joint that is wrong, in red, on the skeleton.
  * Says the correction out loud ("keep your left elbow closer").
  * Shows a range-of-motion bar: how far you are from completing the
    current phase, and which direction to move.
  * Tells you when it cannot see you, instead of silently not counting.

Speech uses the macOS ``say`` binary rather than pyttsx3: it needs no
install, never blocks on a driver, and is trivially killable.  Speech
runs on a worker thread and drops queued lines when it falls behind —
coaching that arrives three reps late is worse than no coaching.

Control flow is timer-driven, not keyboard-driven.  The OpenCV window
frequently never takes keyboard focus on macOS, so relying on waitKey
means the session silently ends with nothing captured.
"""

from __future__ import annotations

import argparse
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GREEN, RED, YELLOW, CYAN, BOLD, RESET = (
    "\033[92m", "\033[91m", "\033[93m", "\033[96m", "\033[1m", "\033[0m",
)

# BGR — OpenCV's channel order.
C_OK = (80, 220, 80)
C_BAD = (60, 60, 235)
C_WARN = (40, 190, 245)
C_TEXT = (245, 245, 245)
C_DIM = (150, 150, 150)



# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Exercise selection
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#: Display name -> rep-config key. Only exercises with a real angle
#: config appear; offering one without thresholds would give a counter
#: that silently never increments.
MENU: dict[str, list[tuple[str, str]]] = {
    "Arms": [
        ("Barbell / dumbbell curl", "bicep_curl"),
        ("Hammer curl", "bicep_curl"),
        ("Tricep dip", "tricep_dip"),
        ("Tricep pushdown", "tricep_dip"),
    ],
    "Chest": [
        ("Push-up", "pushup"),
        ("Bench press", "pushup"),
    ],
    "Back": [
        ("Deadlift", "deadlift"),
        ("Romanian deadlift", "deadlift"),
        ("Bent-over row", "bent_over_row"),
        ("Lat pulldown", "bent_over_row"),
    ],
    "Shoulders": [
        ("Shoulder press", "shoulder_press"),
        ("Lateral raise", "lateral_raise"),
        ("Front raise", "front_raise"),
    ],
    "Legs": [
        ("Squat", "squat"),
        ("Lunge", "lunge"),
        ("Leg press", "leg_press"),
    ],
    "Core": [
        ("Russian twist", "russian_twist"),
    ],
}


def choose_exercise() -> tuple[str, str]:
    """Terminal menu. Returns ``(display_name, rep_key)``.

    Deliberately in the terminal rather than as an on-screen overlay:
    the OpenCV window often never takes keyboard focus on macOS, so an
    in-window menu would be unusable exactly where this runs.
    """
    flat: list[tuple[str, str, str]] = []
    print(f"\n{BOLD}{CYAN}Choose an exercise{RESET}")
    for group, items in MENU.items():
        print(f"\n  {BOLD}{group}{RESET}")
        for name, key in items:
            flat.append((group, name, key))
            print(f"    {len(flat):>2}. {name}")

    while True:
        try:
            raw = input(f"\n  number (1-{len(flat)}), or Enter for curl: ").strip()
        except (EOFError, KeyboardInterrupt):
            sys.exit(0)
        if not raw:
            return "Barbell / dumbbell curl", "bicep_curl"
        if raw.isdigit() and 1 <= int(raw) <= len(flat):
            _, name, key = flat[int(raw) - 1]
            return name, key
        print(f"  {RED}Enter a number between 1 and {len(flat)}.{RESET}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Speech
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class Voice:
    """Non-blocking speech with barge-in.

    A queue depth of 1 is deliberate: if a new cue arrives while one is
    still speaking, the old one is dropped and the new one interrupts.
    Stale coaching is worse than silence during a set.
    """

    def __init__(self, enabled: bool = True, rate: int = 190) -> None:
        self.enabled = enabled and platform.system() == "Darwin"
        self.rate = rate
        self._q: queue.Queue[str] = queue.Queue(maxsize=1)
        self._proc: subprocess.Popen | None = None
        if self.enabled:
            threading.Thread(target=self._worker, daemon=True).start()
        elif enabled:
            print(f"{YELLOW}Speech needs macOS 'say'; running silent.{RESET}")

    def say(self, text: str) -> None:
        if not self.enabled or not text:
            return
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()          # barge-in
        try:
            self._q.put_nowait(text)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(text)
            except queue.Full:
                pass

    def _worker(self) -> None:
        while True:
            text = self._q.get()
            try:
                self._proc = subprocess.Popen(
                    ["say", "-r", str(self.rate), text],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self._proc.wait()
            except Exception:
                pass

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()




# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SR-RAG background worker
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class CoachBrain:
    """Runs the SR-RAG pipeline off the video thread.

    The pipeline takes seconds; the video loop must stay at camera rate.
    So this is a worker with a depth-1 queue: if a new rep arrives while
    the previous one is still being reasoned about, the older request is
    dropped. Coaching about rep 4 delivered during rep 9 is worse than
    no coaching — the lifter has already moved on.

    The agents log to this terminal as they run, so the Proposer ->
    Refuter -> Judge debate is visible live.
    """

    def __init__(self, voice, every_n_reps: int = 3, use_smplx: bool = False):
        self.voice = voice
        self.every = every_n_reps
        self.latest_cue = ""
        self.latest_score = 0.0
        self.latest_latency = 0.0
        self.ready = False
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._last_rep = 0
        self._smplx = None

        try:
            from reasoning.rag_orchestrator import SRRAGOrchestrator
            print(f"{CYAN}Loading SR-RAG (FAISS index + Groq)...{RESET}")
            self._rag = SRRAGOrchestrator()
            self.ready = True
            print(f"{GREEN}SR-RAG ready — "
                  f"{self._rag.vectorstore.index.ntotal} guideline vectors{RESET}")
        except Exception as exc:
            print(f"{RED}SR-RAG unavailable: {exc}{RESET}")
            print(f"{YELLOW}Running with local cues only.{RESET}")
            self._rag = None
            return

        if use_smplx:
            try:
                from perception.smplx_spotcheck import SMPLXSpotChecker
                self._smplx = SMPLXSpotChecker(
                    MOCK_MODE=False, model_folder="models", strict=True,
                )
                print(f"{GREEN}SMPL-X ready "
                      f"(provenance={self._smplx.provenance.value}){RESET}")
            except Exception as exc:
                print(f"{YELLOW}SMPL-X unavailable ({exc}); skipping.{RESET}")

        threading.Thread(target=self._worker, daemon=True).start()

    def maybe_submit(self, rep_count: int, telemetry: dict, frame) -> None:
        if not self.ready or rep_count <= 0:
            return
        due = (rep_count == 1
               or telemetry.get("neuromuscular_fatigue")
               or rep_count - self._last_rep >= self.every)
        if not due:
            return
        self._last_rep = rep_count
        try:
            self._q.put_nowait((rep_count, dict(telemetry),
                                frame.copy() if self._smplx else None))
        except queue.Full:
            pass          # still thinking about the previous rep

    def _worker(self) -> None:
        while True:
            rep, telemetry, frame = self._q.get()
            smplx_payload = None
            if self._smplx is not None and frame is not None:
                try:
                    smplx_payload = self._smplx.process_frame(frame)
                except Exception:
                    pass
            print(f"\n{BOLD}{CYAN}{'='*66}{RESET}")
            print(f"{BOLD}{CYAN}  SR-RAG  |  rep {rep}{RESET}")
            print(f"{BOLD}{CYAN}{'='*66}{RESET}")
            try:
                res = self._rag.run(telemetry, smplx_payload)
                cue = res.get("final_coaching", "")
                self.latest_cue = cue
                self.latest_score = float(res.get("form_score", 0.0) or 0.0)
                self.latest_latency = float(res.get("latency_ms", 0.0) or 0.0)
                print(f"{BOLD}  -> verdict={res.get('judge_verdict')} "
                      f"form={self.latest_score:.2f} "
                      f"{self.latest_latency:.0f}ms "
                      f"calls={res.get('llm_calls')}{RESET}")
                if cue:
                    self.voice.say(cue)
            except Exception as exc:
                print(f"{RED}  SR-RAG failed: {exc}{RESET}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Drawing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#: Telemetry angle key -> MediaPipe landmark index of the vertex joint.
JOINT_LANDMARK = {
    "left_elbow": 13, "right_elbow": 14,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
}


def _banner(img, text, colour, y=0, height=52):
    import cv2
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y), (w, y + height), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, text, (18, y + int(height * 0.66)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, colour, 2, cv2.LINE_AA)


def _highlight_joints(img, landmarks, joint_keys):
    """Ring the offending joints in red so the fault is locatable."""
    import cv2
    h, w = img.shape[:2]
    for key in joint_keys:
        idx = JOINT_LANDMARK.get(key)
        if idx is None or idx >= len(landmarks):
            continue
        lm = landmarks[idx]
        if lm.x is None or lm.y is None:
            continue
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(img, (cx, cy), 26, C_BAD, 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 34, C_BAD, 1, cv2.LINE_AA)
        cv2.putText(img, key.split("_")[-1].upper(), (cx + 40, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_BAD, 2, cv2.LINE_AA)


def _rom_bar(img, angle, contracted, extended, inverted, phase):
    """Range-of-motion bar: where you are between the two thresholds.

    Without this a lifter with a short range just sees the counter refuse
    to move, with no indication why. With it, the gap is visible.
    """
    import cv2
    h, w = img.shape[:2]
    x0, x1 = 18, w - 18
    y = h - 46

    lo, hi = min(contracted, extended), max(contracted, extended)
    frac = (angle - lo) / (hi - lo) if hi > lo else 0.0
    frac = max(0.0, min(1.0, frac))

    cv2.rectangle(img, (x0, y), (x1, y + 22), (48, 48, 48), -1)
    target_ok = (phase == "CONTRACTED")
    fill = int(x0 + frac * (x1 - x0))
    cv2.rectangle(img, (x0, y), (fill, y + 22),
                  C_OK if target_ok else C_WARN, -1)
    cv2.rectangle(img, (x0, y), (x1, y + 22), C_DIM, 1)

    cv2.putText(img, f"{angle:.0f}deg", (x0 + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(img, f"contracted {contracted:.0f}  |  extended {extended:.0f}",
                (x1 - 320, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                C_DIM, 1, cv2.LINE_AA)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def main() -> None:
    ap = argparse.ArgumentParser(description="Live coaching with voice")
    ap.add_argument("--exercise", default=None,
                    help="Rep-config key. Omit to pick from a menu.")
    ap.add_argument("--width", type=int, default=640,
                    help="Capture width. Lower = faster; 640 is plenty for pose.")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--countdown", type=int, default=8)
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--llm", action="store_true",
                    help="Run the SR-RAG pipeline (Proposer/Refuter/Judge) on a "
                         "background thread and print the debate to this "
                         "terminal. Needs GROQ_API_KEY.")
    ap.add_argument("--llm-every", type=int, default=3,
                    help="Run the LLM every N reps (it takes seconds; the "
                         "local cues carry the live loop meanwhile).")
    ap.add_argument("--smplx", action="store_true",
                    help="Also run the SMPL-X volumetric pass (needs "
                         "models/smplx/SMPLX_NEUTRAL.npz).")
    ap.add_argument("--mirror", action="store_true", default=True,
                    help="Flip horizontally (default: on, acts like a mirror)")
    args = ap.parse_args()

    import cv2
    from perception.coaching_cues import (
        form_faults, instant_cue, range_of_motion_hint, setup_guidance,
    )
    from perception.rep_counter import resolve_rep_config
    from vision_engine import PoseTracker

    if args.exercise:
        display, rep_key = args.exercise, args.exercise
    else:
        display, rep_key = choose_exercise()
    _, cfg = resolve_rep_config(rep_key)
    contracted, extended = cfg["contracted"], cfg["extended"]
    inverted = cfg.get("inverted", False)
    required = cfg["primary_angles"]

    print(f"\n{BOLD}{CYAN}Neuro-Fit live coach{RESET}")
    print(f"  exercise : {display} -> '{rep_key}'")
    print(f"  tracking : {required}")
    print(f"  rep when : contracted <= {contracted}  ->  extended >= {extended}\n")

    voice = Voice(enabled=not args.no_voice)

    cap = cv2.VideoCapture(args.camera)
    # Smaller frames are the single biggest speed lever: BlazePose
    # downsamples internally anyway, so capturing at 1080p just costs
    # copy and colour-convert time for no accuracy gain.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always process the newest frame
    if not cap.isOpened():
        print(f"{RED}Cannot open camera. Grant camera access to your terminal "
              f"in System Settings > Privacy & Security > Camera.{RESET}")
        sys.exit(1)

    tracker = PoseTracker()
    tracker.reset()

    brain = None
    if args.llm:
        brain = CoachBrain(voice, args.llm_every, args.smplx)

    armed = False
    t0 = time.monotonic()
    t_armed = 0.0
    last_rep = 0
    last_spoken_guidance = ""
    last_guidance_at = 0.0
    spoken_countdown = set()
    fps, fps_t0, fps_n = 0.0, time.monotonic(), 0

    voice.say(f"Get ready for {display.lower()}. "
              f"Stand back so I can see you.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print(f"{RED}Camera read failed.{RESET}")
                break

            now = time.monotonic()
            fps_n += 1
            if now - fps_t0 >= 0.5:
                fps = fps_n / (now - fps_t0)
                fps_t0, fps_n = now, 0

            annotated, telemetry = tracker.process_frame(
                frame, tracking_active=armed, locked_exercise=rep_key,
            )

            # ── countdown ────────────────────────────────────────────
            if not armed:
                left = args.countdown - int(now - t0)
                if left <= 0:
                    armed = True
                    t_armed = now
                    tracker.reset()
                    last_rep = 0
                    voice.say("Go.")
                    print(f"{GREEN}{BOLD}>>> GO{RESET}")
                else:
                    if left <= 3 and left not in spoken_countdown:
                        spoken_countdown.add(left)
                        voice.say(str(left))
                    hint = setup_guidance(telemetry, required)
                    _banner(annotated, f"STARTING IN {left}", C_WARN)
                    if hint:
                        _banner(annotated, hint, C_BAD, y=54, height=44)
                        if hint != last_spoken_guidance and now - last_guidance_at > 3:
                            voice.say(hint)
                            last_spoken_guidance = hint
                            last_guidance_at = now
                    cv2.imshow("Neuro-Fit live coach", annotated)
                    cv2.waitKey(1)
                    continue

            if now - t_armed >= args.duration:
                print(f"{GREEN}>>> Set complete{RESET}")
                break

            # ── framing check ────────────────────────────────────────
            hint = setup_guidance(telemetry, required)
            if hint:
                _banner(annotated, hint, C_BAD)
                if hint != last_spoken_guidance and now - last_guidance_at > 4:
                    voice.say(hint)
                    last_spoken_guidance = hint
                    last_guidance_at = now
                cv2.imshow("Neuro-Fit live coach", annotated)
                cv2.waitKey(1)
                continue

            state = tracker.rep_state
            reps, phase = state.rep_count, state.phase.name
            angles = telemetry["angles_deg"]
            raw = [angles.get(k, 180.0) for k in required]
            driving = max(raw) if inverted else min(raw)

            # ── new rep -> speak the cue ─────────────────────────────
            if reps > last_rep:
                last_rep = reps
                cue = instant_cue(reps, telemetry)
                # Local cue speaks immediately; the LLM (if enabled)
                # answers later on its own thread and speaks then.
                voice.say(cue)
                print(f"  {BOLD}rep {reps}{RESET}  {cue}")
                if brain is not None:
                    brain.maybe_submit(reps, telemetry, frame)

            # ── what to fix, right now ───────────────────────────────
            faults = form_faults(telemetry)
            rom = range_of_motion_hint(driving, phase, contracted, extended, inverted)

            secs_left = max(0, args.duration - int(now - t_armed))
            _banner(annotated,
                    f"REPS {reps}    {phase}    {secs_left}s left    "
                    f"{fps:.0f} fps", C_OK)

            active = faults[0] if faults else rom
            if active is not None:
                detail = active.advice
                if active.target:
                    detail += f"   [{active.measured} -> {active.target}]"
                _banner(annotated, f"{active.title}: {detail}",
                        C_BAD if faults else C_WARN, y=54, height=46)
                _highlight_joints(annotated, tracker._last_norm_landmarks or [],
                                  active.joints)

            if brain is not None and brain.latest_cue:
                _banner(annotated,
                        f"AI: {brain.latest_cue[:78]}", C_WARN,
                        y=annotated.shape[0] - 116, height=42)

            _rom_bar(annotated, driving, contracted, extended, inverted, phase)

            cv2.imshow("Neuro-Fit live coach", annotated)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print(f"\n{YELLOW}stopped{RESET}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    reps = tracker.rep_state.rep_count
    print(f"\n{BOLD}Set summary{RESET}")
    print(f"  reps counted : {reps}")
    if tracker.rep_state.rep_durations:
        durs = list(tracker.rep_state.rep_durations)
        print(f"  mean rep time: {sum(durs)/len(durs):.2f}s")
    if tracker.rep_state.baseline_avg_duration:
        print(f"  baseline     : {tracker.rep_state.baseline_avg_duration:.2f}s")
    voice.say(f"Set complete. {reps} reps.")
    time.sleep(2.0)
    voice.stop()

    print(f"\n{YELLOW}How many reps did you ACTUALLY do?{RESET}")
    print("  Compare against the count above — that difference is the "
          "measurement this component has been missing.")
    print(f"\n  Another set:  {BOLD}.venv/bin/python scripts/live_coach.py{RESET}")


if __name__ == "__main__":
    main()
