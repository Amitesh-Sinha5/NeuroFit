"""
rep_counter.py — Pure, dependency-free repetition counting and fatigue detection.
=================================================================================

Extracted out of ``vision_engine.PoseTracker`` so that the repetition
state machine and the fatigue estimator can be unit-tested without
importing MediaPipe, OpenCV, or PyTorch.  ``vision_engine`` now imports
from here; behaviour is unchanged.

The two testability affordances that matter:

  * **Clock injection** — ``RepCounter(clock=fake_clock)`` lets tests
    drive rep timing deterministically instead of sleeping.
  * **Event return** — ``update()`` returns a ``RepEvent`` on the frame a
    rep completes and ``None`` otherwise, so callers no longer have to
    diff the state object to notice a rep.

Only ``numpy`` is imported, and only for ``mean``.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from utils.biomech import (
    FATIGUE_DURATION_RATIO,
    FATIGUE_WARMUP_REPS,
    MAX_PLAUSIBLE_REP_S,
    REP_HISTORY_SIZE,
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Per-exercise angle thresholds
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# ``primary_angles``  which JOINT_TRIPLETS keys drive the phase detector
# ``contracted``      angle <= this  → joint contracted (peak effort)
# ``extended``        angle >= this  → joint fully extended
# ``inverted``        for abduction movements where the tracked angle
#                     *increases* toward peak effort (lateral/front
#                     raise), the two comparisons flip.
#
# A full rep is EXTENDED → CONTRACTED → EXTENDED.
#
# PROVENANCE: these thresholds were tuned by hand on pilot footage, not
# derived from a validated protocol, and their accuracy has NOT been
# measured.  ``scripts/validate_rep_counter.py`` scores them against
# hand-counted ground truth once you have annotated clips; until that is
# run, treat every number derived from these thresholds as unvalidated.

EXERCISE_REP_CONFIG: dict[str, dict] = {
    "bicep_curl":     {"primary_angles": ["left_elbow", "right_elbow"],       "contracted": 85.0,  "extended": 110.0},
    "squat":          {"primary_angles": ["left_knee", "right_knee"],         "contracted": 120.0, "extended": 145.0},
    "pushup":         {"primary_angles": ["left_elbow", "right_elbow"],       "contracted": 110.0, "extended": 145.0},
    "deadlift":       {"primary_angles": ["left_hip", "right_hip"],           "contracted": 125.0, "extended": 150.0},
    "shoulder_press": {"primary_angles": ["left_elbow", "right_elbow"],       "contracted": 110.0, "extended": 145.0},
    "lunge":          {"primary_angles": ["left_knee", "right_knee"],         "contracted": 120.0, "extended": 148.0},
    "lateral_raise":  {"primary_angles": ["left_shoulder", "right_shoulder"], "contracted": 50.0,  "extended": 38.0, "inverted": True},
    "front_raise":    {"primary_angles": ["left_shoulder", "right_shoulder"], "contracted": 50.0,  "extended": 38.0, "inverted": True},
    "tricep_dip":     {"primary_angles": ["left_elbow", "right_elbow"],       "contracted": 105.0, "extended": 140.0},
    "bent_over_row":  {"primary_angles": ["left_elbow", "right_elbow"],       "contracted": 95.0,  "extended": 130.0},
    "leg_press":      {"primary_angles": ["left_knee", "right_knee"],         "contracted": 115.0, "extended": 148.0},
    "russian_twist":  {"primary_angles": ["left_hip", "right_hip"],           "contracted": 75.0,  "extended": 88.0},
}

DEFAULT_REP_CONFIG: dict = {
    "primary_angles": ["left_elbow", "right_elbow"],
    "contracted": 90.0,
    "extended": 125.0,
}

#: Classifier emits dataset folder names; the rep configs use short keys.
CLASSIFIER_LABEL_TO_REP_KEY: dict[str, str] = {
    "barbell biceps curl": "bicep_curl",
    "hammer curl": "bicep_curl",
    "bench press": "pushup",
    "decline bench press": "pushup",
    "incline bench press": "pushup",
    "chest fly machine": "pushup",
    "push-up": "pushup",
    "deadlift": "deadlift",
    "romanian deadlift": "deadlift",
    "squat": "squat",
    "hip thrust": "deadlift",
    "lateral raise": "lateral_raise",
    "shoulder press": "shoulder_press",
    "lat pulldown": "bent_over_row",
    "t bar row": "bent_over_row",
    "pull Up": "bent_over_row",
    "tricep dips": "tricep_dip",
    "tricep Pushdown": "tricep_dip",
    "leg extension": "leg_press",
    "leg raises": "russian_twist",
    "russian twist": "russian_twist",
    "plank": "pushup",
}


def resolve_rep_config(exercise: str) -> tuple[str, dict]:
    """Map a classifier label (or short key) to its rep config.

    Returns ``(rep_key, config)``.  Unknown exercises fall back to
    ``DEFAULT_REP_CONFIG`` under their own name, so the state machine
    still counts something rather than crashing.
    """
    rep_key = CLASSIFIER_LABEL_TO_REP_KEY.get(exercise, exercise)
    return rep_key, EXERCISE_REP_CONFIG.get(rep_key, DEFAULT_REP_CONFIG)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# State
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class Phase(Enum):
    UNKNOWN = auto()
    EXTENDED = auto()
    CONTRACTED = auto()


@dataclass
class RepState:
    phase: Phase = Phase.UNKNOWN
    rep_count: int = 0
    phase_start_time: float = 0.0
    concentric_duration: float = 0.0
    eccentric_duration: float = 0.0
    current_rep_duration: float = 0.0
    rep_durations: deque = field(
        default_factory=lambda: deque(maxlen=REP_HISTORY_SIZE)
    )
    neuromuscular_fatigue: bool = False
    detected_exercise: str = "unknown"
    exercise_confidence: float = 0.0
    baseline_avg_duration: float = 0.0


@dataclass
class RepEvent:
    """Emitted on the frame a repetition completes."""

    rep_number: int
    exercise: str
    rep_key: str
    concentric_sec: float
    eccentric_sec: float
    total_sec: float
    is_warmup: bool
    neuromuscular_fatigue: bool
    #: False when the duration was implausibly long (idle time, not
    #: effort) and was therefore excluded from timing statistics.
    timing_counted: bool
    baseline_avg_sec: float
    driving_angle: float


def _mean(values) -> float:
    seq = list(values)
    return sum(seq) / len(seq) if seq else 0.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Counter
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class RepCounter:
    """Two-phase angle-threshold repetition counter with fatigue flagging.

    Parameters
    ----------
    clock:
        Callable returning monotonically increasing seconds.  Injectable
        so tests can advance time deterministically.
    fatigue_ratio, warmup_reps:
        Overrides for the thresholds in :mod:`utils.biomech`.  Exposed so
        the evaluation harness can sweep them without editing source.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        fatigue_ratio: float = FATIGUE_DURATION_RATIO,
        warmup_reps: int = FATIGUE_WARMUP_REPS,
        max_plausible_rep_s: float = MAX_PLAUSIBLE_REP_S,
    ) -> None:
        self._clock = clock
        self.fatigue_ratio = fatigue_ratio
        self.warmup_reps = warmup_reps
        self.max_plausible_rep_s = max_plausible_rep_s
        self.state = RepState()
        self._active_rep_key: str = ""

    # -- public API --------------------------------------------------------

    def reset(self) -> None:
        self.state = RepState()
        self._active_rep_key = ""

    def driving_angle(self, angles: dict[str, float], config: dict) -> float:
        """Reduce the primary joint angles to the single value that drives
        the state machine.

        Uses ``min()`` (or ``max()`` when inverted) rather than the mean:
        averaging lets one poorly-tracked limb drag the value into the
        dead-zone between thresholds, where the machine stalls and stops
        counting entirely.
        """
        raw = [angles.get(k, 180.0) for k in config["primary_angles"]]
        return float(max(raw)) if config.get("inverted", False) else float(min(raw))

    def update(
        self,
        angles: dict[str, float],
        exercise: str,
        now: Optional[float] = None,
    ) -> Optional[RepEvent]:
        """Advance the state machine by one frame.

        Returns a :class:`RepEvent` on the frame a rep completes,
        otherwise ``None``.
        """
        now = self._clock() if now is None else now
        rep_key, config = resolve_rep_config(exercise)
        inverted = config.get("inverted", False)
        angle = self.driving_angle(angles, config)

        is_extended = (
            angle <= config["extended"] if inverted else angle >= config["extended"]
        )
        is_contracted = (
            angle >= config["contracted"] if inverted else angle <= config["contracted"]
        )

        st = self.state

        # Switching exercise mid-set invalidates the phase, but NOT the
        # rep count or the fatigue baseline.
        if rep_key != self._active_rep_key:
            self._active_rep_key = rep_key
            st.phase = Phase.UNKNOWN

        if st.phase is Phase.UNKNOWN:
            if is_extended:
                st.phase = Phase.EXTENDED
            elif is_contracted:
                st.phase = Phase.CONTRACTED
            st.phase_start_time = now
            return None

        if st.phase is Phase.EXTENDED and is_contracted:
            st.concentric_duration = now - st.phase_start_time
            st.phase = Phase.CONTRACTED
            st.phase_start_time = now
            return None

        if st.phase is Phase.CONTRACTED and is_extended:
            st.eccentric_duration = now - st.phase_start_time
            st.phase = Phase.EXTENDED
            st.phase_start_time = now
            st.current_rep_duration = (
                st.concentric_duration + st.eccentric_duration
            )
            st.rep_count += 1

            # A rep longer than any real repetition is idle time — the
            # lifter paused, adjusted grip, or had not started yet. Count
            # the rep, but keep the duration out of the statistics: one
            # such value locks a baseline that fatigue can never exceed.
            timing_counted = st.current_rep_duration <= self.max_plausible_rep_s
            if timing_counted:
                st.rep_durations.append(st.current_rep_duration)
            self._evaluate_fatigue()
            return RepEvent(
                rep_number=st.rep_count,
                exercise=exercise,
                rep_key=rep_key,
                concentric_sec=round(st.concentric_duration, 3),
                eccentric_sec=round(st.eccentric_duration, 3),
                total_sec=round(st.current_rep_duration, 3),
                is_warmup=st.rep_count <= self.warmup_reps,
                neuromuscular_fatigue=st.neuromuscular_fatigue,
                timing_counted=timing_counted,
                baseline_avg_sec=round(st.baseline_avg_duration, 3),
                driving_angle=round(angle, 1),
            )

        return None

    # -- fatigue -----------------------------------------------------------

    def _evaluate_fatigue(self) -> None:
        """Flag a rep as fatigued when it exceeds the baseline ratio.

        Reps 1..``warmup_reps`` are never flagged; their mean duration is
        locked as the baseline on the final warmup rep.  Locking a fixed
        baseline (rather than comparing against a rolling mean) is
        deliberate: a rolling mean drifts upward as the lifter slows, so
        fatigue would mask itself and the flag would never fire.
        """
        st = self.state

        # Count TIMED reps, not total reps: if rep 1 was excluded as idle
        # the baseline must wait for another valid rep rather than lock
        # on a short sample.
        n_timed = len(st.rep_durations)
        if n_timed < self.warmup_reps:
            st.neuromuscular_fatigue = False
            return
        if st.baseline_avg_duration <= 0:
            st.baseline_avg_duration = _mean(
                list(st.rep_durations)[: self.warmup_reps]
            )
            st.neuromuscular_fatigue = False
            return

        if st.baseline_avg_duration <= 0:
            st.neuromuscular_fatigue = False
            return

        st.neuromuscular_fatigue = (
            st.current_rep_duration > self.fatigue_ratio * st.baseline_avg_duration
        )

    # -- telemetry ---------------------------------------------------------

    def telemetry(self, angles: dict[str, float]) -> dict:
        """JSON-serialisable snapshot of the current state."""
        st = self.state
        return {
            "exercise": st.detected_exercise,
            "exercise_confidence": round(st.exercise_confidence, 3),
            "phase": st.phase.name,
            "rep_count": st.rep_count,
            "angles_deg": angles,
            "concentric_sec": round(st.concentric_duration, 3),
            "eccentric_sec": round(st.eccentric_duration, 3),
            "current_rep_sec": round(st.current_rep_duration, 3),
            "avg_rep_sec": round(_mean(st.rep_durations), 3),
            "baseline_avg_sec": round(st.baseline_avg_duration, 3),
            "fatigue_threshold_sec": (
                round(self.fatigue_ratio * st.baseline_avg_duration, 3)
                if st.baseline_avg_duration > 0
                else 0.0
            ),
            "neuromuscular_fatigue": st.neuromuscular_fatigue,
        }
