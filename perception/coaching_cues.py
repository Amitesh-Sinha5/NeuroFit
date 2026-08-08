"""
coaching_cues.py — Instant, local coaching cues from telemetry alone.
=====================================================================

Pure functions over a telemetry dict: no LLM, no network, ~0 ms.  This is
the *fast* path in the two-speed design — a lifter needs feedback during
the rep, and the SR-RAG pipeline takes seconds.  The LLM layer runs every
N reps on top of this; it never blocks the live loop.

Extracted from ``app.py`` so it can be reused by the live coach and
unit-tested without importing Streamlit.

Faults are **structured, not just strings**.  A cue that says "your form
is off" is useless; the user needs to know *which joint* and *which
direction*.  :class:`Fault` therefore carries the joints to highlight,
the measured value, the target, and which way to move — everything an
overlay needs to point at the problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from utils.biomech import ECCENTRIC_RATIO_MIN, SYMMETRY_THRESHOLD_DEG

#: Rotated so a long set does not repeat one phrase.
_ENCOURAGEMENT = (
    "Good form, keep that range of motion",
    "Solid rep, core tight",
    "Nice tempo, stay controlled",
    "Great rep, keep it up",
)


@dataclass
class Fault:
    """One detected form problem, with everything needed to show it."""

    #: Short label drawn on screen, e.g. "LEFT ELBOW".
    title: str
    #: Spoken/printed correction — what to actually do.
    advice: str
    #: Telemetry angle keys to highlight on the skeleton.
    joints: List[str] = field(default_factory=list)
    #: Measured value and target, for the on-screen readout.
    measured: Optional[float] = None
    target: Optional[str] = None
    #: "up" | "down" | None — direction to move, for an arrow hint.
    direction: Optional[str] = None
    #: Higher sorts first.
    severity: int = 1


_SYMMETRY_CHECKS = (
    ("left_elbow", "right_elbow", "ELBOW", "Keep your {side} elbow closer to your body"),
    ("left_knee", "right_knee", "KNEE", "Push your {side} knee out, keep both aligned"),
    ("left_shoulder", "right_shoulder", "SHOULDER", "Level your shoulders"),
    ("left_hip", "right_hip", "HIP", "Keep your hips square"),
)


def form_faults(telemetry: dict) -> List[Fault]:
    """Every form issue detectable from this telemetry, worst first."""
    angles = telemetry.get("angles_deg") or {}
    faults: List[Fault] = []

    if telemetry.get("neuromuscular_fatigue"):
        faults.append(Fault(
            title="FATIGUE",
            advice="Rack it and rest. Your reps have slowed past your baseline.",
            severity=10,
        ))

    for left_key, right_key, label, template in _SYMMETRY_CHECKS:
        left, right = angles.get(left_key), angles.get(right_key)
        if left is None or right is None:
            continue
        gap = abs(left - right)
        if gap > SYMMETRY_THRESHOLD_DEG:
            # The joint that stayed *more extended* is the lagging side.
            lagging_key = left_key if left > right else right_key
            side = "left" if left > right else "right"
            faults.append(Fault(
                title=f"{side.upper()} {label}",
                advice=template.format(side=side),
                joints=[lagging_key],
                measured=round(gap, 1),
                target=f"under {SYMMETRY_THRESHOLD_DEG:.0f} deg apart",
                severity=5,
            ))

    concentric = telemetry.get("concentric_sec", 0.0) or 0.0
    eccentric = telemetry.get("eccentric_sec", 0.0) or 0.0
    if concentric > 0.3 and eccentric > 0.1:
        ratio = eccentric / concentric
        if ratio < ECCENTRIC_RATIO_MIN:
            faults.append(Fault(
                title="TEMPO",
                advice="Slow down the lowering phase. Take about two seconds down.",
                measured=round(ratio, 2),
                target=f"eccentric/concentric over {ECCENTRIC_RATIO_MIN}",
                direction="down",
                severity=3,
            ))
        elif concentric > 3.0:
            faults.append(Fault(
                title="TEMPO",
                advice="Be more explosive on the way up.",
                measured=round(concentric, 2),
                target="under 3 s concentric",
                direction="up",
                severity=2,
            ))

    return sorted(faults, key=lambda f: -f.severity)


def instant_cue(rep_count: int, telemetry: dict) -> str:
    """One spoken cue for the rep that just completed.

    Fatigue short-circuits everything: continuing past neuromuscular
    fatigue is what produces compensatory movement, so it is never worth
    trading against a tempo note.
    """
    faults = form_faults(telemetry)
    if faults:
        return f"Rep {rep_count}. {faults[0].advice}"
    return f"Rep {rep_count}. {_ENCOURAGEMENT[rep_count % len(_ENCOURAGEMENT)]}."


def range_of_motion_hint(
    driving_angle: float, phase: str, contracted: float, extended: float,
    inverted: bool = False,
) -> Optional[Fault]:
    """Tell the lifter how far they are from completing the current phase.

    This is the cue that makes a threshold-based counter usable: without
    it, a lifter with a short range of motion simply sees the counter not
    move and has no idea why. With it, they are told they are 12 degrees
    short and which way to go.
    """
    if phase == "EXTENDED":
        gap = (contracted - driving_angle) if inverted else (driving_angle - contracted)
        if gap > 0:
            return Fault(
                title="RANGE",
                advice="Go deeper to complete the rep.",
                measured=round(driving_angle, 0),
                target=f"reach {contracted:.0f} deg",
                direction="up" if inverted else "down",
                severity=1,
            )
    elif phase == "CONTRACTED":
        gap = (driving_angle - extended) if inverted else (extended - driving_angle)
        if gap > 0:
            return Fault(
                title="RANGE",
                advice="Extend fully to finish the rep.",
                measured=round(driving_angle, 0),
                target=f"reach {extended:.0f} deg",
                direction="down" if inverted else "up",
                severity=1,
            )
    return None


def setup_guidance(telemetry: Optional[dict], required_joints: List[str]) -> str:
    """What the user must fix before a set can be tracked.

    Empty string when framing is fine. This is the difference between a
    system that silently fails to count and one that says "step back, I
    cannot see your elbows".
    """
    if telemetry is None:
        return "I cannot see you. Step into frame."
    angles = telemetry.get("angles_deg") or {}
    missing = [j for j in required_joints if j not in angles]
    if missing:
        joints = " and ".join(sorted({j.split("_")[-1] for j in missing}))
        return f"I cannot see your {joints}. Step back."
    return ""
