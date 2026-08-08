"""
biomech.py — Single source of truth for every biomechanical threshold.
=======================================================================

Why this module exists
──────────────────────
Before this refactor the fatigue threshold existed in **three** places
with **three different values**:

    README.md                 →  1.3 x average rep time
    vision_engine.py          →  1.5 x baseline rep time
    rag_orchestrator.py       →  "rep velocity > 30 % slower than baseline"
                                 (inside the retrieved guideline text)

The LLM was therefore being told a rule that the detector did not
implement.  Every tunable constant now lives here, and the guideline
text handed to the retrieval corpus is *generated* from the same
constant, so the detector and the knowledge base cannot drift apart.

Duration ratio ↔ velocity loss
──────────────────────────────
Velocity-Based Training (VBT) literature is written in terms of *mean
concentric velocity loss*, but this system measures *rep duration* from
joint-angle phase transitions.  Over a fixed range of motion the two are
reciprocal:

        v ∝ ROM / t        ⇒        v_now / v_base = t_base / t_now

So a duration ratio ``r`` corresponds to a velocity loss of:

        velocity_loss = 1 − 1/r

    r = 1.20  →  16.7 % velocity loss
    r = 1.30  →  23.1 % velocity loss
    r = 1.50  →  33.3 % velocity loss   ← default
    r = 1.67  →  40.0 % velocity loss

Pareja-Blanco et al. (2017, *Scand J Med Sci Sports*) report that a
20 % velocity-loss cut-off preserves neuromuscular performance while a
40 % cut-off maximises hypertrophic stimulus at the cost of greater
fatigue.  The default ``FATIGUE_DURATION_RATIO = 1.5`` (33.3 % velocity
loss) sits deliberately between those two anchors: conservative enough
to fire before form breakdown, permissive enough not to abort every set.

IMPORTANT — this mapping assumes range of motion is held constant.  It
is a *proxy* for instrumented VBT (linear position transducer), not a
substitute for it.  See ``docs/LIMITATIONS.md``.
"""

from __future__ import annotations

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fatigue detection
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#: A rep is flagged as fatigued when its duration exceeds this multiple
#: of the locked baseline.  See module docstring for the derivation.
FATIGUE_DURATION_RATIO: float = 1.5

#: Reps 1..N are never flagged; their mean duration becomes the baseline.
#: Five reps is the smallest window that gives a stable mean without
#: consuming most of a typical 8-12 rep working set.
FATIGUE_WARMUP_REPS: int = 5

#: Rolling window of rep durations retained for reporting.
REP_HISTORY_SIZE: int = 20

#: Longest plausible single repetition, in seconds. Durations above this
#: are treated as idle time rather than as slow reps.
#:
#: Discovered from a live set: the lifter pressed GO, stood with the arm
#: extended for ~20 s, then began. The state machine had already entered
#: EXTENDED and started timing, so the first rep recorded a 20 s
#: "concentric" phase. That single value dragged the locked baseline from
#: ~5 s to 9 s and pushed the fatigue threshold to 13.5 s — meaning
#: fatigue could never fire for the rest of the set. One contaminated rep
#: silently disabled the whole detector.
#:
#: 15 s is generous: a genuine grinding rep rarely exceeds ~10 s even at
#: maximal load. Reps longer than this still COUNT — they are just
#: excluded from the timing statistics, because they measure hesitation
#: rather than effort.
MAX_PLAUSIBLE_REP_S: float = 15.0


def velocity_loss_from_duration_ratio(ratio: float) -> float:
    """Convert a rep-duration ratio into an equivalent velocity loss.

    ``velocity_loss = 1 - 1/ratio``, valid for ratio >= 1.0 and constant
    range of motion.  Returns a fraction in [0, 1).

    >>> round(velocity_loss_from_duration_ratio(1.5), 3)
    0.333
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    if ratio < 1.0:
        return 0.0
    return 1.0 - (1.0 / ratio)


def duration_ratio_from_velocity_loss(loss: float) -> float:
    """Inverse of :func:`velocity_loss_from_duration_ratio`.

    Lets you specify the threshold in the units the VBT literature uses
    and convert into the units this system measures.

    >>> round(duration_ratio_from_velocity_loss(0.40), 3)
    1.667
    """
    if not 0.0 <= loss < 1.0:
        raise ValueError(f"velocity loss must be in [0, 1), got {loss}")
    return 1.0 / (1.0 - loss)


#: Equivalent velocity loss of the configured threshold, as a percentage.
#: Derived — never hardcode this number anywhere else.
FATIGUE_VELOCITY_LOSS_PCT: float = round(
    velocity_loss_from_duration_ratio(FATIGUE_DURATION_RATIO) * 100.0, 1
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Postural / symmetry thresholds
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#: Bilateral joint-angle difference (degrees) above which the local cue
#: generator reports asymmetry.  Chosen to exceed the reported MediaPipe
#: world-landmark angular error so noise alone does not trigger a cue.
SYMMETRY_THRESHOLD_DEG: float = 15.0

#: Minimum eccentric:concentric duration ratio before a "control the
#: descent" cue fires.  NASM prescribes a >= 2 s eccentric phase; this
#: ratio-based form is scale-free with respect to lifter tempo.
ECCENTRIC_RATIO_MIN: float = 0.8

#: Mean inter-segment spinal deviation (degrees) mapped to a score of 0.0.
MAX_SPINAL_DEVIATION_DEG: float = 30.0

#: Spinal alignment score tiers (from the SMPL-X / kinematic estimator).
SPINE_SCORE_SEVERE: float = 0.70
SPINE_SCORE_MILD: float = 0.85

#: Shoulder-height difference (metres) mapped to a symmetry score of 0.0.
SHOULDER_SYMMETRY_ZERO_AT_M: float = 0.10


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Risk classification bands (used by the SR-RAG router)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RISK_CRITICAL_SPINE: float = 0.50
RISK_HIGH_SPINE: float = 0.70
RISK_HIGH_SHOULDER: float = 0.70
RISK_MODERATE_SPINE: float = 0.85
RISK_MODERATE_SHOULDER: float = 0.85


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Generated guideline text — keeps the RAG corpus in sync with the code
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def fatigue_guideline_text() -> str:
    """Render the fatigue guideline using the *live* constant.

    This string is injected into the retrieval corpus.  Generating it
    means the Refuter can never be grounded in a threshold that differs
    from the one the detector actually applies.
    """
    return (
        f"ACSM: Clients exhibiting neuromuscular fatigue (rep duration "
        f"exceeding {FATIGUE_DURATION_RATIO:.2f}x the individual's warmup "
        f"baseline, equivalent to approximately "
        f"{FATIGUE_VELOCITY_LOSS_PCT:.0f}% mean-concentric-velocity loss) "
        f"should terminate the set to prevent compensatory movement "
        f"patterns that increase injury risk. The baseline is established "
        f"over the first {FATIGUE_WARMUP_REPS} repetitions of the set."
    )


def spinal_guideline_text() -> str:
    """Render the spinal-alignment guideline using the live thresholds."""
    return (
        f"NASM: Hip hinge movements require posterior chain activation. "
        f"If the spinal alignment score drops below "
        f"{SPINE_SCORE_SEVERE:.2f}, stop the set and cue the client to "
        f"rehearse the hip hinge pattern with a dowel before adding load. "
        f"Scores between {SPINE_SCORE_SEVERE:.2f} and "
        f"{SPINE_SCORE_MILD:.2f} indicate mild spinal flexion warranting a "
        f"bracing cue rather than set termination."
    )


def all_generated_guidelines() -> list[str]:
    """Every guideline whose text is derived from a runtime constant."""
    return [fatigue_guideline_text(), spinal_guideline_text()]
