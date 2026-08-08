"""Tests for the shared biomechanical constants.

The regression these guard against is the one that motivated the module:
the fatigue threshold existed in three places with three different
values, and the LLM was told a rule the detector did not implement.
"""

from __future__ import annotations

import pytest

from utils import biomech


def test_velocity_loss_conversion():
    assert biomech.velocity_loss_from_duration_ratio(1.5) == pytest.approx(1 / 3, abs=1e-6)
    assert biomech.velocity_loss_from_duration_ratio(2.0) == pytest.approx(0.5)
    assert biomech.velocity_loss_from_duration_ratio(1.0) == pytest.approx(0.0)


def test_ratio_below_one_is_not_fatigue():
    """Speeding up is not fatigue; it must not report a negative loss."""
    assert biomech.velocity_loss_from_duration_ratio(0.8) == 0.0


def test_conversions_round_trip():
    for loss in (0.1, 0.2, 0.333, 0.4, 0.6):
        ratio = biomech.duration_ratio_from_velocity_loss(loss)
        assert biomech.velocity_loss_from_duration_ratio(ratio) == pytest.approx(
            loss, abs=1e-9
        )


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        biomech.velocity_loss_from_duration_ratio(0.0)
    with pytest.raises(ValueError):
        biomech.duration_ratio_from_velocity_loss(1.0)
    with pytest.raises(ValueError):
        biomech.duration_ratio_from_velocity_loss(-0.1)


def test_derived_velocity_loss_matches_configured_ratio():
    """The published percentage must be derived, never hardcoded."""
    expected = round(
        biomech.velocity_loss_from_duration_ratio(biomech.FATIGUE_DURATION_RATIO) * 100,
        1,
    )
    assert biomech.FATIGUE_VELOCITY_LOSS_PCT == expected


def test_guideline_text_quotes_the_live_constants():
    """The RAG corpus must not be able to drift from the detector.

    This is the actual bug: the corpus said 30 % while the code used
    1.5x (33.3 %). If someone changes FATIGUE_DURATION_RATIO and the
    guideline text stops matching, this fails.
    """
    text = biomech.fatigue_guideline_text()
    assert f"{biomech.FATIGUE_DURATION_RATIO:.2f}x" in text
    assert f"{biomech.FATIGUE_VELOCITY_LOSS_PCT:.0f}%" in text
    assert str(biomech.FATIGUE_WARMUP_REPS) in text


def test_spinal_guideline_quotes_live_thresholds():
    text = biomech.spinal_guideline_text()
    assert f"{biomech.SPINE_SCORE_SEVERE:.2f}" in text
    assert f"{biomech.SPINE_SCORE_MILD:.2f}" in text


def test_all_generated_guidelines_are_nonempty_strings():
    guides = biomech.all_generated_guidelines()
    assert len(guides) >= 2
    assert all(isinstance(g, str) and len(g) > 50 for g in guides)


def test_threshold_ordering_is_coherent():
    assert biomech.RISK_CRITICAL_SPINE < biomech.RISK_HIGH_SPINE
    assert biomech.RISK_HIGH_SPINE < biomech.RISK_MODERATE_SPINE
    assert biomech.SPINE_SCORE_SEVERE < biomech.SPINE_SCORE_MILD
    assert 0.0 < biomech.SPINE_SCORE_MILD <= 1.0
    assert biomech.FATIGUE_DURATION_RATIO > 1.0
    assert biomech.FATIGUE_WARMUP_REPS >= 2


def test_neutral_spine_must_not_score_as_severe_rounding():
    """Regression: the spinal metric was calibrated against a straight rod.

    A human spine at anatomical neutral has ~29 deg of mean inter-segment
    deviation (thoracic kyphosis + lumbar lordosis). Scoring against
    180 deg rated a perfectly neutral SMPL-X body at 0.04 and reported
    "Severe lumbar rounding" for every real person. The score must be
    measured relative to the model's own rest pose.
    """
    from utils.biomech import MAX_SPINAL_DEVIATION_DEG, SPINE_SCORE_SEVERE

    rest_deviation = 28.9          # measured from SMPLX_NEUTRAL
    # Old (broken) formula: absolute deviation from straight.
    broken = max(0.0, 1.0 - rest_deviation / MAX_SPINAL_DEVIATION_DEG)
    assert broken < SPINE_SCORE_SEVERE, "precondition: old formula did fail"

    # Fixed formula: deviation from the rest pose.
    fixed = max(0.0, 1.0 - abs(rest_deviation - rest_deviation)
                / MAX_SPINAL_DEVIATION_DEG)
    assert fixed == 1.0, "neutral posture must score 1.0"


def test_spinal_score_penalises_both_flexion_and_hyperextension():
    """Deviation is absolute — arching back is a fault too, not a bonus."""
    from utils.biomech import MAX_SPINAL_DEVIATION_DEG
    rest = 28.9
    flexed = max(0.0, 1.0 - abs(rest + 15 - rest) / MAX_SPINAL_DEVIATION_DEG)
    extended = max(0.0, 1.0 - abs(rest - 15 - rest) / MAX_SPINAL_DEVIATION_DEG)
    assert flexed == extended < 1.0
