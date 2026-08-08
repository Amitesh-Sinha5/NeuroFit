"""Tests for the local (non-LLM) coaching cue generator."""

from __future__ import annotations

from perception.coaching_cues import (
    form_faults, instant_cue, range_of_motion_hint, setup_guidance,
)
from utils.biomech import SYMMETRY_THRESHOLD_DEG


def tele(**kw):
    base = {"angles_deg": {}, "concentric_sec": 1.0, "eccentric_sec": 1.5,
            "neuromuscular_fatigue": False}
    base.update(kw)
    return base


def test_clean_telemetry_yields_no_faults():
    assert form_faults(tele(angles_deg={"left_elbow": 90, "right_elbow": 92})) == []


def test_fatigue_outranks_every_other_fault():
    """Continuing past fatigue is what causes compensation — it must win."""
    f = form_faults(tele(neuromuscular_fatigue=True,
                         angles_deg={"left_elbow": 40, "right_elbow": 120}))
    assert f[0].title == "FATIGUE"


def test_asymmetry_identifies_the_lagging_side():
    gap = SYMMETRY_THRESHOLD_DEG + 20
    f = form_faults(tele(angles_deg={"left_elbow": 60 + gap, "right_elbow": 60}))
    assert f and "LEFT" in f[0].title
    assert f[0].joints == ["left_elbow"]


def test_asymmetry_below_threshold_is_ignored():
    gap = SYMMETRY_THRESHOLD_DEG - 1
    assert form_faults(tele(angles_deg={"left_elbow": 60 + gap,
                                        "right_elbow": 60})) == []


def test_fast_eccentric_is_flagged():
    f = form_faults(tele(concentric_sec=2.0, eccentric_sec=0.5))
    assert any(x.title == "TEMPO" for x in f)


def test_faults_carry_joints_to_highlight():
    """The overlay needs to point AT something, not just print text."""
    f = form_faults(tele(angles_deg={"left_knee": 150, "right_knee": 100}))
    assert f and f[0].joints and all("_" in j for j in f[0].joints)


def test_instant_cue_mentions_rep_number():
    assert "Rep 7" in instant_cue(7, tele())


def test_instant_cue_prioritises_fatigue():
    assert "rest" in instant_cue(9, tele(neuromuscular_fatigue=True)).lower()


def test_rom_hint_when_short_of_contraction():
    h = range_of_motion_hint(120.0, "EXTENDED", contracted=85.0, extended=110.0)
    assert h is not None and h.title == "RANGE"


def test_rom_hint_absent_once_target_reached():
    assert range_of_motion_hint(70.0, "EXTENDED", 85.0, 110.0) is None


def test_rom_hint_handles_inverted_exercises():
    """Lateral raise peaks at a LARGER angle — direction must flip."""
    h = range_of_motion_hint(30.0, "EXTENDED", contracted=50.0,
                             extended=38.0, inverted=True)
    assert h is not None and h.direction == "up"


def test_setup_guidance_reports_missing_joints():
    g = setup_guidance(tele(angles_deg={"left_elbow": 90}),
                       ["left_elbow", "right_elbow"])
    assert "elbow" in g.lower() and "step back" in g.lower()


def test_setup_guidance_silent_when_framing_is_good():
    assert setup_guidance(tele(angles_deg={"left_elbow": 90, "right_elbow": 91}),
                          ["left_elbow", "right_elbow"]) == ""


def test_setup_guidance_handles_no_person():
    assert "cannot see" in setup_guidance(None, ["left_elbow"]).lower()
