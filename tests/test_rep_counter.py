"""Tests for the repetition state machine and fatigue detector.

Time is injected rather than slept, so a 20-rep fatigue scenario runs in
microseconds and is exactly reproducible.
"""

from __future__ import annotations

import pytest

from perception.rep_counter import (
    CLASSIFIER_LABEL_TO_REP_KEY,
    DEFAULT_REP_CONFIG,
    EXERCISE_REP_CONFIG,
    Phase,
    RepCounter,
    resolve_rep_config,
)
from utils.biomech import FATIGUE_DURATION_RATIO, FATIGUE_WARMUP_REPS


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def curl(angle: float) -> dict:
    return {"left_elbow": angle, "right_elbow": angle}


def do_rep(counter, clock, *, concentric=1.0, eccentric=1.5,
           contracted=60.0, extended=170.0, angles=curl):
    """Drive one full EXTENDED -> CONTRACTED -> EXTENDED cycle."""
    counter.update(angles(extended), "bicep_curl")
    clock.advance(concentric)
    counter.update(angles(contracted), "bicep_curl")
    clock.advance(eccentric)
    return counter.update(angles(extended), "bicep_curl")


# ── config resolution ────────────────────────────────────────────────


def test_classifier_labels_map_to_real_configs():
    """Every mapped label must land on a config that exists."""
    for label, key in CLASSIFIER_LABEL_TO_REP_KEY.items():
        assert key in EXERCISE_REP_CONFIG, f"{label!r} -> missing config {key!r}"


def test_every_config_is_well_formed():
    for name, cfg in EXERCISE_REP_CONFIG.items():
        assert cfg["primary_angles"], name
        if cfg.get("inverted"):
            # Inverted movements peak at a LARGER angle.
            assert cfg["contracted"] > cfg["extended"], name
        else:
            assert cfg["contracted"] < cfg["extended"], name


def test_unknown_exercise_falls_back_to_default():
    key, cfg = resolve_rep_config("underwater basket weaving")
    assert key == "underwater basket weaving"
    assert cfg == DEFAULT_REP_CONFIG


# ── counting ─────────────────────────────────────────────────────────


def test_counts_a_single_rep():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    event = do_rep(c, clock)
    assert event is not None
    assert event.rep_number == 1
    assert c.state.rep_count == 1


def test_partial_rep_does_not_count():
    """Going down without coming back up is not a repetition."""
    clock = FakeClock()
    c = RepCounter(clock=clock)
    c.update(curl(170.0), "bicep_curl")
    clock.advance(1.0)
    assert c.update(curl(60.0), "bicep_curl") is None
    assert c.state.rep_count == 0
    assert c.state.phase is Phase.CONTRACTED


def test_dead_zone_holds_phase():
    """Angles between the thresholds must not toggle the state machine."""
    clock = FakeClock()
    c = RepCounter(clock=clock)
    c.update(curl(170.0), "bicep_curl")
    for a in (100.0, 95.0, 105.0, 99.0):
        assert c.update(curl(a), "bicep_curl") is None
    assert c.state.rep_count == 0
    assert c.state.phase is Phase.EXTENDED


def test_phase_durations_recorded():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    e = do_rep(c, clock, concentric=0.8, eccentric=2.2)
    assert e.concentric_sec == pytest.approx(0.8, abs=1e-6)
    assert e.eccentric_sec == pytest.approx(2.2, abs=1e-6)
    assert e.total_sec == pytest.approx(3.0, abs=1e-6)


def test_min_reduction_prevents_stall_on_one_bad_limb():
    """One badly-tracked limb stuck mid-range must not block counting.

    This is why the counter uses min(), not mean(): with mean() a limb
    frozen at 180 deg would hold the driving angle in the dead zone and
    the user would see the counter stop.
    """
    clock = FakeClock()
    c = RepCounter(clock=clock)
    good_extended = {"left_elbow": 170.0, "right_elbow": 180.0}
    good_contracted = {"left_elbow": 60.0, "right_elbow": 180.0}

    c.update(good_extended, "bicep_curl")
    clock.advance(1.0)
    c.update(good_contracted, "bicep_curl")
    clock.advance(1.0)
    event = c.update(good_extended, "bicep_curl")
    assert event is not None and event.rep_number == 1


def test_inverted_exercise_counts():
    """Lateral raise peaks at a LARGER shoulder angle, not a smaller one."""
    clock = FakeClock()
    c = RepCounter(clock=clock)

    def sh(a):
        return {"left_shoulder": a, "right_shoulder": a}

    c.update(sh(20.0), "lateral raise")      # extended (arms down)
    clock.advance(1.0)
    c.update(sh(80.0), "lateral raise")      # contracted (arms up)
    clock.advance(1.0)
    event = c.update(sh(20.0), "lateral raise")
    assert event is not None and event.rep_number == 1


def test_switching_exercise_resets_phase_but_keeps_count():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    do_rep(c, clock)
    assert c.state.rep_count == 1

    c.update({"left_knee": 170.0, "right_knee": 170.0}, "squat")
    assert c.state.rep_count == 1  # not lost
    assert c.state.phase is Phase.EXTENDED


def test_reset_clears_everything():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    do_rep(c, clock)
    c.reset()
    assert c.state.rep_count == 0
    assert c.state.phase is Phase.UNKNOWN
    assert not c.state.rep_durations


# ── fatigue ──────────────────────────────────────────────────────────


def test_warmup_reps_are_never_flagged():
    """Even absurdly slow warmup reps must not fire the flag."""
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for i in range(FATIGUE_WARMUP_REPS):
        e = do_rep(c, clock, concentric=5.0 * (i + 1), eccentric=5.0)
        assert not e.neuromuscular_fatigue, f"flagged during warmup rep {i+1}"


def test_baseline_locks_after_warmup():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)
    assert c.state.baseline_avg_duration == pytest.approx(2.0, abs=1e-6)


def test_fatigue_fires_past_threshold():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)   # baseline 2.0 s

    just_under = do_rep(c, clock, concentric=1.0, eccentric=1.9)  # 2.9 < 3.0
    assert not just_under.neuromuscular_fatigue

    just_over = do_rep(c, clock, concentric=1.0, eccentric=2.2)   # 3.2 > 3.0
    assert just_over.neuromuscular_fatigue


def test_baseline_is_fixed_not_rolling():
    """A rolling baseline would drift upward and mask fatigue.

    Locking the baseline at warmup is the whole reason the flag can fire
    at all during a progressively slowing set.
    """
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)
    baseline = c.state.baseline_avg_duration

    for eccentric in (2.5, 3.0, 3.5, 4.0):
        do_rep(c, clock, concentric=1.0, eccentric=eccentric)

    assert c.state.baseline_avg_duration == pytest.approx(baseline)
    assert c.state.neuromuscular_fatigue


def test_fatigue_ratio_is_configurable():
    clock = FakeClock()
    c = RepCounter(clock=clock, fatigue_ratio=1.1, warmup_reps=2)
    for _ in range(2):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)
    e = do_rep(c, clock, concentric=1.0, eccentric=1.3)  # 2.3 > 1.1*2.0
    assert e.neuromuscular_fatigue


def test_telemetry_is_json_serialisable():
    import json

    clock = FakeClock()
    c = RepCounter(clock=clock)
    do_rep(c, clock)
    t = c.telemetry(curl(90.0))
    json.dumps(t)  # must not raise
    assert t["rep_count"] == 1
    assert t["fatigue_threshold_sec"] == 0.0  # no baseline yet


def test_telemetry_threshold_matches_constant():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)
    t = c.telemetry(curl(90.0))
    assert t["fatigue_threshold_sec"] == pytest.approx(
        FATIGUE_DURATION_RATIO * 2.0, abs=1e-6
    )


# ── idle-time contamination (found in a live set) ────────────────────


def test_idle_before_first_rep_does_not_poison_the_baseline():
    """Regression from a real session.

    The lifter pressed GO, stood with the arm extended for ~20 s, then
    began curling. The state machine had already entered EXTENDED and
    started timing, so rep 1 recorded a 20 s concentric phase. That one
    value dragged the locked baseline from ~5 s to 9 s and pushed the
    fatigue threshold to 13.5 s — fatigue could never fire again.

    The implausible rep must still COUNT but must not enter the timing
    statistics.
    """
    clock = FakeClock()
    c = RepCounter(clock=clock)

    first = do_rep(c, clock, concentric=20.0, eccentric=1.5)   # idle + rep
    assert first.rep_number == 1, "the rep must still count"
    assert not first.timing_counted, "20 s must be excluded from timing"

    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=2.0, eccentric=3.0)        # 5 s each

    assert c.state.baseline_avg_duration == pytest.approx(5.0, abs=1e-6), (
        "baseline must come from the real reps, not the idle one"
    )


def test_plausible_reps_are_all_counted_in_timing():
    clock = FakeClock()
    c = RepCounter(clock=clock)
    for _ in range(FATIGUE_WARMUP_REPS):
        e = do_rep(c, clock, concentric=2.0, eccentric=2.0)
        assert e.timing_counted


def test_baseline_waits_for_enough_timed_reps():
    """An excluded rep must delay the baseline, not shrink its sample."""
    clock = FakeClock()
    c = RepCounter(clock=clock)
    do_rep(c, clock, concentric=30.0, eccentric=1.0)      # excluded
    for _ in range(FATIGUE_WARMUP_REPS - 1):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)
    assert c.state.baseline_avg_duration == 0.0, "locked too early"
    do_rep(c, clock, concentric=1.0, eccentric=1.0)       # 5th timed rep
    assert c.state.baseline_avg_duration == pytest.approx(2.0, abs=1e-6)


def test_fatigue_still_fires_after_an_excluded_rep():
    """The end-to-end property the bug destroyed."""
    clock = FakeClock()
    c = RepCounter(clock=clock)
    do_rep(c, clock, concentric=25.0, eccentric=1.0)      # idle start
    for _ in range(FATIGUE_WARMUP_REPS):
        do_rep(c, clock, concentric=1.0, eccentric=1.0)   # baseline 2.0 s
    slow = do_rep(c, clock, concentric=1.0, eccentric=2.5)  # 3.5 > 1.5*2.0
    assert slow.neuromuscular_fatigue
