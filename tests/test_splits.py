"""Tests for leak-free dataset splitting.

The property under test is the one that decides whether reported
accuracy means anything: no group may appear on both sides of a split.
"""

from __future__ import annotations

import numpy as np
import pytest

from utils.splits import assert_no_leakage, group_split, grouped_kfold


def make_dataset(n_groups=20, frames_per_group=50, n_classes=4):
    """Frames labelled by group, mimicking video clips."""
    groups, y = [], []
    for g in range(n_groups):
        groups += [f"vid{g:03d}"] * frames_per_group
        y += [g % n_classes] * frames_per_group
    return np.array(groups), np.array(y)


def test_no_group_spans_both_splits():
    groups, y = make_dataset()
    tr, va, _ = group_split(groups, y, 0.2, seed=1)
    assert not (set(groups[tr]) & set(groups[va]))


def test_assert_no_leakage_catches_a_deliberate_leak():
    groups, y = make_dataset(n_groups=4, frames_per_group=10)
    tr = np.ones(len(groups), dtype=bool)
    va = np.zeros(len(groups), dtype=bool)
    va[:5] = True   # first 5 frames in BOTH -> leak
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(groups, tr, va)


def test_splits_cover_every_sample_exactly_once():
    groups, y = make_dataset()
    tr, va, _ = group_split(groups, y, 0.2, seed=3)
    assert (tr | va).all()
    assert not (tr & va).any()


def test_validation_size_is_near_target():
    groups, y = make_dataset(n_groups=40, frames_per_group=25)
    tr, va, _ = group_split(groups, y, 0.25, seed=5)
    frac = va.sum() / len(groups)
    assert 0.12 < frac < 0.40, f"validation fraction {frac:.3f} far off target"


def test_every_class_keeps_training_data():
    """A class must never lose all of its groups to validation."""
    groups, y = make_dataset(n_groups=12, frames_per_group=10, n_classes=4)
    tr, va, _ = group_split(groups, y, 0.5, seed=9)
    assert set(np.unique(y[tr])) == set(np.unique(y))


def test_single_group_class_is_never_moved_to_validation():
    """With one group for a class, moving it would strand the class."""
    groups = np.array(["a"] * 10 + ["b"] * 10 + ["rare"] * 10)
    y = np.array([0] * 10 + [0] * 10 + [1] * 10)
    tr, va, val_groups = group_split(groups, y, 0.5, seed=0)
    assert "rare" not in val_groups
    assert 1 in set(y[tr])


def test_deterministic_for_a_given_seed():
    groups, y = make_dataset()
    a = group_split(groups, y, 0.2, seed=7)[2]
    b = group_split(groups, y, 0.2, seed=7)[2]
    assert a == b


def test_different_seeds_give_different_splits():
    groups, y = make_dataset(n_groups=30)
    a = group_split(groups, y, 0.2, seed=1)[2]
    b = group_split(groups, y, 0.2, seed=2)[2]
    assert a != b


def test_invalid_arguments_raise():
    groups, y = make_dataset(n_groups=4, frames_per_group=5)
    with pytest.raises(ValueError):
        group_split(groups, y, 0.0)
    with pytest.raises(ValueError):
        group_split(groups, y, 1.0)
    with pytest.raises(ValueError):
        group_split(groups, y[:3], 0.2)
    with pytest.raises(ValueError):
        group_split([], [], 0.2)


# ── k-fold ───────────────────────────────────────────────────────────


def test_kfold_partitions_groups_without_overlap():
    groups, _ = make_dataset(n_groups=20)
    folds = grouped_kfold(groups, 5, seed=4)
    assert len(folds) == 5
    seen = set()
    for f in folds:
        s = set(f.tolist())
        assert not (seen & s), "group appeared in two folds"
        seen |= s
    assert seen == set(np.unique(groups).tolist())


def test_kfold_rejects_impossible_configurations():
    groups, _ = make_dataset(n_groups=3, frames_per_group=5)
    with pytest.raises(ValueError):
        grouped_kfold(groups, 5)
    with pytest.raises(ValueError):
        grouped_kfold(groups, 1)


def test_random_frame_split_would_leak():
    """Demonstrates the bug this module exists to prevent.

    A random split over frames puts essentially every group on both
    sides — which is exactly why the old validation accuracy was
    meaningless.
    """
    groups, y = make_dataset(n_groups=20, frames_per_group=50)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr = np.zeros(len(y), dtype=bool)
    va = np.zeros(len(y), dtype=bool)
    tr[idx[:cut]] = True
    va[idx[cut:]] = True

    leaked = set(groups[tr]) & set(groups[va])
    assert len(leaked) == 20, "random frame split should leak every group"
    with pytest.raises(AssertionError):
        assert_no_leakage(groups, tr, va)
