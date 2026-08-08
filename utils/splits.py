"""
splits.py — Leak-free dataset splitting.
=========================================

Lives in ``utils`` rather than inside the training script so it can be
unit-tested without importing PyTorch or pandas.  The property it
guarantees — no group appears on both sides of a split — is the one that
decides whether the reported accuracy means anything, so it is tested
directly rather than trusted.

Only numpy is required.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Set, Tuple

import numpy as np


def group_split(
    groups: Sequence,
    y: Sequence[int],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Set]:
    """Split by group so no group's samples span train and validation.

    Greedy and label-aware: group ids are shuffled, then moved into the
    validation set until it holds ``val_fraction`` of all samples,
    skipping any group whose class would otherwise be left with no
    training groups at all.

    Returns ``(train_mask, val_mask, val_group_ids)``.

    Note on what this does and does not guarantee: the validation set is
    group-disjoint, but it is *not* stratified — with few groups per
    class, some classes may be absent from validation entirely. The
    caller should check per-class support in the results, which is why
    ``per_class_metrics`` reports it.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    groups_arr = np.asarray(groups)
    y_arr = np.asarray(y)
    if len(groups_arr) != len(y_arr):
        raise ValueError("groups and y must be the same length")
    if len(groups_arr) == 0:
        raise ValueError("cannot split an empty dataset")

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups_arr)
    rng.shuffle(uniq)

    group_label = {
        g: Counter(y_arr[groups_arr == g]).most_common(1)[0][0] for g in uniq
    }
    group_size = {g: int((groups_arr == g).sum()) for g in uniq}
    remaining_per_label = Counter(group_label.values())

    target = val_fraction * len(groups_arr)
    val_groups: Set = set()
    running = 0

    for g in uniq:
        if running >= target:
            break
        label = group_label[g]
        # Never strand a class with zero training groups.
        if remaining_per_label[label] <= 1:
            continue
        val_groups.add(g)
        remaining_per_label[label] -= 1
        running += group_size[g]

    val_mask = np.isin(groups_arr, list(val_groups)) if val_groups else np.zeros(
        len(groups_arr), dtype=bool
    )
    return ~val_mask, val_mask, val_groups


def grouped_kfold(
    groups: Sequence, n_folds: int = 5, seed: int = 42,
) -> List[np.ndarray]:
    """Partition unique group ids into *n_folds* roughly equal arrays."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    uniq = np.unique(np.asarray(groups))
    if len(uniq) < n_folds:
        raise ValueError(
            f"cannot make {n_folds} folds from {len(uniq)} groups"
        )
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return np.array_split(uniq, n_folds)


def assert_no_leakage(groups: Sequence, train_mask, val_mask) -> None:
    """Raise if any group id appears on both sides. Cheap insurance."""
    g = np.asarray(groups)
    overlap = set(np.unique(g[train_mask])) & set(np.unique(g[val_mask]))
    if overlap:
        raise AssertionError(
            f"Group leakage: {len(overlap)} group(s) in both splits: "
            f"{sorted(overlap)[:5]}"
        )
