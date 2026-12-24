"""Pairing, source quotas and history filtering on synthetic stand-ins."""

from collections import Counter

import pytest

from driving.av2_ablation import ARMS, ablate, constrained, diagnostics, log_order, training_pool
from driving.dataset import DrivingDataset
from driving.study import settings
from driving.windows import Window


def examples(logs):
    return DrivingDataset(
        [
            Window(
                str(s),
                f"{s}-{i}",
                tuple(f"{s}-{t}" for t in range(i, i + 5)),
                (),
                [[i * 0.1, 0.0, 0.1, 0.5]] * 4,
                i % 3,
                i % 2,
            )
            for s in range(logs)
            for i in range(24)
        ]
    )


def test_balanced_nested_training_pools():
    data = examples(96)
    for size in (24, 48, 96):
        counts = Counter()
        for draw in range(12):
            part = training_pool(data, 1, draw, size, 20261224)
            ids = {w.scene for w in part.windows}
            counts.update(ids)
            assert len(part) == 24 * size
            chosen = log_order([str(i) for i in range(96)], 1, draw, 20261224)
            assert ids == set(chosen[:size])
            if size == 96:
                assert data.windows == part.windows
        assert len(counts) == 96 and set(counts.values()) == {size // 8}
    with pytest.raises(ValueError, match="inventory"):
        training_pool(examples(95), 0, 0, 24, 20261224)


def test_temporal_filter_considers_entire_global_pool():
    rows = examples(2).windows
    # A non-overlapping option in the same log is still eligible without a quota.
    order, trace = constrained(rows, [0], {1: 22.0, 5: 10.0, 24: 1.0}, 2, 15, "temporal")
    assert order == [0, 5] and trace["overlap"] == [True]
    # A quota must go to the unrepresented log even though its candidate has lower loss.
    order, trace = constrained(rows, [0], {1: 22.0, 5: 10.0, 24: 1.0}, 2, 15, "scene")
    assert order == [0, 24] and trace["quota"] == [True]
    # Minimum overlap is still feasible after full frame coverage is impossible.
    order, trace = constrained(rows, [0], {1: 22.0, 3: 1.0}, 2, 15, "temporal")
    assert order == [0, 3] and trace["singleton"] == [True]


def test_identical_prefix_and_controlled_temporal_ablation():
    data = examples(12)
    cfg, policy = settings()
    policy.update(pilot_size=4, pilot_steps=2, budgets=[12, 64])
    orders, traces, info = ablate(data, cfg, policy, 101, "state")
    assert tuple(orders) == ARMS
    for order in orders.values():
        assert order[:4] == info["pilot"]
        assert len(set(order)) == len(order) == 64
    assert orders["scene"][:12] == orders["both"][:12]
    assert [data.windows[i].scene for i in orders["scene"]] == [
        data.windows[i].scene for i in orders["both"]
    ]
    small = diagnostics(orders, traces, 4, 12)
    large = diagnostics(orders, traces, 4, 64)
    assert small["both"]["overlap"] == 0
    assert small["both_vs_scene"]["different_steps"] == 0
    assert large["both"]["overlap"] > 0
    assert large["both_vs_scene"]["replaced"] > 0
    assert large["temporal"]["quota"] == large["local"]["quota"] == 0
    assert large["scene"]["overlap"] == large["local"]["overlap"] == 0
