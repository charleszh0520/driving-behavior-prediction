"""Exercise the selection policy and source-paired metric conventions."""

from collections import Counter

import numpy as np
import pytest
from sklearn.metrics import f1_score

from driving.dataset import DrivingDataset
from driving.diversity import METHODS, diverse_order, grouped_assignment, paired_orders, rank
from driving.diversity_metrics import contrast, score_draws, source_weights
from driving.study import settings
from driving.windows import Window


def sample():
    return DrivingDataset(
        [
            Window(
                s,
                f"{s}-{i}",
                tuple(f"{s}-{j}" for j in range(i, i + 5)),
                (),
                [[i / 10, 0.1, 0.2, 0.5]] * 4,
                i % 3,
                i % 2,
            )
            for s in "ABC"
            for i in range(12)
        ]
    )


def test_scene_coverage_precedes_hardness_and_overlap_precedes_loss():
    pool = sample()
    scores = {i: -i for i in range(len(pool))}
    chosen = diverse_order(pool, [0], [1, 5, 12, 24], 4, 10, scores)
    assert set(chosen[:2]) == {12, 24}
    assert chosen[2:] == [5, 1]
    assert diverse_order(pool, [0], [5, 6], 1, 0, {5: 1, 6: 9}) == [6]


def test_controls_pair_coverage_and_pilot_and_allow_exact_replay():
    cfg, policy = settings()
    policy.update(pilot_size=4, budgets=[12, 24], pilot_steps=2)
    data = sample()
    orders, info = paired_orders(data, cfg, policy, 101, "state")
    replay, stats = paired_orders(data, cfg, policy, 101, "state")
    assert orders == replay and info["loss_by_index"] == stats["loss_by_index"]
    assert set(orders) == set(METHODS)
    for order in orders.values():
        assert order[:4] == info["pilot"]
        assert len(set(order)) == len(order) == 24
    for n in policy["budgets"]:
        a, b = (orders[k][:n] for k in ("diversity", "diverse_hard"))
        assert [data.windows[i].scene for i in a] == [data.windows[i].scene for i in b]
        assert set(Counter(data.windows[i].scene for i in a).values()) == {n // 3}
    assert set(info["loss_by_index"]) == set(range(36)) - set(info["pilot"])
    assert (
        orders["hard"][4:]
        == sorted(info["loss_by_index"], key=info["loss_by_index"].get, reverse=True)[:20]
    )
    with pytest.raises(ValueError):
        rank(data, [], [], 1, 1, {}, "bad_method")
    with pytest.raises(ValueError, match="budget"):
        paired_orders(data, cfg, {**policy, "budgets": [40]}, 101, "state")
    data.windows[1] = data.windows[0]
    with pytest.raises(ValueError, match="Duplicate"):
        paired_orders(data, cfg, policy, 101, "state")


def test_spatial_group_is_indivisible():
    groups = {"1": "x", "2": "x", "3": "y", "4": "z"}
    split = grouped_assignment(groups, 2)
    assert split["1"] == split["2"] != split["3"] == split["4"]
    with pytest.raises(ValueError):
        grouped_assignment(groups, 4)


def test_bootstrap_scores_match_explicit_row_repetition():
    ids, weights = source_weights(["a", "a", "b", "b", "c"], 20, 43)
    actual = np.array([0, 0, 1, 1, 0])
    pred = np.array([[0, 0, 1, 1, 0], [2, 0, 2, 0, 0]])
    scores = score_draws(actual, pred, ids, weights)
    assert scores[0, 0] == 1 and scores[:, 0].min() == 0.5
    for row, w in zip(scores, weights, strict=True):
        idx = np.repeat(np.arange(5), w[ids])
        expected = [
            f1_score(actual[idx], p[idx], labels=[0, 1], average="macro", zero_division=0)
            for p in pred
        ]
        np.testing.assert_allclose(row, expected)
    with pytest.raises(ValueError, match="Misaligned"):
        score_draws(actual, pred[:, :3], ids, weights)


def test_stability_is_counted_after_averaging_fits_and_ties_do_not_win():
    random = np.zeros((11, 36))
    candidate = np.ones_like(random)
    candidate[0, :9] = 0
    result = contrast(candidate, random, 3, 9)
    assert result["wins"] == 9 and result["ties"] == 3 and result["passed"]
    assert not contrast(candidate, random, 3, 10)["passed"]
    candidate[2:] = 0
    assert not contrast(candidate, random, 3, 9)["passed"]
