"""Small independent fixtures for the read-only selection demo."""

import numpy as np
import pytest

from scripts.inspect_selection import check_folds, compare, pooled_f1


def test_groups_cannot_cross_folds():
    first = {"valid_ids": [1, 2], "groups": ["a", "a"], "train_ids": [3]}
    other = {"valid_ids": [3], "groups": ["b"], "train_ids": [2, 1]}
    assert check_folds([first, other]) == (3, 2)
    with pytest.raises(ValueError, match="spatial"):
        check_folds([first, other | {"groups": ["a"]}])
    with pytest.raises(ValueError, match="complement"):
        check_folds([first, other | {"train_ids": [2, 3]}])


def test_pool_before_scoring():
    folds = [{"valid_ids": [1, 2], "truth": {"h": [0, 1]}}, {"valid_ids": [3], "truth": {"h": [2]}}]
    fits = [
        {"updates": 390, "predictions": {"h": [0, 1]}},
        {"updates": 390, "predictions": {"h": [1]}},
    ]
    assert pooled_f1(folds, fits, "h") == pytest.approx((1 + 2 / 3 + 0) / 3)
    fits[1]["updates"] = 391
    with pytest.raises(ValueError, match="budget"):
        pooled_f1(folds, fits, "h")


def test_win_is_one_draw_averaged_over_fits():
    scores = np.array([[0.8, 0.8, 0.3], [0.6, 0.6, 0.0]])
    ref = {"selection_deltas": [0.4 / 3, -0.1], "mean": 0.1 / 6, "wins": 1}
    assert compare(scores, np.full_like(scores, 0.5), ref) == 1
    with pytest.raises(ValueError, match="win count"):
        compare(scores, np.full_like(scores, 0.5), ref | {"wins": 4})
