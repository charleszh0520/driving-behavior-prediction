"""Source, pairing and masking checks for the exploratory train/dev analysis."""

from dataclasses import replace

import pytest
import torch

from driving.dataset import DrivingDataset
from driving.robustness import (
    blank,
    coverage,
    folds,
    joint_counts,
    matched_random,
    pool_predictions,
)
from driving.selection import subset
from driving.windows import Window


def sample():
    rows = [
        Window(
            scene,
            str(i),
            tuple(f"{scene}{j}" for j in range(i, i + 5)),
            (),
            [[i, 1, 0, 0.5]] * 4,
            i % 2,
            1,
        )
        for i, scene in enumerate("AAABBCCC")
    ]
    return DrivingDataset(
        rows, embeddings={t: torch.ones(512) for w in rows for t in w.camera_tokens}
    )


def test_grouped_and_scene_disjoint():
    data = sample()
    parts = list(folds(data, {"A": "1", "B": "2", "C": "1"}))
    assert len(parts) == 2
    assert {w.scene for w in parts[0][2].windows} == {"A", "C"}
    assert {w.scene for w in parts[0][1].windows} == {"B"}
    data.windows[3] = replace(data.windows[3], camera_tokens=data.windows[0].camera_tokens)
    with pytest.raises(ValueError, match="Shared camera"):
        list(folds(data, {"A": "1", "B": "2", "C": "1"}))


def test_matched_control_retains_pilot_joint_counts_and_order():
    data = sample()
    hard = subset(data, [0, 1, 3, 5, 7])
    result = matched_random(data, hard, ["0", "5"], 43)
    ids = [w.anchor_token for w in result.windows]
    assert {"0", "5"} <= set(ids)
    assert ids == sorted(set(ids))
    assert joint_counts(result) == joint_counts(hard)
    assert matched_random(data, hard, ["0", "5"], 43).windows == result.windows
    with pytest.raises(ValueError, match="pilot"):
        matched_random(data, hard, ["0", "4"], 43)


def test_blank_control_keeps_states_and_does_not_mutate_images():
    data = sample()
    changed = blank(data)
    assert coverage(data)["adjacent_pairs"] == 5
    assert coverage(data)["images"] == 20
    assert changed.windows == data.windows
    assert torch.all(changed[0]["embeddings"] == 0)
    assert torch.all(data[0]["embeddings"] == 1)


def test_out_of_fold_requires_exactly_one_prediction_per_id():
    data = sample()
    parts = []
    for idx in [[2, 4, 6, 7], [3, 1, 0, 5]]:
        predictions = {"longitudinal": [i % 2 for i in idx], "lateral": [1] * len(idx)}
        parts.append(
            {
                "valid_ids": [str(i) for i in idx],
                "runs": {"42": {"model": {"predictions": predictions}}},
            }
        )
    assert pool_predictions(data, parts, 42)["model"]["longitudinal"]["accuracy"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        pool_predictions(data, parts[:1], 42)
    with pytest.raises(ValueError, match="Misaligned"):
        pool_predictions(data, parts + parts, 42)


def test_within_scene_randomization_preserves_each_scene_pair():
    data = sample()
    hard = subset(data, [0, 1, 3, 6, 7])
    for seed in range(10):
        matched = matched_random(data, hard, ["3"], seed, by_scene=True)
        assert "3" in {w.anchor_token for w in matched.windows}
        assert joint_counts(matched, True) == joint_counts(hard, True)
