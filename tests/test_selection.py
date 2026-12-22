from dataclasses import replace

import pytest
import torch

from driving.dataset import DrivingDataset
from driving.selection import balance_pairs, select, training_epochs
from driving.study import settings
from driving.windows import Window


def pool() -> DrivingDataset:
    rows = []
    for i in range(24):
        tokens = tuple(str(j) for j in range(i, i + 5))
        rows.append(Window("fit", str(i), tokens, (), [[i, 0, 0, 0.5]] * 4, int(i < 20), 1))
    return DrivingDataset(rows, embeddings={str(i): v for i, v in enumerate(torch.eye(28, 512))})


def test_balancing_accounts_for_pilot_and_exhaustion() -> None:
    rest = [*range(4, 20), 23, 20, 21, 22]
    assert balance_pairs(pool(), [0, 1, 2, 3], rest, 6) == [23, 20, 21, 22, 4, 5]


@pytest.mark.parametrize("method", ["random", "balanced", "hard"])
def test_nested_unique_budgets_and_scores(method: str) -> None:
    cfg, policy = settings()
    policy = {**policy, "pilot_size": 4, "pilot_steps": 2}
    data = pool()
    small, info = select(data, ["fit"], cfg, policy, method, 42, 8)
    large, replay = select(data, ["fit"], cfg, policy, method, 42, 16)
    ids = {w.anchor_token for w in small.windows}
    assert len(ids) == 8 and len(large) == 16
    assert set(info["pilot_ids"]) < ids < {w.anchor_token for w in large.windows}
    assert info["pilot_ids"] == replay["pilot_ids"]
    assert torch.equal(
        small[0]["embeddings"][0], data.embeddings[small.windows[0].camera_tokens[0]]
    )
    if method == "hard":
        scores = info["loss_by_id"]
        assert scores == replay["loss_by_id"]
        assert len(scores) == 20 and info["warmup_updates"] == 2
        assert not set(scores).intersection(info["pilot_ids"])
        assert ids - set(info["pilot_ids"]) == set(sorted(scores, key=scores.get, reverse=True)[:4])
    else:
        assert info["warmup_updates"] == info["scored"] == 0


def test_reject_foreign_scenes_duplicates_and_bad_budgets() -> None:
    cfg, policy = settings()
    data = pool()
    with pytest.raises(ValueError, match="pilot"):
        select(data, ["fit"], cfg, policy, "random", 42, 25)
    data.windows[0] = replace(data.windows[0], scene="dev")
    with pytest.raises(ValueError, match="scenes"):
        select(data, ["fit"], cfg, policy, "hard", 42, 20)
    data.windows[0] = data.windows[1]
    with pytest.raises(ValueError, match="Duplicate"):
        select(data, ["fit"], cfg, policy, "random", 42, 20)


def test_update_matching() -> None:
    assert training_epochs(48, 16, 390) == 130
    assert training_epochs(96, 16, 390) == 65
    for size in [0, 49, 64]:
        with pytest.raises(ValueError):
            training_epochs(size, 16, 390)
