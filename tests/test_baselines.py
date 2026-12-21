from pathlib import Path

import pytest
import torch
from sklearn.metrics import f1_score

from driving.dataset import DrivingDataset
from driving.evaluation import predict_logits
from driving.metrics import classification_metrics
from driving.state import StateMLP, load_checkpoint, majority_classes, save_checkpoint
from driving.training import dual_loss, fit_state, tiny_subset
from driving.windows import LONGITUDINAL, Window


def dataset() -> DrivingDataset:
    rows = []
    for i, (a, b) in enumerate([(0, 1), (1, 1), (1, 0), (1, 1), (2, 0)]):
        rows.append(Window("demo", str(i), (), (), [[float(i), 0.0, 0.0, 0.5]] * 4, a, b))
    return DrivingDataset(rows)


def test_independent_modes_and_training_subset() -> None:
    data = dataset()
    assert majority_classes(data) == {"longitudinal": 1, "lateral": 1}
    sample = tiny_subset(data, 4, 42)
    assert {(w.longitudinal, w.lateral) for w in sample.windows} == {(0, 1), (1, 1), (1, 0), (2, 0)}
    with pytest.raises(ValueError):
        tiny_subset(data, 3, 42)


def test_scaler_ignores_inference_batch_and_handles_constant_channels() -> None:
    model = StateMLP(4, [8])
    model.fit_scaler(dataset())
    mean, scale = model.mean.clone(), model.scale.clone()
    torch.testing.assert_close(mean, torch.tensor([2.0, 0.0, 0.0, 0.5]))
    torch.testing.assert_close(scale, torch.tensor([2**0.5, 1.0, 1.0, 1.0]))
    outputs = model(torch.full((2, 4, 4), 9999.0))
    for head in outputs.values():
        assert head.shape == (2, 3) and torch.isfinite(head).all()
    assert torch.equal(model.mean, mean) and torch.equal(model.scale, scale)
    with pytest.raises(ValueError):
        model(torch.zeros(2, 16))


def test_loss_reaches_both_heads() -> None:
    logits = {h: torch.zeros(2, 3, requires_grad=True) for h in ("longitudinal", "lateral")}
    labels = {h: torch.tensor([0, 1]) for h in logits}
    loss = dual_loss(logits, labels)
    torch.testing.assert_close(loss, torch.tensor(3.0).log())
    loss.backward()
    assert all(scores.grad.abs().sum() > 0 for scores in logits.values())


def test_metrics_when_classes_are_absent() -> None:
    actual = [1, 1, 2, 2]
    guessed = [1, 0, 1, 1]
    scores = classification_metrics(actual, guessed, LONGITUDINAL)
    assert scores["confusion"] == [[0, 0, 0], [1, 1, 0], [0, 2, 0]]
    assert scores["accuracy"] == 0.25
    assert scores["supported_classes"] == ["maintain", "decelerate"]
    assert scores["per_class"]["accelerate"]["recall"] is None
    assert scores["per_class"]["decelerate"]["precision"] is None
    assert scores["per_class"]["decelerate"]["recall"] == 0
    for key, ids in [("macro_f1_supported", [1, 2]), ("macro_f1_fixed", [0, 1, 2])]:
        assert scores[key] == pytest.approx(
            f1_score(actual, guessed, labels=ids, average="macro", zero_division=0)
        )


@pytest.mark.parametrize("truth,pred", [([], []), ([0], [1, 2]), ([1], [-1]), ([3], [1])])
def test_reject_invalid_labels(truth: list, pred: list) -> None:
    with pytest.raises(ValueError):
        classification_metrics(truth, pred, LONGITUDINAL)


def test_checkpoint_replays_ordered_predictions(tmp_path: Path) -> None:
    device = torch.device("cpu")
    data = dataset()
    config = {
        "epochs": 2,
        "batch_size": 3,
        "hidden": [8],
        "learning_rate": 0.003,
        "weight_decay": 0.0,
    }
    model, summary = fit_state(data, config, 42, device)
    assert summary["updates"] == 4
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, {"seed": 42})
    restored, info = load_checkpoint(path, device)
    assert info["seed"] == 42
    before = predict_logits(model, data, 3)
    after = predict_logits(restored, data, 3)
    for h in before:
        assert before[h].shape == (len(data), 3)
        assert torch.equal(before[h], after[h])
        torch.testing.assert_close(before[h], model(torch.stack([x["state"] for x in data]))[h])
