"""Invariants of the ordered state encoder and frozen visual comparisons."""

from pathlib import Path

import pytest
import torch

from driving.dataset import DrivingDataset
from driving.evaluation import predict_logits
from driving.fusion import VisualMLP, load_visual, save_visual
from driving.state import CLASSES
from driving.training import dual_loss, fit_visual
from driving.windows import Window


def visual_data(n: int = 8) -> DrivingDataset:
    rows = []
    for i in range(n):
        tokens = tuple(str(j) for j in range(i, i + 5))
        rows.append(Window("mini", str(i), tokens, (), [[i, 1, 0, 0.5]] * 4, i % 3, i % 2))
    vectors = {str(i): t for i, t in enumerate(torch.eye(n + 4, 512))}
    return DrivingDataset(rows, embeddings=vectors)


def test_vision_ignores_state_and_pooled_order() -> None:
    model = VisualMLP("vision", 4, [32, 16], 16)
    images = torch.randn(3, 5, 512)
    before = model(images)
    after = model(images.flip(1), torch.randn(3, 4, 4))
    assert model.state is None
    for h in CLASSES:
        assert before[h].shape == (3, 3)
        torch.testing.assert_close(before[h], after[h])


def test_zero_after_projection_preserves_state_and_heads() -> None:
    model = VisualMLP("fused", 4, [32, 16], 16)
    x, s = torch.randn(3, 5, 512), torch.randn(3, 4, 4)
    full = model(x, s)
    masked = model(x, s, zero_vision=True)
    other = model(10 * x, s, zero_vision=True)
    for h, head in model.heads.items():
        assert head.in_features == 32
        expected = model.state(s) @ head.weight[:, :16].T + head.bias
        visual = model.vision(x.mean(1)) @ head.weight[:, 16:].T
        torch.testing.assert_close(expected, masked[h])
        torch.testing.assert_close(full[h] - masked[h], visual)
        assert torch.equal(masked[h], other[h])
    dual_loss(full, {h: torch.arange(3) for h in CLASSES}).backward()
    for branch in (model.vision, model.state, *model.heads.values()):
        assert sum(p.grad.abs().sum() for p in branch.parameters()) > 0


def test_shapes_and_modalities() -> None:
    model = VisualMLP("fused", 4, [32, 16], 16)
    with pytest.raises(ValueError, match="512-vector"):
        model(torch.zeros(2, 4, 512))
    with pytest.raises(ValueError, match="matching"):
        model(torch.zeros(2, 5, 512))
    with pytest.raises(ValueError, match="matching"):
        model(torch.zeros(2, 5, 512), torch.zeros(1, 4, 4))


@pytest.mark.parametrize("mode", ["vision", "fused"])
def test_repeatable_training_and_reload(tmp_path: Path, mode: str) -> None:
    cfg = {
        "pooling": "mean",
        "visual_width": 16,
        "hidden": [32, 16],
        "learning_rate": 0.003,
        "weight_decay": 0.01,
        "epochs": 2,
        "batch_size": 3,
    }
    data = visual_data()
    cpu = torch.device("cpu")
    one, a = fit_visual(data, cfg, 42, cpu, mode)
    two, b = fit_visual(data, cfg, 42, cpu, mode)
    assert a["updates"] == 6 and a["loss_by_epoch"] == b["loss_by_epoch"]
    path = tmp_path / "classifier.pt"
    save_visual(path, one, {"config": cfg})
    model, meta = load_visual(path, cpu)
    assert not model.training and meta["config"] == cfg
    x, y = predict_logits(two, data, 3), predict_logits(model, data, 3)
    for head in CLASSES:
        assert torch.equal(x[head], y[head])
