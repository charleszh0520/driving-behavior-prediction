import pytest
import torch

from driving.fusion import VisualMLP
from scripts.trace_fusion import trace


@pytest.mark.parametrize("batch", [1, 8, 16])
def test_fusion_preserves_rows(batch):
    model = VisualMLP("fused", 4, [32, 16], 16).eval()
    result = trace(model, torch.randn(batch, 5, 512), torch.randn(batch, 4, 4))
    assert result["Mean across frames"].shape == (batch, 512)
    assert result["Visual projection + ReLU"].shape == (batch, 16)
    assert result["Motion encoder"].shape == (batch, 16)
    joined = result["Concatenate features"]
    assert joined.shape == (batch, 32)
    assert torch.equal(joined[:, :16], result["Motion encoder"])
    assert torch.equal(joined[:, 16:], result["Visual projection + ReLU"])
    assert result["Speed logits"].shape == result["Turn logits"].shape == (batch, 3)
