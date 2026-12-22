"""Ordered inference and evaluation, independent of training and model selection."""

import torch

from driving.dataset import DrivingDataset, make_loader
from driving.fusion import VisualMLP, batch_logits
from driving.metrics import classification_metrics
from driving.state import CLASSES, StateMLP


@torch.inference_mode()
def predict_logits(
    model: StateMLP | VisualMLP, data: DrivingDataset, batch_size: int, *, zero_vision: bool = False
) -> dict[str, torch.Tensor]:
    model.eval()
    device = next(model.parameters()).device
    predictions = {h: [] for h in CLASSES}
    for batch in make_loader(data, batch_size, shuffle=False, seed=0):
        inputs = {k: v.to(device) for k, v in batch.items() if k in ("state", "embeddings")}
        logits = batch_logits(model, inputs, zero_vision=zero_vision)
        for h in CLASSES:
            predictions[h].append(logits[h].cpu())
    return {h: torch.cat(parts) for h, parts in predictions.items()}


def class_ids(logits: dict[str, torch.Tensor]) -> dict[str, list[int]]:
    return {h: values.argmax(dim=-1).tolist() for h, values in logits.items()}


def evaluate(data: DrivingDataset, predictions: dict[str, list[int]]) -> dict:
    return {
        h: classification_metrics([getattr(w, h) for w in data.windows], predictions[h], labels)
        for h, labels in CLASSES.items()
    }
