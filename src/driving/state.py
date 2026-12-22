"""Majority and state-only predictors for the two behavior heads."""

from itertools import pairwise
from pathlib import Path

import torch
from torch import nn

from driving.dataset import DrivingDataset
from driving.windows import LATERAL, LONGITUDINAL, STATE_COLUMNS

CLASSES = {"longitudinal": LONGITUDINAL, "lateral": LATERAL}


def majority_classes(train: DrivingDataset) -> dict[str, int]:
    """Fit two independent modes. Break ties by the declared class order."""
    if not len(train):
        raise ValueError("Empty training set")
    return {
        head: torch.tensor([getattr(w, head) for w in train.windows]).bincount().argmax().item()
        for head in CLASSES
    }


class StateEncoder(nn.Module):
    """Standardize channels, preserve temporal order, and share the hidden layers."""

    def __init__(self, steps: int, hidden: list[int]) -> None:
        super().__init__()
        self.steps = steps
        self.hidden = hidden
        channels = len(STATE_COLUMNS)
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))
        widths = [steps * channels, *hidden]
        layers = []
        for inp, out in pairwise(widths):
            layers.extend([nn.Linear(inp, out), nn.ReLU()])
        self.encoder = nn.Sequential(*layers)

    @torch.no_grad()
    def fit_scaler(self, train: DrivingDataset) -> None:
        x = torch.tensor([w.state for w in train.windows], dtype=torch.float32)
        if x.shape != (len(train), self.steps, len(STATE_COLUMNS)) or not torch.isfinite(x).all():
            raise ValueError("Expected finite training states with shape [N,T,D]")
        std, mean = torch.std_mean(x, dim=(0, 1), correction=0)
        self.mean.copy_(mean)
        self.scale.copy_(torch.where(std < 1e-6, 1.0, std))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim != 3 or state.shape[1:] != (self.steps, len(STATE_COLUMNS)):
            raise ValueError("Expected [batch, steps, channels]")
        standardized = (state - self.mean) / self.scale
        return self.encoder(standardized.flatten(start_dim=1))


class StateMLP(StateEncoder):
    """Keep the state-only checkpoint layout and initialization order."""

    def __init__(self, steps: int, hidden: list[int]) -> None:
        super().__init__(steps, hidden)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(hidden[-1], len(labels)) for name, labels in CLASSES.items()}
        )

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = super().forward(state)
        return {name: head(hidden) for name, head in self.heads.items()}


def save_checkpoint(path: Path, model: StateMLP, metadata: dict) -> None:
    """Save a portable inference checkpoint, including normalization buffers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "steps": model.steps,
            "hidden": model.hidden,
            "classes": CLASSES,
            "features": STATE_COLUMNS,
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[StateMLP, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["features"] != STATE_COLUMNS or saved["classes"] != CLASSES:
        raise ValueError("Checkpoint schema mismatch")
    model = StateMLP(saved["steps"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved["metadata"]
