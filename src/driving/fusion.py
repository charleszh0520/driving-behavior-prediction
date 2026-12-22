"""Mean-pooled frozen vision, optionally concatenated with the causal state encoder."""

from pathlib import Path

import torch
from torch import nn

from driving.features import DIM
from driving.state import CLASSES, StateEncoder, StateMLP
from driving.windows import STATE_COLUMNS


class VisualMLP(nn.Module):
    def __init__(self, mode: str, steps: int, hidden: list[int], visual_width: int) -> None:
        super().__init__()
        if mode not in ("vision", "fused"):
            raise ValueError("Expected vision or fused mode")
        self.settings = {
            "mode": mode,
            "steps": steps,
            "hidden": hidden,
            "visual_width": visual_width,
        }
        self.state = StateEncoder(steps, hidden) if mode == "fused" else None
        self.vision = nn.Sequential(nn.Linear(DIM, visual_width), nn.ReLU())
        width = visual_width + (hidden[-1] if self.state is not None else 0)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(width, len(labels)) for name, labels in CLASSES.items()}
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        state: torch.Tensor | None = None,
        *,
        zero_vision: bool = False,
    ) -> dict[str, torch.Tensor]:
        if embeddings.ndim != 3 or embeddings.shape[1:] != (self.settings["steps"] + 1, DIM):
            raise ValueError("Expected one 512-vector per observed frame")
        visual = self.vision(embeddings.mean(dim=1))
        if zero_vision:
            # Mask after projection to also remove its learned bias.
            visual = torch.zeros_like(visual)
        if self.state is not None:
            if state is None or len(state) != len(visual):
                raise ValueError("Fused inputs must have matching state and vision batches")
            hidden = torch.cat([self.state(state), visual], dim=1)
        else:
            hidden = visual
        return {name: head(hidden) for name, head in self.heads.items()}


def batch_logits(
    model: StateMLP | VisualMLP, batch: dict[str, torch.Tensor], *, zero_vision: bool = False
) -> dict[str, torch.Tensor]:
    if isinstance(model, VisualMLP):
        return model(batch["embeddings"], batch["state"], zero_vision=zero_vision)
    if zero_vision:
        raise ValueError("No visual branch to ablate")
    return model(batch["state"])


def save_visual(path: Path, model: VisualMLP, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "settings": model.settings,
            "classes": CLASSES,
            "features": STATE_COLUMNS,
            "metadata": metadata,
        },
        path,
    )


def load_visual(path: Path, device: torch.device) -> tuple[VisualMLP, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["classes"] != CLASSES or saved["features"] != STATE_COLUMNS:
        raise ValueError("Visual checkpoint schema mismatch")
    model = VisualMLP(**saved["settings"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved["metadata"]
