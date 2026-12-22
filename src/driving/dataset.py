"""A state-only or joint state and image view of the same precomputed windows."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from driving.windows import Window


class DrivingDataset(Dataset):
    def __init__(
        self,
        windows: Sequence[Window],
        root: Path = Path("data/raw/nuscenes"),
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        embeddings: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if transform is not None and embeddings is not None:
            raise ValueError("Choose raw images or cached embeddings")
        self.windows = list(windows)
        self.root = root
        self.transform = transform
        self.embeddings = embeddings

    @classmethod
    def from_jsonl(cls, path: Path, **kwargs) -> "DrivingDataset":
        with path.open() as f:
            rows = []
            for line in f:
                item = json.loads(line)
                for field in ("filenames", "camera_tokens"):
                    item[field] = tuple(item[field])
                rows.append(Window(**item))
        return cls(rows, **kwargs)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        window = self.windows[index]
        item = {
            "state": torch.tensor(window.state, dtype=torch.float32),
            "longitudinal": torch.tensor(window.longitudinal, dtype=torch.long),
            "lateral": torch.tensor(window.lateral, dtype=torch.long),
        }
        if self.embeddings is not None:
            item["embeddings"] = torch.stack([self.embeddings[t] for t in window.camera_tokens])
        if self.transform is not None:
            frames = []
            for name in window.filenames:
                with Image.open(self.root / name) as image:
                    frames.append(self.transform(image.convert("RGB")))
            item["images"] = torch.stack(frames)
        return item


def make_loader(
    dataset: DrivingDataset, batch_size: int, *, shuffle: bool, seed: int
) -> DataLoader:
    """Keep all examples, including a short final batch, and seed the sampler."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
