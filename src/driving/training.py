"""Fit behavior models on the supplied training subset, without dev feedback."""

from math import isfinite
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from driving.dataset import DrivingDataset, make_loader
from driving.fusion import VisualMLP, batch_logits
from driving.runtime import seed_everything
from driving.state import CLASSES, StateMLP


def dual_loss(logits: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([F.cross_entropy(logits[h], batch[h]) for h in CLASSES]).mean()


def fit_state(
    train: DrivingDataset, config: dict, seed: int, device: torch.device
) -> tuple[StateMLP, dict]:
    if not len(train) or config["epochs"] < 1:
        raise ValueError("Need training examples and a positive epoch budget")
    seed_everything(seed)
    model = StateMLP(len(train.windows[0].state), config["hidden"])
    model.fit_scaler(train)
    return model, optimize(model, train, config, seed, device)


def fit_visual(
    train: DrivingDataset, config: dict, seed: int, device: torch.device, mode: str
) -> tuple[VisualMLP, dict]:
    if not len(train) or train.embeddings is None or config["epochs"] < 1:
        raise ValueError("Need cached training examples and a positive epoch budget")
    if config["pooling"] != "mean":
        raise ValueError("Only temporal mean pooling is implemented")
    seed_everything(seed)
    model = VisualMLP(mode, len(train.windows[0].state), config["hidden"], config["visual_width"])
    if model.state is not None:
        model.state.fit_scaler(train)
    return model, optimize(model, train, config, seed, device)


def optimize(
    model: StateMLP | VisualMLP,
    train: DrivingDataset,
    config: dict,
    seed: int,
    device: torch.device,
) -> dict:
    model.to(device).train()
    loader = make_loader(train, config["batch_size"], shuffle=True, seed=seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    for _ in range(config["epochs"]):
        total = torch.zeros((), device=device)
        for batch in loader:
            batch = {key: t.to(device) for key, t in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = dual_loss(batch_logits(model, batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch["state"])
        history.append(total.item() / len(train))
    seconds = perf_counter() - start
    if not all(map(isfinite, history)):
        raise RuntimeError("Non-finite training loss")
    model.eval()
    return {
        "n": len(train),
        "seed": seed,
        "updates": len(loader) * len(history),
        "loss_by_epoch": history,
        "loop_seconds": seconds,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }


def tiny_subset(train: DrivingDataset, size: int, seed: int) -> DrivingDataset:
    """Include a representative of every observed label pair, then fill randomly."""
    order = list(train.windows)
    Random(seed).shuffle(order)
    representatives = {}
    extra = []
    for window in order:
        key = (window.longitudinal, window.lateral)
        if key in representatives:
            extra.append(window)
        else:
            representatives[key] = window
    if not len(representatives) <= size <= len(train) or size <= 0:
        raise ValueError("Invalid diagnostic size for the observed class pairs")
    return DrivingDataset([*representatives.values(), *extra][:size])
