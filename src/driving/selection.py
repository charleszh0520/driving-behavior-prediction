"""Fixed-budget subsets of a labeled training pool, with separately costed pilot fitting."""

from collections import Counter, defaultdict, deque
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from driving.dataset import DrivingDataset
from driving.evaluation import predict_logits
from driving.state import CLASSES
from driving.training import fit_visual


def subset(pool: DrivingDataset, indices: list[int]) -> DrivingDataset:
    return DrivingDataset([pool.windows[i] for i in indices], embeddings=pool.embeddings)


def training_epochs(budget: int, batch_size: int, updates: int) -> int:
    """Require full batches, complete passes and equal optimizer steps."""
    if (
        min(budget, batch_size, updates) < 1
        or budget % batch_size
        or updates % (budget // batch_size)
    ):
        raise ValueError("Budget must give whole epochs of full batches")
    return updates // (budget // batch_size)


def balance_pairs(pool: DrivingDataset, pilot: list[int], rest: list[int], take: int) -> list[int]:
    """Greedily fill the least-represented available joint class, including pilot counts."""
    pairs = [(w.longitudinal, w.lateral) for w in pool.windows]
    counts = Counter(pairs[i] for i in pilot)
    queues = defaultdict(deque)
    for priority, i in enumerate(rest):
        queues[pairs[i]].append((priority, i))
    chosen = []
    for _ in range(take):
        pair = min(queues, key=lambda label: (counts[label], queues[label][0][0]))
        chosen.append(queues[pair].popleft()[1])
        counts[pair] += 1
        if not queues[pair]:
            del queues[pair]
    return chosen


def hardness(model, data: DrivingDataset, batch_size: int) -> list[float]:
    """One mean two-head cross entropy per remaining training example."""
    logits = predict_logits(model, data, batch_size)
    losses = []
    for h in CLASSES:
        truth = torch.tensor([getattr(w, h) for w in data.windows])
        losses.append(F.cross_entropy(logits[h], truth, reduction="none"))
    scores = torch.stack(losses).mean(dim=0)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite ranking scores")
    return scores.tolist()


def select(
    pool: DrivingDataset,
    train_scenes: list[str],
    config: dict,
    policy: dict,
    method: str,
    seed: int,
    budget: int,
) -> tuple[DrivingDataset, dict]:
    start = perf_counter()
    n = policy["pilot_size"]
    if not 0 < n < budget <= len(pool):
        raise ValueError("Require pilot < budget <= pool size")
    if {w.scene for w in pool.windows} != set(train_scenes):
        raise ValueError("Expected the training scenes only")
    if len({w.anchor_token for w in pool.windows}) != len(pool):
        raise ValueError("Duplicate window in training pool")
    order = list(range(len(pool)))
    Random(seed).shuffle(order)
    pilot, rest = order[:n], order[n:]
    take = budget - n
    info = {
        "method": method,
        "budget": budget,
        "pilot_ids": [pool.windows[i].anchor_token for i in pilot],
        "warmup_updates": 0,
        "warmup_seconds": 0.0,
        "scored": 0,
    }
    if method == "random":
        chosen = rest[:take]
    elif method == "balanced":
        chosen = balance_pairs(pool, pilot, rest, take)
    elif method == "hard":
        pilot_cfg = {**config, "epochs": policy["pilot_steps"], "batch_size": n}
        warmup = perf_counter()
        model, stats = fit_visual(
            subset(pool, pilot), pilot_cfg, seed, torch.device(config["device"]), "fused"
        )
        info["warmup_seconds"] = perf_counter() - warmup
        info["warmup_updates"] = stats["updates"]
        scores = hardness(model, subset(pool, rest), config["batch_size"])
        info["scored"] = len(scores)
        info["loss_by_id"] = {
            pool.windows[i].anchor_token: s for i, s in zip(rest, scores, strict=True)
        }
        ranking = sorted(range(len(rest)), key=scores.__getitem__, reverse=True)
        chosen = [rest[i] for i in ranking[:take]]
    else:
        raise ValueError(f"Unknown selector {method}")
    indices = sorted(pilot + chosen)
    if len(indices) != budget or len(set(indices)) != budget:
        raise RuntimeError("Unique training budget violated")
    data = subset(pool, indices)
    info["selection_seconds"] = perf_counter() - start - info["warmup_seconds"]
    return data, info
