"""Matched training-only rankings for hard mining and its diversity controls."""

from collections import Counter, defaultdict
from random import Random
from time import perf_counter

import torch

from driving.dataset import DrivingDataset
from driving.selection import hardness, subset
from driving.training import fit_state, fit_visual

METHODS = ("random", "hard", "tournament", "diversity", "diverse_hard")
MINING = {"hard", "tournament", "diverse_hard"}


def grouped_assignment(components: dict[str, str], n_folds: int) -> dict[str, str]:
    """Greedy size balancing with each spatial component entirely in one fold."""
    sizes = Counter(components.values())
    if not 2 <= n_folds <= len(sizes):
        raise ValueError("Insufficient spatial groups for the requested folds")
    load = [0] * n_folds
    owners = {}
    for group in sorted(sizes, key=lambda k: (-sizes[k], k)):
        fold = load.index(min(load))
        owners[group] = str(fold)
        load[fold] += sizes[group]
    return {log: owners[group] for log, group in components.items()}


def _draw(options, rng, scores):
    pair = rng.sample(options, min(2, len(options)))
    return pair[0] if scores is None else max(pair, key=scores.__getitem__)


def diverse_order(pool, pilot, rest, take, seed, scores=None):
    """Favor underrepresented scenes, then maximize newly covered history frames."""
    rows = pool.windows
    counts = Counter(rows[i].scene for i in pilot)
    frames = {t for i in pilot for t in rows[i].camera_tokens}
    remaining = defaultdict(list)
    for i in rest:
        remaining[rows[i].scene].append(i)
    scene_rng = Random(seed + 10000)
    draw_rng = Random(seed + 20000)
    chosen = []
    for _ in range(take):
        minimum = min(counts[s] for s in remaining)
        scene = scene_rng.choice([s for s in remaining if counts[s] == minimum])
        candidates = remaining[scene]
        overlap = {i: sum(t in frames for t in rows[i].camera_tokens) for i in candidates}
        fewest = min(overlap.values())
        eligible = [i for i in candidates if overlap[i] == fewest]
        winner = _draw(eligible, draw_rng, scores)
        chosen.append(winner)
        counts[scene] += 1
        frames.update(rows[winner].camera_tokens)
        candidates.remove(winner)
        if not candidates:
            del remaining[scene]
    return chosen


def rank(pool, pilot, rest, take, seed, scores, method):
    if method == "random":
        return rest[:take]
    if method == "hard":
        return sorted(rest, key=scores.__getitem__, reverse=True)[:take]
    if method == "tournament":
        remaining = rest.copy()
        rng = Random(seed + 20000)
        chosen = []
        for _ in range(take):
            winner = _draw(remaining, rng, scores)
            remaining.remove(winner)
            chosen.append(winner)
        return chosen
    if method in ("diversity", "diverse_hard"):
        losses = scores if method == "diverse_hard" else None
        return diverse_order(pool, pilot, rest, take, seed, losses)
    raise ValueError("Unknown selector")


def paired_orders(pool: DrivingDataset, config, policy, seed, mode):
    """Compute the common pilot once. Returned indices always address this fold's pool."""
    n, budget = policy["pilot_size"], max(policy["budgets"])
    if not 0 < n < min(policy["budgets"]) <= budget <= len(pool):
        raise ValueError("Invalid pilot or subset budget")
    if len({w.anchor_token for w in pool.windows}) != len(pool):
        raise ValueError("Duplicate training windows")
    if mode not in ("fused", "state"):
        raise ValueError("Unsupported pilot architecture")
    order = list(range(len(pool)))
    Random(seed).shuffle(order)
    pilot, rest = order[:n], order[n:]
    cfg = {**config, "epochs": policy["pilot_steps"], "batch_size": n}
    args = (subset(pool, pilot), cfg, seed, torch.device(config["device"]))
    start = perf_counter()
    model, stats = fit_state(*args) if mode == "state" else fit_visual(*args, mode)
    trained = perf_counter()
    values = hardness(model, subset(pool, rest), config["batch_size"])
    scores = dict(zip(rest, values, strict=True))
    scored = perf_counter()
    if stats["updates"] != policy["pilot_steps"]:
        raise RuntimeError("Invalid pilot budget")
    info = {
        "seed": seed,
        "pilot": pilot,
        "updates": stats["updates"],
        "pilot_seconds": trained - start,
        "scoring_seconds": scored - trained,
        "loss_by_index": scores,
        "ranking_seconds": {},
    }
    orders = {}
    for method in METHODS:
        start = perf_counter()
        chosen = rank(pool, pilot, rest, budget - n, seed, scores, method)
        info["ranking_seconds"][method] = perf_counter() - start
        orders[method] = pilot + chosen
        if len(orders[method]) != budget or len(set(orders[method])) != budget:
            raise RuntimeError("Unique budget violated")
    return orders, info
