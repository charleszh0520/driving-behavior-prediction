"""Separate source balancing and history overlap in the fixed-budget AV2 study."""

from collections import Counter, defaultdict
from random import Random
from time import perf_counter

from driving.diversity import paired_orders
from driving.selection import subset

ARMS = ("tournament", "scene", "temporal", "both", "local")
COMPARISONS = (
    ("scene", "tournament"),
    ("temporal", "tournament"),
    ("both", "tournament"),
    ("both", "scene"),
    ("scene", "local"),
)


def log_order(logs, fold, draw, seed):
    """Each consecutive block of four draws uses each quarter as the first quarter."""
    ordered = sorted(set(logs))
    if not ordered or len(ordered) % 4:
        raise ValueError("Expected equal log quarters")
    block, quarter = divmod(draw, 4)
    Random(seed + 100 * fold + block).shuffle(ordered)
    start = quarter * (len(ordered) // 4)
    return ordered[start:] + ordered[:start]


def training_pool(train, fold, draw, size, seed):
    sizes = Counter(w.scene for w in train.windows)
    if len(sizes) != 96 or set(sizes.values()) != {24} or size not in (24, 48, 96):
        raise ValueError("Unexpected AV2 training inventory")
    chosen = set(log_order(sizes, fold, draw, seed)[:size])
    return subset(train, [i for i, w in enumerate(train.windows) if w.scene in chosen])


def constrained(rows, pilot, scores, budget, seed, arm):
    """Use one shared loss table. Track strict reductions in the candidate set."""
    if arm not in ("scene", "temporal", "both", "local"):
        raise ValueError("Unknown ablation")
    remaining = list(scores)
    by_log = defaultdict(list)
    for i in remaining:
        by_log[rows[i].scene].append(i)
    counts = Counter(rows[i].scene for i in pilot)
    covered = {t for i in pilot for t in rows[i].camera_tokens}
    source_rng = Random(seed + 10000)
    pair_rng = Random(seed + 20000)
    order = pilot.copy()
    trace = {"quota": [], "overlap": [], "singleton": []}
    while len(order) < budget:
        quota = False
        if arm in ("scene", "both"):
            minimum = min(counts[s] for s in by_log)
            eligible_logs = [s for s in by_log if counts[s] == minimum]
            quota = len(eligible_logs) < len(by_log)
            options = by_log[source_rng.choice(eligible_logs)]
        elif arm == "local":
            options = by_log[rows[source_rng.choice(remaining)].scene]
        else:
            options = remaining
        before = len(options)
        if arm in ("temporal", "both"):
            overlaps = {i: len(covered.intersection(rows[i].camera_tokens)) for i in options}
            lowest = min(overlaps.values())
            options = [i for i in options if overlaps[i] == lowest]
        trace["quota"].append(quota)
        trace["overlap"].append(len(options) < before)
        trace["singleton"].append(len(options) == 1)
        pair = pair_rng.sample(options, min(2, len(options)))
        winner = max(pair, key=scores.__getitem__)
        scene = rows[winner].scene
        counts[scene] += 1
        covered.update(rows[winner].camera_tokens)
        order.append(winner)
        remaining.remove(winner)
        by_log[scene].remove(winner)
        if not by_log[scene]:
            del by_log[scene]
    return order, trace


def ablate(pool, config, policy, seed, mode):
    original, info = paired_orders(pool, config, policy, seed, mode)
    pilot = info["pilot"]
    orders = {"tournament": original["tournament"]}
    traces = {}
    budget = max(policy["budgets"])
    times = {"tournament": info["ranking_seconds"]["tournament"]}
    for arm in ARMS[1:]:
        start = perf_counter()
        orders[arm], traces[arm] = constrained(
            pool.windows, pilot, info["loss_by_index"], budget, seed, arm
        )
        times[arm] = perf_counter() - start
    info["ranking_seconds"] = times
    if orders["both"] != original["diverse_hard"]:
        raise RuntimeError("Combined order departed from the original selector")
    paths = [[pool.windows[i].scene for i in orders[k]] for k in ("scene", "both")]
    if paths[0] != paths[1]:
        raise RuntimeError("Scene and Both must follow exactly the same source sequence")
    n = len({w.scene for w in pool.windows})
    if orders["both"][:n] != orders["scene"][:n]:
        raise RuntimeError("Overlap affected a previously unseen log")
    return orders, traces, info


def diagnostics(orders, traces, pilot_size, budget):
    n = budget - pilot_size
    if n <= 0:
        raise ValueError("Expected positive post-pilot budget")
    report = {
        arm: {key: sum(indicators[:n]) for key, indicators in trace.items()}
        for arm, trace in traces.items()
    }
    report["steps"] = n
    for arm, ref in COMPARISONS:
        left, right = (orders[m][pilot_size:budget] for m in (arm, ref))
        report[f"{arm}_vs_{ref}"] = {
            "different_steps": sum(x != y for x, y in zip(left, right, strict=True)),
            "replaced": len(set(left) - set(right)),
        }
    return report
