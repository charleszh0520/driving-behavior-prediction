"""Camera and pose aligned AV2 windows using the original behavior definitions."""

import itertools

from driving.trajectory import Observation, heading
from driving.windows import Window, WindowConfig, build_window, valid_anchors


def observations(log, record):
    result = []
    for frame in record["series"]:
        ns = frame["ns"]
        us = ns // 1000
        token = f"{log}/{ns}"
        x, y, _ = frame["xyz"]
        result.append(
            Observation(
                log,
                token,
                token,
                token,
                token + ".jpg",
                us,
                us,
                us,
                x,
                y,
                heading(frame["rotation"]),
            )
        )
    return result


def windows_for(table, cfg: WindowConfig):
    result = {}
    for log, record in table.items():
        rows = observations(log, record)
        result[log] = [build_window(rows, i, cfg) for i in valid_anchors(rows, cfg)]
    return result


def blocks(rows, size):
    """Contiguous anchors require the exact same four camera tokens across neighbors."""
    for i in range(len(rows) - size + 1):
        block = rows[i : i + size]
        if all(a.camera_tokens[1:] == b.camera_tokens[:-1] for a, b in itertools.pairwise(block)):
            yield block


def pick_block(options, log, salt):
    from hashlib import sha256

    return min(
        options, key=lambda block: sha256((salt + log + block[0].anchor_token).encode()).digest()
    )


def pair_logs(table, windows, config):
    """Use the first eligible same-city pair in the frozen source order per slot."""
    from itertools import combinations

    used = set()
    pairs = []
    for label in config["joint_pairs"]:
        eligible = {}
        for log, rows in windows.items():
            if log in used:
                continue
            choices = [
                block
                for block in blocks(rows, config["block_windows"])
                if all([w.longitudinal, w.lateral] == label for w in block)
            ]
            if choices:
                eligible[log] = pick_block(choices, log, config["salt"])
        for a, b in combinations(eligible, 2):
            if table[a]["city"] == table[b]["city"]:
                used.update((a, b))
                pairs.append([eligible[a], eligible[b]])
                break
        else:
            raise ValueError(f"Insufficient same-city logs for {label}")
    return pairs


def distance_m(a, b):
    import numpy as np

    if a["city"] != b["city"]:
        return float("inf")
    x, y = (np.asarray([r["xyz"][:2] for r in record["series"]]) for record in (a, b))
    return float(np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2).min())


def validation_blocks(table, windows, train_logs, config):
    picked = []
    for log, rows in windows.items():
        if log in train_logs:
            raise ValueError("Shared log between pool and validation")
        if any(distance_m(table[log], tr) < 100 for tr in train_logs.values()):
            continue
        options = list(blocks(rows, config["block_windows"]))
        if options:
            picked.append(pick_block(options, log, config["salt"]))
        if len(picked) == config["validation_logs"]:
            return picked
    raise ValueError("Insufficient validation logs")


def spatial_groups(records, separation=100):
    """Cluster nearby trajectories transitively, always within city coordinates."""
    owners = {key: key for key in records}
    for a, b in itertools.combinations(records, 2):
        if distance_m(records[a], records[b]) < separation and owners[a] != owners[b]:
            old = owners[b]
            owners = {k: owners[a] if v == old else v for k, v in owners.items()}
    return owners


def as_windows(block):
    return [
        Window(
            **{
                **row,
                "camera_tokens": tuple(row["camera_tokens"]),
                "filenames": tuple(row["filenames"]),
            }
        )
        for row in block
    ]
