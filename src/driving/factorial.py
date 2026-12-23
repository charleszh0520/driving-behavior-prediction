"""Paired log selection and whole-log bootstrap for the two-by-two comparisons."""

from collections import Counter
from random import Random

import numpy as np

from driving.state import CLASSES


def matched_draws(pairs, draws, seed):
    """Consecutive draws are complements so every window has the same marginal weight."""
    if draws < 2 or draws % 2 or not pairs:
        raise ValueError("Need pairs and a positive even draw count")
    logs = set()
    for pair in pairs:
        if len(pair) != 2 or any(len(b) != 4 for b in pair):
            raise ValueError("Expected two blocks of four")
        if len({(w.longitudinal, w.lateral) for b in pair for w in b}) != 1:
            raise ValueError("Mismatch in joint behavior")
        for block in pair:
            scene = block[0].scene
            if scene in logs or any(w.scene != scene for w in block):
                raise ValueError("Expected distinct logs")
            logs.add(scene)
    rng = Random(seed)
    for _ in range(draws // 2):
        plans = [(rng.randrange(2), rng.randrange(2), rng.randrange(2)) for _ in pairs]
        for offset in (0, 1):
            low, high = [], []
            for pair, (which, i, j) in zip(pairs, plans, strict=True):
                low.extend(pair[which ^ offset])
                for block, half in zip(pair, (i, j), strict=True):
                    a = 2 * (half ^ offset)
                    high.extend(block[a : a + 2])
            yield {"low": low, "high": high}


def per_log_confusion(rows, predictions, h):
    """Return [run, log, truth, prediction], retaining the joint resampling unit."""
    n = len(rows)
    y = np.array([getattr(w, h) for w in rows])
    logs, idx = np.unique([w.scene for w in rows], return_inverse=True)
    guesses = np.asarray(predictions)
    if guesses.ndim != 2 or guesses.shape[1] != n or not np.isin(guesses, [0, 1, 2]).all():
        raise ValueError("Misaligned predictions")
    matrices = np.zeros((len(guesses), len(logs), 3, 3), dtype=np.int32)
    np.add.at(matrices, (np.arange(len(guesses))[:, None], idx[None, :], y[None, :], guesses), 1)
    return matrices


def fixed_f1(matrices):
    diag = 2 * np.diagonal(matrices, axis1=-2, axis2=-1)
    denom = matrices.sum(-2) + matrices.sum(-1)
    return np.divide(diag, denom, where=denom != 0, out=np.zeros_like(diag, dtype=float)).mean(-1)


def effects(scores):
    low = scores["low_fused"] - scores["low_state"]
    high = scores["high_fused"] - scores["high_state"]
    return {
        "low_lift": low,
        "high_lift": high,
        "interaction": high - low,
        "state_gain": scores["high_state"] - scores["low_state"],
        "fused_gain": scores["high_fused"] - scores["low_fused"],
        "low_vs_blank": scores["low_fused"] - scores["low_blank"],
        "high_vs_blank": scores["high_fused"] - scores["high_blank"],
    }


def paired_intervals(rows, runs, repeats=2000, seed=20261223):
    """Average per-fit metrics in each group bootstrap, never pool across training runs."""
    ids = Counter(w.scene for w in rows)
    n = len(ids)
    counts = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=repeats)
    weights = np.vstack([np.ones(n, dtype=int), counts])
    result = {}
    for h in CLASSES:
        scores = {}
        for condition in runs[0]["conditions"]:
            guesses = [run["conditions"][condition]["predictions"][h] for run in runs]
            tables = per_log_confusion(rows, guesses, h)
            pooled = np.einsum("bl,rlij->brij", weights, tables, optimize=True)
            f1 = fixed_f1(pooled)
            saved = [run["conditions"][condition]["metrics"][h]["macro_f1_fixed"] for run in runs]
            np.testing.assert_allclose(f1[0], saved, atol=1e-12)
            scores[condition] = f1.mean(axis=1)
        result[h] = {
            k: {"estimate": float(v[0]), "interval": np.quantile(v[1:], [0.025, 0.975]).tolist()}
            for k, v in {**scores, **effects(scores)}.items()
        }
    return result
