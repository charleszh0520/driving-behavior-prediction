"""Conditional, source-paired inference for the subset comparison."""

import numpy as np


def source_weights(groups, repeats, seed):
    labels, group_ids = np.unique(groups, return_inverse=True)
    n = len(labels)
    if not n or repeats <= 0:
        raise ValueError("Need sources and positive bootstrap count")
    counts = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=repeats)
    return group_ids, np.vstack([np.ones(n, dtype=int), counts])


def score_draws(truth, predictions, group_ids, weights):
    """Return [original + resamples, runs] using the original supported class set."""
    y = np.asarray(truth)
    pred = np.asarray(predictions)
    if (
        pred.ndim != 2
        or pred.shape[1:] != y.shape
        or y.shape != group_ids.shape
        or not np.isin(y, (0, 1, 2)).all()
        or not np.isin(pred, (0, 1, 2)).all()
    ):
        raise ValueError("Misaligned predictions or invalid classes")
    tables = np.zeros((weights.shape[1], len(pred), 3, 3), dtype=np.int32)
    np.add.at(tables, (group_ids, np.arange(len(pred))[:, None], y, pred), 1)
    matrices = (weights @ tables.reshape(len(tables), -1)).reshape(len(weights), len(pred), 3, 3)
    denom = matrices.sum(-1) + matrices.sum(-2)
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return f1[..., np.unique(y)].mean(axis=-1)


def contrast(candidate, reference, fit_count, min_wins):
    """Selection seeds are the rows. The final fit seeds are paired within each row."""
    diff = candidate - reference
    matrix = diff[0].reshape(-1, fit_count)
    draws = matrix.mean(1)
    fits = matrix.mean(0)
    interval = np.quantile(diff[1:].mean(1), [0.025, 0.975])
    wins = int((draws > 0).sum())
    return {
        "mean": float(matrix.mean()),
        "interval": interval.tolist(),
        "selection_deltas": draws.tolist(),
        "fit_deltas": fits.tolist(),
        "wins": wins,
        "ties": int((draws == 0).sum()),
        "pair_wins": int((matrix > 0).sum()),
        "passed": bool(
            matrix.mean() > 0 and wins >= min_wins and fits.min() > 0 and interval[0] > 0
        ),
    }
