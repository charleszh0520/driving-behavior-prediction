"""Compute fixed-order confusion matrices and support-aware scores."""

from collections.abc import Sequence

import numpy as np


def classification_metrics(
    actual: Sequence[int], predicted: Sequence[int], labels: tuple[str, ...]
) -> dict:
    """Confusion matrix rows are true labels. Undefined ratios serialize as null."""
    truth, guess = np.asarray(actual), np.asarray(predicted)
    k = len(labels)
    if truth.ndim != 1 or truth.size == 0 or truth.shape != guess.shape:
        raise ValueError("Expected nonempty, aligned class vectors")
    if any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= k for a in (truth, guess)):
        raise ValueError("Invalid class index")
    matrix = np.zeros((k, k), dtype=np.int64)
    np.add.at(matrix, (truth, guess), 1)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    per_class = {}
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        n = int(support[i])
        p = int(predicted_count[i])
        per_class[label] = {
            "support": n,
            "predicted": p,
            "precision": tp / p if p else None,
            "recall": tp / n if n else None,
            "f1": 2 * tp / (n + p) if n + p else None,
        }
    included = [label for label in labels if per_class[label]["support"]]
    return {
        "n": int(truth.size),
        "accuracy": float(matrix.trace() / truth.size),
        "macro_f1_supported": sum(per_class[name]["f1"] for name in included) / len(included),
        "supported_classes": included,
        "macro_f1_fixed": sum(row["f1"] or 0.0 for row in per_class.values()) / k,
        "classes": list(labels),
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }
