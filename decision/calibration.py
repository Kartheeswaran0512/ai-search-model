"""
Temperature scaling and calibration metrics.

Temperature scaling
    calibrated = softmax(logits / T)

    T > 1 flattens the probabilities (less confident), T < 1 sharpens them.
    Dividing every logit by the same T never changes which class is largest,
    so the predicted label is exactly the same; only the confidence and the
    margin change.

    T is chosen on the VALIDATION set only, by minimizing the negative
    log-likelihood (the same cross-entropy used for training) over a fixed
    grid of T values. The test and holdout sets are never used.

What calibration does NOT do
    A calibrated model whose "0.80" really means right about 80% of the time
    on data like the validation set is still wrong 20% of the time. And the
    validation set is small and synthetic: calibration on it says little
    about real emails. Calibrated confidence is a better signal for review
    rules, not a guarantee of correctness.

Metrics (lower is better for all three)
    NLL    mean -log p(correct class)
    Brier  mean squared distance between the probability vector and the one-hot answer
    ECE    expected calibration error: group predictions into confidence bins,
           and average |accuracy - mean confidence| per bin, weighted by bin size.
           With few examples per bin it is noisy; read it together with the
           reliability table, not alone.
"""

import numpy as np

from loss import log_softmax


# Fixed, data-independent grid: 0.05 .. 20, evenly spaced in log space
TEMPERATURE_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 601))


def scaled_probabilities(logits, temperature=1.0):
    """softmax(logits / T) for one (k,) row or many (m, k) rows."""
    if not temperature > 0:
        raise ValueError("temperature must be greater than 0")

    return np.exp(log_softmax(np.asarray(logits, dtype=float) / temperature, axis=-1))


def negative_log_likelihood(logits, targets, temperature=1.0):
    logits = np.asarray(logits, dtype=float)
    targets = np.asarray(targets, dtype=int)

    if logits.ndim != 2 or logits.shape[0] != targets.shape[0] or logits.shape[0] == 0:
        raise ValueError("Need logits (m, k) and one target per row, m >= 1")

    log_probabilities = log_softmax(logits / temperature, axis=-1)

    return float(-log_probabilities[np.arange(len(targets)), targets].mean())


def fit_temperature(logits, targets, grid=TEMPERATURE_GRID):
    """The grid T with the lowest NLL. Ties go to the smaller T (first in the grid)."""
    losses = [negative_log_likelihood(logits, targets, t) for t in grid]

    return float(grid[int(np.argmin(losses))])


def brier_score(probabilities, targets):
    probabilities = np.asarray(probabilities, dtype=float)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(targets)), targets] = 1.0

    return float(((probabilities - one_hot) ** 2).sum(axis=1).mean())


def reliability_table(probabilities, targets, bins=10):
    """
    One row per equal-width confidence bin (0-0.1, 0.1-0.2, ...):
    count, mean confidence, accuracy. Empty bins have count 0 and None values.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=int)

    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    edges = np.linspace(0.0, 1.0, bins + 1)

    rows = []

    for i in range(bins):
        low, high = edges[i], edges[i + 1]
        # last bin includes 1.0
        inside = (confidence > low) & (confidence <= high) if i > 0 else (confidence >= low) & (confidence <= high)

        count = int(inside.sum())
        rows.append({
            "low": float(low),
            "high": float(high),
            "count": count,
            "confidence": float(confidence[inside].mean()) if count else None,
            "accuracy": float(correct[inside].mean()) if count else None,
        })

    return rows


def expected_calibration_error(probabilities, targets, bins=10):
    rows = reliability_table(probabilities, targets, bins)
    total = sum(row["count"] for row in rows)

    if total == 0:
        return None

    return float(sum(row["count"] / total * abs(row["accuracy"] - row["confidence"])
                     for row in rows if row["count"]))


def calibration_summary(logits, targets, temperature=1.0, bins=10):
    """NLL, Brier, ECE, accuracy, mean confidence and the reliability table at temperature T."""
    probabilities = scaled_probabilities(logits, temperature)
    targets = np.asarray(targets, dtype=int)

    return {
        "temperature": float(temperature),
        "nll": negative_log_likelihood(logits, targets, temperature),
        "brier": brier_score(probabilities, targets),
        "ece": expected_calibration_error(probabilities, targets, bins),
        "accuracy": float((probabilities.argmax(axis=1) == targets).mean()),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "reliability": reliability_table(probabilities, targets, bins),
    }
