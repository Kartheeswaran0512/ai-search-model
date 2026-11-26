"""
Classification-only cross-entropy, for any number of classes.

    loss = -log(probability the model gave to the correct class)

Same stable log-softmax as the Search Model's loss.py; only the fixed
"4 intents" shape check is replaced by the logits' own length.
"""

import numpy as np

from loss import check_target, log_softmax


def classification_loss(logits, target):
    """
    logits:  (k,)  the head's logits
    target:  int   the correct class ID

    Returns loss, log_probabilities, probabilities, target.
    """
    logits = np.asarray(logits, dtype=float)

    if logits.ndim != 1 or logits.shape[0] < 2:
        raise ValueError(f"Logits must have shape (k,) with k >= 2; got {logits.shape}")

    target = check_target(target, logits.shape[0], "Class target")

    log_probabilities = log_softmax(logits)

    return {
        "loss": float(-log_probabilities[target]),
        "log_probabilities": log_probabilities,
        "probabilities": np.exp(log_probabilities),
        "target": target,
    }
