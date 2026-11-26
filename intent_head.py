"""
Intent head: the whole query -> one of the INTENT_LABELS.

    Transformer output   (n, d)    one row per token
    keep real tokens     (r, d)    drop <PAD> rows using the padding mask
    mean of the rows     (d,)      one vector for the whole query
    @ W + b              (4,)      one score (logit) per intent
    softmax              (4,)      probabilities that add up to 1
    largest              "job_search" / "greeting" / "help" / "unknown"

Why the mean: the intent belongs to the whole sentence, not one word, so
every real token gets an equal vote. <PAD> rows are left out; otherwise
adding padding would change the average and the answer.

Untrained: W is random, so the predicted intent is random too.
"""

import numpy as np

from attention import softmax
from labels import INTENT_LABELS, NUM_INTENTS
from transformer import check_dimension, check_rows


def mean_pool(H, mask=None):
    """
    Average the rows of H where mask is True. (n, d) -> (d,)

    With no mask every row counts.
    """
    H = np.asarray(H, dtype=float)

    if H.ndim != 2 or H.shape[0] == 0:
        raise ValueError(f"H must be 2-D with at least one row; got shape {H.shape}")

    if mask is None:
        return H.mean(axis=0)

    mask = np.asarray(mask)

    if mask.shape != (H.shape[0],):
        raise ValueError(f"mask must have one entry per row, shape ({H.shape[0]},); got {mask.shape}")

    mask = mask.astype(bool)

    if not mask.any():
        raise ValueError("mask hides every row; there is nothing to average")

    return H[mask].mean(axis=0)


class IntentHead:

    def __init__(self, input_dim, seed=None):
        """
        input_dim: width of each Transformer output row
        seed:      fixed seed -> same W every time
        """
        check_dimension("input_dim", input_dim)

        self.input_dim = input_dim
        self.num_intents = NUM_INTENTS

        random = np.random.default_rng(seed)

        self.W = random.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, NUM_INTENTS))
        self.b = np.zeros(NUM_INTENTS)

    def steps(self, H, mask=None):
        H = check_rows(H, self.input_dim)

        pooled = mean_pool(H, mask)
        logits = pooled @ self.W + self.b
        probabilities = softmax(logits)
        intent_id = int(np.argmax(probabilities))

        return {
            "pooled": pooled,
            "logits": logits,
            "probabilities": probabilities,
            "intent_id": intent_id,
            "intent": INTENT_LABELS[intent_id],
        }

    def predict(self, H, mask=None):
        """(label, probabilities)"""
        result = self.steps(H, mask)

        return result["intent"], result["probabilities"]
