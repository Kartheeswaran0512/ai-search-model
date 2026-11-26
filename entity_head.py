"""
Entity head: every token -> one of the ENTITY_LABELS (BIO tags).

    Transformer output   (n, d)     one row per token
    @ W + b              (n, 11)    one score per label, per token
    softmax (each row)   (n, 11)    probabilities per token
    largest per row      n tags     "B-ROLE", "O", ...

Row i of the output always belongs to token i: nothing is reordered,
pooled or dropped, so tags line up with tokens one to one.

<PAD> rows are still computed (it is the same multiplication), but their
tag is None, never a real label, so a <PAD> can never become an entity.

Untrained: W is random, so the tags are random too.
"""

import numpy as np

from attention import softmax
from labels import ENTITY_LABELS, NUM_ENTITY_LABELS
from transformer import check_dimension, check_rows


class EntityHead:

    def __init__(self, input_dim, seed=None):
        """
        input_dim: width of each Transformer output row
        seed:      fixed seed -> same W every time
        """
        check_dimension("input_dim", input_dim)

        self.input_dim = input_dim
        self.num_labels = NUM_ENTITY_LABELS

        random = np.random.default_rng(seed)

        self.W = random.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, NUM_ENTITY_LABELS))
        self.b = np.zeros(NUM_ENTITY_LABELS)

    def steps(self, H, mask=None):
        H = check_rows(H, self.input_dim)
        n = H.shape[0]

        if mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(mask)

            if mask.shape != (n,):
                raise ValueError(f"mask must have one entry per token, shape ({n},); got {mask.shape}")

            mask = mask.astype(bool)

        logits = H @ self.W + self.b
        probabilities = softmax(logits, axis=-1)
        best = np.argmax(probabilities, axis=-1)

        label_ids = [int(best[i]) if mask[i] else None for i in range(n)]
        tags = [ENTITY_LABELS[label_id] if label_id is not None else None for label_id in label_ids]

        return {
            "logits": logits,
            "probabilities": probabilities,
            "mask": mask,
            "label_ids": label_ids,
            "tags": tags,
        }

    def predict(self, H, mask=None):
        """(tags, probabilities). tags[i] is None for a <PAD> position."""
        result = self.steps(H, mask)

        return result["tags"], result["probabilities"]
