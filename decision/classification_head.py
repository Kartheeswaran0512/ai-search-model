"""
Classification head: the whole text -> one of num_classes labels.

The same arithmetic as the Search Model's IntentHead, but the number of
classes is a parameter instead of the 4 search intents:

    Transformer output   (n, d)    one row per token
    mean of real rows    (d,)      <PAD> rows left out (intent_head.mean_pool)
    @ W + b              (k,)      one score (logit) per class
    softmax              (k,)      probabilities that add up to 1
    largest              class ID

Untrained: W is random, so the predicted class is random too.
"""

import numpy as np

from attention import softmax
from intent_head import mean_pool
from transformer import check_dimension, check_rows


class ClassificationHead:

    def __init__(self, input_dim, num_classes, seed=None):
        """
        input_dim:    width of each Transformer output row
        num_classes:  number of output classes (at least 2)
        seed:         fixed seed -> same W every time
        """
        check_dimension("input_dim", input_dim)
        check_dimension("num_classes", num_classes)

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")

        self.input_dim = input_dim
        self.num_classes = num_classes

        random = np.random.default_rng(seed)

        self.W = random.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, num_classes))
        self.b = np.zeros(num_classes)

    def steps(self, H, mask=None):
        H = check_rows(H, self.input_dim)

        pooled = mean_pool(H, mask)
        logits = pooled @ self.W + self.b
        probabilities = softmax(logits)

        return {
            "pooled": pooled,
            "logits": logits,
            "probabilities": probabilities,
            "class_id": int(np.argmax(probabilities)),
        }
