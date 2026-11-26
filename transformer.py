"""
One Transformer encoder block (post-normalization), in plain numpy.

    X                       (n, d)   token embeddings + positional encoding
    |
    attention_output = SelfAttention(X, mask)          (n, d)
    residual_1       = X + attention_output            (n, d)
    norm_1           = LayerNorm1(residual_1)          (n, d)
    |
    ffn_hidden       = relu(norm_1 @ W1 + b1)          (n, hidden)
    ffn_output       = ffn_hidden @ W2 + b2            (n, d)
    residual_2       = norm_1 + ffn_output             (n, d)
    output           = LayerNorm2(residual_2)          (n, d)

The output has the same shape as the input: one vector per token, but each
vector has now been mixed with the other tokens (attention) and reshaped by
a small per-token network (feed-forward).

Post-norm means LayerNorm comes AFTER each "add" step, as in the original
Transformer paper. (Pre-norm, which normalizes before attention and the
FFN, is a different design and is not used here.)

Untrained: every weight is random. This block does not understand job
queries, does not know "developer" relates to "software", and extracts
nothing. It only proves the shapes and arithmetic are right.
"""

import numpy as np

from attention import SelfAttention


def check_dimension(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive whole number; got {value!r}")


def check_rows(X, width):
    """X must be (n, width) with at least one token."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError(f"Input must be 2-D (sequence_length, {width}); got shape {X.shape}")

    if X.shape[0] == 0:
        raise ValueError("Input has no tokens")

    if X.shape[1] != width:
        raise ValueError(f"Input rows must have width {width}; got {X.shape[1]}")

    return X


# -------------------------
# Layer normalization
# -------------------------

class LayerNorm:
    """
    Normalize each token's vector on its own.

    For one row x = [x1, x2, ..., xd]:

        mean      = (x1 + ... + xd) / d                 the row's average value
        variance  = ((x1-mean)^2 + ... + (xd-mean)^2) / d
                                                        how spread out the values are
        normalized = (x - mean) / sqrt(variance + epsilon)
                                                        now mean 0, variance 1
        output     = gamma * normalized + beta

    Why: after adding things together (the residual step) some rows can end
    up with big numbers and some with small ones. Normalizing puts every
    row on the same scale, so the next layer always gets inputs of a
    familiar size. This matters most during training.

    Why per row: each row is one token. Normalizing across the whole
    sentence would make one token's numbers depend on how long the sentence
    is and what the other tokens are. Per row, each token is scaled only by
    its own values.

    Why epsilon: a row whose values are all the same has variance 0, and
    dividing by sqrt(0) is division by zero. The tiny epsilon keeps the
    bottom above zero; such a row just becomes all zeros.

    Why gamma and beta: forcing mean 0 and variance 1 might throw away a
    scale the model needs. gamma (a multiplier per column) and beta (a shift
    per column) let training choose a different scale and centre. They
    start as ones and zeros, which changes nothing.
    """

    def __init__(self, dim, epsilon=1e-5):
        check_dimension("dim", dim)

        if not epsilon > 0:
            raise ValueError("epsilon must be greater than 0")

        self.dim = dim
        self.epsilon = epsilon
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)

    def normalize(self, X):
        """(X - mean) / sqrt(variance + epsilon), before gamma and beta."""
        X = check_rows(X, self.dim)

        mean = np.mean(X, axis=1, keepdims=True)
        variance = np.mean((X - mean) ** 2, axis=1, keepdims=True)

        return (X - mean) / np.sqrt(variance + self.epsilon)

    def forward(self, X):
        return self.gamma * self.normalize(X) + self.beta


# -------------------------
# Feed-forward network
# -------------------------

def relu(values):
    """Keep positive numbers, turn negative numbers into 0."""
    return np.maximum(0.0, values)


class FeedForward:
    """
    FFN(x) = relu(x @ W1 + b1) @ W2 + b2, applied to every token row separately.

        x       (n, d)
        W1      (d, hidden)     widen: each token gets `hidden` new features
        b1      (hidden,)
        relu    keeps only positive features, so the network is not just
                one big multiplication (two matrix multiplications in a row
                with nothing between them would equal a single one)
        W2      (hidden, d)     narrow back to d, so the residual add works
        b2      (d,)
        output  (n, d)

    Attention mixes information BETWEEN tokens. The FFN works on each token
    alone: the same W1, W2 for every row, and no row sees another row.
    """

    def __init__(self, dim, hidden_dim, seed=None):
        check_dimension("dim", dim)
        check_dimension("hidden_dim", hidden_dim)

        self.dim = dim
        self.hidden_dim = hidden_dim

        # Random weights, spread 1/sqrt(inputs) as in Phase 4. Biases start at 0.
        random = np.random.default_rng(seed)

        self.W1 = random.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = random.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, dim))
        self.b2 = np.zeros(dim)

    def steps(self, X):
        X = check_rows(X, self.dim)

        before_relu = X @ self.W1 + self.b1
        hidden = relu(before_relu)
        output = hidden @ self.W2 + self.b2

        return {"before_relu": before_relu, "hidden": hidden, "output": output}

    def forward(self, X):
        return self.steps(X)["output"]


# -------------------------
# The encoder block
# -------------------------

class TransformerEncoderBlock:
    """
    SelfAttention -> add -> LayerNorm -> FeedForward -> add -> LayerNorm.

        block = TransformerEncoderBlock(embedding_dim=4, seed=0)
        output = block.forward(X, padding_mask(token_ids))
    """

    def __init__(self, embedding_dim, attention_dim=None, ffn_hidden_dim=None, epsilon=1e-5, seed=None):
        """
        embedding_dim:   width of X (and of the output)
        attention_dim:   width of Q, K, V. Defaults to embedding_dim and must
                         equal it, because X + attention_output needs equal widths.
        ffn_hidden_dim:  width inside the FFN. Defaults to 4 * embedding_dim,
                         the ratio the original Transformer used.
        seed:            fixed seed -> same weights every time. Attention uses
                         seed, the FFN uses seed + 1, so they are not copies.
        """
        check_dimension("embedding_dim", embedding_dim)

        if attention_dim is None:
            attention_dim = embedding_dim

        if ffn_hidden_dim is None:
            ffn_hidden_dim = 4 * embedding_dim

        check_dimension("attention_dim", attention_dim)
        check_dimension("ffn_hidden_dim", ffn_hidden_dim)

        if attention_dim != embedding_dim:
            raise ValueError(
                f"attention_dim ({attention_dim}) must equal embedding_dim ({embedding_dim}): "
                f"the residual X + attention_output adds them row by row"
            )

        self.embedding_dim = embedding_dim
        self.attention_dim = attention_dim
        self.ffn_hidden_dim = ffn_hidden_dim

        self.attention = SelfAttention(embedding_dim, attention_dim, seed=seed)
        self.norm_1 = LayerNorm(embedding_dim, epsilon)
        self.feed_forward = FeedForward(embedding_dim, ffn_hidden_dim, seed=None if seed is None else seed + 1)
        self.norm_2 = LayerNorm(embedding_dim, epsilon)

    def steps(self, X, mask=None):
        """Every matrix along the way, for inspection and tests."""
        X = check_rows(X, self.embedding_dim)

        attention = self.attention.steps(X, mask)
        attention_output = attention["output"]

        # Residual 1: keep the original X and add what attention found.
        # "+" makes a new array, so X itself is never changed.
        residual_1 = X + attention_output
        norm_1 = self.norm_1.forward(residual_1)

        ffn = self.feed_forward.steps(norm_1)

        # Residual 2: keep norm_1 and add what the FFN found.
        residual_2 = norm_1 + ffn["output"]
        output = self.norm_2.forward(residual_2)

        return {
            "X": X,
            "attention": attention,
            "attention_output": attention_output,
            "residual_1": residual_1,
            "norm_1": norm_1,
            "ffn_hidden": ffn["hidden"],
            "ffn_output": ffn["output"],
            "residual_2": residual_2,
            "output": output,
        }

    def forward(self, X, mask=None):
        """X (n, embedding_dim) -> output (n, embedding_dim)."""
        return self.steps(X, mask)["output"]
