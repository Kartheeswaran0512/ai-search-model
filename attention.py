"""
Single-head scaled dot-product self-attention, in plain numpy.

    X  (one row per token: token embedding + positional encoding)
    |
    |   Q = X @ Wq      what each token is looking for
    |   K = X @ Wk      what each token offers to be found by
    |   V = X @ Wv      what each token hands over when it is picked
    |
    raw_scores    = Q @ K.T                     how well each query matches each key
    scaled_scores = raw_scores / sqrt(d_k)      keep the numbers in a sensible range
    weights       = softmax(scaled_scores)      each row becomes percentages that add up to 1
    output        = weights @ V                 each token's new vector: a weighted mix of V rows

A library analogy
    Every token is both a reader and a book.
    Query: the question the reader brings ("I need something that describes me").
    Key:   the label on each book's spine.
    Value: what is actually written inside the book.
    The reader compares its question with every label (Q . K), turns the
    matches into percentages (softmax), and leaves with a mix of the books'
    contents in those percentages (weights @ V).

What this is NOT
    The model does not understand English here. Wq, Wk and Wv start as
    random numbers, so which token "matches" which is random too. Training
    (a later phase) changes Wq, Wk and Wv until useful matches get high
    scores, for example "developer" matching "software". Attention itself
    is only the arithmetic below.

Shapes (sequence_length = n tokens):
    X        (n, input_dim)
    Wq/Wk/Wv (input_dim, attention_dim)
    Q, K, V  (n, attention_dim)
    Q @ K.T  (n, n)      row i = token i's query compared with every token's key
    weights  (n, n)      row i adds up to 1
    output   (n, attention_dim)
"""

import numpy as np

from tokenizer import PAD_ID


# -------------------------
# Softmax
# -------------------------

def softmax(scores, axis=-1):
    """
    Turn a row of scores into weights between 0 and 1 that add up to 1.

        softmax(x)_i = exp(x_i) / sum_j exp(x_j)

    Stable version: subtract the row's largest score first. The answer does
    not change, because exp(x_i - m) / sum_j exp(x_j - m) cancels the
    exp(-m) on top and bottom. But now the largest value inside exp() is 0,
    so exp() can never overflow: exp(1000) is infinity, exp(0) is 1.

    A score of -inf (a masked position) gives exp(-inf) = 0: zero weight.
    """
    scores = np.asarray(scores, dtype=float)

    row_max = np.max(scores, axis=axis, keepdims=True)

    if not np.all(np.isfinite(row_max)):
        raise ValueError("Every softmax row needs at least one finite score")

    exp_scores = np.exp(scores - row_max)

    return exp_scores / np.sum(exp_scores, axis=axis, keepdims=True)


# -------------------------
# Padding mask
# -------------------------

def padding_mask(token_ids):
    """
    True for a real token, False for <PAD>.

        token IDs  [10, 18, 19, 0, 0]
        mask       [True, True, True, False, False]

    Attention uses it to stop every token from looking at the <PAD> places:
    their scores become -inf, so after softmax their weight is exactly 0.
    """
    return np.asarray(token_ids) != PAD_ID


# -------------------------
# The attention calculation
# -------------------------

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V

    Q, K:  (n, d_k)       V: (n, d_v)
    mask:  (n,) True for tokens that may be looked at, False for <PAD>

    Returns every step, so each matrix can be inspected:
        raw_scores     (n, n)  Q @ K.T
        scaled_scores  (n, n)  raw_scores / sqrt(d_k)
        masked_scores  (n, n)  scaled_scores with <PAD> columns set to -inf
        weights        (n, n)  softmax of each row
        output         (n, d_v)
    """
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)

    for name, matrix in [("Q", Q), ("K", K), ("V", V)]:
        if matrix.ndim != 2:
            raise ValueError(f"{name} must be 2-D (sequence_length, dim); got shape {matrix.shape}")

    if Q.shape[1] != K.shape[1]:
        raise ValueError(f"Q and K must have the same width to compare them; got {Q.shape[1]} and {K.shape[1]}")

    if K.shape[0] != V.shape[0]:
        raise ValueError(f"K and V need one row per token each; got {K.shape[0]} and {V.shape[0]}")

    d_k = K.shape[1]

    # Row i, column j = dot product of token i's query with token j's key.
    # K is (n, d_k); K.T is (d_k, n), so (n, d_k) @ (d_k, n) gives (n, n).
    raw_scores = Q @ K.T

    # A dot product adds up d_k products, so it grows with d_k. Dividing by
    # sqrt(d_k) keeps the scores near the same size whatever d_k is.
    scaled_scores = raw_scores / np.sqrt(d_k)

    masked_scores = scaled_scores

    if mask is not None:
        mask = np.asarray(mask)

        if mask.shape != (K.shape[0],):
            raise ValueError(f"mask must have one entry per token, shape ({K.shape[0]},); got {mask.shape}")

        mask = mask.astype(bool)

        if not mask.any():
            raise ValueError("mask hides every token; there is nothing to attend to")

        # Same mask for every row: column j is hidden from every query.
        masked_scores = np.where(mask[np.newaxis, :], scaled_scores, -np.inf)

    weights = softmax(masked_scores, axis=-1)

    # Row i of the output = sum over j of weights[i, j] * V[j]
    output = weights @ V

    return {
        "raw_scores": raw_scores,
        "scaled_scores": scaled_scores,
        "masked_scores": masked_scores,
        "weights": weights,
        "output": output,
    }


# -------------------------
# Self-attention with learned projections
# -------------------------

class SelfAttention:
    """
    One attention head with its own Wq, Wk, Wv.

    "Self" attention: Q, K and V all come from the same sentence X, so the
    tokens of one sentence look at each other.
    """

    def __init__(self, input_dim, attention_dim, seed=None):
        """
        input_dim:      width of each row of X (the embedding dimension)
        attention_dim:  width of Q, K and V (d_k)
        seed:           a fixed seed gives the same Wq, Wk, Wv every time
        """
        for name, value in [("input_dim", input_dim), ("attention_dim", attention_dim)]:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive whole number; got {value!r}")

        self.input_dim = input_dim
        self.attention_dim = attention_dim

        # Three separate random matrices. Spread 1/sqrt(input_dim) keeps
        # Q, K, V about as large as X, whatever input_dim is.
        random = np.random.default_rng(seed)
        spread = 1.0 / np.sqrt(input_dim)

        self.Wq = random.normal(0.0, spread, size=(input_dim, attention_dim))
        self.Wk = random.normal(0.0, spread, size=(input_dim, attention_dim))
        self.Wv = random.normal(0.0, spread, size=(input_dim, attention_dim))

    def project(self, X):
        """X (n, input_dim) -> Q, K, V, each (n, attention_dim)."""
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (sequence_length, input_dim); got shape {X.shape}")

        if X.shape[0] == 0:
            raise ValueError("X has no tokens")

        if X.shape[1] != self.input_dim:
            raise ValueError(f"X rows must have width {self.input_dim}; got {X.shape[1]}")

        Q = X @ self.Wq
        K = X @ self.Wk
        V = X @ self.Wv

        return Q, K, V

    def steps(self, X, mask=None):
        """Every matrix along the way: Q, K, V, scores, weights, output."""
        Q, K, V = self.project(X)

        result = scaled_dot_product_attention(Q, K, V, mask)

        return {"X": np.asarray(X, dtype=float), "Q": Q, "K": K, "V": V, **result}

    def forward(self, X, mask=None):
        """X (n, input_dim) -> output (n, attention_dim) and weights (n, n)."""
        result = self.steps(X, mask)

        return result["output"], result["weights"]


# -------------------------
# Building X for the demo
# -------------------------

def attention_input(token_embedding, positional_encoding, token_ids):
    """
    X = token embeddings + positional encoding, shape (n, embedding_dim).

    Token embeddings say which word; the positional encoding says where it
    is. Attention on its own ignores order (swapping two tokens just swaps
    their rows), so the position is added in before attention sees X.

    <PAD> rows are no longer zero after this (they get their position's
    numbers), which is why attention must use padding_mask().
    """
    if token_embedding.embedding_dim != positional_encoding.embedding_dim:
        raise ValueError(
            f"Token embeddings are {token_embedding.embedding_dim} wide but positions are "
            f"{positional_encoding.embedding_dim} wide; they must match to be added"
        )

    vectors = token_embedding.lookup(token_ids)

    return vectors + positional_encoding.for_length(len(vectors))


# -------------------------
# Old demo
# -------------------------

def self_attention(X, mask=None):
    """
    The original learning demo, kept so transformer.py still runs until it
    is rebuilt in Phase 5. It uses identity matrices (Q = K = V = X) and no
    sqrt(d_k) scaling, and only works for width 4. Use SelfAttention instead.
    """
    Wq = np.eye(4)
    Wk = np.eye(4)
    Wv = np.eye(4)

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    scores = Q @ K.T

    if mask is not None:
        scores = np.where(np.array(mask)[None, :] == 0, -1e9, scores)

    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))

    attention_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    return attention_weights @ V
