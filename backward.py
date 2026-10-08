r"""
Backpropagation: how much each weight is to blame for the loss.

For every trainable number w, the gradient dL/dw says: "if w went up a
tiny bit, the loss would change by this much per unit". Training (a later
phase) will nudge each weight against its gradient. This file only
computes the gradients; it changes no weights.

The chain rule, run backwards through the forward pass:

    total_loss = intent_loss + entity_weight * entity_loss
        |                           |
    d_intent_logits (4,)        d_entity_logits (n, 11)     p - one_hot(target)
        |                           |
    intent head backward        entity head backward        dW, db, and dH for each
        |                           |
    mean-pool backward              |
        |                           |
      dH_intent (n, d)   +   dH_entity (n, d)     both heads read the same H,
                   \       /                      so their gradients ADD
                   dH (n, d)
                       |
    LayerNorm 2 backward                          dgamma2, dbeta2
                       |
    residual 2:  d(norm_1) = d(residual_2) + FFN backward(d(residual_2))
                       |                          dW1, db1, dW2, db2
    LayerNorm 1 backward                          dgamma1, dbeta1
                       |
    residual 1:  dX = d(residual_1) + attention backward(d(residual_1))
                       |                          dWq, dWk, dWv
    positional encoding: fixed numbers, so dX passes straight through
                       |
    embedding backward: add each token's dX into its row   d(embedding matrix)

A residual "X + f(X)" sends the gradient down two roads, straight to X and
through f, and the two are added: that is why every "+" in the forward
pass becomes a "+" of gradients here.
"""

import numpy as np

from loss import entity_loss, intent_loss, joint_loss
from tokenizer import PAD_ID
from attention import padding_mask


# -------------------------
# Forward pass that keeps every step
# -------------------------

def forward(model, token_ids):
    """
    Same computation as SearchModel.predict(), from token IDs, keeping every
    intermediate the backward pass needs.
    """
    token_ids = list(token_ids)

    if not token_ids:
        raise ValueError("Need at least one token")

    mask = padding_mask(token_ids)
    token_vectors = model.embedding.lookup(token_ids)
    X = token_vectors + model.positions.for_length(len(token_ids))
    block = model.block.steps(X, mask)
    H = block["output"]

    return {
        "token_ids": token_ids,
        "mask": mask,
        "token_vectors": token_vectors,
        "X": X,
        "block": block,
        "H": H,
        "intent": model.intent_head.steps(H, mask),
        "entity": model.entity_head.steps(H, mask),
    }


# -------------------------
# Softmax + cross-entropy
# -------------------------

def intent_logits_gradient(probabilities, target):
    """
    d(intent_loss)/d(logits) = probabilities - one_hot(target)      (4,)

    Why so simple: loss = -log_softmax(logits)[target]. Differentiating
    gives -1 at the target (from the -logits[target] part) plus
    softmax(logits) everywhere (from the log-sum-exp part).
    """
    gradient = np.array(probabilities, dtype=float)
    gradient[target] -= 1.0

    return gradient


def entity_logits_gradient(probabilities, targets, counted):
    """
    d(entity_loss)/d(logits)                                        (n, 11)

    entity_loss is the MEAN over counted tokens, so each counted row is
    (probabilities - one_hot) / count. Rows that did not count (<PAD> or
    IGNORE_INDEX) are exactly zero: they were not in the loss.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    counted = np.asarray(counted, dtype=bool)
    targets = np.asarray(targets)

    gradient = np.zeros_like(probabilities)
    count = int(counted.sum())

    if count == 0:
        return gradient

    positions = np.flatnonzero(counted)
    gradient[positions] = probabilities[positions]
    gradient[positions, targets[positions]] -= 1.0

    return gradient / count


# -------------------------
# Heads
# -------------------------

def mean_pool_backward(d_pooled, mask):
    """
    pooled = mean of the N real rows, so each real row gets d_pooled / N
    and every <PAD> row gets 0.                                     (n, d)
    """
    mask = np.asarray(mask, dtype=bool)
    count = int(mask.sum())

    if count == 0:
        raise ValueError("mask hides every row; mean pooling had nothing to average")

    d_rows = np.zeros((mask.shape[0], np.shape(d_pooled)[0]))
    d_rows[mask] = np.asarray(d_pooled) / count

    return d_rows


def intent_head_backward(W, pooled, d_logits, mask):
    """
    Forward: logits = pooled @ W + b,   pooled = mean(H[real rows])

    dW = outer(pooled, d_logits)     (d, 4)
    db = d_logits                    (4,)
    dH = mean-pool backward of (W @ d_logits)     (n, d)
    """
    d_logits = np.asarray(d_logits, dtype=float)

    dW = np.outer(pooled, d_logits)
    db = d_logits.copy()
    d_pooled = W @ d_logits

    return {"W": dW, "b": db, "H": mean_pool_backward(d_pooled, mask)}


def entity_head_backward(W, H, d_logits):
    """
    Forward: logits = H @ W + b      row i only uses H[i]

    dW = H.T @ d_logits      (d, 11)
    db = sum of rows         (11,)
    dH = d_logits @ W.T      (n, d)   zero rows stay zero (so <PAD> gets 0)
    """
    d_logits = np.asarray(d_logits, dtype=float)

    return {"W": H.T @ d_logits, "b": d_logits.sum(axis=0), "H": d_logits @ W.T}


# -------------------------
# LayerNorm
# -------------------------

def layernorm_backward(X, gamma, epsilon, d_output):
    """
    Forward, per row:  x_hat = (x - mean) / sqrt(var + eps),  y = gamma * x_hat + beta

    d_gamma = sum over rows of d_output * x_hat     (d,)
    d_beta  = sum over rows of d_output             (d,)

    For x, every value in the row affects the mean and variance, so each
    x_i gets three pieces: its own direct effect, minus its share of the
    mean's effect, minus its share of the variance's effect:

        d_x_hat = d_output * gamma
        dx = (1/d) / sqrt(var + eps) * (d * d_x_hat - sum(d_x_hat) - x_hat * sum(d_x_hat * x_hat))
    """
    X = np.asarray(X, dtype=float)
    d_output = np.asarray(d_output, dtype=float)
    width = X.shape[1]

    mean = X.mean(axis=1, keepdims=True)
    variance = ((X - mean) ** 2).mean(axis=1, keepdims=True)
    inverse_std = 1.0 / np.sqrt(variance + epsilon)
    x_hat = (X - mean) * inverse_std

    d_gamma = (d_output * x_hat).sum(axis=0)
    d_beta = d_output.sum(axis=0)

    d_x_hat = d_output * gamma
    dX = (inverse_std / width) * (
        width * d_x_hat
        - d_x_hat.sum(axis=1, keepdims=True)
        - x_hat * (d_x_hat * x_hat).sum(axis=1, keepdims=True)
    )

    return {"X": dX, "gamma": d_gamma, "beta": d_beta}


# -------------------------
# Feed-forward
# -------------------------

def ffn_backward(X, W1, b1, W2, d_output):
    """
    Forward: before = X @ W1 + b1,  hidden = relu(before),  out = hidden @ W2 + b2

    dW2 = hidden.T @ d_out,  db2 = sum(d_out)
    d_hidden = d_out @ W2.T
    d_before = d_hidden where before > 0, else 0     (ReLU is flat below 0)
    dW1 = X.T @ d_before,    db1 = sum(d_before)
    dX  = d_before @ W1.T
    """
    before_relu = X @ W1 + b1
    hidden = np.maximum(0.0, before_relu)

    dW2 = hidden.T @ d_output
    db2 = d_output.sum(axis=0)

    d_hidden = d_output @ W2.T
    d_before = d_hidden * (before_relu > 0)

    return {
        "X": d_before @ W1.T,
        "W1": X.T @ d_before,
        "b1": d_before.sum(axis=0),
        "W2": dW2,
        "b2": db2,
    }


# -------------------------
# Self-attention
# -------------------------

def softmax_backward(weights, d_weights):
    """
    Row by row, for s = softmax(z):  dz_j = s_j * (ds_j - sum_k ds_k * s_k)
    A column with weight exactly 0 (a masked <PAD>) gets exactly 0.
    """
    return weights * (d_weights - (d_weights * weights).sum(axis=1, keepdims=True))


def attention_backward(X, Wq, Wk, Wv, steps, d_output, mask=None):
    """
    Forward:
        Q = X Wq,  K = X Wk,  V = X Wv
        S = Q K.T / sqrt(d_k)    (masked columns -> -inf)
        A = softmax(S)
        O = A V

    Backward:
        dV = A.T dO            dA = dO V.T
        dS = softmax backward of dA   (masked columns forced to 0)
        dQ = dS K / sqrt(d_k)  dK = dS.T Q / sqrt(d_k)
        dWq = X.T dQ,  dWk = X.T dK,  dWv = X.T dV
        dX = dQ Wq.T + dK Wk.T + dV Wv.T      (X was used three times)
    """
    Q, K, V, A = steps["Q"], steps["K"], steps["V"], steps["weights"]
    scale = np.sqrt(K.shape[1])

    dV = A.T @ d_output
    dA = d_output @ V.T
    dS = softmax_backward(A, dA)

    # A masked key had weight 0 and no path to the loss. softmax_backward
    # already gives 0 there; this line makes the rule explicit.
    if mask is not None:
        dS = np.where(np.asarray(mask, dtype=bool)[np.newaxis, :], dS, 0.0)

    dQ = dS @ K / scale
    dK = dS.T @ Q / scale

    return {
        "X": dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T,
        "Wq": X.T @ dQ,
        "Wk": X.T @ dK,
        "Wv": X.T @ dV,
        "Q": dQ,
        "K": dK,
        "V": dV,
        "scores": dS,
    }


# -------------------------
# Transformer block
# -------------------------

def block_backward(block, steps, d_output, mask=None):
    """
    Reverse of TransformerEncoderBlock.steps():

        residual_1 = X + attention(X)       norm_1 = LN1(residual_1)
        residual_2 = norm_1 + FFN(norm_1)   output = LN2(residual_2)
    """
    ln2 = layernorm_backward(steps["residual_2"], block.norm_2.gamma, block.norm_2.epsilon, d_output)
    d_residual_2 = ln2["X"]

    ffn = ffn_backward(steps["norm_1"], block.feed_forward.W1, block.feed_forward.b1,
                       block.feed_forward.W2, d_residual_2)

    # Residual 2: norm_1 reached residual_2 directly AND through the FFN
    d_norm_1 = d_residual_2 + ffn["X"]

    ln1 = layernorm_backward(steps["residual_1"], block.norm_1.gamma, block.norm_1.epsilon, d_norm_1)
    d_residual_1 = ln1["X"]

    attention = attention_backward(steps["X"], block.attention.Wq, block.attention.Wk,
                                   block.attention.Wv, steps["attention"], d_residual_1, mask)

    # Residual 1: X reached residual_1 directly AND through attention
    dX = d_residual_1 + attention["X"]

    return {
        "X": dX,
        "attention.Wq": attention["Wq"],
        "attention.Wk": attention["Wk"],
        "attention.Wv": attention["Wv"],
        "norm_1.gamma": ln1["gamma"],
        "norm_1.beta": ln1["beta"],
        "ffn.W1": ffn["W1"],
        "ffn.b1": ffn["b1"],
        "ffn.W2": ffn["W2"],
        "ffn.b2": ffn["b2"],
        "norm_2.gamma": ln2["gamma"],
        "norm_2.beta": ln2["beta"],
        "d_residual_1": d_residual_1,
        "d_norm_1": d_norm_1,
        "d_residual_2": d_residual_2,
    }


# -------------------------
# Embeddings
# -------------------------

def embedding_backward(vocab_size, token_ids, d_token_vectors):
    """
    Forward: token_vectors[i] = matrix[token_ids[i]]

    Each position's gradient goes back into the row it was read from. A
    word used twice gets both gradients added. Rows of words not in the
    query stay 0, and the <PAD> row always stays 0.
    """
    d_token_vectors = np.asarray(d_token_vectors, dtype=float)
    d_matrix = np.zeros((vocab_size, d_token_vectors.shape[1]))

    token_ids = np.asarray(token_ids)
    real = token_ids != PAD_ID

    # np.add.at adds repeated rows correctly (plain d_matrix[ids] += ... would not)
    np.add.at(d_matrix, token_ids[real], d_token_vectors[real])

    return d_matrix


# -------------------------
# Whole model
# -------------------------

PARAMETER_NAMES = [
    "embedding.matrix",
    "attention.Wq",
    "attention.Wk",
    "attention.Wv",
    "norm_1.gamma",
    "norm_1.beta",
    "ffn.W1",
    "ffn.b1",
    "ffn.W2",
    "ffn.b2",
    "norm_2.gamma",
    "norm_2.beta",
    "intent.W",
    "intent.b",
    "entity.W",
    "entity.b",
]


def parameters(model):
    """Every trainable array in the model, by name (the arrays themselves, not copies)."""
    block = model.block

    return {
        "embedding.matrix": model.embedding.matrix,
        "attention.Wq": block.attention.Wq,
        "attention.Wk": block.attention.Wk,
        "attention.Wv": block.attention.Wv,
        "norm_1.gamma": block.norm_1.gamma,
        "norm_1.beta": block.norm_1.beta,
        "ffn.W1": block.feed_forward.W1,
        "ffn.b1": block.feed_forward.b1,
        "ffn.W2": block.feed_forward.W2,
        "ffn.b2": block.feed_forward.b2,
        "norm_2.gamma": block.norm_2.gamma,
        "norm_2.beta": block.norm_2.beta,
        "intent.W": model.intent_head.W,
        "intent.b": model.intent_head.b,
        "entity.W": model.entity_head.W,
        "entity.b": model.entity_head.b,
    }


def backward(model, cache, d_intent_logits, d_entity_logits):
    """
    Gradients of every parameter, given the gradients arriving at the two
    heads' logits. d_entity_logits must already include entity_weight.
    """
    H = cache["H"]
    mask = cache["mask"]

    intent = intent_head_backward(model.intent_head.W, cache["intent"]["pooled"], d_intent_logits, mask)
    entity = entity_head_backward(model.entity_head.W, H, d_entity_logits)

    # Both heads read the same H: add their gradients
    dH = intent["H"] + entity["H"]

    block = block_backward(model.block, cache["block"], dH, mask)

    # X = token_vectors + positions; positions are fixed, so the gradient
    # for token_vectors is dX unchanged
    d_token_vectors = block["X"]

    d_embedding = embedding_backward(model.embedding.vocab_size, cache["token_ids"], d_token_vectors)

    gradients = {name: block[name] for name in PARAMETER_NAMES if name in block}
    gradients["embedding.matrix"] = d_embedding
    gradients["intent.W"] = intent["W"]
    gradients["intent.b"] = intent["b"]
    gradients["entity.W"] = entity["W"]
    gradients["entity.b"] = entity["b"]

    flow = {
        "dH_intent": intent["H"],
        "dH_entity": entity["H"],
        "dH": dH,
        "dX": block["X"],
        "d_token_vectors": d_token_vectors,
        "d_residual_1": block["d_residual_1"],
        "d_norm_1": block["d_norm_1"],
        "d_residual_2": block["d_residual_2"],
    }

    return {name: gradients[name] for name in PARAMETER_NAMES}, flow


def compute_loss(model, token_ids, intent_target, entity_targets, entity_weight=1.0):
    """Only the loss (forward pass). Used by numerical gradient checks."""
    cache = forward(model, token_ids)

    return joint_loss(cache["intent"]["logits"], intent_target, cache["entity"]["logits"],
                      entity_targets, cache["mask"], entity_weight)["loss"]


def loss_and_gradients(model, token_ids, intent_target, entity_targets, entity_weight=1.0):
    """
    Forward, loss, and backward for one query.

        total_loss = intent_loss + entity_weight * entity_loss

    Returns the losses, a gradient for every parameter (same shapes as the
    parameters), and the intermediate gradients for inspection.
    """
    cache = forward(model, token_ids)

    intent = intent_loss(cache["intent"]["logits"], intent_target)
    entity = entity_loss(cache["entity"]["logits"], entity_targets, cache["mask"])
    total = intent["loss"] + entity_weight * entity["loss"]

    d_intent_logits = intent_logits_gradient(intent["probabilities"], intent["target"])
    d_entity_logits = entity_weight * entity_logits_gradient(entity["probabilities"], entity["targets"],
                                                             entity["counted"])

    gradients, flow = backward(model, cache, d_intent_logits, d_entity_logits)

    return {
        "loss": float(total),
        "intent_loss": intent["loss"],
        "entity_loss": entity["loss"],
        "entity_weight": entity_weight,
        "entity_count": entity["count"],
        "gradients": gradients,
        "d_intent_logits": d_intent_logits,
        "d_entity_logits": d_entity_logits,
        "flow": flow,
        "cache": cache,
    }


# -------------------------
# Numerical gradient checking
# -------------------------

def numerical_gradient(loss_function, array, indices=None, epsilon=1e-5):
    """
    Central differences, one entry at a time:

        dL/dw  ~  (L(w + eps) - L(w - eps)) / (2 * eps)

    `array` is changed in place for each measurement and always put back
    exactly as it was. Returns an array the shape of `array` (entries not
    in `indices` are left at 0).
    """
    gradient = np.zeros_like(array, dtype=float)

    if indices is None:
        indices = list(np.ndindex(array.shape))

    for index in indices:
        original = array[index]

        try:
            array[index] = original + epsilon
            loss_plus = loss_function()

            array[index] = original - epsilon
            loss_minus = loss_function()
        finally:
            array[index] = original

        gradient[index] = (loss_plus - loss_minus) / (2.0 * epsilon)

    return gradient


def relative_error(analytical, numerical):
    """|a - n| / (|a| + |n|), elementwise; 0 where both are 0."""
    analytical = np.asarray(analytical, dtype=float)
    numerical = np.asarray(numerical, dtype=float)
    scale = np.abs(analytical) + np.abs(numerical)

    return np.divide(np.abs(analytical - numerical), scale, out=np.zeros_like(scale), where=scale > 0)


def gradients_match(analytical, numerical, rtol=1e-5, atol=1e-8):
    """True when every entry is close either relatively or absolutely (for values near 0)."""
    difference = np.abs(np.asarray(analytical) - np.asarray(numerical))

    return bool(np.all((difference <= atol) | (relative_error(analytical, numerical) <= rtol)))
