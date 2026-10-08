r"""
Backpropagation for the Decision Model.

The same chain rule as the Search Model's backward.py, with ONE head
instead of two, so dH comes only from the classification head:

    classification_loss
        |
    d_logits (k,)              p - one_hot(target)        backward.intent_logits_gradient
        |
    head backward              dW, db, dH                 backward.intent_head_backward
        |                      (mean-pool + linear; works for any k)
    block backward             every block weight         backward.block_backward
        |
    embedding backward         d(embedding matrix)        backward.embedding_backward

Every piece above is the Search Model's own function, imported, not
copied: they never assumed 4 intents. Only the wiring is new.
"""

import numpy as np

from backward import block_backward, embedding_backward, intent_head_backward, intent_logits_gradient

from decision.loss import classification_loss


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
    "head.W",
    "head.b",
]


def parameters(model):
    """Every trainable array in a DecisionModel, by name (the arrays themselves, not copies)."""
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
        "head.W": model.head.W,
        "head.b": model.head.b,
    }


def backward(model, cache, d_logits):
    """Gradients of every parameter, given the gradient arriving at the head's logits."""
    mask = cache["mask"]

    head = intent_head_backward(model.head.W, cache["head"]["pooled"], d_logits, mask)
    block = block_backward(model.block, cache["block"], head["H"], mask)

    # X = token_vectors + positions; positions are fixed, so dX goes
    # straight to the token vectors
    d_embedding = embedding_backward(model.embedding.vocab_size, cache["token_ids"], block["X"])

    gradients = {name: block[name] for name in PARAMETER_NAMES if name in block}
    gradients["embedding.matrix"] = d_embedding
    gradients["head.W"] = head["W"]
    gradients["head.b"] = head["b"]

    return {name: gradients[name] for name in PARAMETER_NAMES}


def compute_loss(model, token_ids, target):
    """Only the loss (forward pass). Used by numerical gradient checks."""
    return classification_loss(model.steps(token_ids)["head"]["logits"], target)["loss"]


def loss_and_gradients(model, token_ids, target):
    """Forward, loss and backward for one text."""
    cache = model.steps(token_ids)

    loss = classification_loss(cache["head"]["logits"], target)
    d_logits = intent_logits_gradient(loss["probabilities"], loss["target"])

    return {
        "loss": loss["loss"],
        "probabilities": loss["probabilities"],
        "gradients": backward(model, cache, d_logits),
        "d_logits": d_logits,
        "cache": cache,
    }
