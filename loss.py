"""
Loss functions: how wrong is the model? One number, lower is better.

Cross-entropy for one prediction:

    loss = -log(probability the model gave to the correct label)

    correct label got 0.99  ->  loss 0.01    (almost right, tiny loss)
    correct label got 0.25  ->  loss 1.39    (a blind guess among 4)
    correct label got 0.01  ->  loss 4.61    (confidently wrong, big loss)

Intent loss:  one cross-entropy for the whole query, over the 4 intents.
Entity loss:  one cross-entropy per real token, over the 11 BIO labels,
              then the average over real tokens. <PAD> tokens are skipped.

Why these take logits, not probabilities
    Taking the log of a softmax probability can go wrong: a probability
    that rounds to 0.0 gives log(0) = -inf. log_softmax computes the same
    log-probabilities straight from the logits without ever forming the
    tiny probability, so it stays finite.

        log_softmax(x)_i = x_i - m - log(sum_j exp(x_j - m)),   m = max(x)

What the results are for later
    Each function also returns the probabilities and, per token, which
    positions counted. Training (a later phase) will use them: for
    softmax + cross-entropy, how the loss changes with each logit is
    simply  probabilities - one_hot(target).  Nothing here computes that
    yet; this phase only measures the loss.
"""

import numpy as np

from labels import NUM_ENTITY_LABELS, NUM_INTENTS, entity_to_id


# An entity target with this value is skipped by entity_loss. Used for
# <PAD> positions (their tag is None in Phase 6).
IGNORE_INDEX = -100


# -------------------------
# Stable log-softmax
# -------------------------

def log_softmax(logits, axis=-1):
    """
    log(softmax(logits)), computed without overflow or log(0).

    Subtracting the max m first means the largest value inside exp() is 0,
    so exp() cannot overflow, and the sum is at least 1, so its log is
    at least 0 and never -inf.
    """
    logits = np.asarray(logits, dtype=float)

    if not np.all(np.isfinite(logits)):
        raise ValueError("Logits must be finite numbers")

    shifted = logits - np.max(logits, axis=axis, keepdims=True)

    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def check_target(target, count, name):
    if not isinstance(target, (int, np.integer)) or isinstance(target, (bool, np.bool_)):
        raise ValueError(f"{name} must be a whole-number label ID; got {target!r}")

    if not 0 <= target < count:
        raise ValueError(f"{name} must be 0 to {count - 1}; got {target}")

    return int(target)


# -------------------------
# Intent loss
# -------------------------

def intent_loss(logits, target):
    """
    Cross-entropy for one query.

    logits:  (4,)  the intent head's logits (IntentHead.steps()["logits"])
    target:  int   the correct intent ID (labels.intent_to_id("job_search") = 0)

    Returns:
        loss               float   -log p(target)
        log_probabilities  (4,)
        probabilities      (4,)    same values as the head's softmax
        target             int
    """
    logits = np.asarray(logits, dtype=float)

    if logits.shape != (NUM_INTENTS,):
        raise ValueError(f"Intent logits must have shape ({NUM_INTENTS},); got {logits.shape}")

    target = check_target(target, NUM_INTENTS, "Intent target")

    log_probabilities = log_softmax(logits)

    return {
        "loss": float(-log_probabilities[target]),
        "log_probabilities": log_probabilities,
        "probabilities": np.exp(log_probabilities),
        "target": target,
    }


# -------------------------
# Entity loss
# -------------------------

def entity_targets_from_tags(tags):
    """
    ["B-ROLE", "I-ROLE", "O", None] -> [1, 2, 0, IGNORE_INDEX]

    None (a <PAD> position) becomes IGNORE_INDEX.
    """
    return np.array([IGNORE_INDEX if tag is None else entity_to_id(tag) for tag in tags], dtype=int)


def entity_loss(logits, targets, mask=None):
    """
    Masked cross-entropy over tokens.

    logits:   (n, 11)  the entity head's logits (EntityHead.steps()["logits"])
    targets:  (n,)     correct label ID per token; IGNORE_INDEX to skip one
    mask:     (n,)     optional; False (a <PAD>) also skips a position

    A position counts only if mask is True AND its target is not
    IGNORE_INDEX. The loss is the average over counted positions, so
    adding <PAD> never changes it.

    Returns:
        loss               float   average of per-token losses that count
        per_token_loss     (n,)    -log p(target) per token, 0.0 where skipped
        counted            (n,)    True where the token counted
        count              int     how many tokens counted
        log_probabilities  (n, 11)
        probabilities      (n, 11)
        targets            (n,)

    If nothing counts (all <PAD>), loss is 0.0 and count is 0: there is
    nothing to learn from, and 0.0 keeps a later sum over queries free of
    NaN. Check count when that matters.
    """
    logits = np.asarray(logits, dtype=float)

    if logits.ndim != 2 or logits.shape[1] != NUM_ENTITY_LABELS:
        raise ValueError(f"Entity logits must have shape (n, {NUM_ENTITY_LABELS}); got {logits.shape}")

    n = logits.shape[0]

    targets = np.asarray(targets)

    if targets.shape != (n,):
        raise ValueError(f"Need one target per token, shape ({n},); got {targets.shape}")

    if n > 0 and not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Entity targets must be whole-number label IDs")

    targets = targets.astype(int)

    if mask is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(mask)

        if mask.shape != (n,):
            raise ValueError(f"mask must have one entry per token, shape ({n},); got {mask.shape}")

        mask = mask.astype(bool)

    counted = mask & (targets != IGNORE_INDEX)

    bad = counted & ((targets < 0) | (targets >= NUM_ENTITY_LABELS))
    if bad.any():
        raise ValueError(
            f"Entity targets must be 0 to {NUM_ENTITY_LABELS - 1} or IGNORE_INDEX ({IGNORE_INDEX}); "
            f"got {targets[bad].tolist()}"
        )

    log_probabilities = log_softmax(logits, axis=-1) if n > 0 else np.zeros((0, NUM_ENTITY_LABELS))

    per_token_loss = np.zeros(n)
    positions = np.flatnonzero(counted)
    per_token_loss[positions] = -log_probabilities[positions, targets[positions]]

    count = int(counted.sum())
    loss = float(per_token_loss.sum() / count) if count > 0 else 0.0

    return {
        "loss": loss,
        "per_token_loss": per_token_loss,
        "counted": counted,
        "count": count,
        "log_probabilities": log_probabilities,
        "probabilities": np.exp(log_probabilities),
        "targets": targets,
    }


# -------------------------
# Both together
# -------------------------

def total_loss(intent_loss_value, entity_loss_value, entity_weight=1.0):
    """intent + entity_weight * entity. The weight lets training balance the two."""
    if not entity_weight >= 0:
        raise ValueError("entity_weight must be 0 or more")

    return float(intent_loss_value + entity_weight * entity_loss_value)


def joint_loss(intent_logits, intent_target, entity_logits, entity_targets, mask=None, entity_weight=1.0):
    """Both losses for one query, plus their weighted sum."""
    intent = intent_loss(intent_logits, intent_target)
    entity = entity_loss(entity_logits, entity_targets, mask)

    return {
        "loss": total_loss(intent["loss"], entity["loss"], entity_weight),
        "intent": intent,
        "entity": entity,
        "entity_weight": entity_weight,
    }
