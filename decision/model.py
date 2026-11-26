"""
The Decision Model: text -> one recruitment label + confidence + review status.

    text
    -> tokenize()                  tokens (same tokenizer as the Search Model)
    -> keep the first max_length   long emails are cut, and the output says so
    -> Vocabulary                  token IDs (its OWN vocabulary, not model/vocab.json)
    -> TokenEmbedding              (n, d)
    -> + PositionalEncoding        X (n, d)
    -> TransformerEncoderBlock     H (n, d)   same class as the Search Model, own weights
    -> ClassificationHead          k probabilities
    -> review rules                "auto" or "needs_review"

Nothing here is shared with the Search Model at run time: only the code
(classes) is reused. The two models have separate vocabularies and weights
and are saved in separate directories.

Subject + body
    compose_input(body, subject) is the ONE place an email becomes model
    text: training, evaluation and inference all go through it. The subject
    comes first. The " . " between them is dropped by the tokenizer, so the
    model reads subject words then body words, with nothing marking the
    boundary (no extra token, no architecture change).

About "confidence"
    It is the largest probability after temperature scaling
    (softmax(logits / temperature), see calibration.py). The temperature is
    fitted on validation data only. Even then it is NOT a guarantee of
    correctness: it is fitted on a small synthetic set, and a model can be
    calibrated on average and still confidently wrong on a given email.
    The raw (temperature 1) probabilities are kept in the output for
    comparison. The review rules are a safety net, not a guarantee.
"""

import numpy as np

from attention import attention_input, padding_mask
from embeddings import PositionalEncoding, TokenEmbedding
from tokenizer import UNK_ID, is_number, tokenize
from transformer import TransformerEncoderBlock
from vocabulary import Vocabulary

from decision.calibration import scaled_probabilities
from decision.classification_head import ClassificationHead
from decision.labels import DECISION_LABELS, DISPLAY_NAMES


MODEL_VERSION = "decision-v2"

DEFAULT_EMBEDDING_DIM = 16
DEFAULT_MAX_LENGTH = 128

# A prediction is sent to a person ("needs_review") when ANY rule fires.
DEFAULT_REVIEW_RULES = {
    # top probability below this
    "min_confidence": 0.60,
    # top probability minus the second below this
    "min_margin": 0.20,
    # share of word tokens the vocabulary does not know above this
    "max_unknown_ratio": 0.50,
}

# Same idea as model.py: each part gets its own seed
EMBEDDING_SEED_OFFSET = 0
BLOCK_SEED_OFFSET = 10
HEAD_SEED_OFFSET = 20


def offset_seed(seed, offset):
    return None if seed is None else seed + offset


def compose_input(body, subject=None):
    """The text the model reads for one email: subject (if any), then body."""
    if not isinstance(body, str):
        raise TypeError("body must be a string")

    if subject is not None and not isinstance(subject, str):
        raise TypeError("subject must be a string or None")

    if subject and subject.strip():
        return f"{subject} . {body}"

    return body


def review(probabilities, labels, unknown_ratio=0.0, rules=None):
    """
    Turn probabilities into the decision fields.

    Returns label, confidence (top probability), margin (top minus second),
    status ("auto" / "needs_review") and the list of reasons for review.
    """
    rules = dict(DEFAULT_REVIEW_RULES, **(rules or {}))
    probabilities = np.asarray(probabilities, dtype=float)

    order = np.argsort(-probabilities, kind="stable")
    confidence = float(probabilities[order[0]])
    margin = float(probabilities[order[0]] - probabilities[order[1]])

    reasons = []

    if confidence < rules["min_confidence"]:
        reasons.append(f"confidence {confidence:.2f} < {rules['min_confidence']:.2f}")

    if margin < rules["min_margin"]:
        reasons.append(f"margin {margin:.2f} < {rules['min_margin']:.2f}")

    if unknown_ratio > rules["max_unknown_ratio"]:
        reasons.append(f"unknown words {unknown_ratio:.2f} > {rules['max_unknown_ratio']:.2f}")

    return {
        "label": labels[int(order[0])],
        "confidence": confidence,
        "margin": margin,
        "status": "needs_review" if reasons else "auto",
        "review_reasons": reasons,
    }


class DecisionModel:

    def __init__(
        self,
        vocab,
        labels=DECISION_LABELS,
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        ffn_hidden_dim=None,
        max_length=DEFAULT_MAX_LENGTH,
        seed=None,
        model_version=MODEL_VERSION,
        review_rules=None,
        temperature=1.0,
    ):
        if not isinstance(vocab, Vocabulary):
            raise TypeError("vocab must be a Vocabulary")

        if not temperature > 0:
            raise ValueError("temperature must be greater than 0")

        self.vocab = vocab
        self.labels = list(labels)
        self.max_length = max_length
        self.model_version = model_version
        self.review_rules = dict(DEFAULT_REVIEW_RULES, **(review_rules or {}))

        # 1.0 = uncalibrated. Set by training from VALIDATION data only.
        self.temperature = float(temperature)

        self.embedding = TokenEmbedding(vocab, embedding_dim, seed=offset_seed(seed, EMBEDDING_SEED_OFFSET))
        self.positions = PositionalEncoding(max_length, embedding_dim)
        self.block = TransformerEncoderBlock(
            embedding_dim, ffn_hidden_dim=ffn_hidden_dim, seed=offset_seed(seed, BLOCK_SEED_OFFSET)
        )
        self.head = ClassificationHead(embedding_dim, len(self.labels), seed=offset_seed(seed, HEAD_SEED_OFFSET))

    @property
    def num_classes(self):
        return len(self.labels)

    def prepare(self, text):
        """
        text -> tokens (cut to max_length), token IDs, and facts about the input.

        Long emails keep their FIRST max_length tokens: in an application the
        role is usually named early (subject line, first sentence).
        """
        tokens = tokenize(text)

        if not tokens:
            raise ValueError("The text has no tokens to read")

        truncated = len(tokens) > self.max_length
        tokens = tokens[:self.max_length]
        token_ids = self.vocab.encode(tokens)

        words = [token for token in tokens if not is_number(token)]
        unknown = sum(1 for token, token_id in zip(tokens, token_ids) if token_id == UNK_ID)

        return {
            "tokens": tokens,
            "token_ids": token_ids,
            "truncated": truncated,
            "unknown_ratio": unknown / len(words) if words else 0.0,
        }

    def steps(self, token_ids):
        """Token IDs -> every intermediate array, for training and tests."""
        token_ids = list(token_ids)

        if not token_ids:
            raise ValueError("Need at least one token")

        mask = padding_mask(token_ids)
        X = attention_input(self.embedding, self.positions, token_ids)
        block = self.block.steps(X, mask)
        H = block["output"]

        return {
            "token_ids": token_ids,
            "mask": mask,
            "X": X,
            "block": block,
            "H": H,
            "head": self.head.steps(H, mask),
        }

    def probabilities(self, logits):
        """Calibrated probabilities: softmax(logits / temperature)."""
        return scaled_probabilities(logits, self.temperature)

    def predict(self, text, subject=None):
        """
        One email (body, optional subject) -> the decision.

            {"label": "developer", "display_label": "Developer",
             "confidence": 0.91, "margin": 0.85, "status": "auto",
             "review_reasons": [], "probabilities": {...},
             "raw_confidence": 0.97, "raw_probabilities": {...},
             "temperature": 1.8, "model_version": "decision-v2",
             "truncated": false, "token_count": 11, "unknown_token_ratio": 0.0}

        "probabilities" / "confidence" / "margin" are calibrated, and the
        review rules use them. "raw_*" are the plain softmax (temperature 1).
        Values are unrounded floats; round only for display.
        """
        prepared = self.prepare(compose_input(text, subject))
        logits = self.steps(prepared["token_ids"])["head"]["logits"]

        raw = scaled_probabilities(logits, 1.0)
        calibrated = self.probabilities(logits)

        decision = review(calibrated, self.labels, prepared["unknown_ratio"], self.review_rules)

        return {
            "label": decision["label"],
            "display_label": DISPLAY_NAMES.get(decision["label"], decision["label"]),
            "confidence": decision["confidence"],
            "margin": decision["margin"],
            "status": decision["status"],
            "review_reasons": decision["review_reasons"],
            "probabilities": {label: float(p) for label, p in zip(self.labels, calibrated)},
            "raw_confidence": float(raw.max()),
            "raw_probabilities": {label: float(p) for label, p in zip(self.labels, raw)},
            "temperature": self.temperature,
            "model_version": self.model_version,
            "truncated": prepared["truncated"],
            "token_count": len(prepared["tokens"]),
            "unknown_token_ratio": prepared["unknown_ratio"],
        }
