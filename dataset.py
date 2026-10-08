# """
# The training data: hand-written job-search queries, one JSON object per line.

#     {"text": "part time accountant jobs in Chennai",
#      "intent": "job_search",
#      "tokens": ["part", "time", "accountant", "jobs", "in", "chennai"],
#      "tags":   ["B-JOB_TYPE", "I-JOB_TYPE", "B-ROLE", "O", "O", "B-LOCATION"]}

# "tokens" is what tokenize(text) gives; it is stored so each tag can be
# read next to its word. Every example is checked on load: the tokens must
# match the tokenizer, there must be one tag per token, every label must be
# a Phase 6 label, and an I- tag must continue a B-/I- tag of the same type.

# Split
#     Examples containing a HOLDOUT_WORD always go to the test set, so those
#     words never reach the training vocabulary and become <UNK> at test
#     time. The rest is shuffled with a fixed seed and split per intent, so
#     every intent appears in both sets.
# """

# import json
# import os

# import numpy as np

# from labels import ENTITY_LABELS, INTENT_LABELS, intent_to_id, split_entity_label
# from loss import entity_targets_from_tags
# from tokenizer import tokenize


# DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "job_queries.jsonl")

# # Roles and cities that appear only in test examples
# HOLDOUT_WORDS = {"plumber", "pharmacist", "welder", "coimbatore", "trichy", "salem"}


# def validate_example(example, where="example"):
#     """Raise ValueError describing the first problem found."""
#     if not isinstance(example, dict):
#         raise ValueError(f"{where}: must be a JSON object")

#     for key in ["text", "intent", "tags"]:
#         if key not in example:
#             raise ValueError(f"{where}: missing {key!r}")

#     if not isinstance(example["text"], str) or not example["text"].strip():
#         raise ValueError(f"{where}: text must be a non-empty string")

#     if example["intent"] not in INTENT_LABELS:
#         raise ValueError(f"{where}: unknown intent {example['intent']!r}")

#     tokens = tokenize(example["text"])

#     if not tokens:
#         raise ValueError(f"{where}: text has no tokens")

#     if "tokens" in example and example["tokens"] != tokens:
#         raise ValueError(f"{where}: tokens {example['tokens']} do not match tokenize(text) {tokens}")

#     tags = example["tags"]

#     if not isinstance(tags, list) or len(tags) != len(tokens):
#         raise ValueError(f"{where}: need one tag per token ({len(tokens)} tokens, {len(tags) if isinstance(tags, list) else 'no'} tags)")

#     previous_type = None

#     for position, tag in enumerate(tags):
#         if tag not in ENTITY_LABELS:
#             raise ValueError(f"{where}: token {position} has unknown tag {tag!r}")

#         prefix, entity_type = split_entity_label(tag)

#         if prefix == "I" and previous_type != entity_type:
#             raise ValueError(f"{where}: token {position} {tokens[position]!r} is {tag} but does not continue a {entity_type}")

#         previous_type = entity_type

#     return {"text": example["text"], "intent": example["intent"], "tokens": tokens, "tags": list(tags)}


# def load_examples(path=DATA_PATH):
#     examples = []

#     with open(path, encoding="utf-8") as file:
#         for line_number, line in enumerate(file, start=1):
#             if not line.strip():
#                 continue

#             try:
#                 data = json.loads(line)
#             except json.JSONDecodeError as error:
#                 raise ValueError(f"{path} line {line_number}: not valid JSON ({error})") from None

#             examples.append(validate_example(data, f"{path} line {line_number}"))

#     return examples


# def has_holdout_word(example, holdout_words=HOLDOUT_WORDS):
#     return any(token in holdout_words for token in example["tokens"])


# def split_examples(examples, test_fraction=0.2, seed=0, holdout_words=HOLDOUT_WORDS):
#     """
#     Returns (train, test).

#     For each intent, the test set gets round(count * test_fraction)
#     examples: first every example with a holdout word, then seeded random
#     picks from the rest. Order inside each set follows the file.
#     """
#     random = np.random.default_rng(seed)
#     test_positions = set()

#     for intent in INTENT_LABELS:
#         positions = [i for i, example in enumerate(examples) if example["intent"] == intent]
#         forced = [i for i in positions if has_holdout_word(examples[i], holdout_words)]
#         others = [i for i in positions if i not in forced]

#         wanted = max(int(round(len(positions) * test_fraction)), len(forced))
#         extra = wanted - len(forced)

#         picked = list(random.permutation(others)[:extra]) if extra > 0 else []
#         test_positions.update(forced)
#         test_positions.update(int(i) for i in picked)

#     train = [example for i, example in enumerate(examples) if i not in test_positions]
#     test = [example for i, example in enumerate(examples) if i in test_positions]

#     return train, test


# def encode_example(example, vocab):
#     """-> token_ids, intent ID, entity target IDs (what backward.loss_and_gradients takes)"""
#     return (
#         vocab.encode(example["tokens"]),
#         intent_to_id(example["intent"]),
#         entity_targets_from_tags(example["tags"]),
#     )


# def describe(examples):
#     """Counts per intent and per entity type (whole spans)."""
#     intents = {intent: 0 for intent in INTENT_LABELS}
#     entities = {}

#     for example in examples:
#         intents[example["intent"]] += 1

#         for tag in example["tags"]:
#             prefix, entity_type = split_entity_label(tag)

#             if prefix == "B":
#                 entities[entity_type] = entities.get(entity_type, 0) + 1

#     return {"count": len(examples), "intents": intents, "entities": entities}




"""
The training data: hand-written job-search queries, one JSON object per line.

    {"text": "part time accountant jobs in Chennai",
     "intent": "job_search",
     "tokens": ["part", "time", "accountant", "jobs", "in", "chennai"],
     "tags":   ["B-JOB_TYPE", "I-JOB_TYPE", "B-ROLE", "O", "O", "B-LOCATION"]}

"tokens" is what tokenize(text) gives; it is stored so each tag can be
read next to its word. Every example is checked on load: the tokens must
match the tokenizer, there must be one tag per token, every label must be
a Phase 6 label, and an I- tag must continue a B-/I- tag of the same type.

Split
    Examples containing a HOLDOUT_WORD always go to the test set, so those
    words never reach the training vocabulary and become <UNK> at test
    time.

    The remaining examples are split into train / validation / test.
    The split is done per intent with a fixed seed, so every intent gets
    representation in the splits when the dataset is large enough.

    Validation is used during training for early stopping.
    Test is kept untouched until final evaluation.
"""

import json
import os

import numpy as np

from labels import ENTITY_LABELS, INTENT_LABELS, intent_to_id, split_entity_label
from loss import entity_targets_from_tags
from tokenizer import tokenize


DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "job_queries.jsonl",
)

# Roles and cities that appear only in test examples.
# These words must never enter the training vocabulary.
HOLDOUT_WORDS = {
    "plumber",
    "pharmacist",
    "welder",
    "coimbatore",
    "trichy",
    "salem",
}


def validate_example(example, where="example"):
    """Raise ValueError describing the first problem found."""

    if not isinstance(example, dict):
        raise ValueError(f"{where}: must be a JSON object")

    for key in ["text", "intent", "tags"]:
        if key not in example:
            raise ValueError(f"{where}: missing {key!r}")

    if not isinstance(example["text"], str) or not example["text"].strip():
        raise ValueError(f"{where}: text must be a non-empty string")

    if example["intent"] not in INTENT_LABELS:
        raise ValueError(
            f"{where}: unknown intent {example['intent']!r}"
        )

    tokens = tokenize(example["text"])

    if not tokens:
        raise ValueError(f"{where}: text has no tokens")

    if "tokens" in example and example["tokens"] != tokens:
        raise ValueError(
            f"{where}: tokens {example['tokens']} "
            f"do not match tokenize(text) {tokens}"
        )

    tags = example["tags"]

    if not isinstance(tags, list) or len(tags) != len(tokens):
        raise ValueError(
            f"{where}: need one tag per token "
            f"({len(tokens)} tokens, "
            f"{len(tags) if isinstance(tags, list) else 'no'} tags)"
        )

    previous_type = None

    for position, tag in enumerate(tags):
        if tag not in ENTITY_LABELS:
            raise ValueError(
                f"{where}: token {position} has unknown tag {tag!r}"
            )

        prefix, entity_type = split_entity_label(tag)

        if prefix == "I" and previous_type != entity_type:
            raise ValueError(
                f"{where}: token {position} {tokens[position]!r} "
                f"is {tag} but does not continue a {entity_type}"
            )

        previous_type = entity_type

    return {
        "text": example["text"],
        "intent": example["intent"],
        "tokens": tokens,
        "tags": list(tags),
    }


def load_examples(path=DATA_PATH):
    """Load and validate every JSONL training example."""

    examples = []

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} line {line_number}: "
                    f"not valid JSON ({error})"
                ) from None

            examples.append(
                validate_example(
                    data,
                    f"{path} line {line_number}",
                )
            )

    return examples


def has_holdout_word(example, holdout_words=HOLDOUT_WORDS):
    """Return True when an example contains a deliberately unseen word."""

    return any(
        token in holdout_words
        for token in example["tokens"]
    )


def split_examples(
    examples,
    validation_fraction=0.15,
    test_fraction=0.15,
    seed=0,
    holdout_words=HOLDOUT_WORDS,
):
    """
    Return (train, validation, test).

    Rules:

    1. Examples containing a HOLDOUT_WORD always go to TEST.
       Therefore words such as "trichy" never enter the training
       vocabulary.

    2. The remaining examples are split per intent.

    3. validation_fraction and test_fraction are fractions of the
       non-holdout examples.

    4. A fixed seed makes the split reproducible.

    5. TEST is kept separate from VALIDATION because validation is
       used for early stopping during training.
    """

    if validation_fraction < 0:
        raise ValueError("validation_fraction must be >= 0")

    if test_fraction < 0:
        raise ValueError("test_fraction must be >= 0")

    if validation_fraction + test_fraction >= 1:
        raise ValueError(
            "validation_fraction + test_fraction must be less than 1"
        )

    random = np.random.default_rng(seed)

    validation_positions = set()
    test_positions = set()

    for intent in INTENT_LABELS:
        positions = [
            i
            for i, example in enumerate(examples)
            if example["intent"] == intent
        ]

        # Holdout examples are ALWAYS test examples.
        forced_test = [
            i
            for i in positions
            if has_holdout_word(examples[i], holdout_words)
        ]

        normal = [
            i
            for i in positions
            if i not in forced_test
        ]

        # Shuffle only the normal examples.
        shuffled = list(random.permutation(normal))

        # Calculate validation/test counts from the normal examples.
        validation_count = int(
            round(len(normal) * validation_fraction)
        )

        extra_test_count = int(
            round(len(normal) * test_fraction)
        )

        # Keep at least one training example for an intent when possible.
        available = len(normal)

        total_reserved = validation_count + extra_test_count

        if available > 1 and total_reserved >= available:
            total_reserved = available - 1

            validation_count = min(
                validation_count,
                total_reserved,
            )

            extra_test_count = total_reserved - validation_count

        validation_part = shuffled[
            :validation_count
        ]

        test_part = shuffled[
            validation_count:
            validation_count + extra_test_count
        ]

        validation_positions.update(
            int(i) for i in validation_part
        )

        test_positions.update(
            int(i) for i in forced_test
        )

        test_positions.update(
            int(i) for i in test_part
        )

    train = []
    validation = []
    test = []

    for i, example in enumerate(examples):
        if i in test_positions:
            test.append(example)
        elif i in validation_positions:
            validation.append(example)
        else:
            train.append(example)

    return train, validation, test


def encode_example(example, vocab):
    """
    Convert one example into the values required by the model.

    Returns:
        token_ids
        intent ID
        entity target IDs
    """

    return (
        vocab.encode(example["tokens"]),
        intent_to_id(example["intent"]),
        entity_targets_from_tags(example["tags"]),
    )


def describe(examples):
    """Counts per intent and per entity type (whole spans)."""

    intents = {
        intent: 0
        for intent in INTENT_LABELS
    }

    entities = {}

    for example in examples:
        intents[example["intent"]] += 1

        for tag in example["tags"]:
            prefix, entity_type = split_entity_label(tag)

            if prefix == "B":
                entities[entity_type] = (
                    entities.get(entity_type, 0) + 1
                )

    return {
        "count": len(examples),
        "intents": intents,
        "entities": entities,
    }

