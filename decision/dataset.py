"""
The recruitment dataset: one JSON object per line in data/recruitment/.

    {"id": "dev-0001",
     "text": "I have 2 years of React Native and TypeScript experience.",
     "label": "developer",
     "source": "synthetic"}

Required: id, text, label, source.
Optional: subject  (an email subject; put in front of the text)
          case     (a short tag for the kind of example, e.g. "dev_plus_qa",
                    "spam", used only to read errors by group)

Checks on load (ValueError naming the line on failure):
    - every required field present, label is a DECISION_LABEL
    - source is "synthetic" or "real_anonymized"
    - ids are unique
    - no two examples have the same text after tokenizing
      ("React developer!" and "react developer" are the same example),
      so a duplicate can never sit in train and test at once

Split: stratified per label with a fixed seed. Every label appears in
train, validation and test (when it has at least 3 examples).

Files and what each may be used for (build_splits / load_holdout)

    recruitment.jsonl            the original 200 (decision-v1). Split exactly
                                 as in v1 (seed 0, 15% / 15%):
                                   train       -> training
                                   validation  -> held-back pool (see below)
                                   test        -> "dev_test_v1": looked at twice
                                                  during v1 development, so it is
                                                  CONTAMINATED. Reported for
                                                  comparison only; never used to
                                                  choose anything.
    recruitment_additions_v2.jsonl
                                 new synthetic examples (Phase 2.5), split
                                 stratified into train and validation only.

    The held-back pool (original validation + additions' validation) is then
    split 50/50, stratified:
        validation   -> early stopping only
        calibration  -> temperature and review thresholds only
    holdout_v1.jsonl             UNTOUCHED evaluation set. Not used for training,
                                 temperature, thresholds or any setting. Only
                                 decision/evaluate_holdout.py reads it, for the
                                 final evaluation.
"""

import json
import os
import re

import numpy as np

from tokenizer import tokenize

from decision.labels import DECISION_LABELS, label_to_id
from decision.model import compose_input


DATA_DIRECTORY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "recruitment",
)

DATA_PATH = os.path.join(DATA_DIRECTORY, "recruitment.jsonl")
ADDITIONS_PATH = os.path.join(DATA_DIRECTORY, "recruitment_additions_v2.jsonl")
HOLDOUT_PATH = os.path.join(DATA_DIRECTORY, "holdout_v1.jsonl")

# Share of the v2 additions that go to validation (the rest to training).
# Larger than 15% on purpose: temperature and review thresholds are chosen
# on validation, and 30 examples were too few for that.
ADDITIONS_VALIDATION_FRACTION = 0.4

# Share of the held-back pool (original validation + additions' validation)
# kept apart as the CALIBRATION set. Early stopping picks the epoch with the
# lowest validation loss, so a temperature or threshold fitted on that same
# data looks calibrated by construction; the calibration set never takes
# part in choosing the epoch.
CALIBRATION_FRACTION = 0.5

# Token-set overlap at or above this counts as a near-duplicate between
# the development data and the holdout
NEAR_DUPLICATE_THRESHOLD = 0.8

SOURCES = {"synthetic", "real_anonymized"}

REQUIRED = ["id", "text", "label", "source"]


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


def _is_bool(value):
    return isinstance(value, bool)


# Optional metadata, mainly for real (anonymized) emails. None is allowed for each.
# Written by decision/anonymize.py or by the labellers.
METADATA_FIELDS = {
    "sender_group": _is_text,          # salted hash of the sender address
    "template_group": _is_text,        # set by labellers for portal/form templates
    "received_month": lambda v: isinstance(v, str) and bool(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", v)),
    "sample": lambda v: v in {"natural", "balanced_extra"},   # how the email was sampled (views.py)
    "ambiguous": _is_bool,             # labellers were unsure / disagreed
    "also_mentions": lambda v: isinstance(v, list) and all(x in DECISION_LABELS for x in v),
    "language": _is_text,
    "has_quoted_thread": _is_bool,
    "forwarded": _is_bool,
    "subject_prefix_removed": _is_bool,
    "signature_removed": _is_bool,
    "was_html": _is_bool,
}


def full_text(example):
    """The text the model reads: subject (if any) then body, via model.compose_input."""
    return compose_input(example["text"], example.get("subject"))


def normalized(example):
    """The tokens joined by spaces: two examples with the same value are duplicates."""
    return " ".join(tokenize(full_text(example)))


def validate_example(example, where="example"):
    """Raise ValueError describing the first problem found. Returns a clean copy."""
    if not isinstance(example, dict):
        raise ValueError(f"{where}: must be a JSON object")

    for key in REQUIRED:
        if key not in example:
            raise ValueError(f"{where}: missing {key!r}")

    for key in ["id", "text", "source"] + [k for k in ["subject", "case"] if k in example]:
        if not isinstance(example[key], str) or not example[key].strip():
            raise ValueError(f"{where}: {key} must be a non-empty string")

    if example["label"] not in DECISION_LABELS:
        raise ValueError(f"{where}: unknown label {example['label']!r}; expected one of {DECISION_LABELS}")

    if example["source"] not in SOURCES:
        raise ValueError(f"{where}: source must be one of {sorted(SOURCES)}; got {example['source']!r}")

    unknown_keys = set(example) - set(REQUIRED) - {"subject", "case"} - set(METADATA_FIELDS)

    if unknown_keys:
        raise ValueError(f"{where}: unknown fields {sorted(unknown_keys)}")

    for key, check in METADATA_FIELDS.items():
        if key in example and example[key] is not None and not check(example[key]):
            raise ValueError(f"{where}: invalid {key} {example[key]!r}")

    clean = {key: example[key] for key in REQUIRED + ["subject", "case"] + list(METADATA_FIELDS) if key in example}

    if not tokenize(full_text(clean)):
        raise ValueError(f"{where}: text has no tokens")

    return clean


def check_unique(examples, where="dataset"):
    """No repeated id, no repeated normalized text."""
    seen_ids = {}
    seen_texts = {}

    for example in examples:
        if example["id"] in seen_ids:
            raise ValueError(f"{where}: id {example['id']!r} appears twice")

        seen_ids[example["id"]] = True

        key = normalized(example)

        if key in seen_texts:
            raise ValueError(
                f"{where}: {example['id']!r} has the same text as {seen_texts[key]!r}"
            )

        seen_texts[key] = example["id"]


def load_examples(path=DATA_PATH):
    examples = []

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {line_number}: not valid JSON ({error})") from None

            examples.append(validate_example(data, f"{path} line {line_number}"))

    check_unique(examples, path)

    return examples


def split_examples(examples, validation_fraction=0.15, test_fraction=0.15, seed=0):
    """
    Return (train, validation, test), stratified per label.

    Per label: shuffle with the seed, then take round(n * fraction) for
    validation and for test, at least 1 each when the label has 3 or more
    examples, and always leave at least 1 for training. Order inside each
    part follows the original file order, so the result is reproducible.
    """
    if validation_fraction < 0 or test_fraction < 0:
        raise ValueError("fractions must be >= 0")

    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1")

    check_unique(examples)

    random = np.random.default_rng(seed)

    validation_positions = set()
    test_positions = set()

    for label in DECISION_LABELS:
        positions = [i for i, example in enumerate(examples) if example["label"] == label]
        shuffled = [int(i) for i in random.permutation(positions)]
        n = len(shuffled)

        validation_count = int(round(n * validation_fraction))
        test_count = int(round(n * test_fraction))

        if n >= 3:
            validation_count = max(validation_count, 1 if validation_fraction > 0 else 0)
            test_count = max(test_count, 1 if test_fraction > 0 else 0)

        while n > 0 and validation_count + test_count >= n:
            if test_count >= validation_count and test_count > 0:
                test_count -= 1
            elif validation_count > 0:
                validation_count -= 1

        validation_positions.update(shuffled[:validation_count])
        test_positions.update(shuffled[validation_count:validation_count + test_count])

    train, validation, test = [], [], []

    for i, example in enumerate(examples):
        if i in test_positions:
            test.append(example)
        elif i in validation_positions:
            validation.append(example)
        else:
            train.append(example)

    return train, validation, test


def build_splits(seed=0):
    """
    The development splits: {"train", "validation", "dev_test_v1"}.

    The original file is split exactly as in decision-v1, so dev_test_v1 is
    the same 30 examples v1 was tested on. The additions (if the file
    exists) go to train and validation only. The holdout is NOT included.
    """
    original = load_examples(DATA_PATH)
    train, validation, dev_test = split_examples(original, 0.15, 0.15, seed)

    if os.path.exists(ADDITIONS_PATH):
        additions = load_examples(ADDITIONS_PATH)
        check_unique(original + additions, "original + additions")

        add_train, add_validation, add_test = split_examples(additions, ADDITIONS_VALIDATION_FRACTION, 0.0, seed)
        assert not add_test

        train = train + add_train
        validation = validation + add_validation

    # Half of the held-back pool picks the early-stopping epoch, the other
    # half (never used for that) fits the temperature and review rules.
    validation, calibration, unused = split_examples(validation, CALIBRATION_FRACTION, 0.0, seed)
    assert not unused

    return {"train": train, "validation": validation, "calibration": calibration, "dev_test_v1": dev_test}


def development_examples():
    """Every example that is NOT holdout (original + additions)."""
    examples = load_examples(DATA_PATH)

    if os.path.exists(ADDITIONS_PATH):
        examples += load_examples(ADDITIONS_PATH)

    return examples


def load_holdout(path=HOLDOUT_PATH):
    """
    The untouched evaluation set. Raises ValueError if any holdout example
    repeats (exactly) a development example.
    """
    holdout = load_examples(path)
    check_unique(development_examples() + holdout, "development + holdout")

    return holdout


def token_overlap(a, b):
    """Jaccard overlap of the two examples' token sets (0 = nothing shared, 1 = same words)."""
    first, second = set(tokenize(full_text(a))), set(tokenize(full_text(b)))

    return len(first & second) / len(first | second) if first | second else 0.0


def near_duplicates(examples_a, examples_b, threshold=NEAR_DUPLICATE_THRESHOLD):
    """[(id_a, id_b, overlap)] for every pair at or above threshold."""
    return [
        (a["id"], b["id"], overlap)
        for a in examples_a
        for b in examples_b
        if (overlap := token_overlap(a, b)) >= threshold
    ]


def encode_example(example, model):
    """Example -> (token_ids, target class ID), using the model's vocabulary and max_length."""
    return model.prepare(full_text(example))["token_ids"], label_to_id(example["label"])


def describe(examples):
    """Counts per label and per source."""
    labels = {label: 0 for label in DECISION_LABELS}
    sources = {}

    for example in examples:
        labels[example["label"]] += 1
        sources[example["source"]] = sources.get(example["source"], 0) + 1

    return {"count": len(examples), "labels": labels, "sources": sources}
