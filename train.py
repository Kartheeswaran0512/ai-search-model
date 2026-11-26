# """
# Training: make the model learn from data/job_queries.jsonl.

#     for each epoch:
#         shuffle the training examples (fixed seed)
#         for each group ("batch") of batch_size examples:
#             forward + loss + backward for each example     (backward.py)
#             average the gradients over the batch
#             optimizer step: change every weight a little    (optimizer.py)
#             keep the <PAD> embedding row at zero
#         measure loss and metrics on the train AND test set  (metrics.py)

# The vocabulary is built from the TRAINING texts only, so words that appear
# only in the test set become <UNK>, just as new words will in real use.

# Run:  python train.py           full training run with a report
#       python train.py --sgd     the same with plain SGD, for comparison

# Nothing is saved: the trained model exists only while this runs.
# """

# import sys
# import time

# import numpy as np

# from backward import forward, loss_and_gradients, parameters, PARAMETER_NAMES
# from dataset import HOLDOUT_WORDS, describe, encode_example, has_holdout_word, load_examples, split_examples
# from entity_decoder import decode_entities, group_entities
# from labels import INTENT_LABELS
# from loss import joint_loss
# from metrics import confusion_matrix, intent_accuracy, span_scores, token_accuracy
# from model import SearchModel
# from optimizer import make_optimizer
# from tokenizer import PAD_ID, is_number
# from vocabulary import Vocabulary


# DEFAULT_CONFIG = {
#     "embedding_dim": 16,
#     "ffn_hidden_dim": 64,
#     "optimizer": "adam",
#     "learning_rate": 0.01,
#     "batch_size": 8,
#     "epochs": 40,
#     "entity_weight": 1.0,
#     "seed": 0,
#     "test_fraction": 0.2,
# }


# def make_config(**changes):
#     unknown = set(changes) - set(DEFAULT_CONFIG)

#     if unknown:
#         raise ValueError(f"Unknown settings: {sorted(unknown)}")

#     config = dict(DEFAULT_CONFIG, **changes)

#     if not isinstance(config["batch_size"], int) or config["batch_size"] < 1:
#         raise ValueError("batch_size must be a whole number of at least 1")

#     if not isinstance(config["epochs"], int) or config["epochs"] < 0:
#         raise ValueError("epochs must be a whole number of at least 0")

#     return config


# def build_model(train_examples, config):
#     vocab = Vocabulary.from_texts([example["text"] for example in train_examples])

#     return SearchModel(
#         vocab,
#         embedding_dim=config["embedding_dim"],
#         ffn_hidden_dim=config["ffn_hidden_dim"],
#         seed=config["seed"],
#     )


# # -------------------------
# # One optimizer step
# # -------------------------

# def batch_gradients(model, encoded_batch, entity_weight=1.0):
#     """Average loss and average gradients over a list of (token_ids, intent, targets)."""
#     if not encoded_batch:
#         raise ValueError("A batch needs at least one example")

#     totals = {name: np.zeros_like(array, dtype=float) for name, array in parameters(model).items()}
#     loss = intent_part = entity_part = 0.0

#     for token_ids, intent_target, entity_targets in encoded_batch:
#         result = loss_and_gradients(model, token_ids, intent_target, entity_targets, entity_weight)

#         loss += result["loss"]
#         intent_part += result["intent_loss"]
#         entity_part += result["entity_loss"]

#         for name in PARAMETER_NAMES:
#             totals[name] += result["gradients"][name]

#     size = len(encoded_batch)

#     return {
#         "loss": loss / size,
#         "intent_loss": intent_part / size,
#         "entity_loss": entity_part / size,
#         "gradients": {name: total / size for name, total in totals.items()},
#     }


# def train_step(model, optimizer, encoded_batch, entity_weight=1.0):
#     result = batch_gradients(model, encoded_batch, entity_weight)

#     optimizer.step(parameters(model), result["gradients"])

#     # <PAD> never gets a gradient, so it cannot move; this keeps the rule explicit
#     model.embedding.matrix[PAD_ID] = 0.0

#     return result


# # -------------------------
# # Evaluation
# # -------------------------

# def predict_example(model, example):
#     token_ids = model.vocab.encode(example["tokens"])
#     cache = forward(model, token_ids)

#     return {
#         "token_ids": token_ids,
#         "cache": cache,
#         "intent": cache["intent"]["intent"],
#         "tags": cache["entity"]["tags"],
#     }


# def evaluate(model, examples, entity_weight=1.0):
#     """Loss and every metric over a list of examples. Changes nothing."""
#     losses = []
#     gold_intents, predicted_intents = [], []
#     gold_tags, predicted_tags = [], []

#     for example in examples:
#         prediction = predict_example(model, example)
#         token_ids, intent_target, entity_targets = encode_example(example, model.vocab)
#         cache = prediction["cache"]

#         losses.append(joint_loss(cache["intent"]["logits"], intent_target, cache["entity"]["logits"],
#                                  entity_targets, cache["mask"], entity_weight)["loss"])

#         gold_intents.append(example["intent"])
#         predicted_intents.append(prediction["intent"])
#         gold_tags.append(example["tags"])
#         predicted_tags.append(prediction["tags"])

#     spans = span_scores(gold_tags, predicted_tags)

#     return {
#         "loss": float(np.mean(losses)) if losses else None,
#         "intent_accuracy": intent_accuracy(gold_intents, predicted_intents),
#         "token_accuracy": token_accuracy(gold_tags, predicted_tags),
#         "span": spans["overall"],
#         "span_per_type": spans["per_type"],
#         "confusion": confusion_matrix(gold_intents, predicted_intents),
#         "predicted_intents": predicted_intents,
#         "predicted_tags": predicted_tags,
#     }


# # -------------------------
# # The training loop
# # -------------------------

# def train(train_examples, test_examples, config=None, log=None):
#     """
#     Returns (model, history). history[0] is before any training; history[e]
#     is after epoch e. log(text) is called with one line per epoch, if given.
#     """
#     config = config or make_config()
#     model = build_model(train_examples, config)
#     optimizer = make_optimizer(config["optimizer"], config["learning_rate"])
#     shuffle = np.random.default_rng(config["seed"])

#     encoded = [encode_example(example, model.vocab) for example in train_examples]
#     weight = config["entity_weight"]

#     def snapshot(epoch, batch_loss):
#         entry = {
#             "epoch": epoch,
#             "batch_loss": batch_loss,
#             "train": evaluate(model, train_examples, weight),
#             "test": evaluate(model, test_examples, weight) if test_examples else None,
#         }

#         if log:
#             log(format_epoch(entry))

#         return entry

#     history = [snapshot(0, None)]

#     for epoch in range(1, config["epochs"] + 1):
#         order = shuffle.permutation(len(encoded))
#         batch_losses = []

#         for start in range(0, len(order), config["batch_size"]):
#             batch = [encoded[i] for i in order[start:start + config["batch_size"]]]
#             batch_losses.append(train_step(model, optimizer, batch, weight)["loss"])

#         history.append(snapshot(epoch, float(np.mean(batch_losses))))

#     return model, history


# # -------------------------
# # Reading the history honestly
# # -------------------------

# def overfitting_notes(history):
#     """Plain-language warnings, computed from the numbers (not assumed)."""
#     notes = []
#     trained = [h for h in history if h["epoch"] > 0 and h["test"] is not None]

#     if not trained:
#         return notes

#     first, last = history[0], trained[-1]
#     best = min(trained, key=lambda h: h["test"]["loss"])

#     if last["train"]["loss"] >= first["train"]["loss"]:
#         notes.append("Training loss did not go down: the model did not learn. Investigate before trusting anything else.")

#     if last["test"]["loss"] > best["test"]["loss"] * 1.10:
#         notes.append(
#             f"Test loss was lowest at epoch {best['epoch']} ({best['test']['loss']:.3f}) and ended at "
#             f"{last['test']['loss']:.3f} while training loss kept falling: the model started memorising "
#             f"the training set (overfitting)."
#         )

#     for name, key in [("intent accuracy", "intent_accuracy"), ("span F1", None)]:
#         train_value = last["train"][key] if key else last["train"]["span"]["f1"]
#         test_value = last["test"][key] if key else last["test"]["span"]["f1"]

#         if train_value is not None and test_value is not None and train_value - test_value > 0.15:
#             notes.append(f"Final {name} is {train_value:.2f} on train but {test_value:.2f} on test: "
#                          f"a gap of {train_value - test_value:.2f}, which points to overfitting.")

#     return notes


# def value(number, digits=3):
#     return "n/a" if number is None else f"{number:.{digits}f}"


# def format_epoch(entry):
#     train, test = entry["train"], entry["test"]
#     batch = value(entry["batch_loss"]) if entry["batch_loss"] is not None else "  -  "

#     return (
#         f"{entry['epoch']:>5}  {batch:>6}  | {value(train['loss']):>6} {value(test['loss']):>6}"
#         f"  | {value(train['intent_accuracy'], 2):>5} {value(test['intent_accuracy'], 2):>5}"
#         f"  | {value(train['token_accuracy'], 2):>5} {value(test['token_accuracy'], 2):>5}"
#         f"  | {value(train['span']['f1'], 2):>5} {value(test['span']['f1'], 2):>5}"
#     )


# EPOCH_HEADER = (
#     "epoch   batch  |  loss (train test)  | intent acc  | token acc   | span F1\n"
#     "        loss   |  train   test       | train test  | train test  | train test"
# )


# # -------------------------
# # The full run
# # -------------------------

# def main(argv=None):
#     argv = sys.argv[1:] if argv is None else argv
#     config = make_config(optimizer="sgd", learning_rate=0.1) if "--sgd" in argv else make_config()

#     examples = load_examples()
#     train_examples, test_examples = split_examples(examples, config["test_fraction"], config["seed"])

#     print("=== Phase 9: Training ===")
#     print()
#     print("Data:", len(examples), "hand-written examples,", len(train_examples), "train /", len(test_examples), "test")
#     for name, part in [("train", train_examples), ("test", test_examples)]:
#         summary = describe(part)
#         print(f"  {name:<5} intents {summary['intents']}")
#         print(f"        entity spans {summary['entities']}")
#     print("Held-out words (test only, become <UNK>):", sorted(HOLDOUT_WORDS))
#     print("Settings:", config)
#     print()

#     started = time.time()
#     model, history = train(train_examples, test_examples, config, log=None)
#     seconds = time.time() - started

#     print("Training vocabulary size:", len(model.vocab))
#     unk_in_test = sum(1 for e in test_examples for t in e["tokens"] if t not in model.vocab and not is_number(t))
#     print("Test tokens that are <UNK>:", unk_in_test)
#     print()
#     print(EPOCH_HEADER)
#     for entry in history:
#         print(format_epoch(entry))
#     print(f"({config['epochs']} epochs in {seconds:.1f} s)")
#     print()

#     final = history[-1]
#     test = final["test"]

#     print("--- Final test set, per entity type (whole spans) ---")
#     print(f"  {'type':<10} {'gold':>4} {'found':>5} {'right':>5}  {'precision':>9} {'recall':>6} {'F1':>5}")
#     for entity_type, scores in test["span_per_type"].items():
#         print(f"  {entity_type:<10} {scores['gold']:>4} {scores['predicted']:>5} {scores['true_positives']:>5}"
#               f"  {value(scores['precision'], 2):>9} {value(scores['recall'], 2):>6} {value(scores['f1'], 2):>5}")
#     overall = test["span"]
#     print(f"  {'ALL':<10} {overall['gold']:>4} {overall['predicted']:>5} {overall['true_positives']:>5}"
#           f"  {value(overall['precision'], 2):>9} {value(overall['recall'], 2):>6} {value(overall['f1'], 2):>5}")
#     print()

#     print("--- Final test set, intent confusion (rows = gold, columns = predicted) ---")
#     print("  " + " " * 11 + "".join(f"{label:>11}" for label in INTENT_LABELS))
#     for gold in INTENT_LABELS:
#         print(f"  {gold:<11}" + "".join(f"{test['confusion'][gold][p]:>11}" for p in INTENT_LABELS))
#     print()

#     print("--- Every test example ---")
#     for example, intent, tags in zip(test_examples, test["predicted_intents"], test["predicted_tags"]):
#         right = intent == example["intent"] and tags == example["tags"]
#         marker = "OK  " if right else "MISS"
#         held = " [held-out word]" if has_holdout_word(example) else ""
#         print(f"  {marker} {example['text']!r}{held}")
#         print(f"       intent: {intent} (gold {example['intent']})")
#         found = group_entities(decode_entities(example["tokens"], tags))
#         gold = group_entities(decode_entities(example["tokens"], example["tags"]))
#         print(f"       entities: {found}")
#         if found != gold:
#             print(f"       gold:     {gold}")
#     print()

#     print("--- Overfitting check ---")
#     notes = overfitting_notes(history)
#     for note in notes or ["No overfitting signal by these rules (test loss did not rise >10% above its best, gaps <= 0.15)."]:
#         print(" -", note)
#     print()
#     print(f"Reminder: {len(train_examples)} training examples is tiny. These numbers show the model learns this data;")
#     print("they do not show it understands arbitrary job queries. Nothing was saved.")

#     return model, history


# if __name__ == "__main__":
#     main()




"""
Phase 10 Training: <UNK> handling + validation + early stopping.

    for each epoch:
        shuffle the training examples (fixed seed)
        for each group ("batch") of batch_size examples:
            forward + loss + backward for each example
            average the gradients over the batch
            optimizer step: change every weight a little
            keep the <PAD> embedding row at zero

        evaluate TRAIN and VALIDATION sets

        if validation loss improves:
            keep a copy of the best model parameters

        if validation loss does not improve for "patience" epochs:
            stop early

    after training:
        restore the best validation model
        evaluate the TEST set exactly once

The vocabulary is built from TRAINING texts only.
Words that appear only in validation/test or future real queries become <UNK>.

Run:
    python train.py
    python train.py --sgd

Only `python train.py` saves: the best validation model goes to
MODEL_DIRECTORY ("model/"). Calling train() from code (tests,
experiments) saves nothing unless output_directory is given.
"""

import sys
import time

import numpy as np

from model_io import save_model

from backward import forward, loss_and_gradients, parameters, PARAMETER_NAMES
from dataset import (
    HOLDOUT_WORDS,
    describe,
    encode_example,
    has_holdout_word,
    load_examples,
    split_examples,
)
from entity_decoder import decode_entities, group_entities
from labels import INTENT_LABELS
from loss import joint_loss
from metrics import (
    confusion_matrix,
    intent_accuracy,
    span_scores,
    token_accuracy,
)
from model import SearchModel
from optimizer import make_optimizer
from tokenizer import PAD_ID, is_number
from vocabulary import Vocabulary


# Where `python train.py` saves the trained search model
# (inference.py loads it from here).
MODEL_DIRECTORY = "model"


DEFAULT_CONFIG = {
    "embedding_dim": 16,
    "ffn_hidden_dim": 64,
    "optimizer": "adam",
    "learning_rate": 0.01,
    "batch_size": 8,
    "epochs": 40,
    "entity_weight": 1.0,
    "seed": 0,

    # Phase 10
    "validation_fraction": 0.15,
    "test_fraction": 0.15,
    "patience": 5,
}


def make_config(**changes):
    unknown = set(changes) - set(DEFAULT_CONFIG)

    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")

    config = dict(DEFAULT_CONFIG, **changes)

    if not isinstance(config["batch_size"], int) or config["batch_size"] < 1:
        raise ValueError("batch_size must be a whole number of at least 1")

    if not isinstance(config["epochs"], int) or config["epochs"] < 0:
        raise ValueError("epochs must be a whole number of at least 0")

    if not isinstance(config["patience"], int) or config["patience"] < 1:
        raise ValueError("patience must be a whole number of at least 1")

    if config["validation_fraction"] < 0:
        raise ValueError("validation_fraction must be >= 0")

    if config["test_fraction"] < 0:
        raise ValueError("test_fraction must be >= 0")

    if config["validation_fraction"] + config["test_fraction"] >= 1:
        raise ValueError(
            "validation_fraction + test_fraction must be less than 1"
        )

    return config


def build_model(train_examples, config):
    """
    Build the model using TRAINING texts only.

    This is important for the unseen-word experiment:
    validation/test words do not enter the vocabulary.
    """

    vocab = Vocabulary.from_texts(
        [example["text"] for example in train_examples]
    )

    return SearchModel(
        vocab,
        embedding_dim=config["embedding_dim"],
        ffn_hidden_dim=config["ffn_hidden_dim"],
        seed=config["seed"],
    )


# -------------------------
# One optimizer step
# -------------------------

def batch_gradients(model, encoded_batch, entity_weight=1.0):
    """Average loss and average gradients over a batch."""

    if not encoded_batch:
        raise ValueError("A batch needs at least one example")

    totals = {
        name: np.zeros_like(array, dtype=float)
        for name, array in parameters(model).items()
    }

    loss = 0.0
    intent_part = 0.0
    entity_part = 0.0

    for token_ids, intent_target, entity_targets in encoded_batch:
        result = loss_and_gradients(
            model,
            token_ids,
            intent_target,
            entity_targets,
            entity_weight,
        )

        loss += result["loss"]
        intent_part += result["intent_loss"]
        entity_part += result["entity_loss"]

        for name in PARAMETER_NAMES:
            totals[name] += result["gradients"][name]

    size = len(encoded_batch)

    return {
        "loss": loss / size,
        "intent_loss": intent_part / size,
        "entity_loss": entity_part / size,
        "gradients": {
            name: total / size
            for name, total in totals.items()
        },
    }


def train_step(model, optimizer, encoded_batch, entity_weight=1.0):
    result = batch_gradients(
        model,
        encoded_batch,
        entity_weight,
    )

    optimizer.step(
        parameters(model),
        result["gradients"],
    )

    # <PAD> must remain all zeros.
    model.embedding.matrix[PAD_ID] = 0.0

    return result


# -------------------------
# Model checkpoint helpers
# -------------------------

def copy_parameters(model):
    """
    Keep an in-memory copy of every model parameter.

    Nothing is written to disk.
    """

    return {
        name: array.copy()
        for name, array in parameters(model).items()
    }


def restore_parameters(model, saved):
    """Restore an in-memory model checkpoint."""

    current = parameters(model)

    for name in PARAMETER_NAMES:
        current[name][...] = saved[name]

    # Keep the explicit <PAD> rule.
    model.embedding.matrix[PAD_ID] = 0.0


# -------------------------
# Evaluation
# -------------------------

def predict_example(model, example):
    token_ids = model.vocab.encode(example["tokens"])
    cache = forward(model, token_ids)

    return {
        "token_ids": token_ids,
        "cache": cache,
        "intent": cache["intent"]["intent"],
        "tags": cache["entity"]["tags"],
    }


def evaluate(model, examples, entity_weight=1.0):
    """Loss and every metric over a list of examples. Changes nothing."""

    losses = []

    gold_intents = []
    predicted_intents = []

    gold_tags = []
    predicted_tags = []

    for example in examples:
        prediction = predict_example(
            model,
            example,
        )

        token_ids, intent_target, entity_targets = encode_example(
            example,
            model.vocab,
        )

        cache = prediction["cache"]

        losses.append(
            joint_loss(
                cache["intent"]["logits"],
                intent_target,
                cache["entity"]["logits"],
                entity_targets,
                cache["mask"],
                entity_weight,
            )["loss"]
        )

        gold_intents.append(example["intent"])
        predicted_intents.append(prediction["intent"])

        gold_tags.append(example["tags"])
        predicted_tags.append(prediction["tags"])

    spans = span_scores(
        gold_tags,
        predicted_tags,
    )

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "intent_accuracy": intent_accuracy(
            gold_intents,
            predicted_intents,
        ),
        "token_accuracy": token_accuracy(
            gold_tags,
            predicted_tags,
        ),
        "span": spans["overall"],
        "span_per_type": spans["per_type"],
        "confusion": confusion_matrix(
            gold_intents,
            predicted_intents,
        ),
        "predicted_intents": predicted_intents,
        "predicted_tags": predicted_tags,
    }


# -------------------------
# Training loop
# -------------------------

def train(
    train_examples,
    validation_examples,
    test_examples,
    *,
    config=None,
    log=None,
    output_directory=None,
):
    """
    Train using TRAIN only.

    VALIDATION:
        Used after every epoch for early stopping.
        May be empty: then early stopping is off and the
        last epoch's weights are kept.

    TEST:
        Not evaluated during training.
        Evaluated only after the best validation model is restored.

    config, log and output_directory must be passed by name, so a
    config can never land in the test_examples slot by mistake.

    output_directory:
        None (the default) saves nothing. Only main() passes
        MODEL_DIRECTORY, so tests and experiments can never
        overwrite the real model.

    Returns:
        model, history
    """

    for name, examples in [
        ("train_examples", train_examples),
        ("validation_examples", validation_examples),
        ("test_examples", test_examples),
    ]:
        if not isinstance(examples, list):
            raise TypeError(
                f"{name} must be a list of examples; "
                f"got {type(examples).__name__}"
            )

    config = config or make_config()

    model = build_model(
        train_examples,
        config,
    )

    optimizer = make_optimizer(
        config["optimizer"],
        config["learning_rate"],
    )

    shuffle = np.random.default_rng(
        config["seed"]
    )

    encoded = [
        encode_example(example, model.vocab)
        for example in train_examples
    ]

    weight = config["entity_weight"]

    def snapshot(epoch, batch_loss):
        entry = {
            "epoch": epoch,
            "batch_loss": batch_loss,
            "train": evaluate(
                model,
                train_examples,
                weight,
            ),
            "validation": evaluate(
                model,
                validation_examples,
                weight,
            ) if validation_examples else None,
            "test": None,
        }

        if log:
            log(format_epoch(entry))

        return entry

    # Initial state before training.
    history = [
        snapshot(0, None)
    ]

    # Best validation checkpoint.
    best_validation_loss = None
    best_parameters = None
    best_epoch = 0

    # Number of consecutive epochs without improvement.
    bad_epochs = 0

    # If there is no validation data, early stopping cannot work.
    if not validation_examples:
        print(
            "WARNING: validation set is empty; "
            "early stopping is disabled."
        )

    for epoch in range(1, config["epochs"] + 1):

        order = shuffle.permutation(
            len(encoded)
        )

        batch_losses = []

        for start in range(
            0,
            len(order),
            config["batch_size"],
        ):
            batch = [
                encoded[i]
                for i in order[
                    start:start + config["batch_size"]
                ]
            ]

            result = train_step(
                model,
                optimizer,
                batch,
                weight,
            )

            batch_losses.append(
                result["loss"]
            )

        batch_loss = (
            float(np.mean(batch_losses))
            if batch_losses
            else None
        )

        entry = snapshot(
            epoch,
            batch_loss,
        )

        history.append(entry)

        validation_loss = (
            entry["validation"]["loss"]
            if entry["validation"] is not None
            else None
        )

        # -------------------------
        # Early stopping
        # -------------------------

        if validation_loss is not None:

            improved = (
                best_validation_loss is None
                or validation_loss < best_validation_loss
            )

            if improved:
                best_validation_loss = validation_loss

                best_parameters = copy_parameters(
                    model
                )

                best_epoch = epoch
                bad_epochs = 0

            else:
                bad_epochs += 1

                if bad_epochs >= config["patience"]:
                    print()
                    print(
                        f"Early stopping at epoch {epoch}: "
                        f"validation loss did not improve for "
                        f"{config['patience']} consecutive epochs."
                    )
                    break

    # -------------------------
    # Restore best model
    # -------------------------

    # Without validation data there is no best epoch to go back to,
    # so the last epoch's weights are kept as they are.
    if best_parameters is not None:
        restore_parameters(
            model,
            best_parameters,
        )

        print(
            f"Best validation model: epoch {best_epoch}, "
            f"validation loss {best_validation_loss:.4f}"
        )

    # Save the restored best-validation model, only when asked.
    if output_directory is not None:
        save_model(
            model,
            output_directory,
            overwrite=True,
        )

    # -------------------------
    # Final TEST evaluation
    # -------------------------

    final_test = evaluate(
        model,
        test_examples,
        weight,
    ) if test_examples else None

    # Store the final test result only after training
    # and best-model restoration.
    if history:
        history[-1]["test"] = final_test
        history[-1]["best_epoch"] = best_epoch
        history[-1]["best_validation_loss"] = best_validation_loss

    return model, history


# -------------------------
# Reading the history honestly
# -------------------------

def overfitting_notes(history):
    """
    Plain-language warnings based on TRAIN vs VALIDATION.

    The TEST set is intentionally not used here because it should remain
    untouched until final evaluation.
    """

    notes = []

    trained = [
        h
        for h in history
        if h["epoch"] > 0
        and h["validation"] is not None
    ]

    if not trained:
        return notes

    first = history[0]
    last = trained[-1]

    best = min(
        trained,
        key=lambda h: h["validation"]["loss"],
    )

    if last["train"]["loss"] >= first["train"]["loss"]:
        notes.append(
            "Training loss did not go down: "
            "the model did not learn. "
            "Investigate before trusting anything else."
        )

    if last["validation"]["loss"] > best["validation"]["loss"] * 1.10:
        notes.append(
            f"Validation loss was lowest at epoch "
            f"{best['epoch']} "
            f"({best['validation']['loss']:.3f}) "
            f"and ended at "
            f"{last['validation']['loss']:.3f} "
            f"while training loss kept falling: "
            f"this is a sign of possible overfitting."
        )

    for name, key in [
        ("intent accuracy", "intent_accuracy"),
        ("span F1", None),
    ]:
        train_value = (
            last["train"][key]
            if key
            else last["train"]["span"]["f1"]
        )

        validation_value = (
            last["validation"][key]
            if key
            else last["validation"]["span"]["f1"]
        )

        if (
            train_value is not None
            and validation_value is not None
            and train_value - validation_value > 0.15
        ):
            notes.append(
                f"Final {name} is "
                f"{train_value:.2f} on train but "
                f"{validation_value:.2f} on validation: "
                f"a gap of "
                f"{train_value - validation_value:.2f}, "
                f"which points to possible overfitting."
            )

    return notes


def value(number, digits=3):
    return (
        "n/a"
        if number is None
        else f"{number:.{digits}f}"
    )


def format_epoch(entry):
    train = entry["train"]
    validation = entry["validation"]

    batch = (
        value(entry["batch_loss"])
        if entry["batch_loss"] is not None
        else "  -  "
    )

    validation_loss = (
        validation["loss"]
        if validation is not None
        else None
    )

    validation_intent = (
        validation["intent_accuracy"]
        if validation is not None
        else None
    )

    validation_token = (
        validation["token_accuracy"]
        if validation is not None
        else None
    )

    validation_span = (
        validation["span"]["f1"]
        if validation is not None
        else None
    )

    return (
        f"{entry['epoch']:>5}  "
        f"{batch:>6}  | "
        f"{value(train['loss']):>6} "
        f"{value(validation_loss):>6}"
        f"  | "
        f"{value(train['intent_accuracy'], 2):>5} "
        f"{value(validation_intent, 2):>5}"
        f"  | "
        f"{value(train['token_accuracy'], 2):>5} "
        f"{value(validation_token, 2):>5}"
        f"  | "
        f"{value(train['span']['f1'], 2):>5} "
        f"{value(validation_span, 2):>5}"
    )


EPOCH_HEADER = (
    "epoch   batch  | loss (train val) | intent acc | "
    "token acc | span F1\n"
    "        loss   | train   val      | train val  | "
    "train val | train val"
)


# -------------------------
# Final run
# -------------------------

def main(argv=None):
    argv = (
        sys.argv[1:]
        if argv is None
        else argv
    )

    config = (
        make_config(
            optimizer="sgd",
            learning_rate=0.1,
        )
        if "--sgd" in argv
        else make_config()
    )

    examples = load_examples()

    (
        train_examples,
        validation_examples,
        test_examples,
    ) = split_examples(
        examples,
        validation_fraction=config["validation_fraction"],
        test_fraction=config["test_fraction"],
        seed=config["seed"],
    )

    print("=== Phase 10: <UNK> + Validation + Early Stopping ===")
    print()

    print(
        "Data:",
        len(examples),
        "hand-written examples,"
    )

    print(
        "      ",
        len(train_examples),
        "train /",
        len(validation_examples),
        "validation /",
        len(test_examples),
        "test",
    )

    for name, part in [
        ("train", train_examples),
        ("validation", validation_examples),
        ("test", test_examples),
    ]:
        summary = describe(part)

        print(
            f"  {name:<10} intents {summary['intents']}"
        )

        print(
            f"             entity spans {summary['entities']}"
        )

    print(
        "Held-out words (test only, become <UNK>):",
        sorted(HOLDOUT_WORDS),
    )

    print(
        "Settings:",
        config,
    )

    print()

    started = time.time()

    model, history = train(
        train_examples,
        validation_examples,
        test_examples,
        config=config,
        log=None,
        output_directory=MODEL_DIRECTORY,
    )

    seconds = time.time() - started

    print()
    print(
        "Training vocabulary size:",
        len(model.vocab),
    )

    # Count test words that are unknown to the training vocabulary.
    unk_in_test = sum(
        1
        for example in test_examples
        for token in example["tokens"]
        if token not in model.vocab
        and not is_number(token)
    )

    print(
        "Test tokens that are <UNK>:",
        unk_in_test,
    )

    print()

    print(EPOCH_HEADER)

    for entry in history:
        print(
            format_epoch(entry)
        )

    print(
        f"({len(history) - 1} epochs actually trained "
        f"in {seconds:.1f} s)"
    )

    print()

    final = history[-1]
    test = final["test"]

    if test is None:
        print("No test examples available.")
        return model, history

    print(
        "--- Final TEST set, per entity type "
        "(whole spans) ---"
    )

    print(
        f"  {'type':<10} "
        f"{'gold':>4} "
        f"{'found':>5} "
        f"{'right':>5}  "
        f"{'precision':>9} "
        f"{'recall':>6} "
        f"{'F1':>5}"
    )

    for entity_type, scores in test["span_per_type"].items():
        print(
            f"  {entity_type:<10} "
            f"{scores['gold']:>4} "
            f"{scores['predicted']:>5} "
            f"{scores['true_positives']:>5}"
            f"  {value(scores['precision'], 2):>9} "
            f"{value(scores['recall'], 2):>6} "
            f"{value(scores['f1'], 2):>5}"
        )

    overall = test["span"]

    print(
        f"  {'ALL':<10} "
        f"{overall['gold']:>4} "
        f"{overall['predicted']:>5} "
        f"{overall['true_positives']:>5}"
        f"  {value(overall['precision'], 2):>9} "
        f"{value(overall['recall'], 2):>6} "
        f"{value(overall['f1'], 2):>5}"
    )

    print()

    print(
        "--- Final TEST set, intent confusion "
        "(rows = gold, columns = predicted) ---"
    )

    print(
        "  "
        + " " * 11
        + "".join(
            f"{label:>11}"
            for label in INTENT_LABELS
        )
    )

    for gold in INTENT_LABELS:
        print(
            f"  {gold:<11}"
            + "".join(
                f"{test['confusion'][gold][predicted]:>11}"
                for predicted in INTENT_LABELS
            )
        )

    print()

    print("--- Every TEST example ---")

    for (
        example,
        intent,
        tags,
    ) in zip(
        test_examples,
        test["predicted_intents"],
        test["predicted_tags"],
    ):
        right = (
            intent == example["intent"]
            and tags == example["tags"]
        )

        marker = (
            "OK  "
            if right
            else "MISS"
        )

        held = (
            " [held-out word]"
            if has_holdout_word(example)
            else ""
        )

        print(
            f"  {marker} "
            f"{example['text']!r}"
            f"{held}"
        )

        print(
            f"       intent: {intent} "
            f"(gold {example['intent']})"
        )

        found = group_entities(
            decode_entities(
                example["tokens"],
                tags,
            )
        )

        gold = group_entities(
            decode_entities(
                example["tokens"],
                example["tags"],
            )
        )

        print(
            f"       entities: {found}"
        )

        if found != gold:
            print(
                f"       gold:     {gold}"
            )

    print()

    print("--- Early stopping / best model ---")

    best_epoch = final.get(
        "best_epoch",
        0,
    )

    best_validation_loss = final.get(
        "best_validation_loss"
    )

    print(
        "Best validation epoch:",
        best_epoch,
    )

    print(
        "Best validation loss:",
        value(best_validation_loss),
    )

    print()

    print("--- Overfitting check ---")

    notes = overfitting_notes(
        history
    )

    for note in notes or [
        "No strong overfitting signal by the current train/validation rules."
    ]:
        print(
            " -",
            note,
        )

    print()

    print(
        f"Reminder: {len(train_examples)} training examples "
        f"is tiny."
    )

    print(
        "These numbers show how the model behaves on this dataset;"
    )

    print(
        "they do not show that it understands arbitrary job queries."
    )

    print(
        "The TEST set was evaluated only after the best validation "
        "model was restored."
    )

    print(
        f"The best validation model was saved to {MODEL_DIRECTORY}/."
    )

    return model, history


if __name__ == "__main__":
    main()

