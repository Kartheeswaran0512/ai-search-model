"""
Train the Decision Model on the recruitment data (see dataset.build_splits).

`python -m decision.train` (main) runs:

    1. train on TRAIN, early stopping on VALIDATION       (train() below)
    2. fit the temperature on CALIBRATION                 (calibrate)
    3. choose the review rules on CALIBRATION             (review_thresholds.py)
    4. save to models/decision/
    5. report VALIDATION and CALIBRATION, and dev_test_v1 marked
       CONTAMINATED (comparison only)

VALIDATION and CALIBRATION are disjoint halves of the held-back data:
validation picks the epoch, calibration (never used for that) fits the
temperature and the review rules.

It never reads the holdout set: that is decision/evaluate_holdout.py, run
once at the very end.

train() uses the same loop as the Search Model's train.py:

    for each epoch:
        shuffle the training examples (fixed seed)
        for each batch: forward + loss + backward per example,
                        average the gradients, one optimizer step,
                        keep the <PAD> embedding row at zero
        evaluate TRAIN and VALIDATION
        keep a copy of the weights with the best validation loss
        stop early after `patience` epochs without improvement

    after training:
        restore the best validation weights
        evaluate the TEST set exactly once
        save to output_directory, only if one was given

The vocabulary is built from the TRAINING texts only.

Run from the project root:
    python -m decision.train
"""

import os
import sys
import time

import numpy as np

from optimizer import make_optimizer
from tokenizer import NUM_ID, PAD_ID, SPECIAL_TOKENS, UNK_ID
from vocabulary import Vocabulary

from decision.backward import PARAMETER_NAMES, loss_and_gradients, parameters
from decision.calibration import calibration_summary, fit_temperature
from decision.dataset import build_splits, describe, encode_example, full_text
from decision.labels import DECISION_LABELS
from decision.loss import classification_loss
from decision.metrics import classification_report
from decision.model import DecisionModel, review
from decision.model_io import DEFAULT_DIRECTORY, load_model, save_model
from decision.review_thresholds import MIN_AUTO_EXAMPLES, TARGET_AUTO_ACCURACY, select_rules


DEFAULT_CONFIG = {
    "embedding_dim": 16,
    "ffn_hidden_dim": 64,
    "max_length": 128,
    "optimizer": "adam",
    "learning_rate": 0.01,
    "batch_size": 8,
    "epochs": 60,
    "patience": 8,
    "seed": 0,
    "validation_fraction": 0.15,
    "test_fraction": 0.15,

    # Words seen fewer times than this in TRAIN are left out of the
    # vocabulary, so they become <UNK> and the <UNK> row gets trained.
    # 1 keeps every word (the Search Model's behaviour). 2 was chosen on
    # VALIDATION loss (0.56 vs 1.14 for 1), never on test.
    "min_word_count": 2,

    # Share of real training tokens swapped for <UNK> in each batch
    # (fixed seed). Teaches the model to cope with unseen words instead of
    # meeting an untrained <UNK> vector for the first time at test.
    "unk_dropout": 0.1,
}


def make_config(**changes):
    unknown = set(changes) - set(DEFAULT_CONFIG)

    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")

    config = dict(DEFAULT_CONFIG, **changes)

    for name, minimum in [("batch_size", 1), ("epochs", 0), ("patience", 1), ("max_length", 1)]:
        value = config[name]

        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be a whole number of at least {minimum}")

    if config["validation_fraction"] < 0 or config["test_fraction"] < 0:
        raise ValueError("fractions must be >= 0")

    if config["validation_fraction"] + config["test_fraction"] >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1")

    if not 0.0 <= config["unk_dropout"] < 1.0:
        raise ValueError("unk_dropout must be at least 0 and below 1")

    return config


def build_vocabulary(texts, min_word_count=1):
    """
    Vocabulary from training texts, keeping words seen at least min_word_count
    times. IDs follow first-seen order, like Vocabulary.from_texts.
    """
    full = Vocabulary.from_texts(texts)

    if min_word_count <= 1:
        return full

    counts = {}

    for text in texts:
        for token_id in full.encode_text(text):
            counts[token_id] = counts.get(token_id, 0) + 1

    special = len(SPECIAL_TOKENS)
    kept = [token for token_id, token in enumerate(full.tokens)
            if token_id < special or counts.get(token_id, 0) >= min_word_count]

    return Vocabulary(kept)


def build_model(train_examples, config):
    """A fresh model whose vocabulary comes from the TRAINING texts only."""
    vocab = build_vocabulary([full_text(example) for example in train_examples], config["min_word_count"])

    return DecisionModel(
        vocab,
        labels=DECISION_LABELS,
        embedding_dim=config["embedding_dim"],
        ffn_hidden_dim=config["ffn_hidden_dim"],
        max_length=config["max_length"],
        seed=config["seed"],
    )


# -------------------------
# One optimizer step
# -------------------------

def batch_gradients(model, encoded_batch):
    """Average loss and average gradients over a batch of (token_ids, target)."""
    if not encoded_batch:
        raise ValueError("A batch needs at least one example")

    totals = {name: np.zeros_like(array, dtype=float) for name, array in parameters(model).items()}
    loss = 0.0

    for token_ids, target in encoded_batch:
        result = loss_and_gradients(model, token_ids, target)
        loss += result["loss"]

        for name in PARAMETER_NAMES:
            totals[name] += result["gradients"][name]

    size = len(encoded_batch)

    return {"loss": loss / size, "gradients": {name: total / size for name, total in totals.items()}}


def train_step(model, optimizer, encoded_batch):
    result = batch_gradients(model, encoded_batch)
    optimizer.step(parameters(model), result["gradients"])

    # <PAD> must remain all zeros
    model.embedding.matrix[PAD_ID] = 0.0

    return result


def drop_to_unk(encoded_batch, rate, random):
    """Replace a share `rate` of real (non-<PAD>, non-<NUM>) tokens with <UNK>. Returns a new batch."""
    if rate <= 0:
        return encoded_batch

    dropped = []

    for token_ids, target in encoded_batch:
        ids = np.asarray(token_ids)
        candidates = (ids != PAD_ID) & (ids != NUM_ID)
        swap = candidates & (random.random(ids.shape[0]) < rate)
        dropped.append((np.where(swap, UNK_ID, ids).tolist(), target))

    return dropped


def copy_parameters(model):
    return {name: array.copy() for name, array in parameters(model).items()}


def restore_parameters(model, saved):
    current = parameters(model)

    for name in PARAMETER_NAMES:
        current[name][...] = saved[name]

    model.embedding.matrix[PAD_ID] = 0.0


# -------------------------
# Evaluation
# -------------------------

def evaluate(model, examples):
    """
    Loss, metrics, and every prediction over a list of examples. Changes nothing.

    "loss" is the plain cross-entropy (temperature 1), the quantity training
    minimizes and early stopping watches. Decisions and review status use
    the model's calibrated probabilities (its temperature).
    """
    losses = []
    gold = []
    predicted = []
    decisions = []
    all_logits = []
    targets = []
    unknown_ratios = []

    for example in examples:
        prepared = model.prepare(full_text(example))
        logits = model.steps(prepared["token_ids"])["head"]["logits"]
        _, target = encode_example(example, model)

        loss = classification_loss(logits, target)
        decision = review(model.probabilities(logits), model.labels, prepared["unknown_ratio"], model.review_rules)

        losses.append(loss["loss"])
        gold.append(example["label"])
        predicted.append(decision["label"])
        decisions.append(decision)
        all_logits.append(logits)
        targets.append(target)
        unknown_ratios.append(prepared["unknown_ratio"])

    report = classification_report(gold, predicted, model.labels)

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "per_class": report["per_class"],
        "confusion": report["confusion"],
        "gold": gold,
        "predicted": predicted,
        "decisions": decisions,
        "logits": np.array(all_logits),
        "targets": np.array(targets, dtype=int),
        "unknown_ratios": unknown_ratios,
    }


# -------------------------
# Calibration and review rules (VALIDATION only)
# -------------------------

def calibrate(model, validation_examples):
    """
    Fit the temperature on VALIDATION and set it on the model.
    Returns the before/after calibration summaries.
    """
    if not validation_examples:
        raise ValueError("Calibration needs validation examples")

    result = evaluate(model, validation_examples)

    before = calibration_summary(result["logits"], result["targets"], 1.0)
    temperature = fit_temperature(result["logits"], result["targets"])
    after = calibration_summary(result["logits"], result["targets"], temperature)

    model.temperature = temperature

    return {"temperature": temperature, "before": before, "after": after, "count": len(validation_examples)}


def choose_review_rules(model, validation_examples):
    """Apply review_thresholds' fixed policy on VALIDATION (calibrated) and set the rules on the model."""
    result = evaluate(model, validation_examples)
    probabilities = model.probabilities(result["logits"])

    chosen, results, qualified = select_rules(probabilities, result["unknown_ratios"], result["gold"], model.labels)
    model.review_rules = dict(chosen["rules"])

    return {"chosen": chosen, "results": results, "qualified": qualified}


# -------------------------
# Training loop
# -------------------------

def train(train_examples, validation_examples, test_examples, *, config=None, log=None, output_directory=None):
    """
    Train on TRAIN, early-stop on VALIDATION, evaluate TEST once at the end.

    output_directory: None (default) saves nothing.

    Returns model, history. history[-1] also holds "test", "best_epoch"
    and "best_validation_loss".
    """
    for name, examples in [("train_examples", train_examples), ("validation_examples", validation_examples),
                           ("test_examples", test_examples)]:
        if not isinstance(examples, list):
            raise TypeError(f"{name} must be a list of examples; got {type(examples).__name__}")

    if not train_examples:
        raise ValueError("train_examples is empty")

    config = config or make_config()
    model = build_model(train_examples, config)
    optimizer = make_optimizer(config["optimizer"], config["learning_rate"])
    shuffle = np.random.default_rng(config["seed"])
    dropout_random = np.random.default_rng(config["seed"] + 1)
    encoded = [encode_example(example, model) for example in train_examples]

    def snapshot(epoch, batch_loss):
        entry = {
            "epoch": epoch,
            "batch_loss": batch_loss,
            "train": evaluate(model, train_examples),
            "validation": evaluate(model, validation_examples) if validation_examples else None,
            "test": None,
        }

        if log:
            log(format_epoch(entry))

        return entry

    history = [snapshot(0, None)]

    best_validation_loss = None
    best_parameters = None
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, config["epochs"] + 1):
        order = shuffle.permutation(len(encoded))
        batch_losses = []

        for start in range(0, len(order), config["batch_size"]):
            batch = [encoded[i] for i in order[start:start + config["batch_size"]]]
            batch = drop_to_unk(batch, config["unk_dropout"], dropout_random)
            batch_losses.append(train_step(model, optimizer, batch)["loss"])

        entry = snapshot(epoch, float(np.mean(batch_losses)))
        history.append(entry)

        if entry["validation"] is None:
            continue

        validation_loss = entry["validation"]["loss"]

        if best_validation_loss is None or validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_parameters = copy_parameters(model)
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

            if bad_epochs >= config["patience"]:
                history[-1]["early_stopped"] = True
                break

    # Without validation data there is no best epoch: keep the last weights
    if best_parameters is not None:
        restore_parameters(model, best_parameters)

    history[-1]["test"] = evaluate(model, test_examples) if test_examples else None
    history[-1]["best_epoch"] = best_epoch
    history[-1]["best_validation_loss"] = best_validation_loss

    if output_directory is not None:
        save_model(model, output_directory, overwrite=True)

    return model, history


# -------------------------
# Printing
# -------------------------

def value(number, digits=3):
    return "n/a" if number is None else f"{number:.{digits}f}"


def format_epoch(entry):
    train = entry["train"]
    validation = entry["validation"] or {}
    batch = value(entry["batch_loss"]) if entry["batch_loss"] is not None else "  -  "

    return (
        f"{entry['epoch']:>5}  {batch:>6}  | "
        f"{value(train['loss']):>6} {value(validation.get('loss')):>6}  | "
        f"{value(train['accuracy'], 2):>5} {value(validation.get('accuracy'), 2):>5}  | "
        f"{value(train['macro_f1'], 2):>5} {value(validation.get('macro_f1'), 2):>5}"
    )


EPOCH_HEADER = (
    "epoch   batch  | loss (train  val) | accuracy    | macro F1\n"
    "        loss   |                   | train  val  | train  val"
)


def print_report(name, result, labels=DECISION_LABELS):
    print(f"--- {name}: accuracy {value(result['accuracy'], 3)}, macro F1 {value(result['macro_f1'], 3)} ---")
    print(f"  {'label':<10} {'gold':>4} {'found':>5} {'right':>5}  {'precision':>9} {'recall':>6} {'F1':>5}")

    for label in labels:
        s = result["per_class"][label]
        print(f"  {label:<10} {s['gold']:>4} {s['predicted']:>5} {s['true_positives']:>5}  "
              f"{value(s['precision'], 2):>9} {value(s['recall'], 2):>6} {value(s['f1'], 2):>5}")

    print()
    print("  confusion (rows = gold, columns = predicted)")
    print("  " + " " * 10 + "".join(f"{label:>10}" for label in labels))

    for gold in labels:
        print(f"  {gold:<10}" + "".join(f"{result['confusion'][gold][p]:>10}" for p in labels))

    print()


def print_review_summary(examples, result):
    """How the review rules split the examples, and how accurate each side is."""
    groups = {"auto": [], "needs_review": []}

    for example, decision in zip(examples, result["decisions"]):
        groups[decision["status"]].append(decision["label"] == example["label"])

    for status, outcomes in groups.items():
        right = sum(outcomes)
        print(f"  {status:<13} {len(outcomes):>3} examples, {right} right"
              + (f" ({right / len(outcomes):.0%})" if outcomes else ""))


def print_calibration(calibration):
    print(f"--- Calibration on CALIBRATION split ({calibration['count']} examples): "
          f"temperature {calibration['temperature']:.3f} ---")
    print(f"  {'':<22} {'NLL':>6} {'Brier':>6} {'ECE':>6} {'mean conf':>9} {'accuracy':>8}")

    for name in ["before", "after"]:
        s = calibration[name]
        print(f"  {name + ' (T=' + format(s['temperature'], '.2f') + ')':<22} {s['nll']:>6.3f} {s['brier']:>6.3f} "
              f"{s['ece']:>6.3f} {s['mean_confidence']:>9.3f} {s['accuracy']:>8.3f}")

    print()
    print("  reliability (after): confidence bin -> count, mean confidence, accuracy")

    for row in calibration["after"]["reliability"]:
        if row["count"]:
            print(f"    {row['low']:.1f}-{row['high']:.1f}: {row['count']:>3}  "
                  f"conf {row['confidence']:.2f}  acc {row['accuracy']:.2f}")

    print()


def print_rule_selection(selection):
    chosen = selection["chosen"]

    print(f"--- Review rules chosen on CALIBRATION split (target auto accuracy >= {TARGET_AUTO_ACCURACY}, "
          f">= {MIN_AUTO_EXAMPLES} auto examples) ---")

    if not selection["qualified"]:
        print("  NO candidate reached the target: using the strictest rule in the grid.")

    print(f"  chosen {chosen['rules']}")
    print(f"  calibration split: {chosen['auto']} of {chosen['count']} auto (coverage {chosen['coverage']:.2f}), "
          f"auto accuracy {value(chosen['auto_accuracy'], 3)}, {chosen['auto_errors']} wrong but auto; "
          f"{chosen['review']} to review ({chosen['review_errors']} of them wrong)")

    # A few reference points from the same grid, to show the trade-off
    print("  trade-off (unknown-ratio rule off):")

    for result in selection["results"]:
        rules = result["rules"]

        if rules["max_unknown_ratio"] == 1.0 and rules["min_margin"] in (0.2, 0.4)                 and rules["min_confidence"] in (0.5, 0.7, 0.9):
            print(f"    conf>={rules['min_confidence']:.2f} margin>={rules['min_margin']:.2f}: "
                  f"coverage {value(result['coverage'], 2)}, auto accuracy {value(result['auto_accuracy'], 3)}, "
                  f"{result['auto_errors']} wrong but auto")

    print()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    config = make_config()

    splits = build_splits(config["seed"])
    train_examples, validation_examples = splits["train"], splits["validation"]
    calibration_examples = splits["calibration"]
    dev_test = splits["dev_test_v1"]

    print("=== Decision Model v2: recruitment email classification ===")
    print()
    print("Data (holdout NOT loaded):")

    for name, part in [("train", train_examples), ("validation", validation_examples),
                       ("calibration", calibration_examples), ("dev_test_v1", dev_test)]:
        summary = describe(part)
        print(f"  {name:<12} {summary['count']:>4} {summary['labels']} {summary['sources']}")

    print("Settings:", config)
    print()

    started = time.time()
    model, history = train(train_examples, validation_examples, [], config=config)
    seconds = time.time() - started

    final = history[-1]

    print("Training vocabulary size:", len(model.vocab))
    print()
    print(EPOCH_HEADER)

    for entry in history:
        print(format_epoch(entry))

    stopped = " (early stopping)" if final.get("early_stopped") else ""
    print(f"({len(history) - 1} epochs trained in {seconds:.1f} s{stopped})")
    print(f"Best validation epoch: {final['best_epoch']}, loss {value(final['best_validation_loss'])}")
    print()

    calibration = calibrate(model, calibration_examples)
    print_calibration(calibration)

    selection = choose_review_rules(model, calibration_examples)
    print_rule_selection(selection)

    model.calibration_info = {
        "temperature_fitted_on": "calibration split (disjoint from early-stopping validation)",
        "review_rules_chosen_on": "calibration split",
        "calibration_examples": len(calibration_examples),
        "calibration_nll_before": calibration["before"]["nll"],
        "calibration_nll_after": calibration["after"]["nll"],
        "calibration_ece_before": calibration["before"]["ece"],
        "calibration_ece_after": calibration["after"]["ece"],
        "review_policy": f"max coverage with auto accuracy >= {TARGET_AUTO_ACCURACY} "
                         f"and >= {MIN_AUTO_EXAMPLES} auto examples",
    }

    save_model(model, DEFAULT_DIRECTORY, overwrite=True)

    for name, part in [("VALIDATION (chose the epoch)", validation_examples),
                       ("CALIBRATION (chose temperature and rules)", calibration_examples)]:
        result = evaluate(model, part)
        print_report(name, result)
        print(f"--- {name} review status ---")
        print_review_summary(part, result)
        print()

    contaminated = evaluate(model, dev_test)
    print_report("dev_test_v1: CONTAMINATED (seen during v1 development), comparison only", contaminated)
    print("--- dev_test_v1 review status ---")
    print_review_summary(dev_test, contaminated)
    print()

    # Save/load check: the saved files must give exactly the same output
    reloaded = load_model(DEFAULT_DIRECTORY)
    same = all(
        model.predict(e["text"], e.get("subject")) == reloaded.predict(e["text"], e.get("subject"))
        for e in train_examples + validation_examples + calibration_examples + dev_test
    )

    print(f"Saved to {os.path.relpath(DEFAULT_DIRECTORY)}; reload gives identical predictions: {same}")
    print()
    print("Reminder: all data is SYNTHETIC. Validation chose the epoch and calibration chose the")
    print("temperature and review rules, so both are optimistic for what they chose.")
    print("Calibrated confidence is not a guarantee of correctness.")
    print("The untouched holdout is evaluated separately: python -m decision.evaluate_holdout")

    return model, history


if __name__ == "__main__":
    main()
