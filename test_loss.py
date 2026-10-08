"""
Phase 7 tests: intent and entity cross-entropy loss.

Run:  python test_loss.py
"""

import contextlib
import importlib
import io
import math
import os
import tempfile

import numpy as np

from attention import softmax
from labels import NUM_ENTITY_LABELS, NUM_INTENTS, entity_to_id, intent_to_id
from loss import (
    IGNORE_INDEX,
    entity_loss,
    entity_targets_from_tags,
    intent_loss,
    joint_loss,
    log_softmax,
    total_loss,
)
from model import SearchModel
from tokenizer import tokenize
from vocabulary import Vocabulary


TRAINING_TEXTS = [
    "I need Vivo 400",
    "software developer",
    "full time software developer jobs in Madurai above 30000",
    "remote React developer",
    "developer salary 30k",
    "jobs for me",
    "part time accountant jobs in Chennai",
    "C++ and Node.js developer 5 lakh",
    "hi",
    "hello",
    "what can you do",
]

QUERY = "full time software developer jobs in Madurai above 30000"

# The correct answer for QUERY, written by hand (the "gold" labels a
# dataset would hold). NOT model output.
QUERY_INTENT = "job_search"
QUERY_TAGS = ["B-JOB_TYPE", "I-JOB_TYPE", "B-ROLE", "I-ROLE", "O", "O", "B-LOCATION", "O", "B-SALARY"]

SEED = 0


def make_model(seed=SEED):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")
        Vocabulary.from_texts(TRAINING_TEXTS).save(path)

        return SearchModel.from_vocab_file(path, seed=seed)


def confident_logits(target_ids, count, margin=20.0):
    """Logits that put almost all probability on each target."""
    target_ids = np.atleast_1d(target_ids)
    logits = np.zeros((len(target_ids), count))
    logits[np.arange(len(target_ids)), target_ids] = margin
    return logits


# -------------------------
# Console demo
# -------------------------

def show_examples():
    model = make_model()
    result = model.predict(QUERY)
    tokens = result["tokens"]

    intent_target = intent_to_id(QUERY_INTENT)
    entity_targets = entity_targets_from_tags(QUERY_TAGS)

    intent = intent_loss(result["intent_steps"]["logits"], intent_target)
    entity = entity_loss(result["entity_steps"]["logits"], entity_targets, result["mask"])

    print("=== Phase 7: Loss ===")
    print()
    print("Model: UNTRAINED / RANDOM (seed", str(SEED) + "). Gold labels: written by hand.")
    print()
    print("Query:", QUERY)
    print()

    print("--- Intent loss (cross-entropy over 4 intents) ---")
    print("logits shape:", result["intent_steps"]["logits"].shape)
    print("gold intent: ", QUERY_INTENT, "(ID", str(intent_target) + ")")
    print("p(gold):      ", f"{intent['probabilities'][intent_target]:.4f}")
    print("loss = -log p(gold) =", f"{intent['loss']:.4f}")
    print("a blind guess among 4 would be -log(1/4) =", f"{math.log(NUM_INTENTS):.4f}")
    print()

    print("--- Entity loss (masked cross-entropy over 11 BIO labels) ---")
    print("logits shape:", result["entity_steps"]["logits"].shape, " targets shape:", entity_targets.shape)
    print(f"  {'token':<11}{'gold tag':<13}{'target':<8}{'p(gold)':<9}{'loss'}")
    for i, token in enumerate(tokens):
        print(f"  {token:<11}{QUERY_TAGS[i]:<13}{entity_targets[i]:<8}"
              f"{entity['probabilities'][i, entity_targets[i]]:<9.4f}{entity['per_token_loss'][i]:.4f}")
    print("counted tokens:", entity["count"])
    print("entity loss (average):", f"{entity['loss']:.4f}")
    print("a blind guess among 11 would be -log(1/11) =", f"{math.log(NUM_ENTITY_LABELS):.4f}")
    print()

    joint = joint_loss(result["intent_steps"]["logits"], intent_target,
                       result["entity_steps"]["logits"], entity_targets, result["mask"])
    print("Total loss = intent + entity =", f"{intent['loss']:.4f} + {entity['loss']:.4f} = {joint['loss']:.4f}")
    print("Training (later) must push this toward 0.")
    print()

    print("--- PAD masking ---")
    padded = model.predict(QUERY, pad_to=14)
    padded_targets = entity_targets_from_tags(QUERY_TAGS + [None] * 5)
    padded_loss = entity_loss(padded["entity_steps"]["logits"], padded_targets, padded["mask"])
    print("targets:       ", padded_targets.tolist())
    print("counted:       ", padded_loss["counted"].astype(int).tolist())
    print("per-token loss:", "[" + ", ".join(f"{v:.2f}" for v in padded_loss["per_token_loss"]) + "]")
    print("count:", padded_loss["count"], "| loss:", f"{padded_loss['loss']:.4f}",
          "| same as without padding:", np.isclose(padded_loss["loss"], entity["loss"]))
    all_pad = entity_loss(np.zeros((3, NUM_ENTITY_LABELS)), [IGNORE_INDEX] * 3)
    print("all <PAD>: loss", all_pad["loss"], "count", all_pad["count"], "(no NaN)")
    print()

    print("--- Perfect vs wrong vs guessing ---")
    target = intent_to_id("job_search")
    for name, logits in [
        ("confident and right", [20.0, 0.0, 0.0, 0.0]),
        ("leaning right", [2.0, 0.0, 0.0, 0.0]),
        ("no idea (all equal)", [0.0, 0.0, 0.0, 0.0]),
        ("leaning wrong", [0.0, 2.0, 0.0, 0.0]),
        ("confident and wrong", [0.0, 20.0, 0.0, 0.0]),
    ]:
        print(f"  {name:<22} logits {logits}  loss {intent_loss(logits, target)['loss']:.6f}")
    print()

    print("--- Numerical stability ---")
    logits = np.array([1000.0, -1000.0])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        naive = -np.log(np.exp(logits) / np.sum(np.exp(logits)))
    print("logits", logits.tolist())
    print("naive  -log(softmax):", naive.tolist())
    print("stable -log_softmax: ", (-log_softmax(logits)).tolist())
    print()


# -------------------------
# log_softmax
# -------------------------

def test_log_softmax_matches_log_of_softmax():
    for logits in [[1.0, 2.0, 3.0], [0.0, 0.0], [-5.0, 2.5, 0.1, 9.0]]:
        assert np.allclose(log_softmax(logits), np.log(softmax(logits)))

    rows = np.random.default_rng(0).normal(size=(5, 11))
    assert np.allclose(log_softmax(rows, axis=-1), np.log(softmax(rows, axis=-1)))
    assert np.allclose(np.exp(log_softmax(rows)).sum(axis=1), 1.0)


def test_log_softmax_is_stable():
    for logits in [[1000.0, 1001.0, 1002.0], [-1000.0, -1001.0], [1000.0, -1000.0], [1e6, 0.0]]:
        values = log_softmax(logits)

        assert np.all(np.isfinite(values))
        assert np.all(values <= 0.0)

    # Shifting every logit by the same amount changes nothing
    assert np.allclose(log_softmax([1000.0, 1001.0, 1002.0]), log_softmax([0.0, 1.0, 2.0]))


def test_log_softmax_rejects_non_finite():
    for bad in [[np.nan, 1.0], [np.inf, 0.0], [-np.inf, 0.0]]:
        try:
            log_softmax(bad)
            assert False, f"{bad} was accepted"
        except ValueError:
            pass


# -------------------------
# Intent loss
# -------------------------

def test_intent_loss_value():
    logits = np.array([2.0, 1.0, 0.1, -1.0])

    for target in range(4):
        expected = -math.log(math.exp(logits[target]) / sum(math.exp(v) for v in logits))

        assert math.isclose(intent_loss(logits, target)["loss"], expected, rel_tol=1e-12)


def test_intent_loss_uniform_is_log_4():
    for target in range(4):
        assert math.isclose(intent_loss(np.zeros(4), target)["loss"], math.log(4))


def test_intent_loss_returns_probabilities():
    logits = np.array([0.5, -0.2, 1.3, 0.0])
    result = intent_loss(logits, 2)

    assert result["probabilities"].shape == (4,)
    assert result["log_probabilities"].shape == (4,)
    assert np.allclose(result["probabilities"], softmax(logits))
    assert np.isclose(result["probabilities"].sum(), 1.0)
    assert result["target"] == 2


def test_intent_perfect_prediction_has_tiny_loss():
    for target in range(4):
        loss = intent_loss(confident_logits(target, 4)[0], target)["loss"]

        assert 0.0 <= loss < 1e-7


def test_intent_wrong_prediction_has_higher_loss():
    target = intent_to_id("job_search")

    right = intent_loss([20.0, 0.0, 0.0, 0.0], target)["loss"]
    leaning_right = intent_loss([2.0, 0.0, 0.0, 0.0], target)["loss"]
    guessing = intent_loss([0.0, 0.0, 0.0, 0.0], target)["loss"]
    leaning_wrong = intent_loss([0.0, 2.0, 0.0, 0.0], target)["loss"]
    wrong = intent_loss([0.0, 20.0, 0.0, 0.0], target)["loss"]

    assert right < leaning_right < guessing < leaning_wrong < wrong
    assert wrong > 19.0


def test_intent_loss_errors():
    for logits, target in [
        (np.zeros(3), 0),
        (np.zeros((1, 4)), 0),
        (np.zeros(4), 4),
        (np.zeros(4), -1),
        (np.zeros(4), 1.0),
        (np.zeros(4), True),
        (np.zeros(4), "job_search"),
        ([np.nan, 0.0, 0.0, 0.0], 0),
    ]:
        try:
            intent_loss(logits, target)
            assert False, f"logits {np.shape(logits)} target {target!r} was accepted"
        except ValueError:
            pass


# -------------------------
# Entity loss
# -------------------------

def test_entity_targets_from_tags():
    targets = entity_targets_from_tags(["B-ROLE", "I-ROLE", "O", None, "B-SALARY"])

    assert targets.tolist() == [1, 2, 0, IGNORE_INDEX, 9]

    try:
        entity_targets_from_tags(["B-CITY"])
        assert False, "an unknown tag was accepted"
    except ValueError:
        pass


def test_entity_loss_value_is_average_of_token_losses():
    logits = np.random.default_rng(0).normal(size=(4, NUM_ENTITY_LABELS))
    targets = np.array([0, 1, 2, 9])

    result = entity_loss(logits, targets)

    by_hand = [-np.log(softmax(logits[i])[targets[i]]) for i in range(4)]

    assert np.allclose(result["per_token_loss"], by_hand)
    assert math.isclose(result["loss"], float(np.mean(by_hand)), rel_tol=1e-12)
    assert result["count"] == 4


def test_entity_loss_shapes():
    for n in [1, 5, 9]:
        result = entity_loss(np.zeros((n, NUM_ENTITY_LABELS)), np.zeros(n, dtype=int))

        assert result["per_token_loss"].shape == (n,)
        assert result["counted"].shape == (n,)
        assert result["log_probabilities"].shape == (n, NUM_ENTITY_LABELS)
        assert result["probabilities"].shape == (n, NUM_ENTITY_LABELS)
        assert math.isclose(result["loss"], math.log(NUM_ENTITY_LABELS))


def test_entity_perfect_prediction_has_tiny_loss():
    targets = entity_targets_from_tags(QUERY_TAGS)
    result = entity_loss(confident_logits(targets, NUM_ENTITY_LABELS), targets)

    assert 0.0 <= result["loss"] < 1e-7


def test_entity_wrong_prediction_has_higher_loss():
    targets = entity_targets_from_tags(QUERY_TAGS)
    wrong_targets = (targets + 1) % NUM_ENTITY_LABELS

    right = entity_loss(confident_logits(targets, NUM_ENTITY_LABELS), targets)["loss"]
    guessing = entity_loss(np.zeros((9, NUM_ENTITY_LABELS)), targets)["loss"]
    wrong = entity_loss(confident_logits(wrong_targets, NUM_ENTITY_LABELS), targets)["loss"]

    assert right < guessing < wrong

    # One wrong token out of nine raises the average by about a ninth of its loss
    one_wrong = confident_logits(targets, NUM_ENTITY_LABELS)
    one_wrong[4] = confident_logits(wrong_targets[4], NUM_ENTITY_LABELS)[0]
    one_wrong_loss = entity_loss(one_wrong, targets)["loss"]

    assert right < one_wrong_loss < wrong
    assert math.isclose(one_wrong_loss, 20.0 / 9, rel_tol=1e-3)


# -------------------------
# PAD masking
# -------------------------

def test_ignore_index_skips_positions():
    logits = np.random.default_rng(1).normal(size=(5, NUM_ENTITY_LABELS))
    targets = np.array([1, 2, 0, IGNORE_INDEX, IGNORE_INDEX])

    result = entity_loss(logits, targets)
    real_only = entity_loss(logits[:3], targets[:3])

    assert result["count"] == 3
    assert result["counted"].tolist() == [True, True, True, False, False]
    assert np.all(result["per_token_loss"][3:] == 0.0)
    assert math.isclose(result["loss"], real_only["loss"], rel_tol=1e-12)


def test_mask_skips_positions_even_with_a_real_target():
    logits = np.random.default_rng(2).normal(size=(5, NUM_ENTITY_LABELS))
    targets = np.array([1, 2, 0, 3, 4])
    mask = np.array([True, True, True, False, False])

    result = entity_loss(logits, targets, mask)

    assert result["count"] == 3
    assert math.isclose(result["loss"], entity_loss(logits[:3], targets[:3])["loss"], rel_tol=1e-12)


def test_pad_logits_cannot_change_the_loss():
    logits = np.random.default_rng(3).normal(size=(6, NUM_ENTITY_LABELS))
    targets = np.array([1, 2, 0, 9, IGNORE_INDEX, IGNORE_INDEX])

    before = entity_loss(logits, targets)["loss"]
    logits[4:] = np.random.default_rng(4).normal(scale=1000.0, size=(2, NUM_ENTITY_LABELS))
    after = entity_loss(logits, targets)["loss"]

    assert math.isclose(before, after, rel_tol=1e-12)


def test_garbage_target_at_a_masked_position_is_ignored():
    logits = np.zeros((3, NUM_ENTITY_LABELS))
    result = entity_loss(logits, [1, 2, 999], mask=[True, True, False])

    assert result["count"] == 2

    try:
        entity_loss(logits, [1, 2, 999])
        assert False, "an out-of-range target at a real position was accepted"
    except ValueError:
        pass


def test_padding_through_the_real_model_changes_nothing():
    model = make_model()
    targets = entity_targets_from_tags(QUERY_TAGS)

    plain = model.predict(QUERY)
    plain_loss = entity_loss(plain["entity_steps"]["logits"], targets, plain["mask"])

    for pad_to in [10, 16, 30]:
        padded = model.predict(QUERY, pad_to=pad_to)
        padded_targets = entity_targets_from_tags(QUERY_TAGS + [None] * (pad_to - 9))
        padded_loss = entity_loss(padded["entity_steps"]["logits"], padded_targets, padded["mask"])

        assert padded_loss["count"] == 9
        assert math.isclose(padded_loss["loss"], plain_loss["loss"], rel_tol=1e-9)

        # The mask alone is enough, even if the targets at <PAD> say "O"
        o_targets = np.concatenate([targets, np.zeros(pad_to - 9, dtype=int)])
        by_mask = entity_loss(padded["entity_steps"]["logits"], o_targets, padded["mask"])
        assert math.isclose(by_mask["loss"], plain_loss["loss"], rel_tol=1e-9)


def test_all_pad_gives_zero_and_no_nan():
    logits = np.random.default_rng(5).normal(size=(4, NUM_ENTITY_LABELS))

    for targets, mask in [
        ([IGNORE_INDEX] * 4, None),
        ([0, 1, 2, 3], [False] * 4),
        ([IGNORE_INDEX] * 4, [False] * 4),
    ]:
        result = entity_loss(logits, targets, mask)

        assert result["loss"] == 0.0
        assert result["count"] == 0
        assert not result["counted"].any()
        assert np.all(result["per_token_loss"] == 0.0)
        assert np.isfinite(result["loss"])


def test_zero_length_sequence():
    result = entity_loss(np.zeros((0, NUM_ENTITY_LABELS)), [])

    assert result["loss"] == 0.0
    assert result["count"] == 0


def test_entity_loss_errors():
    good = np.zeros((3, NUM_ENTITY_LABELS))

    for logits, targets, mask in [
        (np.zeros((3, 10)), [0, 0, 0], None),
        (np.zeros(NUM_ENTITY_LABELS), [0], None),
        (good, [0, 0], None),
        (good, [0.0, 1.0, 2.0], None),
        (good, [0, 0, 11], None),
        (good, [0, 0, -1], None),
        (good, [0, 0, 0], [True, True]),
        (np.full((3, NUM_ENTITY_LABELS), np.inf), [0, 0, 0], None),
    ]:
        try:
            entity_loss(logits, targets, mask)
            assert False, f"logits {np.shape(logits)} targets {targets} mask {mask} was accepted"
        except ValueError:
            pass


# -------------------------
# Numerical stability
# -------------------------

def test_huge_logits_stay_finite():
    intent = intent_loss([1000.0, -1000.0, 0.0, 500.0], 1)

    assert np.isfinite(intent["loss"])
    assert math.isclose(intent["loss"], 2000.0, rel_tol=1e-9)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        logits = np.array([1000.0, -1000.0, 0.0, 500.0])
        naive = -np.log(np.exp(logits) / np.sum(np.exp(logits)))[1]
    assert not np.isfinite(naive), "the naive version was expected to fail here"

    logits = np.full((3, NUM_ENTITY_LABELS), -1e4)
    logits[:, 0] = 1e4
    entity = entity_loss(logits, [5, 0, 0])

    assert np.all(np.isfinite(entity["per_token_loss"]))
    assert math.isclose(entity["per_token_loss"][0], 2e4, rel_tol=1e-9)
    assert entity["per_token_loss"][1] == 0.0


def test_losses_are_never_negative():
    rows = np.random.default_rng(6).normal(scale=50.0, size=(200, NUM_ENTITY_LABELS))
    targets = np.random.default_rng(7).integers(0, NUM_ENTITY_LABELS, size=200)

    result = entity_loss(rows, targets)

    assert np.all(result["per_token_loss"] >= 0.0)

    for i in range(20):
        assert intent_loss(rows[i, :4], int(targets[i]) % 4)["loss"] >= 0.0


# -------------------------
# Deterministic behaviour
# -------------------------

def test_same_inputs_same_loss():
    logits = np.random.default_rng(8).normal(size=(9, NUM_ENTITY_LABELS))
    targets = entity_targets_from_tags(QUERY_TAGS)

    first = entity_loss(logits, targets)
    second = entity_loss(logits, targets)

    assert first["loss"] == second["loss"]
    assert np.array_equal(first["per_token_loss"], second["per_token_loss"])

    assert intent_loss(logits[0, :4], 0)["loss"] == intent_loss(logits[0, :4], 0)["loss"]


def test_inputs_are_not_modified():
    logits = np.random.default_rng(9).normal(size=(4, NUM_ENTITY_LABELS))
    targets = np.array([1, IGNORE_INDEX, 0, 2])
    mask = np.array([True, True, True, False])
    copies = (logits.copy(), targets.copy(), mask.copy())

    entity_loss(logits, targets, mask)
    intent_loss(logits[0, :4], 1)

    assert np.array_equal(logits, copies[0])
    assert np.array_equal(targets, copies[1])
    assert np.array_equal(mask, copies[2])


def test_same_seed_model_gives_same_loss():
    targets = entity_targets_from_tags(QUERY_TAGS)
    losses = []

    for _ in range(2):
        result = make_model(seed=SEED).predict(QUERY)
        losses.append(joint_loss(result["intent_steps"]["logits"], 0,
                                 result["entity_steps"]["logits"], targets, result["mask"])["loss"])

    assert losses[0] == losses[1]


# -------------------------
# Working with the Phase 6 heads
# -------------------------

def test_losses_match_the_heads_probabilities():
    result = make_model().predict(QUERY)
    targets = entity_targets_from_tags(QUERY_TAGS)
    intent_target = intent_to_id(QUERY_INTENT)

    intent = intent_loss(result["intent_steps"]["logits"], intent_target)
    entity = entity_loss(result["entity_steps"]["logits"], targets, result["mask"])

    assert np.allclose(intent["probabilities"], result["intent_probabilities"])
    assert math.isclose(intent["loss"], -math.log(result["intent_probabilities"][intent_target]), rel_tol=1e-9)

    assert np.allclose(entity["probabilities"], result["entity_probabilities"])
    for i in range(9):
        assert math.isclose(entity["per_token_loss"][i],
                            -math.log(result["entity_probabilities"][i, targets[i]]), rel_tol=1e-9)


def test_untrained_model_loss_is_near_blind_guessing():
    result = make_model().predict(QUERY)
    targets = entity_targets_from_tags(QUERY_TAGS)

    intent = intent_loss(result["intent_steps"]["logits"], intent_to_id(QUERY_INTENT))["loss"]
    entity = entity_loss(result["entity_steps"]["logits"], targets, result["mask"])["loss"]

    # Random weights: nowhere near 0, and in the region of a blind guess
    assert 0.5 * math.log(4) < intent < 2.0 * math.log(4)
    assert 0.5 * math.log(11) < entity < 2.0 * math.log(11)


def test_joint_and_total_loss():
    result = make_model().predict(QUERY)
    targets = entity_targets_from_tags(QUERY_TAGS)

    joint = joint_loss(result["intent_steps"]["logits"], 0, result["entity_steps"]["logits"], targets, result["mask"])

    assert math.isclose(joint["loss"], joint["intent"]["loss"] + joint["entity"]["loss"], rel_tol=1e-12)

    weighted = joint_loss(result["intent_steps"]["logits"], 0, result["entity_steps"]["logits"], targets,
                          result["mask"], entity_weight=0.5)
    assert math.isclose(weighted["loss"], joint["intent"]["loss"] + 0.5 * joint["entity"]["loss"], rel_tol=1e-12)

    assert total_loss(1.0, 2.0) == 3.0
    assert total_loss(1.0, 2.0, entity_weight=0.0) == 1.0

    try:
        total_loss(1.0, 2.0, entity_weight=-1.0)
        assert False, "a negative entity_weight was accepted"
    except ValueError:
        pass


def test_import_prints_nothing():
    import loss

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(loss)

    assert output.getvalue() == ""


def run_tests():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]

    failed = 0

    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, type(error).__name__, error)

    print()
    print(len(tests) - failed, "passed,", failed, "failed")

    return failed


if __name__ == "__main__":
    show_examples()
    raise SystemExit(run_tests())
