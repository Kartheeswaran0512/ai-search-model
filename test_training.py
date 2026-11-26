"""
Phase 9 tests: dataset, optimizers, metrics, and the training loop.

Run:  python test_training.py
"""

import contextlib
import copy
import importlib
import io
import json
import os
import tempfile

import numpy as np

import backward as B
from dataset import (
    HOLDOUT_WORDS,
    describe,
    encode_example,
    has_holdout_word,
    load_examples,
    split_examples,
    validate_example,
)
from labels import ENTITY_TYPES, INTENT_LABELS
from loss import IGNORE_INDEX
from metrics import confusion_matrix, intent_accuracy, precision_recall_f1, span_scores, spans, token_accuracy
from optimizer import SGD, Adam, make_optimizer
from tokenizer import PAD_ID, UNK_ID
from train import (
    batch_gradients,
    build_model,
    evaluate,
    make_config,
    overfitting_notes,
    predict_example,
    train,
    train_step,
)


def tiny_examples():
    return [
        validate_example({"text": "remote react developer jobs", "intent": "job_search",
                          "tags": ["B-WORK_MODE", "B-ROLE", "I-ROLE", "O"]}),
        validate_example({"text": "teacher jobs in madurai", "intent": "job_search",
                          "tags": ["B-ROLE", "O", "O", "B-LOCATION"]}),
        validate_example({"text": "hello", "intent": "greeting", "tags": ["O"]}),
        validate_example({"text": "what can you do", "intent": "help", "tags": ["O", "O", "O", "O"]}),
        validate_example({"text": "tell me a joke", "intent": "unknown", "tags": ["O", "O", "O", "O"]}),
    ]


def small_config(**changes):
    settings = {"embedding_dim": 8, "ffn_hidden_dim": 16, "epochs": 3, "batch_size": 2}
    settings.update(changes)
    return make_config(**settings)


def params_of(model):
    return {name: array.copy() for name, array in B.parameters(model).items()}


# -------------------------
# Dataset
# -------------------------

def test_dataset_loads_and_is_valid():
    examples = load_examples()
    summary = describe(examples)

    assert 110 <= len(examples) <= 130
    assert set(summary["intents"]) == set(INTENT_LABELS)
    assert all(count >= 10 for count in summary["intents"].values())
    assert set(summary["entities"]) == set(ENTITY_TYPES)

    for example in examples:
        assert len(example["tokens"]) == len(example["tags"])


def test_dataset_covers_multi_token_and_salary_forms():
    texts = {example["text"].lower() for example in load_examples()}

    for fragment in ["30k", "5 lakh", "work from home", "full-time", "on-site", "25,000"]:
        assert any(fragment in text for text in texts), fragment


def test_validate_rejects_bad_examples():
    good = {"text": "teacher jobs in madurai", "intent": "job_search", "tags": ["B-ROLE", "O", "O", "B-LOCATION"]}
    validate_example(good)

    bad_examples = {
        "too few tags": dict(good, tags=["B-ROLE", "O", "O"]),
        "unknown tag": dict(good, tags=["B-CITY", "O", "O", "B-LOCATION"]),
        "I- without B-": dict(good, tags=["I-ROLE", "O", "O", "B-LOCATION"]),
        "I- after other type": dict(good, tags=["B-ROLE", "I-LOCATION", "O", "B-LOCATION"]),
        "unknown intent": dict(good, intent="search"),
        "tokens do not match": dict(good, tokens=["teacher", "jobs", "in", "Madurai"]),
        "empty text": dict(good, text="   "),
        "no tags": {"text": "hi", "intent": "greeting"},
        "not an object": ["hi"],
    }

    for name, example in bad_examples.items():
        try:
            validate_example(example)
            assert False, f"{name} was accepted"
        except ValueError:
            pass


def test_load_reports_the_bad_line():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "bad.jsonl")

        with open(path, "w", encoding="utf-8") as file:
            file.write(json.dumps({"text": "hi", "intent": "greeting", "tags": ["O"]}) + "\n")
            file.write(json.dumps({"text": "hi there", "intent": "greeting", "tags": ["O"]}) + "\n")

        try:
            load_examples(path)
            assert False, "a bad example was accepted"
        except ValueError as error:
            assert "line 2" in str(error)


def test_split_is_complete_deterministic_and_per_intent():
    examples = load_examples()
    train_a, validation_a, test_a = split_examples(examples, 0.15, 0.15, seed=0)
    train_b, validation_b, test_b = split_examples(examples, 0.15, 0.15, seed=0)
    _, validation_c, test_c = split_examples(examples, 0.15, 0.15, seed=1)

    assert train_a == train_b and validation_a == validation_b and test_a == test_b
    assert (validation_a, test_a) != (validation_c, test_c)

    assert len(train_a) + len(validation_a) + len(test_a) == len(examples)

    train_texts = {e["text"] for e in train_a}
    validation_texts = {e["text"] for e in validation_a}
    test_texts = {e["text"] for e in test_a}
    assert not train_texts & validation_texts
    assert not train_texts & test_texts
    assert not validation_texts & test_texts

    # Test also holds every holdout-word example, so it is a bit above 15%
    assert 0.10 <= len(validation_a) / len(examples) <= 0.20
    assert 0.10 <= len(test_a) / len(examples) <= 0.30

    for intent in INTENT_LABELS:
        assert any(e["intent"] == intent for e in train_a)
        assert any(e["intent"] == intent for e in validation_a)
        assert any(e["intent"] == intent for e in test_a)


def test_holdout_words_are_test_only_and_become_unk():
    examples = load_examples()
    train_examples, validation_examples, test_examples = split_examples(examples)

    train_words = {token for example in train_examples for token in example["tokens"]}
    validation_words = {token for example in validation_examples for token in example["tokens"]}
    assert not train_words & HOLDOUT_WORDS
    assert not validation_words & HOLDOUT_WORDS

    held = [example for example in test_examples if has_holdout_word(example)]
    assert len(held) >= 5

    model = build_model(train_examples, small_config())
    for word in HOLDOUT_WORDS:
        assert word not in model.vocab
        assert model.vocab.token_to_id(word) == UNK_ID


def test_encode_example():
    example = tiny_examples()[1]
    model = build_model(tiny_examples(), small_config())

    token_ids, intent_id, targets = encode_example(example, model.vocab)

    assert token_ids == model.vocab.encode(["teacher", "jobs", "in", "madurai"])
    assert intent_id == 0
    assert targets.tolist() == [1, 0, 0, 3]


# -------------------------
# Optimizers
# -------------------------

def test_sgd_update_math():
    w = np.array([1.0, -2.0, 3.0])
    g = np.array([0.5, 0.5, -1.0])

    SGD(learning_rate=0.1).step({"w": w}, {"w": g})

    assert np.allclose(w, [0.95, -2.05, 3.1])


def test_adam_first_and_second_step_math():
    w = np.array([1.0, -2.0])
    g1 = np.array([0.5, -0.1])
    g2 = np.array([0.2, 0.3])
    adam = Adam(learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8)

    adam.step({"w": w}, {"w": g1})

    # Step 1: m_hat = g, v_hat = g^2, so the step is lr * g / (|g| + eps)
    expected = np.array([1.0, -2.0]) - 0.01 * g1 / (np.abs(g1) + 1e-8)
    assert np.allclose(w, expected)

    adam.step({"w": w}, {"w": g2})

    m = 0.9 * (0.1 * g1) + 0.1 * g2
    v = 0.999 * (0.001 * g1 ** 2) + 0.001 * g2 ** 2
    m_hat = m / (1 - 0.9 ** 2)
    v_hat = v / (1 - 0.999 ** 2)
    expected = expected - 0.01 * m_hat / (np.sqrt(v_hat) + 1e-8)

    assert np.allclose(w, expected)
    assert adam.steps == 2


def test_adam_keeps_separate_state_per_parameter():
    a, b = np.zeros(2), np.zeros(3)
    adam = Adam(learning_rate=0.1)

    adam.step({"a": a, "b": b}, {"a": np.ones(2), "b": -np.ones(3)})

    assert set(adam.m) == {"a", "b"}
    assert adam.m["a"].shape == (2,) and adam.m["b"].shape == (3,)
    assert np.all(a < 0) and np.all(b > 0)


def test_zero_gradient_never_moves_a_parameter():
    for optimizer in [SGD(0.5), Adam(0.5)]:
        w = np.array([1.0, 2.0])

        for _ in range(5):
            optimizer.step({"w": w}, {"w": np.zeros(2)})

        assert np.array_equal(w, [1.0, 2.0])


def test_optimizers_update_in_place_and_leave_gradients_alone():
    for optimizer in [SGD(0.1), Adam(0.1)]:
        w = np.ones(3)
        same_object = w
        g = np.array([1.0, -1.0, 0.5])
        g_before = g.copy()

        optimizer.step({"w": w}, {"w": g})

        assert w is same_object
        assert not np.array_equal(w, np.ones(3))
        assert np.array_equal(g, g_before)


def test_optimizer_errors():
    w = np.zeros(2)

    for optimizer in [SGD(0.1), Adam(0.1)]:
        for gradients in [{}, {"w": np.zeros(3)}, {"w": np.array([np.nan, 0.0])}, {"w": np.zeros(2), "x": np.zeros(1)}]:
            try:
                optimizer.step({"w": w}, gradients)
                assert False, f"{gradients} was accepted"
            except ValueError:
                pass

    for make in [lambda: SGD(0), lambda: SGD(-1), lambda: Adam(0), lambda: Adam(0.1, beta1=1.0),
                 lambda: Adam(0.1, beta2=-0.1), lambda: Adam(0.1, epsilon=0), lambda: make_optimizer("rmsprop", 0.1)]:
        try:
            make()
            assert False, "a bad optimizer setting was accepted"
        except ValueError:
            pass


# -------------------------
# Metrics
# -------------------------

def test_intent_accuracy():
    assert intent_accuracy(["job_search", "help", "greeting"], ["job_search", "help", "unknown"]) == 2 / 3
    assert intent_accuracy([], []) is None

    try:
        intent_accuracy(["help"], [])
        assert False
    except ValueError:
        pass


def test_token_accuracy_skips_pad():
    gold = [["B-ROLE", "O", None], ["O"]]
    predicted = [["B-ROLE", "B-ROLE", "O"], ["O"]]

    assert token_accuracy(gold, predicted) == 2 / 3


def test_spans_must_match_exactly():
    gold = ["B-ROLE", "I-ROLE", "O", "B-LOCATION"]

    assert spans(gold) == {("ROLE", 0, 1), ("LOCATION", 3, 3)}

    cases = {
        "exact": (gold, 2, 2),
        "boundary too short": (["B-ROLE", "O", "O", "B-LOCATION"], 2, 1),
        "wrong type": (["B-ROLE", "I-ROLE", "O", "B-ROLE"], 2, 1),
        "missing": (["B-ROLE", "I-ROLE", "O", "O"], 1, 1),
        "extra": (["B-ROLE", "I-ROLE", "B-SALARY", "B-LOCATION"], 3, 2),
    }

    for name, (predicted, predicted_count, right) in cases.items():
        overall = span_scores([gold], [predicted])["overall"]

        assert overall["predicted"] == predicted_count, name
        assert overall["true_positives"] == right, name
        assert overall["gold"] == 2, name


def test_precision_recall_f1_values():
    scores = precision_recall_f1(true_positives=3, predicted_count=4, gold_count=6)

    assert scores["precision"] == 0.75
    assert scores["recall"] == 0.5
    assert np.isclose(scores["f1"], 2 * 0.75 * 0.5 / 1.25)

    assert precision_recall_f1(0, 0, 0)["f1"] is None
    assert precision_recall_f1(0, 2, 0)["f1"] == 0.0
    assert precision_recall_f1(0, 0, 2)["f1"] == 0.0
    assert precision_recall_f1(2, 2, 2)["f1"] == 1.0


def test_per_type_scores():
    gold = [["B-ROLE", "O", "B-LOCATION"], ["B-SALARY", "I-SALARY"]]
    predicted = [["B-ROLE", "O", "O"], ["B-SALARY", "I-SALARY"]]

    per_type = span_scores(gold, predicted)["per_type"]

    assert set(per_type) == set(ENTITY_TYPES)
    assert per_type["ROLE"]["f1"] == 1.0
    assert per_type["SALARY"]["f1"] == 1.0
    assert per_type["LOCATION"]["recall"] == 0.0 and per_type["LOCATION"]["f1"] == 0.0
    assert per_type["WORK_MODE"]["f1"] is None


def test_confusion_matrix():
    matrix = confusion_matrix(["job_search", "job_search", "help"], ["job_search", "greeting", "help"])

    assert matrix["job_search"]["job_search"] == 1
    assert matrix["job_search"]["greeting"] == 1
    assert matrix["help"]["help"] == 1
    assert sum(sum(row.values()) for row in matrix.values()) == 3


# -------------------------
# Training loop
# -------------------------

def test_batch_gradients_are_the_average():
    examples = tiny_examples()
    model = build_model(examples, small_config())
    encoded = [encode_example(example, model.vocab) for example in examples[:3]]

    result = batch_gradients(model, encoded)
    singles = [B.loss_and_gradients(model, *item) for item in encoded]

    assert np.isclose(result["loss"], np.mean([s["loss"] for s in singles]))

    for name in B.PARAMETER_NAMES:
        assert np.allclose(result["gradients"][name], np.mean([s["gradients"][name] for s in singles], axis=0))

    try:
        batch_gradients(model, [])
        assert False, "an empty batch was accepted"
    except ValueError:
        pass


def test_loss_goes_down_on_a_tiny_set():
    examples = tiny_examples()

    for optimizer, rate in [("adam", 0.01), ("sgd", 0.1)]:
        model, history = train(examples, [], [], config=small_config(optimizer=optimizer, learning_rate=rate, epochs=30))
        losses = [entry["train"]["loss"] for entry in history]

        assert losses[-1] < 0.5 * losses[0], f"{optimizer}: {losses[0]:.3f} -> {losses[-1]:.3f}"
        assert losses[10] < losses[0]


def test_single_example_is_learned_exactly():
    example = tiny_examples()[:1]
    model, history = train(example, [], [], config=small_config(epochs=60, batch_size=1))

    prediction = predict_example(model, example[0])

    assert prediction["intent"] == "job_search"
    assert prediction["tags"] == example[0]["tags"]
    assert history[-1]["train"]["loss"] < 0.05


def test_same_seed_gives_the_same_training():
    examples = tiny_examples()

    model_a, history_a = train(examples, examples[:2], [], config=small_config(seed=3))
    model_b, history_b = train(examples, examples[:2], [], config=small_config(seed=3))
    model_c, history_c = train(examples, examples[:2], [], config=small_config(seed=4))

    assert [h["train"]["loss"] for h in history_a] == [h["train"]["loss"] for h in history_b]
    assert [h["batch_loss"] for h in history_a] == [h["batch_loss"] for h in history_b]

    for name in B.PARAMETER_NAMES:
        assert np.array_equal(B.parameters(model_a)[name], B.parameters(model_b)[name])

    assert [h["train"]["loss"] for h in history_a] != [h["train"]["loss"] for h in history_c]


def test_pad_row_stays_zero():
    examples = tiny_examples()
    model, _ = train(examples, [], [], config=small_config(epochs=5))
    assert np.all(model.embedding.matrix[PAD_ID] == 0.0)

    # Also with padded sequences going through a real optimizer step
    model = build_model(examples, small_config())
    token_ids, intent_id, targets = encode_example(examples[0], model.vocab)
    padded = (token_ids + [PAD_ID] * 3, intent_id, np.concatenate([targets, [IGNORE_INDEX] * 3]))

    for optimizer in [Adam(0.05), SGD(0.5)]:
        for _ in range(5):
            train_step(model, optimizer, [padded])

        assert np.all(model.embedding.matrix[PAD_ID] == 0.0)


def test_train_step_changes_the_weights_the_right_way():
    examples = tiny_examples()
    model = build_model(examples, small_config())
    encoded = [encode_example(example, model.vocab) for example in examples]

    before = batch_gradients(model, encoded)["loss"]
    weights_before = params_of(model)

    train_step(model, SGD(0.05), encoded)

    after = batch_gradients(model, encoded)["loss"]

    assert after < before
    assert any(not np.array_equal(B.parameters(model)[n], weights_before[n]) for n in B.PARAMETER_NAMES)


def test_training_does_not_change_the_examples():
    examples = tiny_examples()
    before = copy.deepcopy(examples)

    train(examples, examples[:2], examples[2:], config=small_config(epochs=2))

    assert examples == before


def test_evaluate_changes_nothing():
    examples = tiny_examples()
    model = build_model(examples, small_config())
    before = params_of(model)

    evaluate(model, examples)

    for name in B.PARAMETER_NAMES:
        assert np.array_equal(B.parameters(model)[name], before[name])


def test_history_shape():
    examples = tiny_examples()
    # patience above epochs, so early stopping cannot cut the history short
    _, history = train(examples, examples[:2], examples[2:], config=small_config(epochs=4, patience=10))

    assert [entry["epoch"] for entry in history] == [0, 1, 2, 3, 4]
    assert history[0]["batch_loss"] is None
    assert all(entry["batch_loss"] is not None for entry in history[1:])

    metric_keys = ["loss", "intent_accuracy", "token_accuracy", "span", "span_per_type", "confusion"]

    for entry in history:
        for part in ["train", "validation"]:
            for key in metric_keys:
                assert key in entry[part]

    # TEST is evaluated once, after training, and stored on the last entry only
    assert all(entry["test"] is None for entry in history[:-1])
    for key in metric_keys:
        assert key in history[-1]["test"]

    assert "best_epoch" in history[-1]
    assert "best_validation_loss" in history[-1]


def test_vocabulary_comes_from_training_text_only():
    examples = tiny_examples()
    model = build_model(examples[:2], small_config())

    assert "teacher" in model.vocab
    assert "joke" not in model.vocab


def test_config_validation():
    for bad in [{"batch_size": 0}, {"epochs": -1}, {"batch_size": 2.5}, {"learning_rat": 0.1}]:
        try:
            make_config(**bad)
            assert False, f"{bad} was accepted"
        except ValueError:
            pass


def test_overfitting_notes_come_from_the_numbers():
    def entry(epoch, train_loss, validation_loss, train_acc=1.0, validation_acc=1.0, train_f1=1.0, validation_f1=1.0):
        return {
            "epoch": epoch,
            "train": {"loss": train_loss, "intent_accuracy": train_acc, "span": {"f1": train_f1}},
            "validation": {"loss": validation_loss, "intent_accuracy": validation_acc, "span": {"f1": validation_f1}},
            "test": None,
        }

    healthy = [entry(0, 5.0, 5.0), entry(1, 1.0, 1.1), entry(2, 0.5, 0.6)]
    assert overfitting_notes(healthy) == []

    rising = [entry(0, 5.0, 5.0), entry(1, 1.0, 1.0), entry(2, 0.1, 1.5)]
    assert any("overfitting" in note for note in overfitting_notes(rising))

    gap = [entry(0, 5.0, 5.0), entry(1, 0.1, 0.9, train_f1=1.0, validation_f1=0.6)]
    assert any("span F1" in note for note in overfitting_notes(gap))

    stuck = [entry(0, 5.0, 5.0), entry(1, 5.2, 5.2)]
    assert any("did not learn" in note for note in overfitting_notes(stuck))


def test_full_training_run_learns():
    """The real run: ~120 examples, default settings (Adam), train/validation/test."""
    train_examples, validation_examples, test_examples = split_examples(load_examples())
    model, history = train(train_examples, validation_examples, test_examples, config=make_config())

    first, last = history[0], history[-1]
    test = last["test"]

    # Untrained: close to blind guessing
    assert first["train"]["intent_accuracy"] < 0.5
    assert first["validation"]["span"]["f1"] < 0.2

    # Trained: learned the training set, and does clearly better than chance on test
    assert last["train"]["loss"] < 0.05 * first["train"]["loss"]
    assert last["train"]["intent_accuracy"] == 1.0
    assert test["intent_accuracy"] >= 0.7
    assert test["span"]["f1"] >= 0.6
    assert np.all(model.embedding.matrix[PAD_ID] == 0.0)


def test_unk_row_never_trains_because_train_has_no_unk():
    """A known limitation, measured: no <UNK> in training data means its row stays at its start value."""
    train_examples, validation_examples, test_examples = split_examples(load_examples())
    config = small_config(epochs=2)
    start = build_model(train_examples, config).embedding.matrix[UNK_ID].copy()

    model, _ = train(train_examples, validation_examples, test_examples, config=config)

    assert np.array_equal(model.embedding.matrix[UNK_ID], start)


# -------------------------
# Saving: tests must never touch the real model/
# -------------------------

REAL_MODEL_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def model_directory_snapshot(directory=REAL_MODEL_DIRECTORY):
    """{file name: bytes} for every file in directory ({} if it does not exist)."""
    if not os.path.isdir(directory):
        return {}

    snapshot = {}

    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)

        if os.path.isfile(path):
            with open(path, "rb") as file:
                snapshot[name] = file.read()

    return snapshot


def test_train_saves_nothing_by_default():
    examples = tiny_examples()
    before = model_directory_snapshot()

    with tempfile.TemporaryDirectory() as folder:
        previous = os.getcwd()
        os.chdir(folder)

        try:
            train(examples, examples[:2], examples[2:], config=small_config(epochs=2))
            created = os.listdir(folder)
        finally:
            os.chdir(previous)

    assert created == [], f"train() wrote files without output_directory: {created}"
    assert model_directory_snapshot() == before


def test_train_saves_to_the_given_directory_and_loads_back():
    from model_io import load_model

    examples = tiny_examples()
    before = model_directory_snapshot()

    with tempfile.TemporaryDirectory() as folder:
        output = os.path.join(folder, "trained")
        model, _ = train(examples, examples[:2], examples[2:], config=small_config(epochs=3), output_directory=output)

        assert sorted(os.listdir(output)) == ["model_config.json", "model_weights.npz", "vocab.json"]

        loaded = load_model(output)

        assert loaded.vocab == model.vocab

        for name in B.PARAMETER_NAMES:
            assert np.array_equal(B.parameters(loaded)[name], B.parameters(model)[name])

        for example in examples:
            original = model.predict(example["text"])
            reloaded = loaded.predict(example["text"])

            assert reloaded["intent"] == original["intent"]
            assert reloaded["entity_tags"] == original["entity_tags"]
            assert np.allclose(reloaded["intent_probabilities"], original["intent_probabilities"])

    assert model_directory_snapshot() == before


def test_train_rejects_a_config_in_the_examples_slot():
    examples = tiny_examples()

    for bad_call in [
        lambda: train(examples, [], small_config()),
        lambda: train(examples, [], [], small_config()),
    ]:
        try:
            bad_call()
            assert False, "a misplaced config was accepted"
        except TypeError:
            pass


def test_empty_validation_keeps_the_last_epoch():
    examples = tiny_examples()
    model, history = train(examples, [], [], config=small_config(epochs=3))

    assert len(history) == 4
    assert history[-1]["best_epoch"] == 0
    assert history[-1]["best_validation_loss"] is None
    assert history[-1]["test"] is None


def test_imports_print_nothing():
    import dataset
    import metrics
    import optimizer
    import train as train_module

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        for module in [dataset, optimizer, metrics, train_module]:
            importlib.reload(module)

    assert output.getvalue() == ""


def run_tests():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]

    failed = 0
    real_model_before = model_directory_snapshot()

    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, type(error).__name__, error)

    # Whatever the tests did, the real model/ must be byte-for-byte unchanged
    if model_directory_snapshot() != real_model_before:
        failed += 1
        print("FAIL the test run changed the real model/ directory")
    else:
        print("PASS the real model/ directory is unchanged")

    print()
    print(len(tests) + 1 - failed, "passed,", failed, "failed")

    return failed


if __name__ == "__main__":
    raise SystemExit(run_tests())
