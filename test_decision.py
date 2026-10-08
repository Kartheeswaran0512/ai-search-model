"""
Decision Model tests: labels, head, loss, gradients, dataset, review rules,
training, save/load, and that the Search Model is left untouched.

Run:  python test_decision.py
"""

import contextlib
import copy
import importlib
import io
import json
import os
import tempfile

import numpy as np

import backward as SB
from tokenizer import NUM_ID, PAD_ID, UNK_ID, tokenize
from vocabulary import Vocabulary

from decision import backward as DB
from decision.calibration import (
    TEMPERATURE_GRID,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    reliability_table,
    scaled_probabilities,
)
from decision.classification_head import ClassificationHead
from decision.dataset import (
    build_splits,
    check_unique,
    describe,
    development_examples,
    encode_example,
    full_text,
    load_examples,
    load_holdout,
    near_duplicates,
    normalized,
    split_examples,
    validate_example,
)
from decision.error_analysis import analyze, markdown
from decision.error_analysis import summary as analysis_summary
from decision.labels import DECISION_LABELS, DISPLAY_NAMES, NUM_CLASSES, id_to_label, label_to_id
from decision.loss import classification_loss
from decision.metrics import classification_report, macro_f1, per_class_scores
from decision.model import DEFAULT_REVIEW_RULES, DecisionModel, compose_input, review
from decision.model_io import SEARCH_MODEL_DIRECTORY, load_model, save_model
from decision.review_thresholds import (
    CONFIDENCE_GRID,
    MARGIN_GRID,
    UNKNOWN_GRID,
    evaluate_rules,
    select_rules,
    strictness,
)
from decision.train import (
    batch_gradients,
    build_model,
    build_vocabulary,
    calibrate,
    drop_to_unk,
    evaluate,
    make_config,
    train,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def tiny_examples():
    """One short example per label."""
    texts = {
        "developer": "react native developer with typescript",
        "tester": "manual tester writing selenium test cases",
        "ui_ux": "ux designer making figma wireframes",
        "hr": "hr executive handling recruitment and payroll",
        "other": "huge discount on shoes click here",
    }

    return [
        validate_example({"id": f"t-{i}", "text": text, "label": label, "source": "synthetic"})
        for i, (label, text) in enumerate(texts.items())
    ]


def small_config(**changes):
    settings = {"embedding_dim": 8, "ffn_hidden_dim": 16, "max_length": 32, "epochs": 3, "batch_size": 2,
                "min_word_count": 1, "unk_dropout": 0.0}
    settings.update(changes)
    return make_config(**settings)


def small_model(seed=1, labels=DECISION_LABELS, **settings):
    vocab = Vocabulary.from_texts([e["text"] for e in tiny_examples()])
    options = {"embedding_dim": 8, "ffn_hidden_dim": 12, "max_length": 16}
    options.update(settings)
    return DecisionModel(vocab, labels=labels, seed=seed, **options)


def params_of(model):
    return {name: array.copy() for name, array in DB.parameters(model).items()}


def check_full_gradients(model, token_ids, target):
    result = DB.loss_and_gradients(model, token_ids, target)

    for name, array in DB.parameters(model).items():
        numerical = SB.numerical_gradient(lambda: DB.compute_loss(model, token_ids, target), array)
        analytical = result["gradients"][name]

        assert SB.gradients_match(analytical, numerical, rtol=1e-4, atol=1e-7), \
            f"{name}: max diff {np.max(np.abs(analytical - numerical)):.2e}"


# -------------------------
# Labels
# -------------------------

def test_labels_are_fixed_and_in_order():
    assert DECISION_LABELS == ["developer", "tester", "ui_ux", "hr", "other"]
    assert NUM_CLASSES == 5
    assert set(DISPLAY_NAMES) == set(DECISION_LABELS)

    for i, label in enumerate(DECISION_LABELS):
        assert label_to_id(label) == i
        assert id_to_label(i) == label

    for bad in ["HR", "qa", ""]:
        try:
            label_to_id(bad)
            assert False, f"{bad!r} was accepted"
        except ValueError:
            pass

    for bad in [-1, 5, True, 1.0]:
        try:
            id_to_label(bad)
            assert False, f"{bad!r} was accepted"
        except ValueError:
            pass


# -------------------------
# Head and loss
# -------------------------

def test_head_works_for_any_number_of_classes():
    H = np.random.default_rng(0).normal(size=(4, 6))

    for k in [2, 3, 5, 7]:
        result = ClassificationHead(6, k, seed=0).steps(H)

        assert result["logits"].shape == (k,)
        assert np.isclose(result["probabilities"].sum(), 1.0)
        assert result["class_id"] == int(np.argmax(result["logits"]))

    for bad in [0, 1]:
        try:
            ClassificationHead(6, bad)
            assert False, f"num_classes={bad} was accepted"
        except ValueError:
            pass


def test_head_ignores_pad_rows():
    head = ClassificationHead(6, 5, seed=0)
    H = np.random.default_rng(1).normal(size=(3, 6))
    padded = np.vstack([H, np.random.default_rng(2).normal(size=(2, 6))])
    mask = np.array([True, True, True, False, False])

    assert np.allclose(head.steps(H)["probabilities"], head.steps(padded, mask)["probabilities"])


def test_classification_loss_values():
    logits = np.array([2.0, 0.5, -1.0, 0.0, 1.0])
    result = classification_loss(logits, 0)

    expected = -np.log(np.exp(2.0) / np.exp(logits).sum())
    assert np.isclose(result["loss"], expected)
    assert np.isclose(result["probabilities"].sum(), 1.0)

    # Huge logits stay finite
    assert np.isfinite(classification_loss(np.array([1000.0, -1000.0, 0.0]), 1)["loss"])

    for bad_target in [-1, 5, 1.5, True]:
        try:
            classification_loss(logits, bad_target)
            assert False, f"target {bad_target!r} was accepted"
        except ValueError:
            pass

    for bad_logits in [np.array([1.0]), np.zeros((2, 5))]:
        try:
            classification_loss(bad_logits, 0)
            assert False, f"logits of shape {bad_logits.shape} were accepted"
        except ValueError:
            pass


# -------------------------
# Gradients
# -------------------------

def test_full_model_numerical_gradient_check():
    model = small_model(seed=1)
    check_full_gradients(model, model.vocab.encode_text("react developer with selenium test cases"), 0)


def test_gradient_check_with_padding_and_other_class():
    model = small_model(seed=4)
    check_full_gradients(model, model.vocab.encode_text("hr executive payroll") + [PAD_ID] * 3, 3)


def test_gradient_check_with_three_classes():
    model = small_model(seed=2, labels=["a", "b", "c"])
    check_full_gradients(model, model.vocab.encode_text("figma wireframes designer"), 2)


def test_padding_does_not_change_gradients():
    model = small_model(seed=3)
    ids = model.vocab.encode_text("manual tester writing test cases")

    plain = DB.loss_and_gradients(model, ids, 1)
    padded = DB.loss_and_gradients(model, ids + [PAD_ID] * 4, 1)

    assert np.isclose(plain["loss"], padded["loss"])

    for name in DB.PARAMETER_NAMES:
        assert np.allclose(plain["gradients"][name], padded["gradients"][name]), name

    assert np.all(padded["gradients"]["embedding.matrix"][PAD_ID] == 0.0)


def test_backward_changes_nothing():
    model = small_model(seed=5)
    before = params_of(model)

    DB.loss_and_gradients(model, model.vocab.encode_text("ux designer"), 2)

    for name in DB.PARAMETER_NAMES:
        assert np.array_equal(DB.parameters(model)[name], before[name])


# -------------------------
# Model: input handling and review rules
# -------------------------

def test_long_text_is_truncated_not_rejected():
    model = small_model(max_length=16)
    text = " ".join(["developer"] * 40)

    result = model.predict(text)

    assert result["truncated"] is True
    assert result["token_count"] == 16
    assert model.predict("react developer")["truncated"] is False


def test_empty_text_is_rejected():
    for text in ["", "   ", "!!!"]:
        try:
            small_model().predict(text)
            assert False, f"{text!r} was accepted"
        except ValueError:
            pass


def test_unknown_ratio_counts_words_not_numbers():
    model = small_model()

    assert model.prepare("react developer")["unknown_ratio"] == 0.0
    assert model.prepare("plumber electrician")["unknown_ratio"] == 1.0
    # "5" is a number (<NUM>), not an unknown word
    assert model.prepare("react plumber 5")["unknown_ratio"] == 0.5


def test_review_rules():
    labels = DECISION_LABELS

    confident = review([0.96, 0.02, 0.01, 0.01, 0.0], labels)
    assert confident["label"] == "developer"
    assert confident["status"] == "auto"
    assert np.isclose(confident["confidence"], 0.96)
    assert np.isclose(confident["margin"], 0.94)
    assert confident["review_reasons"] == []

    low = review([0.40, 0.15, 0.15, 0.15, 0.15], labels)
    assert low["status"] == "needs_review"
    assert any("confidence" in reason for reason in low["review_reasons"])

    close = review([0.05, 0.62, 0.0, 0.0, 0.33], labels)
    assert close["label"] == "tester"
    assert close["status"] == "auto"   # margin 0.29 >= 0.20

    tie = review([0.0, 0.0, 0.55, 0.45, 0.0], labels)
    assert tie["status"] == "needs_review"
    assert any("margin" in reason for reason in tie["review_reasons"])

    unknown = review([0.99, 0.01, 0.0, 0.0, 0.0], labels, unknown_ratio=0.8)
    assert unknown["status"] == "needs_review"
    assert any("unknown" in reason for reason in unknown["review_reasons"])

    relaxed = review([0.40, 0.15, 0.15, 0.15, 0.15], labels, rules={"min_confidence": 0.3, "min_margin": 0.1})
    assert relaxed["status"] == "auto"


def test_predict_output_format():
    model = small_model()
    result = model.predict("I have 2 years of React Native and TypeScript experience.")

    expected = {"label", "display_label", "confidence", "margin", "status", "review_reasons",
                "probabilities", "raw_confidence", "raw_probabilities", "temperature",
                "model_version", "truncated", "token_count", "unknown_token_ratio"}
    assert set(result) == expected

    for key in ["probabilities", "raw_probabilities"]:
        assert list(result[key]) == DECISION_LABELS
        assert np.isclose(sum(result[key].values()), 1.0)

    assert result["label"] == max(result["probabilities"], key=result["probabilities"].get)
    assert result["label"] == max(result["raw_probabilities"], key=result["raw_probabilities"].get)
    assert result["display_label"] == DISPLAY_NAMES[result["label"]]
    assert result["status"] in {"auto", "needs_review"}
    assert result["model_version"] == "decision-v2"
    assert result["temperature"] == 1.0
    assert np.isclose(result["confidence"], result["raw_confidence"])   # T = 1: no change
    json.dumps(result)   # must be plain JSON-serializable values


# -------------------------
# Dataset
# -------------------------

def test_dataset_is_valid_balanced_and_unique():
    examples = load_examples()
    summary = describe(examples)

    assert summary["count"] >= 200
    assert set(summary["labels"]) == set(DECISION_LABELS)
    counts = list(summary["labels"].values())
    assert min(counts) >= 40 and max(counts) - min(counts) <= 5, summary["labels"]

    assert len({e["id"] for e in examples}) == len(examples)
    assert len({normalized(e) for e in examples}) == len(examples)


def test_dataset_covers_the_hard_cases():
    cases = {e.get("case") for e in load_examples()}

    for case in ["dev_plus_qa", "frontend", "backend", "react_native", "qa_automation", "manual_testing",
                 "ui", "ux", "hr_executive", "recruiter_mentions_tech", "email_from_hr", "unrelated",
                 "unclear", "spam", "job_alert_spam", "unsupported_role", "addressed_to_hr"]:
        assert case in cases, f"no example for case {case!r}"


def test_dataset_rejects_bad_examples():
    good = {"id": "x-1", "text": "react developer", "label": "developer", "source": "synthetic"}
    validate_example(good)

    bad_examples = [
        {k: v for k, v in good.items() if k != "label"},
        dict(good, label="Developer"),
        dict(good, source="scraped"),
        dict(good, text="  "),
        dict(good, text="!!!"),
        dict(good, extra="field"),
    ]

    for bad in bad_examples:
        try:
            validate_example(bad)
            assert False, f"{bad} was accepted"
        except ValueError:
            pass


def test_duplicates_are_rejected():
    a = validate_example({"id": "a", "text": "React Developer!", "label": "developer", "source": "synthetic"})
    b = validate_example({"id": "b", "text": "react developer", "label": "developer", "source": "synthetic"})
    c = validate_example({"id": "a", "text": "manual tester", "label": "tester", "source": "synthetic"})

    for pair in [[a, b], [a, c]]:
        try:
            check_unique(pair)
            assert False, "a duplicate was accepted"
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "data.jsonl")

        with open(path, "w", encoding="utf-8") as file:
            for example in [a, b]:
                file.write(json.dumps(example) + "\n")

        try:
            load_examples(path)
            assert False, "a file with duplicates was accepted"
        except ValueError as error:
            assert "same text" in str(error)


def test_split_is_stratified_deterministic_and_disjoint():
    examples = load_examples()

    train_a, validation_a, test_a = split_examples(examples, seed=0)
    train_b, validation_b, test_b = split_examples(examples, seed=0)
    _, validation_c, test_c = split_examples(examples, seed=1)

    assert (train_a, validation_a, test_a) == (train_b, validation_b, test_b)
    assert (validation_a, test_a) != (validation_c, test_c)
    assert len(train_a) + len(validation_a) + len(test_a) == len(examples)

    parts = [{normalized(e) for e in part} for part in [train_a, validation_a, test_a]]
    assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]

    for part in [validation_a, test_a]:
        counts = describe(part)["labels"]
        assert min(counts.values()) >= 1
        assert max(counts.values()) - min(counts.values()) <= 1, counts


def test_subject_is_part_of_the_text():
    example = validate_example({"id": "s", "subject": "QA Engineer", "text": "3 years experience",
                                "label": "tester", "source": "synthetic"})

    assert tokenize(full_text(example))[:2] == ["qa", "engineer"]


# -------------------------
# Training helpers
# -------------------------

def test_vocabulary_comes_from_training_text_only():
    examples = tiny_examples()
    model = build_model(examples[:2], small_config())

    assert "selenium" in model.vocab
    assert "figma" not in model.vocab


def test_min_word_count_drops_rare_words():
    texts = ["react developer", "react tester", "figma"]

    every = build_vocabulary(texts, 1)
    common = build_vocabulary(texts, 2)

    assert "figma" in every and "developer" in every
    assert "react" in common and "figma" not in common and "developer" not in common
    assert common.tokens[:3] == every.tokens[:3]


def test_unk_dropout():
    batch = [([5, 6, NUM_ID, 7, PAD_ID, PAD_ID], 0), ([8, 9], 1)]

    assert drop_to_unk(batch, 0.0, np.random.default_rng(0)) == batch

    first = drop_to_unk(batch, 0.5, np.random.default_rng(0))
    again = drop_to_unk(batch, 0.5, np.random.default_rng(0))
    assert first == again

    everything = drop_to_unk(batch, 0.999999, np.random.default_rng(0))
    assert everything[0][0] == [UNK_ID, UNK_ID, NUM_ID, UNK_ID, PAD_ID, PAD_ID]
    assert [target for _, target in everything] == [0, 1]

    assert batch == [([5, 6, NUM_ID, 7, PAD_ID, PAD_ID], 0), ([8, 9], 1)]


def test_batch_gradients_are_the_average():
    examples = tiny_examples()
    model = build_model(examples, small_config())
    encoded = [(model.prepare(e["text"])["token_ids"], label_to_id(e["label"])) for e in examples[:3]]

    result = batch_gradients(model, encoded)
    singles = [DB.loss_and_gradients(model, *item) for item in encoded]

    assert np.isclose(result["loss"], np.mean([s["loss"] for s in singles]))

    for name in DB.PARAMETER_NAMES:
        assert np.allclose(result["gradients"][name], np.mean([s["gradients"][name] for s in singles], axis=0))


def test_metrics():
    gold = ["developer", "developer", "tester", "hr", "other", "other"]
    predicted = ["developer", "tester", "tester", "hr", "other", "developer"]

    scores = per_class_scores(gold, predicted)

    assert np.isclose(scores["developer"]["precision"], 0.5)
    assert np.isclose(scores["developer"]["recall"], 0.5)
    assert np.isclose(scores["tester"]["precision"], 0.5)
    assert np.isclose(scores["tester"]["recall"], 1.0)
    assert scores["hr"]["f1"] == 1.0
    assert np.isclose(scores["other"]["recall"], 0.5)
    assert scores["ui_ux"]["f1"] is None   # no gold, no predictions

    # Macro F1 averages the 4 classes that have an F1: (0.5 + 2/3 + 1 + 2/3) / 4
    assert np.isclose(macro_f1(scores), (0.5 + 2 / 3 + 1.0 + 2 / 3) / 4)

    report = classification_report(gold, predicted)
    assert np.isclose(report["accuracy"], 4 / 6)
    assert report["confusion"]["other"]["developer"] == 1
    assert sum(sum(row.values()) for row in report["confusion"].values()) == 6


# -------------------------
# Training
# -------------------------

def test_overfits_a_tiny_dataset():
    """Five examples, one per label: the model must learn all of them almost perfectly."""
    examples = tiny_examples()
    model, history = train(examples, [], [], config=small_config(epochs=150, batch_size=5, learning_rate=0.01))

    result = evaluate(model, examples)

    assert result["accuracy"] == 1.0, result["predicted"]
    assert result["loss"] < 0.05, result["loss"]
    assert history[-1]["train"]["loss"] < 0.05 * history[0]["train"]["loss"]


def test_same_seed_gives_the_same_training():
    examples = tiny_examples()
    config = small_config(unk_dropout=0.2, seed=3)

    model_a, history_a = train(examples, examples[:2], [], config=config)
    model_b, history_b = train(examples, examples[:2], [], config=config)
    model_c, _ = train(examples, examples[:2], [], config=small_config(unk_dropout=0.2, seed=4))

    assert [h["batch_loss"] for h in history_a] == [h["batch_loss"] for h in history_b]

    for name in DB.PARAMETER_NAMES:
        assert np.array_equal(DB.parameters(model_a)[name], DB.parameters(model_b)[name])

    assert any(not np.array_equal(DB.parameters(model_a)[n], DB.parameters(model_c)[n]) for n in DB.PARAMETER_NAMES)


def test_pad_row_stays_zero_and_examples_are_not_changed():
    examples = tiny_examples()
    before = copy.deepcopy(examples)

    model, _ = train(examples, examples[:2], examples[2:], config=small_config(epochs=5, unk_dropout=0.3))

    assert np.all(model.embedding.matrix[PAD_ID] == 0.0)
    assert examples == before


def test_history_and_early_stopping():
    examples = tiny_examples()
    _, history = train(examples, examples[:2], examples[2:], config=small_config(epochs=4, patience=10))

    assert [entry["epoch"] for entry in history] == [0, 1, 2, 3, 4]
    assert all(entry["test"] is None for entry in history[:-1])
    assert history[-1]["test"]["accuracy"] is not None
    assert 1 <= history[-1]["best_epoch"] <= 4

    # Validation = a training text with the WRONG label: the better the model
    # learns train, the worse validation gets, so early stopping must fire
    contradiction = [dict(examples[0], id="v-0", label="other")]
    _, short = train(examples, contradiction, [], config=small_config(epochs=200, patience=3))

    assert short[-1].get("early_stopped") is True
    assert len(short) < 201
    assert short[-1]["best_epoch"] == len(short) - 1 - 3


def test_train_rejects_misplaced_arguments():
    examples = tiny_examples()

    for bad_call in [lambda: train(examples, [], small_config()), lambda: train(examples, [], [], small_config())]:
        try:
            bad_call()
            assert False, "a misplaced config was accepted"
        except TypeError:
            pass

    try:
        train([], [], [], config=small_config())
        assert False, "empty training data was accepted"
    except ValueError:
        pass


def test_full_training_run_learns():
    """The real run, default settings. Synthetic data: this shows learning, not real-world accuracy."""
    examples = load_examples()
    train_examples, validation_examples, test_examples = split_examples(examples)

    model, history = train(train_examples, validation_examples, test_examples, config=make_config())
    first, final = history[0], history[-1]

    assert first["train"]["accuracy"] < 0.4                 # untrained: near chance (0.2)
    assert final["train"]["accuracy"] >= 0.9
    assert final["test"]["macro_f1"] >= 0.5                 # clearly above chance
    assert len(model.vocab) < 400                           # min_word_count=2 at work
    assert np.all(model.embedding.matrix[PAD_ID] == 0.0)


# -------------------------
# Save / load, and keeping away from the Search Model
# -------------------------

def test_save_and_load_give_identical_predictions():
    examples = tiny_examples()

    with tempfile.TemporaryDirectory() as folder:
        output = os.path.join(folder, "decision")
        model, _ = train(examples, examples[:2], examples[2:], config=small_config(epochs=5), output_directory=output)

        assert sorted(os.listdir(output)) == ["model_config.json", "model_weights.npz", "vocab.json"]

        loaded = load_model(output)

        assert loaded.vocab == model.vocab
        assert loaded.labels == model.labels
        assert loaded.max_length == model.max_length
        assert loaded.review_rules == model.review_rules

        for name in DB.PARAMETER_NAMES:
            assert np.array_equal(DB.parameters(loaded)[name], DB.parameters(model)[name])

        for text in ["react developer", "manual tester", "something unrelated entirely"]:
            assert loaded.predict(text) == model.predict(text)

        with open(os.path.join(output, "model_config.json"), encoding="utf-8") as file:
            config = json.load(file)

        assert config["model_type"] == "decision"
        assert config["labels"] == DECISION_LABELS


def test_load_rejects_a_search_model_directory():
    try:
        load_model(SEARCH_MODEL_DIRECTORY)
        assert False, "the Search Model's directory loaded as a Decision Model"
    except ValueError:
        pass


def test_save_refuses_the_search_model_directory():
    model = small_model()

    for directory in [SEARCH_MODEL_DIRECTORY, os.path.join(PROJECT_ROOT, "model", "")]:
        try:
            save_model(model, directory, overwrite=True)
            assert False, f"save_model wrote to {directory}"
        except ValueError:
            pass


def test_train_saves_nothing_by_default():
    examples = tiny_examples()

    with tempfile.TemporaryDirectory() as folder:
        previous = os.getcwd()
        os.chdir(folder)

        try:
            train(examples, examples[:2], examples[2:], config=small_config(epochs=2))
            created = os.listdir(folder)
        finally:
            os.chdir(previous)

    assert created == []


def test_search_model_predictions_are_unchanged_by_decision_training():
    from model_io import load_model as load_search_model

    queries = ["python developer jobs in Madurai", "hello", "what can you do", "recipe for biryani"]

    search = load_search_model(os.path.join(PROJECT_ROOT, "model"))
    before = [search.predict(q) for q in queries]

    train(tiny_examples(), [], [], config=small_config(epochs=3))

    search_again = load_search_model(os.path.join(PROJECT_ROOT, "model"))

    for old, new in zip(before, [search_again.predict(q) for q in queries]):
        assert old["intent"] == new["intent"]
        assert old["entity_tags"] == new["entity_tags"]
        assert np.array_equal(old["intent_probabilities"], new["intent_probabilities"])


def test_imports_print_nothing():
    import decision.calibration
    import decision.classification_head
    import decision.dataset
    import decision.error_analysis
    import decision.evaluate_holdout
    import decision.inference
    import decision.metrics
    import decision.model
    import decision.model_io
    import decision.review_thresholds
    import decision.train

    modules = [decision.calibration, decision.classification_head, decision.dataset, decision.error_analysis,
               decision.evaluate_holdout, decision.inference, decision.metrics, decision.model,
               decision.model_io, decision.review_thresholds, decision.train]

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        for module in modules:
            importlib.reload(module)

    assert output.getvalue() == ""


# -------------------------
# Calibration (Phase 2.5)
# -------------------------

def test_temperature_scaling_keeps_the_label():
    logits = np.random.default_rng(0).normal(size=(20, 5)) * 3

    plain = scaled_probabilities(logits, 1.0)
    assert np.allclose(plain, np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))

    for t in [0.3, 0.7, 1.5, 4.0]:
        scaled = scaled_probabilities(logits, t)
        assert np.allclose(scaled.sum(axis=1), 1.0)
        assert np.array_equal(scaled.argmax(axis=1), plain.argmax(axis=1))

    # T > 1 lowers the top probability, T < 1 raises it
    assert np.all(scaled_probabilities(logits, 2.0).max(axis=1) <= plain.max(axis=1) + 1e-12)
    assert np.all(scaled_probabilities(logits, 0.5).max(axis=1) >= plain.max(axis=1) - 1e-12)

    for bad in [0, -1.0]:
        try:
            scaled_probabilities(logits, bad)
            assert False, f"temperature {bad} was accepted"
        except ValueError:
            pass


def test_fit_temperature_recovers_a_known_temperature():
    """Labels drawn from softmax(z / 2): the best temperature for logits z is about 2."""
    random = np.random.default_rng(0)
    logits = random.normal(size=(4000, 5)) * 4
    truth = scaled_probabilities(logits, 2.0)
    targets = np.array([random.choice(5, p=p) for p in truth])

    fitted = fit_temperature(logits, targets)

    assert 1.8 <= fitted <= 2.2, fitted
    assert negative_log_likelihood(logits, targets, fitted) <= negative_log_likelihood(logits, targets, 1.0)


def test_fit_temperature_never_makes_nll_worse():
    random = np.random.default_rng(1)
    logits = random.normal(size=(50, 5)) * 5
    targets = random.integers(0, 5, size=50)

    assert 1.0 in np.round(TEMPERATURE_GRID, 12)
    fitted = fit_temperature(logits, targets)
    assert negative_log_likelihood(logits, targets, fitted) <= negative_log_likelihood(logits, targets, 1.0) + 1e-12


def test_calibration_metrics_known_values():
    # 10 predictions at 0.9 confidence, 9 right: perfectly calibrated
    probabilities = np.tile([0.9, 0.1], (10, 1))
    targets = np.array([0] * 9 + [1])
    assert np.isclose(expected_calibration_error(probabilities, targets), 0.0)

    # Fully confident, half right: ECE 0.5
    probabilities = np.tile([1.0, 0.0], (4, 1))
    targets = np.array([0, 0, 1, 1])
    assert np.isclose(expected_calibration_error(probabilities, targets), 0.5)

    # Brier: right with p=1 -> 0, wrong with p=1 -> 2
    assert np.isclose(brier_score(np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([0, 1])), 1.0)

    table = reliability_table(np.random.default_rng(0).dirichlet([1] * 5, size=37), np.zeros(37, dtype=int))
    assert sum(row["count"] for row in table) == 37
    assert len(table) == 10


def test_calibrate_sets_only_the_temperature():
    examples = tiny_examples()
    model, _ = train(examples, [], [], config=small_config(epochs=20))
    weights = params_of(model)
    labels_before = [model.predict(e["text"])["label"] for e in examples]

    result = calibrate(model, examples)

    assert model.temperature == result["temperature"]
    assert result["after"]["nll"] <= result["before"]["nll"] + 1e-12
    assert [model.predict(e["text"])["label"] for e in examples] == labels_before

    for name in DB.PARAMETER_NAMES:
        assert np.array_equal(DB.parameters(model)[name], weights[name])

    try:
        calibrate(model, [])
        assert False, "calibration without data was accepted"
    except ValueError:
        pass


def test_temperature_is_saved_and_old_configs_load_uncalibrated():
    model = small_model()
    model.temperature = 1.7

    with tempfile.TemporaryDirectory() as folder:
        save_model(model, folder, overwrite=True)
        assert load_model(folder).temperature == 1.7

        # A decision-v1 config has no temperature: it must load as 1.0
        config_path = os.path.join(folder, "model_config.json")

        with open(config_path, encoding="utf-8") as file:
            config = json.load(file)

        del config["temperature"]
        del config["calibration"]

        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(config, file)

        assert load_model(folder).temperature == 1.0


def test_predict_uses_calibrated_probabilities():
    model = small_model()
    text = "react developer with typescript"

    model.temperature = 1.0
    raw = model.predict(text)

    model.temperature = 50.0   # nearly flat: confidence close to 1/5
    flat = model.predict(text)

    assert flat["label"] == raw["label"]
    assert flat["raw_probabilities"] == raw["raw_probabilities"]
    assert flat["confidence"] < 0.25
    assert flat["status"] == "needs_review"
    assert any("confidence" in reason for reason in flat["review_reasons"])


# -------------------------
# Review threshold selection (Phase 2.5)
# -------------------------

def synthetic_rule_data():
    """
    30 confident right answers, 3 confident wrong ones, 7 unsure right ones.
    """
    labels = DECISION_LABELS
    probabilities, gold = [], []

    for _ in range(30):
        probabilities.append([0.95, 0.02, 0.01, 0.01, 0.01])
        gold.append("developer")

    for _ in range(3):
        probabilities.append([0.75, 0.20, 0.03, 0.01, 0.01])
        gold.append("tester")

    for _ in range(7):
        probabilities.append([0.55, 0.40, 0.03, 0.01, 0.01])
        gold.append("developer")

    return np.array(probabilities), [0.0] * len(gold), gold, labels


def test_evaluate_rules_counts():
    probabilities, unknown, gold, labels = synthetic_rule_data()

    loose = evaluate_rules({"min_confidence": 0.5, "min_margin": 0.1, "max_unknown_ratio": 1.0},
                           probabilities, unknown, gold, labels)
    assert loose["auto"] == 40 and loose["auto_errors"] == 3
    assert np.isclose(loose["auto_accuracy"], 37 / 40)

    strict = evaluate_rules({"min_confidence": 0.9, "min_margin": 0.5, "max_unknown_ratio": 1.0},
                            probabilities, unknown, gold, labels)
    assert strict["auto"] == 30 and strict["auto_errors"] == 0
    assert strict["review"] == 10 and strict["review_errors"] == 3


def test_select_rules_prefers_safety_then_coverage():
    probabilities, unknown, gold, labels = synthetic_rule_data()

    chosen, results, qualified = select_rules(probabilities, unknown, gold, labels)

    assert qualified
    assert chosen["auto_accuracy"] >= 0.95
    assert chosen["auto_errors"] == 0
    assert chosen["auto"] == 30
    # Several rules give exactly these 30; the stricter one wins the tie
    tied = [r for r in results if r["auto_accuracy"] is not None and r["auto_accuracy"] >= 0.95
            and r["auto"] >= 20 and r["coverage"] == chosen["coverage"]]
    assert all(strictness(chosen["rules"]) >= strictness(r["rules"]) for r in tied)


def test_select_rules_falls_back_to_the_strictest():
    labels = DECISION_LABELS
    probabilities = np.array([[0.99, 0.01, 0.0, 0.0, 0.0]] * 30)
    gold = ["tester"] * 30   # always confidently wrong

    chosen, _, qualified = select_rules(probabilities, [0.0] * 30, gold, labels)

    assert not qualified
    assert chosen["rules"] == {"min_confidence": max(CONFIDENCE_GRID), "min_margin": max(MARGIN_GRID),
                               "max_unknown_ratio": min(UNKNOWN_GRID)}


def test_unknown_ratio_rule_can_be_turned_off():
    decision = review([0.99, 0.01, 0, 0, 0], DECISION_LABELS, unknown_ratio=1.0,
                      rules={"min_confidence": 0.5, "min_margin": 0.1, "max_unknown_ratio": 1.0})
    assert decision["status"] == "auto"


# -------------------------
# Subject + body (Phase 2.5)
# -------------------------

def test_compose_input():
    assert compose_input("PFA my resume", "QA Engineer") == "QA Engineer . PFA my resume"
    assert compose_input("PFA my resume") == "PFA my resume"
    assert compose_input("PFA my resume", "") == "PFA my resume"
    assert compose_input("PFA my resume", "   ") == "PFA my resume"

    for bad in [lambda: compose_input(None), lambda: compose_input("x", 5)]:
        try:
            bad()
            assert False, "a non-string was accepted"
        except TypeError:
            pass


def test_subject_is_used_the_same_way_in_training_and_inference():
    from decision.inference import classify

    example = validate_example({"id": "s", "subject": "Manual Tester - Resume", "text": "PFA my resume.",
                                "label": "tester", "source": "synthetic"})
    model = build_model(tiny_examples() + [example], small_config())

    training_ids, _ = encode_example(example, model)
    assert training_ids == model.prepare(compose_input(example["text"], example["subject"]))["token_ids"]
    assert full_text(example) == compose_input(example["text"], example["subject"])

    # The subject's words reach the model
    assert tokenize(full_text(example))[:2] == ["manual", "tester"]

    direct = model.predict(example["text"], subject=example["subject"])
    assert direct == model.predict(compose_input(example["text"], example["subject"]))
    assert direct != model.predict(example["text"])   # the subject changes the input

    with tempfile.TemporaryDirectory() as folder:
        save_model(model, folder, overwrite=True)
        assert classify(example["text"], subject=example["subject"], directory=folder) == direct


def test_dataset_has_subject_and_body_variations():
    examples = development_examples()
    cases = {e.get("case") for e in examples}

    assert "subject_only_role" in cases
    with_subject = sum(1 for e in examples if "subject" in e)
    assert 0.3 <= with_subject / len(examples) <= 0.7

    # A role only in the subject, with a generic body, for every applicant label
    subject_only = {e["label"] for e in examples if e.get("case") == "subject_only_role"}
    assert subject_only == {"developer", "tester", "ui_ux", "hr"}


# -------------------------
# Splits and leakage (Phase 2.5)
# -------------------------

# The contaminated v1 test set must never change (frozen list)
DEV_TEST_V1_IDS = [
    "dev-0002", "dev-0004", "dev-0011", "dev-0019", "dev-0023", "dev-0035",
    "hr-0008", "hr-0013", "hr-0016", "hr-0018", "hr-0037", "hr-0039",
    "oth-0010", "oth-0013", "oth-0027", "oth-0031", "oth-0034", "oth-0040",
    "tst-0009", "tst-0020", "tst-0024", "tst-0027", "tst-0028", "tst-0034",
    "uix-0003", "uix-0004", "uix-0022", "uix-0029", "uix-0031", "uix-0039",
]


def test_dev_test_v1_is_unchanged():
    assert sorted(e["id"] for e in build_splits()["dev_test_v1"]) == DEV_TEST_V1_IDS


def test_splits_are_disjoint_stratified_and_deterministic():
    splits = build_splits()
    again = build_splits()

    assert splits == again
    assert set(splits) == {"train", "validation", "calibration", "dev_test_v1"}

    names = list(splits)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not {e["id"] for e in splits[a]} & {e["id"] for e in splits[b]}, (a, b)
            assert not {normalized(e) for e in splits[a]} & {normalized(e) for e in splits[b]}, (a, b)

    assert sum(len(part) for part in splits.values()) == len(development_examples())

    for name in ["validation", "calibration", "dev_test_v1"]:
        counts = describe(splits[name])["labels"]
        assert max(counts.values()) - min(counts.values()) <= 1, (name, counts)


def test_holdout_is_untouched_by_development_splits():
    holdout = load_holdout()
    development = development_examples()

    assert describe(holdout)["labels"] == {label: 20 for label in DECISION_LABELS}
    assert {e["id"] for e in holdout}.isdisjoint({e["id"] for e in development})
    assert {normalized(e) for e in holdout}.isdisjoint({normalized(e) for e in development})
    assert near_duplicates(development, holdout) == []

    split_ids = {e["id"] for part in build_splits().values() for e in part}
    assert split_ids.isdisjoint({e["id"] for e in holdout})


def test_training_code_never_reads_the_holdout():
    import decision.train as train_module

    with open(train_module.__file__, encoding="utf-8") as file:
        source = file.read()

    assert "load_holdout" not in source
    assert "holdout_v1" not in source


def test_all_recruitment_data_is_marked_synthetic():
    for example in development_examples() + load_holdout():
        assert example["source"] == "synthetic", example["id"]


def test_near_duplicate_detection():
    a = validate_example({"id": "a", "text": "manual tester with selenium and jira", "label": "tester",
                          "source": "synthetic"})
    b = validate_example({"id": "b", "text": "Manual tester with Selenium and JIRA!", "label": "tester",
                          "source": "synthetic"})
    c = validate_example({"id": "c", "text": "ux designer making figma wireframes", "label": "ui_ux",
                          "source": "synthetic"})

    assert near_duplicates([a], [b]) == [("a", "b", 1.0)]
    assert near_duplicates([a], [c]) == []


# -------------------------
# Error analysis (Phase 2.5)
# -------------------------

def test_error_analysis_rows_and_report():
    examples = tiny_examples()
    model, _ = train(examples, [], [], config=small_config(epochs=2))

    rows = analyze(model, examples)

    for row, example in zip(rows, examples):
        assert row["gold"] == example["label"]
        assert row["predicted"] in DECISION_LABELS and row["second"] in DECISION_LABELS
        assert row["predicted"] != row["second"]
        assert row["correct"] == (row["predicted"] == row["gold"])
        assert np.isclose(row["margin"], row["confidence"] - row["second_probability"])

        words = set(tokenize(full_text(example)))
        assert all(word in words and drop > 0 for word, drop in row["evidence_predicted"])

    report = markdown(rows, "t", "intro", {rows[0]["id"]: "a reason"})

    for row in rows:
        assert (f"### {row['id']}" in report) == (not row["correct"])

    s = analysis_summary(rows)
    assert s["count"] == len(examples)
    assert s["auto"] + s["review"] == s["count"]


# -------------------------
# Runner
# -------------------------

def directory_snapshot(directory):
    """{relative path: bytes} for every file under directory ({} if missing)."""
    snapshot = {}

    if not os.path.isdir(directory):
        return snapshot

    for folder, _, names in os.walk(directory):
        for name in sorted(names):
            path = os.path.join(folder, name)

            with open(path, "rb") as file:
                snapshot[os.path.relpath(path, directory)] = file.read()

    return snapshot


def run_tests():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]

    # Reloading modules creates new classes (isinstance checks against the
    # old ones then fail), so the import test always runs last
    tests.sort(key=lambda item: item[0] == "test_imports_print_nothing")

    failed = 0

    # Neither the Search Model nor the saved Decision Model may be changed by tests
    guarded = {
        "model/": os.path.join(PROJECT_ROOT, "model"),
        "models/decision/": os.path.join(PROJECT_ROOT, "models", "decision"),
    }
    before = {name: directory_snapshot(path) for name, path in guarded.items()}

    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, type(error).__name__, error)

    for name, path in guarded.items():
        if directory_snapshot(path) != before[name]:
            failed += 1
            print(f"FAIL the test run changed {name}")
        else:
            print(f"PASS {name} is unchanged")

    print()
    print(len(tests) + len(guarded) - failed, "passed,", failed, "failed")

    return failed


if __name__ == "__main__":
    raise SystemExit(run_tests())
