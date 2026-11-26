"""
Phase 6 tests: labels, intent head, entity head, BIO decoder, and the full
Phase 1 -> Phase 6 pipeline.

Run:  python test_heads.py
"""

import contextlib
import importlib
import io
import os
import tempfile

import numpy as np

from attention import padding_mask
from entity_decoder import decode_entities, group_entities
from entity_head import EntityHead
from intent_head import IntentHead, mean_pool
from labels import (
    ENTITY_LABELS,
    ENTITY_TYPES,
    INTENT_LABELS,
    NUM_ENTITY_LABELS,
    NUM_INTENTS,
    entity_to_id,
    id_to_entity,
    id_to_intent,
    intent_to_id,
    split_entity_label,
)
from model import SearchModel
from tokenizer import NUM, NUM_ID, PAD, PAD_ID, tokenize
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

# What a correctly trained model should eventually produce for QUERY.
# Written by hand to test the decoder; NOT model output.
QUERY_GOLD_TAGS = [
    "B-JOB_TYPE", "I-JOB_TYPE", "B-ROLE", "I-ROLE", "O", "O", "B-LOCATION", "O", "B-SALARY",
]

SEED = 0


def make_model(seed=SEED, texts=TRAINING_TEXTS, **settings):
    """Build from a vocabulary saved and loaded in a temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")
        Vocabulary.from_texts(texts).save(path)

        return SearchModel.from_vocab_file(path, seed=seed, **settings)


def force_entity_label(model, label):
    """Make the entity head output `label` for every token: W = 0, big bias on one column."""
    model.entity_head.W = np.zeros_like(model.entity_head.W)
    model.entity_head.b = np.zeros(NUM_ENTITY_LABELS)
    model.entity_head.b[entity_to_id(label)] = 10.0


# -------------------------
# Printing helpers
# -------------------------

def row_text(row):
    return "[" + ", ".join(f"{value:7.4f}" for value in row) + "]"


def show_examples():
    model = make_model()
    result = model.predict(QUERY)
    tokens = result["tokens"]

    print("=== Phase 6: Intent + Entity heads ===")
    print()
    print("!!! Every weight is UNTRAINED / RANDOM (seed", str(SEED) + ").")
    print("!!! The intent and entity predictions below are guesses, not understanding.")
    print()

    print("--- Labels ---")
    print("Intent labels:")
    for label in INTENT_LABELS:
        print(f"  {intent_to_id(label)}  {label}")
    print("Entity labels:")
    for label in ENTITY_LABELS:
        print(f"  {entity_to_id(label):<2} {label}")
    print()

    print("--- Pipeline ---")
    print("Query:     ", QUERY)
    print("Tokens:    ", tokens)
    print("Token IDs: ", result["token_ids"])
    print("Decoded IDs:", model.vocab.decode(result["token_ids"]), " (the model sees <NUM>)")
    print("X (embeddings + positions)   shape", result["X"].shape)
    print("Transformer output H         shape", result["transformer_output"].shape)
    print()

    steps = result["intent_steps"]
    print("--- Intent head   [UNTRAINED / RANDOM] ---")
    print("H real rows   shape", result["transformer_output"][result["mask"]].shape)
    print("mean pooled   shape", steps["pooled"].shape, row_text(steps["pooled"]))
    print("W", model.intent_head.W.shape, " b", model.intent_head.b.shape)
    print("logits        shape", steps["logits"].shape, row_text(steps["logits"]))
    print("probabilities (sum", f"{steps['probabilities'].sum():.4f}):")
    for label, probability in zip(INTENT_LABELS, steps["probabilities"]):
        print(f"  {label:<11} {probability:.4f}")
    print("Predicted intent:", result["intent"], "  <- RANDOM, not a real answer")
    print()

    entity = result["entity_steps"]
    print("--- Entity head   [UNTRAINED / RANDOM] ---")
    print("W", model.entity_head.W.shape, " b", model.entity_head.b.shape)
    print("logits        shape", entity["logits"].shape)
    print("probabilities shape", entity["probabilities"].shape, " (each row sums to 1)")
    print(f"  {'position':<9}{'token':<11}{'random tag':<14}{'probability':<12}{'correct tag (hand-written)'}")
    for position, (token, tag) in enumerate(zip(tokens, result["entity_tags"])):
        probability = entity["probabilities"][position, entity_to_id(tag)]
        print(f"  {position:<9}{token:<11}{tag:<14}{probability:<12.4f}{QUERY_GOLD_TAGS[position]}")
    print()
    print("Entities decoded from the RANDOM tags (meaningless):")
    for e in result["entities"]:
        print(f"  {e['type']:<10} {e['text']!r}  tokens {e['start']}-{e['end']}")
    print()

    print("--- BIO decoder on the HAND-WRITTEN correct tags ---")
    gold = decode_entities(tokens, QUERY_GOLD_TAGS)
    for token, tag in zip(tokens, QUERY_GOLD_TAGS):
        print(f"  {token:<11} {tag}")
    print("->")
    for e in gold:
        print(f"  {e['type']:<10} = {e['text']!r}")
    print("grouped:", group_entities(gold))
    print("SALARY text comes from the tokens, so it is '30000', not", repr(NUM))
    print()

    print("--- Padding ---")
    padded = model.predict(QUERY, pad_to=12)
    print("Token IDs:  ", padded["token_ids"])
    print("Mask:       ", padded["mask"].astype(int).tolist())
    print("Entity tags:", padded["entity_tags"])
    print("Intent probabilities same as without padding:",
          np.allclose(padded["intent_probabilities"], result["intent_probabilities"]))
    print("Real-token tags same as without padding:     ", padded["entity_tags"][:9] == result["entity_tags"])
    print("<PAD> tags are None, never an entity:        ", all(tag is None for tag in padded["entity_tags"][9:]))
    print()

    print("--- Shapes for this query ---")
    print("tokens / token IDs:     ", len(tokens))
    print("X, H:                   ", result["X"].shape, result["transformer_output"].shape)
    print("intent pooled -> logits:", steps["pooled"].shape, "->", steps["logits"].shape)
    print("entity logits / probs:  ", entity["logits"].shape, entity["probabilities"].shape)
    print("entity tags:            ", len(result["entity_tags"]))
    print()


# -------------------------
# Labels
# -------------------------

def test_intent_labels_and_ids():
    assert INTENT_LABELS == ["job_search", "greeting", "help", "unknown"]
    assert NUM_INTENTS == 4

    for label_id, label in enumerate(INTENT_LABELS):
        assert intent_to_id(label) == label_id
        assert id_to_intent(label_id) == label


def test_entity_labels_and_ids():
    assert ENTITY_LABELS == [
        "O",
        "B-ROLE", "I-ROLE",
        "B-LOCATION", "I-LOCATION",
        "B-WORK_MODE", "I-WORK_MODE",
        "B-JOB_TYPE", "I-JOB_TYPE",
        "B-SALARY", "I-SALARY",
    ]
    assert NUM_ENTITY_LABELS == 11

    for label_id, label in enumerate(ENTITY_LABELS):
        assert entity_to_id(label) == label_id
        assert id_to_entity(label_id) == label


def test_every_entity_type_has_b_and_i():
    for entity_type in ENTITY_TYPES:
        assert "B-" + entity_type in ENTITY_LABELS
        assert "I-" + entity_type in ENTITY_LABELS

    assert len(ENTITY_LABELS) == 1 + 2 * len(ENTITY_TYPES)
    assert len(set(ENTITY_LABELS)) == len(ENTITY_LABELS)


def test_split_entity_label():
    assert split_entity_label("O") == ("O", None)
    assert split_entity_label("B-ROLE") == ("B", "ROLE")
    assert split_entity_label("I-WORK_MODE") == ("I", "WORK_MODE")
    assert split_entity_label("B-JOB_TYPE") == ("B", "JOB_TYPE")


def test_bad_labels_raise_errors():
    for call, value in [
        (intent_to_id, "job search"),
        (entity_to_id, "B-CITY"),
        (entity_to_id, "b-role"),
        (split_entity_label, "X-ROLE"),
    ]:
        try:
            call(value)
            assert False, f"{call.__name__}({value!r}) was accepted"
        except ValueError:
            pass

    for call, value in [(id_to_intent, 4), (id_to_intent, -1), (id_to_intent, True),
                        (id_to_entity, 11), (id_to_entity, 1.0)]:
        try:
            call(value)
            assert False, f"{call.__name__}({value!r}) was accepted"
        except ValueError:
            pass


# -------------------------
# Intent head
# -------------------------

def test_intent_head_shapes():
    head = IntentHead(4, seed=0)

    assert head.W.shape == (4, 4)
    assert head.b.shape == (4,)
    assert np.array_equal(head.b, np.zeros(4))

    steps = head.steps(np.random.default_rng(0).normal(size=(9, 4)))

    assert steps["pooled"].shape == (4,)
    assert steps["logits"].shape == (4,)
    assert steps["probabilities"].shape == (4,)


def test_mean_pool_uses_only_real_rows():
    H = np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0], [-50.0, 7.0]])
    mask = [True, True, False, False]

    assert np.allclose(mean_pool(H, mask), [2.0, 3.0])
    assert np.allclose(mean_pool(H), H.mean(axis=0))


def test_intent_head_formula():
    H = np.random.default_rng(0).normal(size=(6, 4))
    mask = np.array([True, True, True, True, False, False])
    head = IntentHead(4, seed=0)
    head.b = np.array([0.1, -0.2, 0.3, 0.0])

    steps = head.steps(H, mask)

    pooled = H[:4].mean(axis=0)
    logits = pooled @ head.W + head.b
    probabilities = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()

    assert np.allclose(steps["pooled"], pooled)
    assert np.allclose(steps["logits"], logits)
    assert np.allclose(steps["probabilities"], probabilities)
    assert steps["intent_id"] == int(np.argmax(probabilities))
    assert steps["intent"] == INTENT_LABELS[steps["intent_id"]]


def test_intent_probabilities_sum_to_one():
    model = make_model()

    for text in [QUERY, "hi", "what can you do", "python jobs in Coimbatore"]:
        probabilities = model.predict(text)["intent_probabilities"]

        assert np.isclose(probabilities.sum(), 1.0)
        assert np.all(probabilities >= 0)


def test_intent_head_errors():
    head = IntentHead(4, seed=0)

    for H, mask in [
        (np.zeros((3, 5)), None),
        (np.zeros((0, 4)), None),
        (np.zeros((3, 4)), [False, False, False]),
        (np.zeros((3, 4)), [True, True]),
    ]:
        try:
            head.steps(H, mask)
            assert False, f"H {H.shape} with mask {mask} was accepted"
        except ValueError:
            pass

    for bad in [0, -1, 2.5, True]:
        try:
            IntentHead(bad)
            assert False, f"input_dim={bad!r} was accepted"
        except ValueError:
            pass


def test_intent_head_can_be_steered_by_its_weights():
    # Proves the head's output really comes from W and b (what training will change)
    model = make_model()
    model.intent_head.W = np.zeros_like(model.intent_head.W)

    for label in INTENT_LABELS:
        model.intent_head.b = np.zeros(NUM_INTENTS)
        model.intent_head.b[intent_to_id(label)] = 5.0

        assert model.predict(QUERY)["intent"] == label


# -------------------------
# Entity head
# -------------------------

def test_entity_head_shapes():
    head = EntityHead(4, seed=0)

    assert head.W.shape == (4, 11)
    assert head.b.shape == (11,)

    for n in [1, 5, 9, 20]:
        steps = head.steps(np.random.default_rng(0).normal(size=(n, 4)))

        assert steps["logits"].shape == (n, 11)
        assert steps["probabilities"].shape == (n, 11)
        assert len(steps["tags"]) == n
        assert np.allclose(steps["probabilities"].sum(axis=1), 1.0)


def test_entity_head_formula_row_by_row():
    H = np.random.default_rng(0).normal(size=(5, 4))
    head = EntityHead(4, seed=0)
    steps = head.steps(H)

    for i in range(5):
        logits = H[i] @ head.W + head.b
        probabilities = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()

        assert np.allclose(steps["logits"][i], logits)
        assert np.allclose(steps["probabilities"][i], probabilities)
        assert steps["tags"][i] == ENTITY_LABELS[int(np.argmax(probabilities))]


def test_entity_tags_are_real_labels():
    result = make_model().predict(QUERY)

    assert all(tag in ENTITY_LABELS for tag in result["entity_tags"])


def test_entity_head_errors():
    head = EntityHead(4, seed=0)

    for H, mask in [(np.zeros((3, 5)), None), (np.zeros((3, 4)), [True]), (np.zeros(4), None)]:
        try:
            head.steps(H, mask)
            assert False, f"H {np.shape(H)} with mask {mask} was accepted"
        except ValueError:
            pass


# -------------------------
# Token alignment
# -------------------------

def test_tags_line_up_with_tokens():
    result = make_model().predict(QUERY)
    n = len(tokenize(QUERY))

    assert len(result["tokens"]) == len(result["token_ids"]) == len(result["entity_tags"]) == n
    assert result["transformer_output"].shape[0] == n
    assert result["entity_probabilities"].shape[0] == n


def test_reordering_rows_reorders_tags():
    H = np.random.default_rng(3).normal(size=(6, 4))
    head = EntityHead(4, seed=0)
    order = [5, 2, 0, 4, 1, 3]

    original = head.steps(H)["tags"]
    reordered = head.steps(H[order])["tags"]

    assert reordered == [original[i] for i in order]


def test_entity_positions_point_at_the_right_tokens():
    model = make_model()
    force_entity_label(model, "B-ROLE")
    result = model.predict(QUERY)

    assert len(result["entities"]) == 9

    for entity in result["entities"]:
        assert entity["tokens"] == result["tokens"][entity["start"]:entity["end"] + 1]


# -------------------------
# Padding
# -------------------------

def test_padding_changes_nothing_for_real_tokens():
    model = make_model()
    plain = model.predict(QUERY)

    for pad_to in [10, 12, 30]:
        padded = model.predict(QUERY, pad_to=pad_to)

        assert len(padded["entity_tags"]) == pad_to
        assert np.allclose(padded["intent_probabilities"], plain["intent_probabilities"])
        assert padded["intent"] == plain["intent"]
        assert padded["entity_tags"][:9] == plain["entity_tags"]
        assert padded["entities"] == plain["entities"]


def test_pad_positions_never_become_entities():
    model = make_model()

    # Even if the head wanted to tag everything as a location...
    force_entity_label(model, "B-LOCATION")
    padded = model.predict("jobs in madurai", pad_to=8)

    assert padded["entity_tags"][:3] == ["B-LOCATION"] * 3
    assert padded["entity_tags"][3:] == [None] * 5
    assert all(PAD not in entity["tokens"] for entity in padded["entities"])
    assert [e["text"] for e in padded["entities"]] == ["jobs", "in", "madurai"]


def test_intent_pooling_ignores_pad_values():
    H = np.random.default_rng(0).normal(size=(5, 4))
    mask = [True, True, True, False, False]
    head = IntentHead(4, seed=0)

    before = head.steps(H, mask)["probabilities"]
    H[3:] = 1e6
    after = head.steps(H, mask)["probabilities"]

    assert np.allclose(before, after)


def test_pad_to_shorter_than_query_is_rejected():
    try:
        make_model().predict(QUERY, pad_to=3)
        assert False, "pad_to shorter than the query was accepted"
    except ValueError:
        pass


# -------------------------
# BIO decoder
# -------------------------

def test_decoder_example_from_the_spec():
    tokens = ["software", "developer", "jobs", "in", "Madurai"]
    tags = ["B-ROLE", "I-ROLE", "O", "O", "B-LOCATION"]

    entities = decode_entities(tokens, tags)

    assert group_entities(entities) == {"ROLE": ["software developer"], "LOCATION": ["Madurai"]}
    assert entities[0]["start"] == 0 and entities[0]["end"] == 1
    assert entities[1]["start"] == 4 and entities[1]["end"] == 4


def test_decoder_full_query():
    entities = decode_entities(tokenize(QUERY), QUERY_GOLD_TAGS)

    assert group_entities(entities) == {
        "JOB_TYPE": ["full time"],
        "ROLE": ["software developer"],
        "LOCATION": ["madurai"],
        "SALARY": ["30000"],
    }


def test_decoder_b_starts_a_new_entity():
    entities = decode_entities(["react", "developer", "java"], ["B-ROLE", "I-ROLE", "B-ROLE"])

    assert [e["text"] for e in entities] == ["react developer", "java"]


def test_decoder_i_without_b_is_dropped():
    # A stray I- tag is not valid BIO: it must not become an entity
    entities = decode_entities(["jobs", "remote", "work"], ["O", "I-WORK_MODE", "I-WORK_MODE"])
    assert entities == []

    entities = decode_entities(["book", "a", "movie", "ticket"], ["O", "O", "I-ROLE", "O"])
    assert entities == []


def test_decoder_i_of_another_type_is_dropped_and_closes_the_entity():
    entities = decode_entities(["developer", "madurai"], ["B-ROLE", "I-LOCATION"])
    assert group_entities(entities) == {"ROLE": ["developer"]}

    # The stray tag closes ROLE, so the I-ROLE after it cannot join across it
    entities = decode_entities(["java", "madurai", "developer"], ["B-ROLE", "I-LOCATION", "I-ROLE"])
    assert entities == [{"type": "ROLE", "text": "java", "start": 0, "end": 0, "tokens": ["java"]}]


def test_decoder_o_and_none_close_entities():
    # The I-LOCATION after O / <PAD> has no open entity to continue
    entities = decode_entities(["new", "york", "x", "delhi"], ["B-LOCATION", "I-LOCATION", "O", "I-LOCATION"])
    assert [e["text"] for e in entities] == ["new york"]

    entities = decode_entities(["madurai", PAD, "city"], ["B-LOCATION", None, "I-LOCATION"])
    assert [e["text"] for e in entities] == ["madurai"]

    entities = decode_entities(["new", "york", "x", "delhi"], ["B-LOCATION", "I-LOCATION", "O", "B-LOCATION"])
    assert [e["text"] for e in entities] == ["new york", "delhi"]


def test_decoder_entity_at_the_end_and_multi_token_salary():
    entities = decode_entities(["salary", "30", "k"], ["O", "B-SALARY", "I-SALARY"])

    assert entities == [{"type": "SALARY", "text": "30 k", "start": 1, "end": 2, "tokens": ["30", "k"]}]

    entities = decode_entities(["5", "lakh"], ["B-SALARY", "I-SALARY"])
    assert group_entities(entities) == {"SALARY": ["5 lakh"]}


def test_decoder_empty_and_all_outside():
    assert decode_entities([], []) == []
    assert decode_entities(["jobs", "for", "me"], ["O", "O", "O"]) == []


def test_decoder_errors():
    for tokens, tags in [
        (["jobs", "in"], ["O"]),
        (["jobs"], ["B-CITY"]),
        (["jobs"], ["ROLE"]),
    ]:
        try:
            decode_entities(tokens, tags)
            assert False, f"{tokens} / {tags} was accepted"
        except ValueError:
            pass


# -------------------------
# Numbers keep their real value
# -------------------------

def test_numbers_survive_while_the_model_sees_num():
    model = make_model()
    force_entity_label(model, "B-SALARY")

    result = model.predict("salary 30000 or 45000")

    assert result["token_ids"][1] == NUM_ID
    assert result["token_ids"][3] == NUM_ID
    assert model.vocab.decode(result["token_ids"])[1] == NUM

    salaries = group_entities(result["entities"])["SALARY"]

    assert "30000" in salaries
    assert "45000" in salaries
    assert NUM not in salaries


def test_thousands_comma_and_units_reach_the_decoder():
    tokens = tokenize("above 30,000 or 5 lakh or 30k")
    tags = ["O", "B-SALARY", "O", "B-SALARY", "I-SALARY", "O", "B-SALARY", "I-SALARY"]

    assert group_entities(decode_entities(tokens, tags)) == {"SALARY": ["30000", "5 lakh", "30 k"]}


# -------------------------
# Deterministic initialization
# -------------------------

def test_same_seed_same_weights_and_predictions():
    first = make_model(seed=0)
    second = make_model(seed=0)

    assert np.array_equal(first.intent_head.W, second.intent_head.W)
    assert np.array_equal(first.entity_head.W, second.entity_head.W)

    a = first.predict(QUERY)
    b = second.predict(QUERY)

    assert np.array_equal(a["transformer_output"], b["transformer_output"])
    assert np.array_equal(a["intent_probabilities"], b["intent_probabilities"])
    assert np.array_equal(a["entity_probabilities"], b["entity_probabilities"])
    assert a["entity_tags"] == b["entity_tags"]


def test_different_seed_different_weights():
    first = make_model(seed=0)
    other = make_model(seed=1)

    assert not np.array_equal(first.intent_head.W, other.intent_head.W)
    assert not np.array_equal(first.entity_head.W, other.entity_head.W)
    assert not np.allclose(first.predict(QUERY)["intent_probabilities"], other.predict(QUERY)["intent_probabilities"])


def test_parts_do_not_share_random_numbers():
    model = make_model(seed=0)

    assert not np.allclose(model.intent_head.W[:, :4], model.entity_head.W[:, :4])
    assert not np.allclose(model.intent_head.W, model.block.attention.Wq)


def test_heads_on_their_own_are_deterministic():
    assert np.array_equal(IntentHead(4, seed=7).W, IntentHead(4, seed=7).W)
    assert np.array_equal(EntityHead(4, seed=7).W, EntityHead(4, seed=7).W)
    assert not np.array_equal(IntentHead(4, seed=7).W, IntentHead(4, seed=8).W)


# -------------------------
# Full pipeline
# -------------------------

def test_full_pipeline_phase_1_to_6():
    model = make_model()
    result = model.predict(QUERY)

    assert result["tokens"] == tokenize(QUERY)
    assert result["token_ids"] == model.vocab.encode(result["tokens"])
    assert result["X"].shape == (9, 4)
    assert result["transformer_output"].shape == (9, 4)
    assert np.allclose(result["transformer_output"], model.block.forward(result["X"], padding_mask(result["token_ids"])))
    assert result["intent"] in INTENT_LABELS
    assert result["intent_probabilities"].shape == (4,)
    assert result["entity_probabilities"].shape == (9, 11)
    assert len(result["entity_tags"]) == 9
    assert result["entities"] == decode_entities(result["tokens"], result["entity_tags"])
    assert result["trained"] is False


def test_heads_read_the_real_transformer_output():
    model = make_model()
    result = model.predict(QUERY)
    H = result["transformer_output"]
    mask = result["mask"]

    assert np.allclose(result["intent_probabilities"], model.intent_head.steps(H, mask)["probabilities"])
    assert np.allclose(result["entity_probabilities"], model.entity_head.steps(H, mask)["probabilities"])


def test_other_sizes():
    for embedding_dim, ffn_hidden_dim in [(3, 12), (8, 32)]:
        model = make_model(embedding_dim=embedding_dim, ffn_hidden_dim=ffn_hidden_dim)
        result = model.predict(QUERY)

        assert result["transformer_output"].shape == (9, embedding_dim)
        assert model.intent_head.W.shape == (embedding_dim, 4)
        assert model.entity_head.W.shape == (embedding_dim, 11)
        assert result["entity_probabilities"].shape == (9, 11)


def test_unknown_words_and_short_queries():
    model = make_model()

    for text in ["hi", "python developer jobs in Coimbatore", "remote"]:
        result = model.predict(text)

        assert len(result["entity_tags"]) == len(tokenize(text))
        assert result["intent"] in INTENT_LABELS

    try:
        model.predict("   !!! ")
        assert False, "text with no tokens was accepted"
    except ValueError:
        pass


def test_imports_print_nothing():
    import entity_decoder
    import entity_head
    import intent_head
    import labels
    import model

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        for module in [labels, intent_head, entity_head, entity_decoder, model]:
            importlib.reload(module)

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
