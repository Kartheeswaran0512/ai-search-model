"""
Phase 8 tests: backpropagation, checked against numerical gradients.

Run:  python test_backward.py
"""

import contextlib
import importlib
import io
import os
import tempfile

import numpy as np

import backward as B
from attention import SelfAttention, padding_mask
from entity_head import EntityHead
from intent_head import IntentHead, mean_pool
from labels import NUM_ENTITY_LABELS, intent_to_id
from loss import IGNORE_INDEX, entity_loss, entity_targets_from_tags, intent_loss
from model import SearchModel
from tokenizer import PAD_ID
from transformer import FeedForward, LayerNorm, TransformerEncoderBlock
from vocabulary import Vocabulary


TRAINING_TEXTS = [
    "I need Vivo 400",
    "software developer",
    "full time software developer jobs in Madurai above 30000",
    "remote React developer",
    "developer salary 30k",
    "jobs for me",
    "part time accountant jobs in Chennai",
    "hi",
    "what can you do",
]

QUERY = "full time software developer jobs in Madurai above 30000"
QUERY_INTENT = "job_search"
QUERY_TAGS = ["B-JOB_TYPE", "I-JOB_TYPE", "B-ROLE", "I-ROLE", "O", "O", "B-LOCATION", "O", "B-SALARY"]

SEED = 0


def make_model(seed=SEED, **settings):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")
        Vocabulary.from_texts(TRAINING_TEXTS).save(path)

        return SearchModel.from_vocab_file(path, seed=seed, **settings)


def query_example(model, pad=0, tags=QUERY_TAGS):
    """Token IDs and targets for QUERY, optionally padded."""
    token_ids = model.vocab.encode_text(QUERY) + [PAD_ID] * pad
    targets = entity_targets_from_tags(list(tags) + [None] * pad)

    return token_ids, intent_to_id(QUERY_INTENT), targets


def check_all_parameters(model, token_ids, intent_target, targets, entity_weight=1.0):
    """Numerical vs analytical for every entry of every parameter. Returns {name: max error}."""
    result = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight)
    loss = lambda: B.compute_loss(model, token_ids, intent_target, targets, entity_weight)

    errors = {}

    for name, array in B.parameters(model).items():
        numerical = B.numerical_gradient(loss, array)
        analytical = result["gradients"][name]

        assert B.gradients_match(analytical, numerical), f"{name}: max diff {np.max(np.abs(analytical - numerical)):.2e}"
        errors[name] = float(np.max(np.abs(analytical - numerical)))

    return errors


def random_matrix(shape, seed):
    return np.random.default_rng(seed).normal(size=shape)


# -------------------------
# Console walkthrough
# -------------------------

def show_examples():
    model = make_model()
    token_ids, intent_target, targets = query_example(model)
    entity_weight = 1.0

    result = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight)
    cache = result["cache"]
    gradients = result["gradients"]

    print("=== Phase 8: Backpropagation ===")
    print()
    print("Model: UNTRAINED / RANDOM (seed", str(SEED) + "). Gradients say how to change the")
    print("weights; nothing is changed in this phase. Gold labels are written by hand.")
    print()
    print("Query:     ", QUERY)
    print("Token IDs: ", token_ids)
    print("Gold intent:", QUERY_INTENT, " gold tags:", QUERY_TAGS)
    print()
    print("Transformer output shape:", cache["H"].shape)
    print("Intent logits shape:     ", cache["intent"]["logits"].shape)
    print("Entity logits shape:     ", cache["entity"]["logits"].shape)
    print()
    print(f"Intent loss: {result['intent_loss']:.4f}")
    print(f"Entity loss: {result['entity_loss']:.4f}")
    print(f"Total loss:  {result['loss']:.4f}  = intent + {entity_weight} * entity")
    print()

    print("--- Softmax + cross-entropy: dL/dlogits = p - one_hot ---")
    p = cache["intent"]["probabilities"]
    print("intent p        ", "[" + ", ".join(f"{v:7.4f}" for v in p) + "]")
    print("one_hot(target) ", "[" + ", ".join(f"{v:7.4f}" for v in np.eye(4)[intent_target]) + "]")
    print("d_intent_logits ", "[" + ", ".join(f"{v:7.4f}" for v in result["d_intent_logits"]) + "]",
          " (sums to", f"{result['d_intent_logits'].sum():.1e})")
    print("d_entity_logits shape", result["d_entity_logits"].shape, "(each counted row divided by",
          result["entity_count"], "tokens)")
    print()

    print("--- Shared Transformer: dH = dH_intent + dH_entity ---")
    flow = result["flow"]
    print("dH_intent row 0:", "[" + ", ".join(f"{v:8.5f}" for v in flow["dH_intent"][0]) + "]", "(same for every real row: dPooled / N)")
    print("dH_entity row 0:", "[" + ", ".join(f"{v:8.5f}" for v in flow["dH_entity"][0]) + "]")
    print("dH        row 0:", "[" + ", ".join(f"{v:8.5f}" for v in flow["dH"][0]) + "]")
    print()

    print("--- Gradient shapes (parameter == gradient) ---")
    for name, array in B.parameters(model).items():
        print(f"  d{name:<18} {str(gradients[name].shape):<9} parameter {str(array.shape):<9}"
              f" {'OK' if gradients[name].shape == array.shape else 'MISMATCH'}")
    print()

    used = sorted(set(token_ids))
    nonzero = [row for row in range(model.embedding.vocab_size) if np.any(gradients["embedding.matrix"][row] != 0)]
    print("--- Embedding gradient ---")
    print("rows used by the query:     ", used)
    print("rows with a non-zero grad:  ", nonzero)
    print("<PAD> row gradient:         ", gradients["embedding.matrix"][PAD_ID].tolist())
    print()

    print("--- Gradient check (finite differences, eps = 1e-5) ---")
    loss = lambda: B.compute_loss(model, token_ids, intent_target, targets, entity_weight)
    for name, index in [("attention.Wq", (1, 2)), ("ffn.W1", (0, 3)), ("norm_1.gamma", (2,)),
                        ("entity.W", (3, 7)), ("embedding.matrix", (token_ids[3], 1))]:
        array = B.parameters(model)[name]
        numerical = B.numerical_gradient(loss, array, [index])[index]
        analytical = gradients[name][index]
        error = B.relative_error(analytical, numerical)
        print(f"{name}{list(index)}:")
        print(f"  analytical     = {analytical: .10f}")
        print(f"  numerical      = {numerical: .10f}")
        print(f"  relative error = {error:.2e}")
        print(f"  {'PASS' if B.gradients_match(analytical, numerical) else 'FAIL'}")
    print()

    print("--- Every entry of every parameter ---")
    errors = check_all_parameters(model, token_ids, intent_target, targets, entity_weight)
    total_entries = sum(array.size for array in B.parameters(model).values())
    print(f"{total_entries} entries checked, largest |analytical - numerical| = {max(errors.values()):.2e}  PASS")
    print()

    print("--- PAD ---")
    padded_ids, _, padded_targets = query_example(model, pad=4)
    padded = B.loss_and_gradients(model, padded_ids, intent_target, padded_targets, entity_weight)
    same = all(np.allclose(padded["gradients"][n], gradients[n]) for n in B.PARAMETER_NAMES)
    print("Token IDs:", padded_ids)
    print("dH at <PAD> rows all zero:     ", bool(np.all(padded["flow"]["dH"][9:] == 0)))
    print("dX at <PAD> rows all zero:     ", bool(np.all(padded["flow"]["dX"][9:] == 0)))
    print("every gradient same as unpadded:", same)
    print()


# -------------------------
# 1. Softmax + cross-entropy
# -------------------------

def test_intent_logits_gradient_is_p_minus_one_hot():
    logits = np.array([0.3, -1.2, 2.0, 0.5])

    for target in range(4):
        probabilities = intent_loss(logits, target)["probabilities"]
        analytical = B.intent_logits_gradient(probabilities, target)

        expected = probabilities.copy()
        expected[target] -= 1.0
        assert np.allclose(analytical, expected)
        assert abs(analytical.sum()) < 1e-12

        work = logits.copy()
        numerical = B.numerical_gradient(lambda: intent_loss(work, target)["loss"], work)
        assert B.gradients_match(analytical, numerical)


def test_entity_logits_gradient_matches_numerical():
    logits = random_matrix((6, NUM_ENTITY_LABELS), 1)
    targets = np.array([1, 2, 0, IGNORE_INDEX, 9, 0])
    mask = np.array([True, True, True, True, True, False])

    result = entity_loss(logits, targets, mask)
    analytical = B.entity_logits_gradient(result["probabilities"], targets, result["counted"])
    numerical = B.numerical_gradient(lambda: entity_loss(logits, targets, mask)["loss"], logits)

    assert B.gradients_match(analytical, numerical)
    assert np.all(analytical[3] == 0) and np.all(analytical[5] == 0)
    assert np.allclose(analytical[result["counted"]].sum(axis=1), 0.0)


def test_entity_logits_gradient_divides_by_count():
    probabilities = np.full((4, NUM_ENTITY_LABELS), 1.0 / NUM_ENTITY_LABELS)
    targets = np.array([0, 0, IGNORE_INDEX, IGNORE_INDEX])
    counted = targets != IGNORE_INDEX

    gradient = B.entity_logits_gradient(probabilities, targets, counted)

    assert np.isclose(gradient[0, 0], (1.0 / NUM_ENTITY_LABELS - 1.0) / 2)
    assert np.isclose(gradient[0, 1], (1.0 / NUM_ENTITY_LABELS) / 2)


def test_entity_logits_gradient_with_nothing_counted_is_zero():
    gradient = B.entity_logits_gradient(np.full((3, NUM_ENTITY_LABELS), 0.1), [IGNORE_INDEX] * 3, [False] * 3)

    assert gradient.shape == (3, NUM_ENTITY_LABELS)
    assert np.all(gradient == 0.0)


# -------------------------
# 2-4. Heads and mean pooling
# -------------------------

def test_intent_head_gradients():
    head = IntentHead(4, seed=3)
    head.b = random_matrix(4, 4)
    H = random_matrix((6, 4), 5)
    mask = np.array([True, True, True, True, False, False])
    target = 2

    def loss():
        return intent_loss(head.steps(H, mask)["logits"], target)["loss"]

    steps = head.steps(H, mask)
    d_logits = B.intent_logits_gradient(steps["probabilities"], target)
    grads = B.intent_head_backward(head.W, steps["pooled"], d_logits, mask)

    assert B.gradients_match(grads["W"], B.numerical_gradient(loss, head.W))
    assert B.gradients_match(grads["b"], B.numerical_gradient(loss, head.b))
    assert B.gradients_match(grads["H"], B.numerical_gradient(loss, H))


def test_entity_head_gradients():
    head = EntityHead(4, seed=6)
    head.b = random_matrix(NUM_ENTITY_LABELS, 7)
    H = random_matrix((5, 4), 8)
    targets = np.array([1, 2, 0, IGNORE_INDEX, IGNORE_INDEX])

    def loss():
        return entity_loss(head.steps(H)["logits"], targets)["loss"]

    result = entity_loss(head.steps(H)["logits"], targets)
    d_logits = B.entity_logits_gradient(result["probabilities"], targets, result["counted"])
    grads = B.entity_head_backward(head.W, H, d_logits)

    assert B.gradients_match(grads["W"], B.numerical_gradient(loss, head.W))
    assert B.gradients_match(grads["b"], B.numerical_gradient(loss, head.b))
    assert B.gradients_match(grads["H"], B.numerical_gradient(loss, H))
    assert np.all(grads["H"][3:] == 0.0)


def test_mean_pool_backward():
    d_pooled = np.array([1.0, -2.0, 3.0])
    mask = np.array([True, False, True, True, False])

    d_rows = B.mean_pool_backward(d_pooled, mask)

    assert d_rows.shape == (5, 3)
    for row in [0, 2, 3]:
        assert np.allclose(d_rows[row], d_pooled / 3)
    assert np.all(d_rows[[1, 4]] == 0.0)

    H = random_matrix((5, 3), 9)
    G = d_pooled
    numerical = B.numerical_gradient(lambda: float(G @ mean_pool(H, mask)), H)
    assert B.gradients_match(d_rows, numerical)

    try:
        B.mean_pool_backward(d_pooled, [False] * 5)
        assert False, "an all-masked pool was accepted"
    except ValueError:
        pass


# -------------------------
# 5. PAD masking
# -------------------------

def test_pad_rows_get_zero_gradient_everywhere():
    model = make_model()
    token_ids, intent_target, targets = query_example(model, pad=5)

    flow = B.loss_and_gradients(model, token_ids, intent_target, targets)["flow"]

    for key in ["dH_intent", "dH_entity", "dH", "d_residual_2", "d_norm_1", "d_residual_1", "dX"]:
        assert np.all(flow[key][9:] == 0.0), f"{key} has gradient at <PAD> rows"
        assert np.any(flow[key][:9] != 0.0), f"{key} has no gradient at real rows"


def test_padding_does_not_change_any_gradient():
    model = make_model()
    plain = B.loss_and_gradients(model, *query_example(model))

    for pad in [1, 4, 12]:
        padded = B.loss_and_gradients(model, *query_example(model, pad=pad))

        assert np.isclose(padded["loss"], plain["loss"])

        for name in B.PARAMETER_NAMES:
            assert np.allclose(padded["gradients"][name], plain["gradients"][name]), name


def test_pad_embedding_row_gets_no_gradient():
    model = make_model()
    token_ids, intent_target, targets = query_example(model, pad=3)

    analytical = B.loss_and_gradients(model, token_ids, intent_target, targets)["gradients"]["embedding.matrix"]
    loss = lambda: B.compute_loss(model, token_ids, intent_target, targets)
    numerical = B.numerical_gradient(loss, model.embedding.matrix, [(PAD_ID, j) for j in range(4)])

    assert np.all(analytical[PAD_ID] == 0.0)
    assert np.allclose(numerical[PAD_ID], 0.0, atol=1e-9)
    assert np.all(model.embedding.matrix[PAD_ID] == 0.0)


def test_attention_masked_keys_get_zero_gradient():
    attention = SelfAttention(4, 4, seed=1)
    X = random_matrix((5, 4), 2)
    mask = np.array([True, True, True, False, False])
    steps = attention.steps(X, mask)

    G = random_matrix((5, 4), 3)
    G[3:] = 0.0

    grads = B.attention_backward(X, attention.Wq, attention.Wk, attention.Wv, steps, G, mask)

    assert np.all(grads["scores"][:, 3:] == 0.0)
    assert np.all(grads["K"][3:] == 0.0)
    assert np.all(grads["V"][3:] == 0.0)
    assert np.all(grads["X"][3:] == 0.0)


# -------------------------
# 6. LayerNorm
# -------------------------

def test_layernorm_gradients():
    norm = LayerNorm(4)
    norm.gamma = random_matrix(4, 10)
    norm.beta = random_matrix(4, 11)
    X = random_matrix((5, 4), 12) * 3.0 + 1.0
    G = random_matrix((5, 4), 13)

    loss = lambda: float(np.sum(G * norm.forward(X)))
    grads = B.layernorm_backward(X, norm.gamma, norm.epsilon, G)

    assert B.gradients_match(grads["X"], B.numerical_gradient(loss, X))
    assert B.gradients_match(grads["gamma"], B.numerical_gradient(loss, norm.gamma))
    assert B.gradients_match(grads["beta"], B.numerical_gradient(loss, norm.beta))
    assert grads["X"].shape == X.shape
    assert grads["gamma"].shape == norm.gamma.shape == grads["beta"].shape


def test_layernorm_gradient_rows_sum_to_zero():
    # Adding the same number to a whole row does not change its LayerNorm output
    X = random_matrix((4, 6), 14)
    grads = B.layernorm_backward(X, np.ones(6), 1e-5, random_matrix((4, 6), 15))

    assert np.allclose(grads["X"].sum(axis=1), 0.0, atol=1e-10)


def test_layernorm_backward_on_constant_rows_is_finite():
    X = np.full((3, 4), 2.5)
    grads = B.layernorm_backward(X, np.ones(4), 1e-5, random_matrix((3, 4), 16))

    assert np.all(np.isfinite(grads["X"]))
    assert np.allclose(grads["gamma"], 0.0)


def test_layernorm_backward_uses_the_forward_epsilon():
    X = np.array([[1.0, 1.0 + 1e-3, 1.0 - 1e-3, 1.0]])
    G = random_matrix((1, 4), 17)

    for epsilon in [1e-5, 1e-3]:
        norm = LayerNorm(4, epsilon=epsilon)
        numerical = B.numerical_gradient(lambda: float(np.sum(G * norm.forward(X))), X, epsilon=1e-7)
        analytical = B.layernorm_backward(X, norm.gamma, epsilon, G)["X"]

        assert B.gradients_match(analytical, numerical, rtol=1e-4)

    block = TransformerEncoderBlock(4, seed=0)
    assert block.norm_1.epsilon == block.norm_2.epsilon == 1e-5


# -------------------------
# 7. FFN
# -------------------------

def test_ffn_gradients():
    ffn = FeedForward(4, 8, seed=18)
    ffn.b1 = random_matrix(8, 19) * 0.5
    ffn.b2 = random_matrix(4, 20)
    X = random_matrix((5, 4), 21)
    G = random_matrix((5, 4), 22)

    loss = lambda: float(np.sum(G * ffn.forward(X)))
    grads = B.ffn_backward(X, ffn.W1, ffn.b1, ffn.W2, G)

    for name, array in [("X", X), ("W1", ffn.W1), ("b1", ffn.b1), ("W2", ffn.W2), ("b2", ffn.b2)]:
        assert grads[name].shape == array.shape
        assert B.gradients_match(grads[name], B.numerical_gradient(loss, array)), name


def test_relu_blocks_gradient():
    ffn = FeedForward(4, 8, seed=23)
    X = random_matrix((3, 4), 24)
    G = random_matrix((3, 4), 25)

    # Every pre-activation below 0: nothing gets through ReLU
    ffn.b1 = np.full(8, -100.0)
    grads = B.ffn_backward(X, ffn.W1, ffn.b1, ffn.W2, G)

    assert np.all(grads["X"] == 0.0)
    assert np.all(grads["W1"] == 0.0)
    assert np.all(grads["b1"] == 0.0)
    assert np.all(grads["W2"] == 0.0)
    assert np.allclose(grads["b2"], G.sum(axis=0))

    # Pre-activation exactly 0 also blocks (the rule is "<= 0")
    ffn.W1 = np.zeros((4, 8))
    ffn.b1 = np.zeros(8)
    assert np.all(B.ffn_backward(X, ffn.W1, ffn.b1, ffn.W2, G)["b1"] == 0.0)


def test_relu_blocks_only_the_negative_units():
    ffn = FeedForward(4, 8, seed=26)
    X = random_matrix((1, 4), 27)
    G = random_matrix((1, 4), 28)

    before = X @ ffn.W1 + ffn.b1
    grads = B.ffn_backward(X, ffn.W1, ffn.b1, ffn.W2, G)

    blocked = before[0] <= 0
    assert blocked.any() and (~blocked).any()
    assert np.all(grads["b1"][blocked] == 0.0)
    assert np.all(grads["b1"][~blocked] != 0.0)


# -------------------------
# 8. Self-attention
# -------------------------

def test_attention_gradients():
    attention = SelfAttention(4, 3, seed=29)
    X = random_matrix((5, 4), 30)
    mask = np.array([True, True, True, True, False])
    G = random_matrix((5, 3), 31)

    loss = lambda: float(np.sum(G * attention.forward(X, mask)[0]))
    grads = B.attention_backward(X, attention.Wq, attention.Wk, attention.Wv, attention.steps(X, mask), G, mask)

    for name, array in [("X", X), ("Wq", attention.Wq), ("Wk", attention.Wk), ("Wv", attention.Wv)]:
        assert grads[name].shape == array.shape
        assert B.gradients_match(grads[name], B.numerical_gradient(loss, array)), name


def test_attention_gradients_without_mask():
    attention = SelfAttention(3, 3, seed=32)
    X = random_matrix((4, 3), 33)
    G = random_matrix((4, 3), 34)

    loss = lambda: float(np.sum(G * attention.forward(X)[0]))
    grads = B.attention_backward(X, attention.Wq, attention.Wk, attention.Wv, attention.steps(X), G)

    assert B.gradients_match(grads["X"], B.numerical_gradient(loss, X))
    assert B.gradients_match(grads["Wq"], B.numerical_gradient(loss, attention.Wq))


def test_softmax_backward_rows():
    weights = np.array([[0.2, 0.3, 0.5, 0.0]])
    d_weights = np.array([[1.0, -1.0, 0.5, 9.0]])

    d_scores = B.softmax_backward(weights, d_weights)

    assert np.isclose(d_scores.sum(), 0.0)
    assert d_scores[0, 3] == 0.0


# -------------------------
# 9. Embeddings
# -------------------------

def test_embedding_backward_adds_repeated_tokens():
    d_vectors = np.array([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0], [5.0, 5.0]])
    d_matrix = B.embedding_backward(6, [3, 4, 3, PAD_ID], d_vectors)

    assert d_matrix.shape == (6, 2)
    assert np.allclose(d_matrix[3], [101.0, 202.0])
    assert np.allclose(d_matrix[4], [10.0, 20.0])
    assert np.all(d_matrix[PAD_ID] == 0.0)
    assert np.all(d_matrix[[1, 2, 5]] == 0.0)


def test_embedding_gradients_through_the_model():
    model = make_model()
    token_ids = model.vocab.encode_text("developer jobs developer in madurai") + [PAD_ID, PAD_ID]
    targets = entity_targets_from_tags(["B-ROLE", "O", "B-ROLE", "O", "B-LOCATION", None, None])

    analytical = B.loss_and_gradients(model, token_ids, 0, targets)["gradients"]["embedding.matrix"]
    numerical = B.numerical_gradient(lambda: B.compute_loss(model, token_ids, 0, targets), model.embedding.matrix)

    assert B.gradients_match(analytical, numerical)

    used = set(token_ids) - {PAD_ID}
    for row in range(model.embedding.vocab_size):
        if row in used:
            assert np.any(analytical[row] != 0.0), f"row {row} is used but got no gradient"
        else:
            assert np.all(analytical[row] == 0.0), f"row {row} is not used but got a gradient"


# -------------------------
# 10. Residual connections
# -------------------------

def test_residual_passes_gradient_straight_through():
    # With Wv = 0 attention outputs 0 and has no gradient path, so the
    # residual alone carries it: dX == d(residual_1)
    block = TransformerEncoderBlock(4, seed=35)
    block.attention.Wv = np.zeros((4, 4))
    X = random_matrix((4, 4), 36)
    G = random_matrix((4, 4), 37)

    steps = block.steps(X)
    grads = B.block_backward(block, steps, G)

    assert np.allclose(grads["X"], grads["d_residual_1"])

    numerical = B.numerical_gradient(lambda: float(np.sum(G * block.forward(X))), X)
    assert B.gradients_match(grads["X"], numerical)


def test_residual_gradients_are_added():
    block = TransformerEncoderBlock(4, seed=38)
    X = random_matrix((5, 4), 39)
    mask = np.array([True, True, True, True, False])
    G = random_matrix((5, 4), 40)
    G[4] = 0.0

    steps = block.steps(X, mask)
    grads = B.block_backward(block, steps, G, mask)

    attention = B.attention_backward(X, block.attention.Wq, block.attention.Wk, block.attention.Wv,
                                     steps["attention"], grads["d_residual_1"], mask)
    assert np.allclose(grads["X"], grads["d_residual_1"] + attention["X"])

    ffn = B.ffn_backward(steps["norm_1"], block.feed_forward.W1, block.feed_forward.b1,
                         block.feed_forward.W2, grads["d_residual_2"])
    assert np.allclose(grads["d_norm_1"], grads["d_residual_2"] + ffn["X"])


def test_block_gradients():
    block = TransformerEncoderBlock(3, ffn_hidden_dim=5, seed=41)
    block.norm_1.gamma = random_matrix(3, 42)
    block.norm_2.beta = random_matrix(3, 43)
    X = random_matrix((4, 3), 44)
    mask = np.array([True, True, True, False])
    G = random_matrix((4, 3), 45)

    loss = lambda: float(np.sum(G * block.forward(X, mask)))
    grads = B.block_backward(block, block.steps(X, mask), G, mask)

    arrays = {
        "X": X,
        "attention.Wq": block.attention.Wq, "attention.Wk": block.attention.Wk, "attention.Wv": block.attention.Wv,
        "norm_1.gamma": block.norm_1.gamma, "norm_1.beta": block.norm_1.beta,
        "ffn.W1": block.feed_forward.W1, "ffn.b1": block.feed_forward.b1,
        "ffn.W2": block.feed_forward.W2, "ffn.b2": block.feed_forward.b2,
        "norm_2.gamma": block.norm_2.gamma, "norm_2.beta": block.norm_2.beta,
    }

    for name, array in arrays.items():
        assert grads[name].shape == array.shape
        assert B.gradients_match(grads[name], B.numerical_gradient(loss, array)), name


# -------------------------
# 11. Intent + entity combined
# -------------------------

def test_shared_gradients_add_up():
    model = make_model()
    token_ids, intent_target, targets = query_example(model, pad=2)
    result = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight=0.6)
    cache = result["cache"]

    zero_intent = np.zeros(4)
    zero_entity = np.zeros_like(result["d_entity_logits"])

    only_intent, flow_intent = B.backward(model, cache, result["d_intent_logits"], zero_entity)
    only_entity, flow_entity = B.backward(model, cache, zero_intent, result["d_entity_logits"])

    assert np.allclose(result["flow"]["dH"], flow_intent["dH"] + flow_entity["dH"])
    assert np.allclose(result["flow"]["dH"], result["flow"]["dH_intent"] + result["flow"]["dH_entity"])

    for name in B.PARAMETER_NAMES:
        assert np.allclose(result["gradients"][name], only_intent[name] + only_entity[name]), name


def test_entity_weight_scales_only_the_entity_part():
    model = make_model()
    token_ids, intent_target, targets = query_example(model)

    one = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight=1.0)
    half = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight=0.5)
    none = B.loss_and_gradients(model, token_ids, intent_target, targets, entity_weight=0.0)

    assert np.isclose(half["loss"], one["intent_loss"] + 0.5 * one["entity_loss"])
    assert np.allclose(half["d_entity_logits"], 0.5 * one["d_entity_logits"])
    assert np.allclose(half["gradients"]["entity.W"], 0.5 * one["gradients"]["entity.W"])
    assert np.allclose(half["gradients"]["intent.W"], one["gradients"]["intent.W"])
    assert np.allclose(half["flow"]["dH_entity"], 0.5 * one["flow"]["dH_entity"])

    assert np.all(none["gradients"]["entity.W"] == 0.0)
    assert np.all(none["gradients"]["entity.b"] == 0.0)
    assert np.allclose(none["flow"]["dH"], none["flow"]["dH_intent"])


def test_weighted_total_loss_gradient_is_correct():
    model = make_model(embedding_dim=3, ffn_hidden_dim=6)
    token_ids, intent_target, targets = query_example(model, pad=2)

    check_all_parameters(model, token_ids, intent_target, targets, entity_weight=0.35)


# -------------------------
# 12-13. Shapes and full numerical check
# -------------------------

def test_every_gradient_has_its_parameter_shape():
    for settings in [{}, {"embedding_dim": 3, "ffn_hidden_dim": 7}, {"embedding_dim": 8}]:
        model = make_model(**settings)
        token_ids, intent_target, targets = query_example(model, pad=2)
        gradients = B.loss_and_gradients(model, token_ids, intent_target, targets)["gradients"]
        params = B.parameters(model)

        assert list(gradients) == B.PARAMETER_NAMES == list(params)

        for name in B.PARAMETER_NAMES:
            assert gradients[name].shape == params[name].shape, name


def test_full_model_numerical_check():
    model = make_model()
    token_ids, intent_target, targets = query_example(model, pad=2)

    errors = check_all_parameters(model, token_ids, intent_target, targets)

    assert set(errors) == set(B.PARAMETER_NAMES)
    assert max(errors.values()) < 1e-7


def test_full_model_numerical_check_other_seed_and_query():
    model = make_model(seed=7, embedding_dim=3, ffn_hidden_dim=5)
    token_ids = model.vocab.encode_text("remote react developer jobs in chennai")
    targets = entity_targets_from_tags(["B-WORK_MODE", "B-ROLE", "I-ROLE", "O", "O", "B-LOCATION"])

    check_all_parameters(model, token_ids, intent_to_id("job_search"), targets)


# -------------------------
# 14-15. Deterministic, no mutation
# -------------------------

def test_gradients_are_deterministic():
    runs = []

    for _ in range(2):
        model = make_model(seed=SEED)
        runs.append(B.loss_and_gradients(model, *query_example(model, pad=2)))

    assert runs[0]["loss"] == runs[1]["loss"]

    for name in B.PARAMETER_NAMES:
        assert np.array_equal(runs[0]["gradients"][name], runs[1]["gradients"][name])


def test_nothing_is_mutated():
    model = make_model()
    token_ids, intent_target, targets = query_example(model, pad=2)
    before = {name: array.copy() for name, array in B.parameters(model).items()}
    ids_before, targets_before = list(token_ids), targets.copy()

    B.loss_and_gradients(model, token_ids, intent_target, targets)
    check_all_parameters(model, token_ids, intent_target, targets)

    for name, array in B.parameters(model).items():
        assert np.array_equal(array, before[name]), f"{name} was changed"

    assert token_ids == ids_before
    assert np.array_equal(targets, targets_before)


def test_numerical_gradient_restores_after_an_error():
    array = np.array([1.0, 2.0])
    calls = []

    def failing_loss():
        calls.append(1)
        raise RuntimeError("boom")

    try:
        B.numerical_gradient(failing_loss, array)
    except RuntimeError:
        pass

    assert np.array_equal(array, [1.0, 2.0])


def test_forward_matches_predict():
    model = make_model()
    token_ids = model.vocab.encode_text(QUERY)

    cache = B.forward(model, token_ids)
    result = model.predict(QUERY)

    assert np.array_equal(cache["X"], result["X"])
    assert np.array_equal(cache["H"], result["transformer_output"])
    assert np.array_equal(cache["intent"]["logits"], result["intent_steps"]["logits"])
    assert np.array_equal(cache["entity"]["logits"], result["entity_steps"]["logits"])


# -------------------------
# 16. Edge cases
# -------------------------

def test_single_token():
    model = make_model()
    token_ids = model.vocab.encode_text("hi")
    targets = entity_targets_from_tags(["O"])

    check_all_parameters(model, token_ids, intent_to_id("greeting"), targets)


def test_no_entity_tokens_counted_leaves_only_the_intent_gradient():
    model = make_model()
    token_ids = model.vocab.encode_text("jobs for me")
    targets = np.array([IGNORE_INDEX] * 3)

    result = B.loss_and_gradients(model, token_ids, 0, targets)

    assert result["entity_loss"] == 0.0
    assert result["entity_count"] == 0
    assert np.all(result["gradients"]["entity.W"] == 0.0)
    assert np.all(result["gradients"]["entity.b"] == 0.0)
    assert np.any(result["gradients"]["intent.W"] != 0.0)
    assert np.any(result["gradients"]["attention.Wq"] != 0.0)

    check_all_parameters(model, token_ids, 0, targets)


def test_empty_and_all_pad_inputs_are_rejected():
    model = make_model()

    for token_ids in [[], [PAD_ID, PAD_ID]]:
        try:
            B.loss_and_gradients(model, token_ids, 0, np.array([IGNORE_INDEX] * len(token_ids), dtype=int))
            assert False, f"{token_ids} was accepted"
        except ValueError:
            pass


def test_perfect_logits_give_near_zero_logit_gradients():
    logits = np.array([30.0, 0.0, 0.0, 0.0])
    gradient = B.intent_logits_gradient(intent_loss(logits, 0)["probabilities"], 0)

    assert np.all(np.abs(gradient) < 1e-12)


def test_relative_error_helper():
    assert B.relative_error(1.0, 1.0) == 0.0
    assert B.relative_error(0.0, 0.0) == 0.0
    assert np.isclose(B.relative_error(1.0, 3.0), 0.5)
    assert B.gradients_match(np.array([1e-12]), np.array([0.0]))
    assert not B.gradients_match(np.array([1.0]), np.array([1.1]))


def test_import_prints_nothing():
    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(B)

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
