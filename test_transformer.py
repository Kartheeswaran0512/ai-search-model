"""
Transformer encoder block tests and a step-by-step console walkthrough.

Run:  python test_transformer.py
"""

import contextlib
import importlib
import io
import os
import tempfile

import numpy as np

import attention as attention_module
import transformer as transformer_module
from attention import SelfAttention, attention_input, padding_mask
from embeddings import PositionalEncoding, TokenEmbedding
from tokenizer import PAD_ID, tokenize
from transformer import FeedForward, LayerNorm, TransformerEncoderBlock, relu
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
]

SHORT_QUERY = "software developer jobs"
LONG_QUERY = "full time software developer jobs in Madurai above 30000"

EMBEDDING_DIM = 4
FFN_HIDDEN_DIM = 16
MAX_LENGTH = 32

EMBEDDING_SEED = 42
BLOCK_SEED = 0


class Pipeline:
    """Phases 1-4 plus one encoder block, built from a saved vocabulary."""

    def __init__(self, folder, embedding_dim=EMBEDDING_DIM, ffn_hidden_dim=FFN_HIDDEN_DIM,
                 block_seed=BLOCK_SEED, texts=TRAINING_TEXTS):
        path = os.path.join(folder, "vocab.json")

        if not os.path.exists(path):
            Vocabulary.from_texts(texts).save(path)

        self.vocab = Vocabulary.load(path)
        self.embedding = TokenEmbedding(self.vocab, embedding_dim, seed=EMBEDDING_SEED)
        self.positions = PositionalEncoding(MAX_LENGTH, embedding_dim)
        self.block = TransformerEncoderBlock(embedding_dim, ffn_hidden_dim=ffn_hidden_dim, seed=block_seed)

    def ids(self, text):
        return self.vocab.encode_text(text)

    def X(self, token_ids):
        return attention_input(self.embedding, self.positions, token_ids)

    def run(self, text=None, token_ids=None):
        if token_ids is None:
            token_ids = self.ids(text)

        return self.block.steps(self.X(token_ids), padding_mask(token_ids))


def make_pipeline(**settings):
    """Save and load the vocabulary in a temporary folder that is removed afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        return Pipeline(folder, **settings)


# -------------------------
# Printing helpers
# -------------------------

def row_text(row):
    return "[" + ", ".join(f"{value:7.4f}" for value in row) + "]"


def print_rows(labels, matrix, indent="  "):
    for label, row in zip(labels, matrix):
        print(f"{indent}{label:<10} {row_text(row)}")


def show_examples():
    pipe = make_pipeline()
    block = pipe.block

    tokens = tokenize(SHORT_QUERY)
    token_ids = pipe.ids(SHORT_QUERY)
    steps = pipe.run(SHORT_QUERY)

    print("=== Phase 5: Transformer Encoder Block ===")
    print()
    print("Settings: embedding_dim =", block.embedding_dim, "| attention_dim =", block.attention_dim,
          "| ffn_hidden_dim =", block.ffn_hidden_dim, "| vocabulary size =", len(pipe.vocab))
    print("All weights are RANDOM (block seed", str(BLOCK_SEED) + "). This block is NOT trained:")
    print("it does not understand job queries and extracts nothing yet.")
    print()
    print("Input:    ", SHORT_QUERY)
    print("Tokens:   ", tokens)
    print("Token IDs:", token_ids)
    print()

    print("Token embeddings            shape", pipe.embedding.lookup(token_ids).shape)
    print("+ positional encoding       shape", pipe.positions.for_length(len(token_ids)).shape)
    print("= X                         shape", steps["X"].shape)
    print_rows(tokens, steps["X"])
    print()

    print("--- Self Attention (Phase 4 SelfAttention) ---")
    a = steps["attention"]
    print("Q, K, V shapes:        ", a["Q"].shape, a["K"].shape, a["V"].shape)
    print("Attention weights shape:", a["weights"].shape)
    print_rows(tokens, a["weights"])
    print("Attention output shape: ", steps["attention_output"].shape)
    print_rows(tokens, steps["attention_output"])
    print()

    print("--- Residual 1: X + Attention(X) ---")
    print("shape:", steps["residual_1"].shape)
    d = tokens.index("developer")
    print(f"  developer:  X {row_text(steps['X'][d])}")
    print(f"            + A {row_text(steps['attention_output'][d])}")
    print(f"            = {row_text(steps['residual_1'][d])}")
    print()

    print("--- LayerNorm 1 (each row on its own) ---")
    print("shape:", steps["norm_1"].shape)
    row = steps["residual_1"][d]
    mean = row.mean()
    variance = ((row - mean) ** 2).mean()
    print(f"  developer row:     {row_text(row)}")
    print(f"  mean     = {mean:.4f}")
    print(f"  variance = {variance:.4f}")
    print(f"  (row - {mean:.4f}) / sqrt({variance:.4f} + 1e-5) = {row_text(steps['norm_1'][d])}")
    print("  every row after LayerNorm 1:")
    for label, norm_row in zip(tokens, steps["norm_1"]):
        print(f"    {label:<10} {row_text(norm_row)}   mean {norm_row.mean():7.4f}   variance {norm_row.var():.4f}")
    print()

    print("--- Feed Forward ---")
    print("W1", block.feed_forward.W1.shape, " b1", block.feed_forward.b1.shape,
          " W2", block.feed_forward.W2.shape, " b2", block.feed_forward.b2.shape)
    ffn = block.feed_forward.steps(steps["norm_1"])
    print("Hidden shape:    ", steps["ffn_hidden"].shape, "  (4 features widened to 16)")
    print("  developer before ReLU (first 8 of 16):", row_text(ffn["before_relu"][d][:8]))
    print("  developer after  ReLU (first 8 of 16):", row_text(ffn["hidden"][d][:8]))
    print("  hidden features set to 0 by ReLU:", int(np.sum(steps["ffn_hidden"] == 0)), "of", steps["ffn_hidden"].size)
    print("FFN output shape:", steps["ffn_output"].shape, "  (narrowed back to 4)")
    print_rows(tokens, steps["ffn_output"])
    print()

    print("--- Residual 2: LayerNorm1 output + FFN output ---")
    print("shape:", steps["residual_2"].shape)
    print_rows(tokens, steps["residual_2"])
    print()

    print("--- LayerNorm 2 ---")
    print("shape:", steps["output"].shape)
    print()

    print("=== Final Transformer Output ===")
    print("Input shape: ", steps["X"].shape)
    print("Output shape:", steps["output"].shape)
    print_rows(tokens, steps["output"])
    print()

    # ---- padding ----
    padded_ids = pipe.ids(SHORT_QUERY) + [PAD_ID, PAD_ID]
    padded = pipe.run(token_ids=padded_ids)
    print("--- Padding ---")
    print("Token IDs:", padded_ids, " mask:", padding_mask(padded_ids).tolist())
    print("Weight on <PAD> columns:", padded["attention"]["weights"][:, 3:].max())
    print("Real-token output same as without padding:", np.allclose(padded["output"][:3], steps["output"]))
    print()

    # ---- long query ----
    long_steps = pipe.run(LONG_QUERY)
    print("--- Real query:", LONG_QUERY, "---")
    print("Token IDs:        ", pipe.ids(LONG_QUERY))
    for name, key in [
        ("Input X", "X"),
        ("Attention output", "attention_output"),
        ("After residual 1", "residual_1"),
        ("After LayerNorm 1", "norm_1"),
        ("FFN hidden", "ffn_hidden"),
        ("FFN output", "ffn_output"),
        ("After residual 2", "residual_2"),
        ("Final output", "output"),
    ]:
        print(f"{name + ':':<19}{long_steps[key].shape}")
    print()


# -------------------------
# Residual connection
# -------------------------

def test_residual_shape():
    steps = make_pipeline().run(LONG_QUERY)

    assert steps["residual_1"].shape == steps["X"].shape == steps["attention_output"].shape == (9, 4)
    assert steps["residual_2"].shape == (9, 4)


def test_residual_is_exact_sum():
    steps = make_pipeline().run(LONG_QUERY)

    assert np.array_equal(steps["residual_1"], steps["X"] + steps["attention_output"])
    assert np.array_equal(steps["residual_2"], steps["norm_1"] + steps["ffn_output"])


def test_input_is_not_modified():
    pipe = make_pipeline()
    token_ids = pipe.ids(LONG_QUERY)
    X = pipe.X(token_ids)
    before = X.copy()
    mask = padding_mask(token_ids)
    mask_before = mask.copy()

    pipe.block.forward(X, mask)

    assert np.array_equal(X, before)
    assert np.array_equal(mask, mask_before)


# -------------------------
# LayerNorm
# -------------------------

def test_layernorm_shape():
    for dim in [1, 3, 4, 8]:
        X = np.random.default_rng(0).normal(size=(5, dim))
        assert LayerNorm(dim).forward(X).shape == (5, dim)


def test_layernorm_rows_have_mean_zero_and_variance_one():
    X = np.random.default_rng(0).normal(3.0, 10.0, size=(6, 8))
    normalized = LayerNorm(8).normalize(X)

    assert np.allclose(normalized.mean(axis=1), 0.0, atol=1e-7)
    assert np.allclose(normalized.var(axis=1), 1.0, atol=1e-4)


def test_layernorm_works_per_row():
    first = np.array([[1.0, 2.0, 3.0, 4.0]])
    both = np.array([[1.0, 2.0, 3.0, 4.0], [100.0, -50.0, 7.0, 0.0]])
    norm = LayerNorm(4)

    # A row's result does not depend on the other rows
    assert np.allclose(norm.forward(first)[0], norm.forward(both)[0])

    # By hand: mean 2.5, variance 1.25
    expected = (np.array([1.0, 2.0, 3.0, 4.0]) - 2.5) / np.sqrt(1.25 + 1e-5)
    assert np.allclose(norm.forward(first)[0], expected)


def test_layernorm_constant_input_has_no_nan():
    norm = LayerNorm(4)

    for X in [np.full((3, 4), 7.0), np.zeros((2, 4)), np.full((1, 4), -1e6)]:
        output = norm.forward(X)

        assert np.all(np.isfinite(output))
        assert np.allclose(output, 0.0)


def test_layernorm_near_constant_input_is_stable():
    X = np.array([[5.0, 5.0 + 1e-9, 5.0 - 1e-9, 5.0]])
    output = LayerNorm(4).forward(X)

    assert np.all(np.isfinite(output))
    assert np.all(np.abs(output) < 1e-3)


def test_epsilon_prevents_division_by_zero():
    X = np.full((1, 4), 3.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = X.mean(axis=1, keepdims=True)
        without_epsilon = (X - mean) / np.sqrt(((X - mean) ** 2).mean(axis=1, keepdims=True))

    assert np.all(np.isnan(without_epsilon)), "without epsilon this is 0/0"
    assert np.all(np.isfinite(LayerNorm(4, epsilon=1e-5).forward(X)))

    for bad in [0, -1e-5]:
        try:
            LayerNorm(4, epsilon=bad)
            assert False, f"epsilon={bad} was accepted"
        except ValueError:
            pass


def test_gamma_and_beta():
    X = np.random.default_rng(0).normal(size=(3, 4))
    norm = LayerNorm(4)

    assert np.array_equal(norm.gamma, np.ones(4))
    assert np.array_equal(norm.beta, np.zeros(4))
    assert np.allclose(norm.forward(X), norm.normalize(X))

    norm.gamma = np.array([2.0, 1.0, 0.5, 3.0])
    norm.beta = np.array([1.0, 0.0, -1.0, 10.0])

    assert np.allclose(norm.forward(X), norm.normalize(X) * norm.gamma + norm.beta)
    assert np.allclose(norm.forward(X).mean(axis=0) - norm.beta, (norm.normalize(X) * norm.gamma).mean(axis=0))


def test_layernorm_rejects_wrong_width():
    try:
        LayerNorm(4).forward(np.zeros((2, 3)))
        assert False, "wrong width was accepted"
    except ValueError:
        pass


# -------------------------
# Feed forward
# -------------------------

def test_ffn_weight_shapes():
    ffn = FeedForward(4, 16, seed=0)

    assert ffn.W1.shape == (4, 16)
    assert ffn.b1.shape == (16,)
    assert ffn.W2.shape == (16, 4)
    assert ffn.b2.shape == (4,)


def test_ffn_hidden_and_output_dimensions():
    X = np.random.default_rng(0).normal(size=(9, 4))
    steps = FeedForward(4, 16, seed=0).steps(X)

    assert steps["before_relu"].shape == (9, 16)
    assert steps["hidden"].shape == (9, 16)
    assert steps["output"].shape == (9, 4)


def test_ffn_formula():
    X = np.random.default_rng(0).normal(size=(5, 4))
    ffn = FeedForward(4, 16, seed=0)
    ffn.b1 = np.random.default_rng(1).normal(size=16)
    ffn.b2 = np.random.default_rng(2).normal(size=4)

    expected = np.maximum(0.0, X @ ffn.W1 + ffn.b1) @ ffn.W2 + ffn.b2

    assert np.allclose(ffn.forward(X), expected)


def test_ffn_treats_each_token_alone():
    X = np.random.default_rng(0).normal(size=(4, 4))
    ffn = FeedForward(4, 16, seed=0)

    together = ffn.forward(X)

    for i in range(4):
        assert np.allclose(together[i], ffn.forward(X[i:i + 1])[0])


def test_relu():
    assert np.array_equal(relu(np.array([-2.0, -0.5, 0.0, 0.5, 3.0])), [0.0, 0.0, 0.0, 0.5, 3.0])

    hidden = FeedForward(4, 16, seed=0).steps(np.random.default_rng(0).normal(size=(9, 4)))
    assert np.all(hidden["hidden"] >= 0)
    assert np.any(hidden["before_relu"] < 0), "some values were expected to be cut by ReLU"
    assert np.array_equal(hidden["hidden"], np.maximum(0.0, hidden["before_relu"]))


def test_different_ffn_hidden_dimensions():
    for hidden_dim in [1, 2, 8, 16, 32]:
        steps = make_pipeline(ffn_hidden_dim=hidden_dim).run(LONG_QUERY)

        assert steps["ffn_hidden"].shape == (9, hidden_dim)
        assert steps["output"].shape == (9, 4)


def test_default_ffn_hidden_is_four_times_embedding():
    assert TransformerEncoderBlock(4, seed=0).ffn_hidden_dim == 16
    assert TransformerEncoderBlock(3, seed=0).ffn_hidden_dim == 12


# -------------------------
# Transformer block
# -------------------------

def test_final_shape_and_every_step():
    steps = make_pipeline().run(LONG_QUERY)

    expected = {
        "X": (9, 4),
        "attention_output": (9, 4),
        "residual_1": (9, 4),
        "norm_1": (9, 4),
        "ffn_hidden": (9, 16),
        "ffn_output": (9, 4),
        "residual_2": (9, 4),
        "output": (9, 4),
    }

    for key, shape in expected.items():
        assert steps[key].shape == shape, f"{key} has shape {steps[key].shape}"


def test_post_norm_order():
    pipe = make_pipeline()
    block = pipe.block
    token_ids = pipe.ids(LONG_QUERY)
    X = pipe.X(token_ids)
    mask = padding_mask(token_ids)

    attention_output, _ = block.attention.forward(X, mask)
    norm_1 = block.norm_1.forward(X + attention_output)
    output = block.norm_2.forward(norm_1 + block.feed_forward.forward(norm_1))

    assert np.allclose(block.forward(X, mask), output)

    final = block.norm_2.normalize(norm_1 + block.feed_forward.forward(norm_1))
    assert np.allclose(final.mean(axis=1), 0.0, atol=1e-7)


def test_uses_the_phase_4_self_attention():
    pipe = make_pipeline()
    block = pipe.block

    assert isinstance(block.attention, SelfAttention)
    assert not hasattr(transformer_module, "self_attention")

    token_ids = pipe.ids(LONG_QUERY)
    X = pipe.X(token_ids)
    steps = block.steps(X, padding_mask(token_ids))

    assert np.array_equal(steps["attention_output"], block.attention.forward(X, padding_mask(token_ids))[0])

    # Break the old demo function: the block must not notice
    original = attention_module.self_attention
    attention_module.self_attention = None
    try:
        block.forward(X, padding_mask(token_ids))
    finally:
        attention_module.self_attention = original


def test_mask_is_passed_to_attention():
    pipe = make_pipeline()
    padded_ids = pipe.ids("jobs for me") + [PAD_ID, PAD_ID]

    masked = pipe.run(token_ids=padded_ids)
    unmasked = pipe.block.steps(pipe.X(padded_ids))

    assert np.all(masked["attention"]["weights"][:, 3:] == 0.0)
    assert np.all(unmasked["attention"]["weights"][:, 3:] > 0.0)


def test_padding_cannot_affect_real_tokens():
    pipe = make_pipeline()
    ids = pipe.ids(LONG_QUERY)

    plain = pipe.run(token_ids=ids)

    for pad_count in [1, 3, 10]:
        padded = pipe.run(token_ids=ids + [PAD_ID] * pad_count)

        assert np.allclose(padded["attention"]["weights"][:9, :9], plain["attention"]["weights"])
        assert np.allclose(padded["output"][:9], plain["output"])


def test_different_inputs_give_different_outputs():
    pipe = make_pipeline()

    first = pipe.run("software developer jobs")["output"]
    second = pipe.run("remote react developer")["output"]

    assert not np.allclose(first, second)


def test_fixed_seed_is_reproducible():
    first = TransformerEncoderBlock(4, seed=0)
    second = TransformerEncoderBlock(4, seed=0)
    other = TransformerEncoderBlock(4, seed=5)

    for a, b in [
        (first.attention.Wq, second.attention.Wq),
        (first.attention.Wk, second.attention.Wk),
        (first.attention.Wv, second.attention.Wv),
        (first.feed_forward.W1, second.feed_forward.W1),
        (first.feed_forward.W2, second.feed_forward.W2),
    ]:
        assert np.array_equal(a, b)

    assert not np.array_equal(first.attention.Wq, other.attention.Wq)

    a = make_pipeline().run(LONG_QUERY)["output"]
    b = make_pipeline().run(LONG_QUERY)["output"]
    assert np.array_equal(a, b)


def test_attention_and_ffn_weights_are_not_copies():
    block = TransformerEncoderBlock(4, ffn_hidden_dim=4, seed=0)

    assert not np.allclose(block.attention.Wq, block.feed_forward.W1)


def test_same_input_and_weights_give_same_output():
    pipe = make_pipeline()
    token_ids = pipe.ids(LONG_QUERY)
    X = pipe.X(token_ids)

    first = pipe.block.forward(X, padding_mask(token_ids))
    second = pipe.block.forward(X, padding_mask(token_ids))

    assert np.array_equal(first, second)


def test_no_hard_coded_sequence_length():
    pipe = make_pipeline()

    for length in [1, 2, 5, 9, 20, 32]:
        token_ids = [pipe.vocab.token_to_id("jobs")] * length
        output = pipe.block.forward(pipe.X(token_ids), padding_mask(token_ids))

        assert output.shape == (length, 4)


def test_no_hard_coded_vocabulary_size():
    small_texts = ["software developer jobs"]
    large_texts = TRAINING_TEXTS + ["python django flask java kotlin swift golang rust"]

    sizes = []

    for texts in [small_texts, large_texts]:
        pipe = make_pipeline(texts=texts)
        sizes.append(len(pipe.vocab))

        assert pipe.embedding.shape == (len(pipe.vocab), 4)
        assert pipe.run(SHORT_QUERY)["output"].shape == (3, 4)

    assert sizes[0] != sizes[1]


def test_other_embedding_dimensions():
    for embedding_dim, hidden_dim in [(3, 12), (8, 32), (8, 5), (3, 1)]:
        pipe = make_pipeline(embedding_dim=embedding_dim, ffn_hidden_dim=hidden_dim)
        steps = pipe.run(LONG_QUERY)

        assert steps["X"].shape == (9, embedding_dim)
        assert steps["attention"]["Q"].shape == (9, embedding_dim)
        assert steps["ffn_hidden"].shape == (9, hidden_dim)
        assert steps["output"].shape == (9, embedding_dim)
        assert np.all(np.isfinite(steps["output"]))


def test_invalid_settings_raise_useful_errors():
    for bad in [0, -1, 2.5, "4", True]:
        for settings in [{"embedding_dim": bad}, {"embedding_dim": 4, "ffn_hidden_dim": bad}]:
            try:
                TransformerEncoderBlock(**settings)
                assert False, f"{settings} was accepted"
            except ValueError as error:
                assert "positive whole number" in str(error)

    try:
        TransformerEncoderBlock(4, attention_dim=3)
        assert False, "attention_dim different from embedding_dim was accepted"
    except ValueError as error:
        assert "residual" in str(error)

    block = TransformerEncoderBlock(4, seed=0)

    for X in [np.zeros((5, 3)), np.zeros(4), np.zeros((0, 4)), np.zeros((2, 5, 4))]:
        try:
            block.forward(X)
            assert False, f"input of shape {X.shape} was accepted"
        except ValueError:
            pass


def test_end_to_end_text_to_transformer_output():
    pipe = make_pipeline()

    tokens = tokenize(LONG_QUERY)
    token_ids = pipe.vocab.encode(tokens)
    embedded = pipe.embedding.lookup(token_ids)
    X = embedded + pipe.positions.for_length(len(token_ids))
    output = pipe.block.forward(X, padding_mask(token_ids))

    assert tokens[3] == "developer"
    assert embedded.shape == (9, 4)
    assert output.shape == (9, 4)
    assert np.all(np.isfinite(output))

    # Post-norm: the final rows are normalized (gamma = 1, beta = 0 here)
    assert np.allclose(output.mean(axis=1), 0.0, atol=1e-7)
    assert np.allclose(output.var(axis=1), 1.0, atol=1e-3)


def test_unknown_words_still_work():
    output = make_pipeline().run("python developer jobs in Coimbatore")["output"]

    assert output.shape == (5, 4)
    assert np.all(np.isfinite(output))


def test_import_prints_nothing():
    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(transformer_module)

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
