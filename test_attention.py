"""
Self-attention tests and a step-by-step console demo.

Run:  python test_attention.py
"""

import contextlib
import importlib
import io
import os
import tempfile

import numpy as np

from attention import (
    SelfAttention,
    attention_input,
    padding_mask,
    scaled_dot_product_attention,
    softmax,
)
from embeddings import PositionalEncoding, TokenEmbedding
from tokenizer import PAD_ID, tokenize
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
ATTENTION_DIM = 4
MAX_LENGTH = 32

EMBEDDING_SEED = 42
ATTENTION_SEED = 0


class Pipeline:
    """Phases 1-3 plus one attention head, built from a saved vocabulary."""

    def __init__(self, folder, attention_seed=ATTENTION_SEED, attention_dim=ATTENTION_DIM):
        path = os.path.join(folder, "vocab.json")

        if not os.path.exists(path):
            Vocabulary.from_texts(TRAINING_TEXTS).save(path)

        self.vocab = Vocabulary.load(path)
        self.embedding = TokenEmbedding(self.vocab, EMBEDDING_DIM, seed=EMBEDDING_SEED)
        self.positions = PositionalEncoding(MAX_LENGTH, EMBEDDING_DIM)
        self.attention = SelfAttention(EMBEDDING_DIM, attention_dim, seed=attention_seed)

    def ids(self, text):
        return self.vocab.encode_text(text)

    def X(self, token_ids):
        return attention_input(self.embedding, self.positions, token_ids)

    def run(self, text=None, token_ids=None, use_mask=True):
        if token_ids is None:
            token_ids = self.ids(text)

        mask = padding_mask(token_ids) if use_mask else None

        return self.attention.steps(self.X(token_ids), mask)


def make_pipeline(**settings):
    """Save and load the vocabulary in a temporary folder that is removed afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        return Pipeline(folder, **settings)


# -------------------------
# Printing helpers
# -------------------------

def row_text(row, width=7):
    return "[" + ", ".join(f"{value:{width}.4f}" for value in row) + "]"


def print_matrix(title, matrix, labels):
    print(title)
    print("            " + "".join(f"{label:>11}" for label in labels))
    for label, row in zip(labels, matrix):
        cells = "".join(f"{'-inf' if value == -np.inf else f'{value:.4f}':>11}" for value in row)
        print(f"  {label:<10}{cells}")
    print()


def show_examples():
    pipe = make_pipeline()

    print("=== Phase 4: Self-Attention ===")
    print()
    print("Settings: embedding_dim =", EMBEDDING_DIM, "| attention_dim (d_k) =", ATTENTION_DIM,
          "| vocabulary size =", len(pipe.vocab))
    print("Wq, Wk, Wv are RANDOM (seed", str(ATTENTION_SEED) + "), not trained.")
    print("So which word 'matches' which below is arithmetic, not understanding.")
    print()

    # ---- short query, every matrix ----
    tokens = tokenize(SHORT_QUERY)
    token_ids = pipe.ids(SHORT_QUERY)
    steps = pipe.run(SHORT_QUERY)

    print("--------------------------------------------------")
    print("Detailed example:", SHORT_QUERY)
    print("--------------------------------------------------")
    print("Tokens:   ", tokens)
    print("Token IDs:", token_ids)
    print()

    embedded = pipe.embedding.lookup(token_ids)
    print("Token embeddings            shape", embedded.shape)
    print("+ positional encoding       shape", pipe.positions.for_length(len(token_ids)).shape)
    print("= X (input to attention)    shape", steps["X"].shape)
    for label, row in zip(tokens, steps["X"]):
        print(f"  {label:<10} {row_text(row)}")
    print()

    print("Projection matrices (input_dim, attention_dim):")
    print("  Wq", pipe.attention.Wq.shape, "  Wk", pipe.attention.Wk.shape, "  Wv", pipe.attention.Wv.shape)
    print()

    print("Q = X @ Wq  shape", steps["Q"].shape, "  what each token is looking for")
    print("K = X @ Wk  shape", steps["K"].shape, "  what each token offers")
    print("V = X @ Wv  shape", steps["V"].shape, "  what each token hands over")
    for label in tokens:
        position = tokens.index(label)
        print(f"  {label:<10} Q {row_text(steps['Q'][position])}")
        print(f"  {'':<10} K {row_text(steps['K'][position])}")
        print(f"  {'':<10} V {row_text(steps['V'][position])}")
    print()

    print("K.T shape", steps["K"].T.shape, "so Q", steps["Q"].shape, "@ K.T", steps["K"].T.shape,
          "=", steps["raw_scores"].shape)
    print()

    print_matrix("Raw QK^T scores  (row = query token, column = key token)", steps["raw_scores"], tokens)
    print_matrix(f"Scaled scores = raw / sqrt({ATTENTION_DIM}) = raw / {np.sqrt(ATTENTION_DIM):.1f}",
                 steps["scaled_scores"], tokens)
    print_matrix("Attention weights = softmax of each row", steps["weights"], tokens)

    print("Attention row sums:", row_text(steps["weights"].sum(axis=1)))
    print()
    print("Attention output = weights @ V   shape", steps["output"].shape)
    for label, row in zip(tokens, steps["output"]):
        print(f"  {label:<10} {row_text(row)}")
    print()

    # ---- one token, by hand ----
    d = tokens.index("developer")
    q = steps["Q"][d]

    print("--------------------------------------------------")
    print("Follow one token: 'developer' (row", d, ")")
    print("--------------------------------------------------")
    print("1. developer's Query:", row_text(q))
    print()
    print("2. Compare with every Key (dot product = multiply matching numbers, add up):")
    for j, label in enumerate(tokens):
        k = steps["K"][j]
        products = " + ".join(f"({a:.2f}*{b:.2f})" for a, b in zip(q, k))
        print(f"   q . k[{label}] = {products} = {q @ k:.4f}")
    print()
    print("3. Scale by sqrt(d_k) =", np.sqrt(ATTENTION_DIM))
    print("   ", row_text(steps["scaled_scores"][d]))
    print()
    print("4. Softmax -> attention weights (add up to 1):")
    for j, label in enumerate(tokens):
        print(f"    {label:<10} {steps['weights'][d, j]:.4f}  ({steps['weights'][d, j] * 100:.1f}%)")
    print()
    print("5. Weighted combination of the Value vectors:")
    by_hand = np.zeros(ATTENTION_DIM)
    for j, label in enumerate(tokens):
        share = steps["weights"][d, j] * steps["V"][j]
        by_hand += share
        print(f"    {steps['weights'][d, j]:.4f} x V[{label:<9}] = {row_text(share)}")
    print(f"    {'sum':<24} = {row_text(by_hand)}")
    print()
    print("6. developer's new representation (output row", d, "):", row_text(steps["output"][d]))
    print("   Same as the hand calculation:", np.allclose(by_hand, steps["output"][d]))
    print()

    # ---- why sqrt(d_k) ----
    print("--------------------------------------------------")
    print("Why divide by sqrt(d_k)?")
    print("--------------------------------------------------")
    random = np.random.default_rng(1)
    print("Dot products of random vectors (values with spread 1) grow with d_k:")
    for d_k in [4, 64, 512]:
        q_rand = random.normal(size=(2000, d_k))
        k_rand = random.normal(size=(2000, d_k))
        dots = np.sum(q_rand * k_rand, axis=1)
        print(f"  d_k = {d_k:<4} spread of q.k = {dots.std():6.2f}   after / sqrt(d_k) = {(dots / np.sqrt(d_k)).std():.2f}")
    big = np.array([22.0, 11.0, 0.0])
    print("Big scores make softmax almost all-or-nothing:")
    print("  softmax([22, 11, 0])        =", row_text(softmax(big)))
    print("  softmax([22, 11, 0] / 8)    =", row_text(softmax(big / 8)))
    print()

    # ---- stable softmax ----
    print("--------------------------------------------------")
    print("Stable softmax")
    print("--------------------------------------------------")
    large = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(large) / np.sum(np.exp(large))
    print("Scores:                  ", large)
    print("Naive exp(x)/sum(exp(x)):", naive, "  (exp(1000) overflows)")
    print("Stable (subtract max):   ", row_text(softmax(large)))
    print()

    # ---- padding ----
    print("--------------------------------------------------")
    print("Padding mask")
    print("--------------------------------------------------")
    padded_ids = pipe.ids("jobs for me") + [PAD_ID, PAD_ID]
    labels = ["jobs", "for", "me", "<PAD>", "<PAD>"]
    mask = padding_mask(padded_ids)
    masked = pipe.run(token_ids=padded_ids)
    unmasked = pipe.run(token_ids=padded_ids, use_mask=False)

    print("Token IDs:", padded_ids)
    print("Mask:     ", mask.tolist(), " (True = real token, may be looked at)")
    print()
    print_matrix("Scores after the mask (<PAD> columns = -inf)", masked["masked_scores"], labels)
    print_matrix("Attention weights WITH the mask", masked["weights"], labels)
    print("Weight on <PAD> columns:", masked["weights"][:, ~mask].max(), " (exactly zero)")
    print("Row sums:               ", row_text(masked["weights"].sum(axis=1)))
    print()
    print("Without the mask, <PAD> would get weight (the bug the mask prevents):")
    print("  largest weight on a <PAD> column:", f"{unmasked['weights'][:, ~mask].max():.4f}")
    print()
    print("The <PAD> ROWS still have numbers: a <PAD> query still looks at the real tokens.")
    print("Their output is ignored later using the same mask.")
    print()

    # ---- positions ----
    print("--------------------------------------------------")
    print("Why X includes positional encoding")
    print("--------------------------------------------------")
    a_ids, b_ids = pipe.ids("jobs in madurai"), pipe.ids("madurai in jobs")
    plain = lambda ids: pipe.attention.forward(pipe.embedding.lookup(ids))[1]
    no_pos_a, no_pos_b = plain(a_ids), plain(b_ids)
    with_pos_a, with_pos_b = pipe.run(token_ids=a_ids)["weights"], pipe.run(token_ids=b_ids)["weights"]
    reorder = [2, 1, 0]
    print("'jobs in madurai' vs 'madurai in jobs':")
    print("  without positions, weights are the same, just reordered:",
          np.allclose(no_pos_a, no_pos_b[np.ix_(reorder, reorder)]))
    print("  with positions, they differ:                           ",
          not np.allclose(with_pos_a, with_pos_b[np.ix_(reorder, reorder)]))
    print()

    # ---- long query ----
    long_ids = pipe.ids(LONG_QUERY)
    long_steps = pipe.run(LONG_QUERY)

    print("--------------------------------------------------")
    print("Real query:", LONG_QUERY)
    print("--------------------------------------------------")
    print("Token IDs:                        ", long_ids)
    print("Embedding shape:                  ", pipe.embedding.lookup(long_ids).shape)
    print("Input + positional encoding shape:", long_steps["X"].shape)
    print("Q shape:                          ", long_steps["Q"].shape)
    print("K shape:                          ", long_steps["K"].shape)
    print("V shape:                          ", long_steps["V"].shape)
    print("QK^T scores shape:                ", long_steps["raw_scores"].shape)
    print("Attention weights shape:          ", long_steps["weights"].shape)
    print("Attention row sums:               ", "[" + ", ".join(f"{s:.4f}" for s in long_steps["weights"].sum(axis=1)) + "]")
    print("Attention output shape:           ", long_steps["output"].shape)
    long_tokens = tokenize(LONG_QUERY)
    top = np.argsort(long_steps["weights"][3])[::-1][:3]
    print("'developer' puts most weight on:  ",
          ", ".join(f"{long_tokens[j]} {long_steps['weights'][3, j]:.3f}" for j in top), "(random weights)")
    print()


# -------------------------
# Tests
# -------------------------

def test_projection_matrix_shapes():
    for input_dim, attention_dim in [(4, 4), (4, 3), (8, 2)]:
        attention = SelfAttention(input_dim, attention_dim, seed=0)

        assert attention.Wq.shape == (input_dim, attention_dim)
        assert attention.Wk.shape == (input_dim, attention_dim)
        assert attention.Wv.shape == (input_dim, attention_dim)


def test_qkv_shapes():
    for attention_dim in [4, 3]:
        pipe = make_pipeline(attention_dim=attention_dim)
        steps = pipe.run(LONG_QUERY)
        n = len(tokenize(LONG_QUERY))

        assert steps["X"].shape == (n, EMBEDDING_DIM)
        assert steps["Q"].shape == (n, attention_dim)
        assert steps["K"].shape == (n, attention_dim)
        assert steps["V"].shape == (n, attention_dim)


def test_projections_are_real_and_different():
    attention = SelfAttention(4, 4, seed=0)

    for W in [attention.Wq, attention.Wk, attention.Wv]:
        assert not np.allclose(W, np.eye(4))

    assert not np.allclose(attention.Wq, attention.Wk)
    assert not np.allclose(attention.Wq, attention.Wv)
    assert not np.allclose(attention.Wk, attention.Wv)

    steps = make_pipeline().run(SHORT_QUERY)

    assert not np.allclose(steps["Q"], steps["K"])
    assert not np.allclose(steps["Q"], steps["V"])
    assert not np.allclose(steps["K"], steps["V"])

    assert np.allclose(steps["Q"], steps["X"] @ attention.Wq)
    assert np.allclose(steps["K"], steps["X"] @ attention.Wk)
    assert np.allclose(steps["V"], steps["X"] @ attention.Wv)


def test_score_shape_is_sequence_by_sequence():
    pipe = make_pipeline()

    for text in [SHORT_QUERY, LONG_QUERY, "jobs"]:
        n = len(tokenize(text))
        steps = pipe.run(text)

        assert steps["raw_scores"].shape == (n, n)
        assert steps["weights"].shape == (n, n)


def test_score_is_query_dot_key():
    steps = make_pipeline().run(SHORT_QUERY)

    for i in range(3):
        for j in range(3):
            assert np.isclose(steps["raw_scores"][i, j], steps["Q"][i] @ steps["K"][j])


def test_scaling_uses_sqrt_dk():
    for attention_dim in [1, 3, 4, 16]:
        pipe = make_pipeline(attention_dim=attention_dim)
        steps = pipe.run(LONG_QUERY)

        assert np.allclose(steps["scaled_scores"], steps["raw_scores"] / np.sqrt(attention_dim))


def test_softmax_is_numerically_stable():
    large = np.array([1000.0, 1001.0, 1002.0])
    small = np.array([-1000.0, -1001.0, -1002.0])

    for scores in [large, small]:
        weights = softmax(scores)

        assert np.all(np.isfinite(weights))
        assert np.isclose(weights.sum(), 1.0)

    # Shifting every score by the same amount changes nothing
    assert np.allclose(softmax(large), softmax(np.array([0.0, 1.0, 2.0])))

    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(large) / np.sum(np.exp(large))
    assert np.any(np.isnan(naive)), "the naive version was expected to fail here"


def test_softmax_values():
    assert np.allclose(softmax([0.0, 0.0]), [0.5, 0.5])
    assert np.allclose(softmax([0.0, np.log(3.0)]), [0.25, 0.75])

    # -inf gets exactly 0; the others share the weight as if it were not there
    a, b = softmax([1.0, 2.0])
    assert np.allclose(softmax([1.0, -np.inf, 2.0]), [a, 0.0, b])

    try:
        softmax([-np.inf, -np.inf])
        assert False, "a row with only -inf was accepted"
    except ValueError:
        pass


def test_every_attention_row_sums_to_one():
    pipe = make_pipeline()

    for text in [SHORT_QUERY, LONG_QUERY, "jobs for me", "python jobs in Coimbatore"]:
        weights = pipe.run(text)["weights"]

        assert np.allclose(weights.sum(axis=1), 1.0)
        assert np.all(weights >= 0)


def test_output_shape_and_formula():
    for attention_dim in [4, 3]:
        pipe = make_pipeline(attention_dim=attention_dim)
        steps = pipe.run(LONG_QUERY)
        n = len(tokenize(LONG_QUERY))

        assert steps["output"].shape == (n, attention_dim)

        expected = softmax(steps["Q"] @ steps["K"].T / np.sqrt(attention_dim)) @ steps["V"]
        assert np.allclose(steps["output"], expected)


def test_output_row_is_weighted_sum_of_values():
    steps = make_pipeline().run(SHORT_QUERY)

    for i in range(3):
        by_hand = sum(steps["weights"][i, j] * steps["V"][j] for j in range(3))
        assert np.allclose(steps["output"][i], by_hand)


def test_padding_mask_values():
    assert padding_mask([10, 18, 19, 0, 0]).tolist() == [True, True, True, False, False]
    assert padding_mask([5]).tolist() == [True]


def test_padding_gets_zero_attention():
    pipe = make_pipeline()
    padded_ids = pipe.ids("jobs for me") + [PAD_ID, PAD_ID]

    steps = pipe.run(token_ids=padded_ids)
    weights = steps["weights"]

    assert np.all(weights[:, 3:] == 0.0)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.all(np.isinf(steps["masked_scores"][:, 3:]))


def test_padding_does_not_change_real_token_results():
    pipe = make_pipeline()
    ids = pipe.ids("jobs for me")

    plain = pipe.run(token_ids=ids)
    padded = pipe.run(token_ids=ids + [PAD_ID, PAD_ID])

    assert np.allclose(padded["weights"][:3, :3], plain["weights"])
    assert np.allclose(padded["output"][:3], plain["output"])


def test_without_mask_padding_would_get_attention():
    pipe = make_pipeline()
    padded_ids = pipe.ids("jobs for me") + [PAD_ID, PAD_ID]

    weights = pipe.run(token_ids=padded_ids, use_mask=False)["weights"]

    assert np.all(weights[:, 3:] > 0)


def test_mask_errors():
    pipe = make_pipeline()
    X = pipe.X(pipe.ids("jobs for me"))

    for bad_mask in [[True, True], [[True, True, True]], [False, False, False]]:
        try:
            pipe.attention.forward(X, bad_mask)
            assert False, f"mask {bad_mask} was accepted"
        except ValueError:
            pass


def test_different_sequences_give_different_weights():
    pipe = make_pipeline()

    first = pipe.run("software developer jobs")["weights"]
    second = pipe.run("remote react developer")["weights"]

    assert first.shape == second.shape
    assert not np.allclose(first, second)


def test_positions_make_word_order_matter():
    pipe = make_pipeline()
    a_ids, b_ids = pipe.ids("jobs in madurai"), pipe.ids("madurai in jobs")
    reorder = [2, 1, 0]

    no_pos_a = pipe.attention.forward(pipe.embedding.lookup(a_ids))[1]
    no_pos_b = pipe.attention.forward(pipe.embedding.lookup(b_ids))[1]
    assert np.allclose(no_pos_a, no_pos_b[np.ix_(reorder, reorder)])

    with_pos_a = pipe.run(token_ids=a_ids)["weights"]
    with_pos_b = pipe.run(token_ids=b_ids)["weights"]
    assert not np.allclose(with_pos_a, with_pos_b[np.ix_(reorder, reorder)])


def test_fixed_seed_is_reproducible():
    first = SelfAttention(4, 4, seed=0)
    second = SelfAttention(4, 4, seed=0)
    other = SelfAttention(4, 4, seed=1)

    assert np.array_equal(first.Wq, second.Wq)
    assert np.array_equal(first.Wk, second.Wk)
    assert np.array_equal(first.Wv, second.Wv)
    assert not np.array_equal(first.Wq, other.Wq)

    a = make_pipeline().run(LONG_QUERY)
    b = make_pipeline().run(LONG_QUERY)

    for key in ["Q", "K", "V", "weights", "output"]:
        assert np.array_equal(a[key], b[key])


def test_same_input_and_weights_give_same_output():
    pipe = make_pipeline()
    X = pipe.X(pipe.ids(LONG_QUERY))

    first_output, first_weights = pipe.attention.forward(X)
    second_output, second_weights = pipe.attention.forward(X)

    assert np.array_equal(first_output, second_output)
    assert np.array_equal(first_weights, second_weights)


def test_invalid_dimensions_raise_useful_errors():
    for bad in [0, -1, 2.5, "4", True]:
        for args in [(bad, 4), (4, bad)]:
            try:
                SelfAttention(*args)
                assert False, f"SelfAttention{args} was accepted"
            except ValueError as error:
                assert "positive whole number" in str(error)

    attention = SelfAttention(4, 4, seed=0)

    bad_inputs = {
        "width 3": np.zeros((5, 3)),
        "1-D": np.zeros(4),
        "3-D": np.zeros((2, 5, 4)),
        "no tokens": np.zeros((0, 4)),
    }

    for name, X in bad_inputs.items():
        try:
            attention.forward(X)
            assert False, f"X with {name} was accepted"
        except ValueError:
            pass

    try:
        scaled_dot_product_attention(np.zeros((3, 4)), np.zeros((3, 2)), np.zeros((3, 4)))
        assert False, "Q and K of different widths were accepted"
    except ValueError as error:
        assert "same width" in str(error)

    try:
        scaled_dot_product_attention(np.zeros((3, 4)), np.zeros((3, 4)), np.zeros((2, 4)))
        assert False, "K and V of different lengths were accepted"
    except ValueError:
        pass


def test_embedding_and_position_widths_must_match():
    vocab = Vocabulary.from_texts(TRAINING_TEXTS)

    try:
        attention_input(TokenEmbedding(vocab, 4, seed=0), PositionalEncoding(16, 6), [3, 4])
        assert False, "mismatched widths were accepted"
    except ValueError:
        pass


def test_end_to_end_text_to_attention():
    pipe = make_pipeline()

    tokens = tokenize(LONG_QUERY)
    token_ids = pipe.vocab.encode(tokens)
    embedded = pipe.embedding.lookup(token_ids)
    X = embedded + pipe.positions.for_length(len(token_ids))
    output, weights = pipe.attention.forward(X, padding_mask(token_ids))

    n = len(tokens)

    assert tokens[3] == "developer"
    assert embedded.shape == (n, EMBEDDING_DIM)
    assert np.allclose(X, pipe.X(token_ids))
    assert weights.shape == (n, n)
    assert output.shape == (n, ATTENTION_DIM)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.all(np.isfinite(output))


def test_unknown_words_still_work():
    steps = make_pipeline().run("python developer jobs in Coimbatore")

    assert steps["output"].shape == (5, ATTENTION_DIM)
    assert np.allclose(steps["weights"].sum(axis=1), 1.0)


def test_single_token_attends_only_to_itself():
    weights = make_pipeline().run("jobs")["weights"]

    assert np.allclose(weights, [[1.0]])


def test_old_self_attention_still_works_for_transformer_py():
    from attention import self_attention

    X = np.array([
        [0.6687795, 1.75336372, 0.32267363, 1.85161215],
        [2.45161192, 1.56886101, 1.94117049, 1.71415278],
        [0.16615045, -1.79634877, -0.89928775, 1.78415324],
        [0.14112001, -0.9899925, 0.0299955, 0.99955003],
    ])

    assert self_attention(X, [1, 1, 1, 0]).shape == (4, 4)


def test_import_prints_nothing():
    import attention

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(attention)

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
