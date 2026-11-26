"""
Embedding tests and examples.

Run:  python test_embeddings.py
"""

import contextlib
import importlib
import io
import os
import tempfile

import numpy as np

from embeddings import DEFAULT_EMBEDDING_DIM, PositionalEncoding, TokenEmbedding
from tokenizer import NUM_ID, PAD, PAD_ID, UNK, UNK_ID, tokenize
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

SAMPLE_QUERY = "full time software developer jobs in Madurai above 30000"

SEED = 42


def saved_vocab_path(folder):
    """Build the Phase 2 vocabulary and save it once, the way training will."""
    path = os.path.join(folder, "vocab.json")

    if not os.path.exists(path):
        Vocabulary.from_texts(TRAINING_TEXTS).save(path)

    return path


def build_embedding(folder, embedding_dim=DEFAULT_EMBEDDING_DIM, seed=SEED):
    return TokenEmbedding.from_vocab_file(saved_vocab_path(folder), embedding_dim, seed)


def vector_text(vector):
    return "[" + ", ".join(f"{value:7.4f}" for value in vector) + "]"


def show_examples():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)
        vocab = embedding.vocab

        print("=== Phase 3: Embeddings ===")
        print()
        print("Vocabulary loaded from saved file: vocab.json")
        print("Vocabulary size:       ", len(vocab))
        print("Embedding dimension:   ", embedding.embedding_dim)
        print("Embedding matrix shape:", embedding.shape)
        print("Random seed:           ", SEED, "(random values, NOT trained)")
        print()

        print("--- token -> ID -> row lookup -> vector ---")
        word = "developer"
        token_id = vocab.token_to_id(word)
        print("Token:           ", word)
        print("Token ID:        ", token_id)
        print("Row", token_id, "of matrix: ", vector_text(embedding.matrix[token_id]))
        print("Embedding vector:", vector_text(embedding.vector(token_id)))
        print("Same numbers:    ", np.array_equal(embedding.vector(token_id), embedding.matrix[token_id]))
        print()

        print("--- special tokens ---")
        for token in [PAD, UNK, "<NUM>"]:
            special_id = vocab.token_to_id(token)
            print(f"  {token:<6} ID {special_id} -> {vector_text(embedding.vector(special_id))}")
        print()

        print("--- sample query ---")
        tokens = tokenize(SAMPLE_QUERY)
        token_ids = vocab.encode(tokens)
        vectors = embedding.lookup(token_ids)

        print("Query:          ", SAMPLE_QUERY)
        print("Tokens:         ", tokens)
        print("Token IDs:      ", token_ids)
        print("Token IDs shape:", np.asarray(token_ids).shape, " = [sequence_length]")
        print("Embedding shape:", vectors.shape, " = [sequence_length, embedding_dim]")
        print()
        print("First few vectors:")
        for position in range(4):
            print(f"  position {position}  {tokens[position]:<9} ID {token_ids[position]:<3} {vector_text(vectors[position])}")
        print(f"  position 8  {tokens[8]:<9} ID {token_ids[8]:<3} {vector_text(vectors[8])}   (<NUM>)")
        print()

        print("--- same token ID always gives the same row ---")
        repeated = embedding.embed_text("developer jobs developer")
        print("Text:     developer jobs developer")
        print("Token IDs:", vocab.encode_text("developer jobs developer"))
        print("  developer (position 0):", vector_text(repeated[0]))
        print("  developer (position 2):", vector_text(repeated[2]))
        print("  Identical:", np.array_equal(repeated[0], repeated[2]))
        print()

        print("--- unknown words go through <UNK> ---")
        unknown_ids = vocab.encode_text("python jobs in Coimbatore")
        unknown_vectors = embedding.embed_text("python jobs in Coimbatore")
        print("Text:     python jobs in Coimbatore")
        print("Token IDs:", unknown_ids, " (python, coimbatore -> 1 = <UNK>)")
        print("  python     ->", vector_text(unknown_vectors[0]))
        print("  coimbatore ->", vector_text(unknown_vectors[3]))
        print("  Both use the <UNK> row:", np.array_equal(unknown_vectors[0], embedding.matrix[UNK_ID]))
        print()

        print("--- <PAD> ---")
        padded = vocab.encode_text("jobs for me") + [PAD_ID, PAD_ID]
        padded_vectors = embedding.lookup(padded)
        print("Token IDs:", padded, " (padded to length 5)")
        print("Shape:    ", padded_vectors.shape)
        for position, token_id in enumerate(padded):
            print(f"  ID {token_id:<3} {vector_text(padded_vectors[position])}")
        print()

        print("--- fixed seed ---")
        again = build_embedding(folder, seed=SEED)
        other = TokenEmbedding(vocab, seed=7)
        print("Seed 42 twice, same matrix:  ", np.array_equal(embedding.matrix, again.matrix))
        print("Seed 42 vs seed 7, different:", not np.array_equal(embedding.matrix, other.matrix))
        print()

        print("--- positional encoding (separate component, not added here) ---")
        positions = PositionalEncoding(max_length=16)
        print("Position table shape:", positions.shape, " = [max_length, embedding_dim]")
        for position in range(3):
            print(f"  position {position}: {vector_text(positions.matrix[position])}")
        print("For the query:       ", positions.for_length(len(token_ids)).shape)
        print()


# -------------------------
# Tests
# -------------------------

def test_matrix_shape_comes_from_the_saved_vocabulary():
    with tempfile.TemporaryDirectory() as folder:
        path = saved_vocab_path(folder)
        embedding = TokenEmbedding.from_vocab_file(path, seed=SEED)

        assert embedding.shape == (len(Vocabulary.load(path)), DEFAULT_EMBEDDING_DIM)
        assert embedding.vocab_size == len(embedding.vocab)


def test_matrix_size_follows_any_vocabulary_size():
    small = Vocabulary.from_texts(["jobs"])
    large = Vocabulary.from_texts(TRAINING_TEXTS + ["python django flask java kotlin swift"])

    assert TokenEmbedding(small, seed=SEED).shape == (len(small), 4)
    assert TokenEmbedding(large, seed=SEED).shape == (len(large), 4)
    assert len(small) != len(large)


def test_embedding_dimension():
    vocab = Vocabulary.from_texts(TRAINING_TEXTS)

    assert TokenEmbedding(vocab, seed=SEED).embedding_dim == 4

    for dim in [1, 4, 8, 16]:
        embedding = TokenEmbedding(vocab, embedding_dim=dim, seed=SEED)

        assert embedding.shape == (len(vocab), dim)
        assert embedding.vector(vocab.token_to_id("developer")).shape == (dim,)


def test_bad_settings_are_rejected():
    vocab = Vocabulary.from_texts(TRAINING_TEXTS)

    for bad in [0, -1, 2.5, "4"]:
        try:
            TokenEmbedding(vocab, embedding_dim=bad)
            assert False, f"embedding_dim={bad!r} was accepted"
        except ValueError:
            pass

    try:
        TokenEmbedding({"jobs": 3})
        assert False, "a plain dict was accepted as a vocabulary"
    except TypeError:
        pass


def test_token_id_selects_its_row():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        for token_id in range(embedding.vocab_size):
            assert np.array_equal(embedding.vector(token_id), embedding.matrix[token_id])

        developer_id = embedding.vocab.token_to_id("developer")
        assert np.array_equal(embedding.embed_tokens(["developer"])[0], embedding.matrix[developer_id])


def test_sequence_shape():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        for length in [1, 3, 9, 20]:
            token_ids = [embedding.vocab.token_to_id("jobs")] * length
            assert embedding.lookup(token_ids).shape == (length, 4)

        token_ids = embedding.vocab.encode_text(SAMPLE_QUERY)
        vectors = embedding.lookup(token_ids)

        assert vectors.shape == (len(token_ids), 4)

        for position, token_id in enumerate(token_ids):
            assert np.array_equal(vectors[position], embedding.matrix[token_id])


def test_batch_of_sentences_shape():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        batch = [
            embedding.vocab.encode_text("remote react developer"),
            embedding.vocab.encode_text("jobs for me"),
        ]

        # [batch, sequence_length] -> [batch, sequence_length, embedding_dim]
        assert embedding.lookup(batch).shape == (2, 3, 4)


def test_empty_input():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        assert embedding.lookup([]).shape == (0, 4)
        assert embedding.embed_text("   ").shape == (0, 4)


def test_same_id_gives_the_same_vector():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)
        developer_id = embedding.vocab.token_to_id("developer")

        vectors = embedding.embed_text("developer jobs developer developer")

        assert np.array_equal(vectors[0], vectors[2])
        assert np.array_equal(vectors[0], vectors[3])
        assert np.array_equal(embedding.vector(developer_id), embedding.vector(developer_id))


def test_different_ids_give_different_vectors():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        rows = [tuple(row) for row in embedding.matrix[1:]]
        assert len(rows) == len(set(rows))


def test_changing_the_output_does_not_change_the_matrix():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)
        before = embedding.matrix.copy()

        vectors = embedding.embed_text("developer jobs")
        vectors[:] = 999.0

        assert np.array_equal(embedding.matrix, before)


def test_pad_row_is_zeros():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        assert np.array_equal(embedding.matrix[PAD_ID], np.zeros(4))

        padded = embedding.vocab.encode_text("jobs for me") + [PAD_ID, PAD_ID]
        vectors = embedding.lookup(padded)

        assert vectors.shape == (5, 4)
        assert np.array_equal(vectors[3], np.zeros(4))
        assert np.array_equal(vectors[4], np.zeros(4))
        assert np.any(vectors[0] != 0)


def test_unknown_words_use_the_unk_row():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        vectors = embedding.embed_text("python jobs in Coimbatore")

        assert np.array_equal(vectors[0], embedding.matrix[UNK_ID])
        assert np.array_equal(vectors[3], embedding.matrix[UNK_ID])
        assert np.any(embedding.matrix[UNK_ID] != 0)


def test_numbers_use_the_num_row():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        vectors = embedding.embed_text("salary 30000 or 45000")

        assert np.array_equal(vectors[1], embedding.matrix[NUM_ID])
        assert np.array_equal(vectors[3], embedding.matrix[NUM_ID])


def test_bad_ids_are_rejected_not_wrapped():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        for bad_ids in [[-1], [embedding.vocab_size], [3, 999], [1.5]]:
            try:
                embedding.lookup(bad_ids)
                assert False, f"{bad_ids} was accepted"
            except ValueError:
                pass


def test_vocabulary_growing_after_the_matrix_is_caught():
    vocab = Vocabulary.from_texts(TRAINING_TEXTS)
    embedding = TokenEmbedding(vocab, seed=SEED)

    vocab.add_texts(["python"])

    try:
        embedding.embed_text("python")
        assert False, "a word newer than the matrix was accepted"
    except ValueError:
        pass


def test_end_to_end_text_to_vectors():
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)
        vocab = embedding.vocab

        tokens = tokenize(SAMPLE_QUERY)
        token_ids = vocab.encode(tokens)

        assert tokens[3] == "developer"
        assert UNK_ID not in token_ids

        by_text = embedding.embed_text(SAMPLE_QUERY)
        by_steps = embedding.matrix[token_ids]

        assert by_text.shape == (9, 4)
        assert np.array_equal(by_text, by_steps)
        assert np.array_equal(by_text[3], embedding.matrix[vocab.token_to_id("developer")])


def test_fixed_seed_is_deterministic():
    with tempfile.TemporaryDirectory() as folder:
        first = build_embedding(folder, seed=SEED)
        second = build_embedding(folder, seed=SEED)
        other = build_embedding(folder, seed=SEED + 1)

        assert np.array_equal(first.matrix, second.matrix)
        assert not np.array_equal(first.matrix, other.matrix)


def test_positional_encoding_is_separate_and_fixed():
    positions = PositionalEncoding(max_length=16, embedding_dim=4)

    assert positions.shape == (16, 4)
    assert np.allclose(positions.matrix[0], [0, 1, 0, 1])
    assert np.allclose(positions.matrix[1], [0.8415, 0.5403, 0.0100, 0.99995], atol=1e-4)
    assert np.allclose(positions.matrix[2], [0.9093, -0.4161, 0.0200, 0.99980], atol=1e-4)

    # The same every time, and no two positions alike
    assert np.array_equal(positions.matrix, PositionalEncoding(16, 4).matrix)
    assert len({tuple(row) for row in positions.matrix}) == 16

    assert positions.for_length(9).shape == (9, 4)

    try:
        positions.for_length(17)
        assert False, "a sequence longer than max_length was accepted"
    except ValueError:
        pass


def test_token_embedding_ignores_word_order():
    # Why positions are needed: without them, order is invisible
    with tempfile.TemporaryDirectory() as folder:
        embedding = build_embedding(folder)

        forward = embedding.embed_text("jobs in madurai")
        backward = embedding.embed_text("madurai in jobs")

        assert np.array_equal(forward[0], backward[2])
        assert np.array_equal(forward[2], backward[0])


def test_import_prints_nothing():
    import embeddings

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(embeddings)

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
