"""
Vocabulary tests and examples.

Run:  python test_vocabulary.py
"""

import contextlib
import io
import json
import os
import tempfile

import tokenizer
from tokenizer import NUM, NUM_ID, PAD, PAD_ID, UNK, UNK_ID, tokenize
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


def build():
    return Vocabulary.from_texts(TRAINING_TEXTS)


def show_examples():
    vocab = build()

    print("Vocabulary size:", len(vocab))
    print()

    print("Special token IDs:")
    for token in [PAD, UNK, NUM]:
        print(f"  {token:<7} -> {vocab.token_to_id(token)}")
    print()

    print("Word -> ID:")
    for word in ["software", "developer", "madurai", "chennai", "c++", "node.js", "k", "lakh", "30000", "coimbatore"]:
        print(f"  {word:<11} -> {vocab.token_to_id(word)}")
    print()

    # "30k" is text, not one token: the tokenizer splits it first
    print("Text -> tokens -> IDs:")
    for text in ["30k", "5 lakh", "Node.js"]:
        tokens = tokenize(text)
        print(f"  {text!r:<9} -> {tokens} -> {vocab.encode(tokens)}")
    print()

    print("ID -> word:")
    for token_id in [0, 1, 2, 3, 8, 12, 14, len(vocab) - 1, len(vocab), 999]:
        print(f"  {token_id:<4} -> {vocab.id_to_token(token_id)}")
    print()

    tokens = tokenize(SAMPLE_QUERY)
    token_ids = vocab.encode(tokens)

    print("Sample query:", SAMPLE_QUERY)
    print("  Tokens:   ", tokens)
    print("  Token IDs:", token_ids)
    print("  Decoded:  ", vocab.decode(token_ids))
    print()

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")

        vocab.save(path)
        loaded = Vocabulary.load(path)

        loaded_ids = loaded.encode(tokens)

        print("Save / load:")
        print("  Saved to:          ", path)
        print("  File size (bytes): ", os.path.getsize(path))
        print("  Size before / after:", len(vocab), "/", len(loaded))
        print("  Same token list:   ", loaded.tokens == vocab.tokens)
        print("  Query IDs after load:", loaded_ids)
        print("  Same query IDs:    ", loaded_ids == token_ids)
        print()

        print("  First lines of the file:")
        with open(path, encoding="utf-8") as file:
            for line in file.read().splitlines()[:10]:
                print("   ", line)
        print("    ...")
    print()


# -------------------------
# Tests
# -------------------------

def test_special_tokens_have_fixed_ids():
    vocab = build()

    assert vocab.token_to_id(PAD) == PAD_ID == vocab.pad_id == 0
    assert vocab.token_to_id(UNK) == UNK_ID == vocab.unk_id == 1
    assert vocab.token_to_id(NUM) == NUM_ID == vocab.num_id == 2
    assert vocab.tokens[:3] == [PAD, UNK, NUM]


def test_empty_vocabulary_has_only_special_tokens():
    vocab = Vocabulary()

    assert len(vocab) == 3
    assert vocab.token_to_id("developer") == UNK_ID


def test_known_words():
    vocab = build()

    for word in ["software", "developer", "madurai", "chennai", "c++", "node.js", "k", "lakh"]:
        token_id = vocab.token_to_id(word)

        assert token_id > NUM_ID
        assert vocab.id_to_token(token_id) == word
        assert word in vocab


def test_unknown_words_give_unk():
    vocab = build()

    assert vocab.token_to_id("coimbatore") == UNK_ID
    assert vocab.token_to_id("python") == UNK_ID
    assert "coimbatore" not in vocab
    assert vocab.encode_text("python jobs in Coimbatore") == [UNK_ID, vocab.token_to_id("jobs"), vocab.token_to_id("in"), UNK_ID]


def test_numbers_give_num_and_are_not_stored():
    vocab = build()

    assert vocab.token_to_id("30000") == NUM_ID
    assert vocab.token_to_id("35000") == NUM_ID
    assert "30000" not in vocab
    assert "400" not in vocab


def test_id_to_word_outside_the_vocabulary_gives_unk():
    vocab = build()

    assert vocab.id_to_token(len(vocab)) == UNK
    assert vocab.id_to_token(-1) == UNK
    assert vocab.id_to_token(999) == UNK
    assert vocab.id_to_token("3") == UNK


def test_ids_match_the_phase_1_tokenizer():
    vocab = build()
    word_to_id = tokenizer.create_vocab(TRAINING_TEXTS)

    assert vocab.token_to_id_map == word_to_id

    tokens = tokenize(SAMPLE_QUERY)
    assert vocab.encode(tokens) == tokenizer.encode(tokens, word_to_id)


def test_sample_query():
    vocab = build()
    token_ids = vocab.encode_text(SAMPLE_QUERY)

    assert UNK_ID not in token_ids
    assert token_ids[-1] == NUM_ID
    assert vocab.decode(token_ids) == [
        "full", "time", "software", "developer", "jobs", "in", "madurai", "above", NUM,
    ]


def test_decode_skips_pad():
    vocab = build()
    token_ids = vocab.encode_text("jobs for me") + [PAD_ID, PAD_ID]

    assert vocab.decode(token_ids) == ["jobs", "for", "me"]


def test_ids_are_deterministic():
    first = build()
    second = build()

    assert first.tokens == second.tokens
    assert first == second


def test_ids_are_contiguous_and_unique():
    vocab = build()
    ids = [vocab.token_to_id(token) for token in vocab.tokens]

    assert ids == list(range(len(vocab)))


def test_save_and_load_keep_every_id():
    vocab = build()

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")

        vocab.save(path)
        loaded = Vocabulary.load(path)

        assert loaded == vocab

        for token_id, token in enumerate(vocab.tokens):
            assert loaded.token_to_id(token) == token_id
            assert loaded.id_to_token(token_id) == token

        assert loaded.encode_text(SAMPLE_QUERY) == vocab.encode_text(SAMPLE_QUERY)


def test_save_writes_the_same_file_every_time():
    with tempfile.TemporaryDirectory() as folder:
        first_path = os.path.join(folder, "first.json")
        second_path = os.path.join(folder, "second.json")

        build().save(first_path)
        build().save(second_path)

        with open(first_path, "rb") as first, open(second_path, "rb") as second:
            assert first.read() == second.read()


def test_save_load_save_does_not_change_the_file():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")
        again = os.path.join(folder, "again.json")

        build().save(path)
        Vocabulary.load(path).save(again)

        with open(path, "rb") as first, open(again, "rb") as second:
            assert first.read() == second.read()


def test_save_does_not_overwrite_without_permission():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")

        build().save(path)

        try:
            Vocabulary.from_texts(["totally different words"]).save(path)
            assert False, "save() replaced an existing file"
        except FileExistsError:
            pass

        assert Vocabulary.load(path) == build()

        Vocabulary.from_texts(["totally different words"]).save(path, overwrite=True)
        assert "totally" in Vocabulary.load(path)


def test_non_ascii_words_survive_save_and_load():
    vocab = Vocabulary.from_texts(["வேலை jobs in Chennai", "développeur"])

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "vocab.json")

        vocab.save(path)
        loaded = Vocabulary.load(path)

        assert loaded == vocab
        assert loaded.token_to_id("வேலை") == vocab.token_to_id("வேலை") != UNK_ID


def test_add_texts_keeps_existing_ids():
    vocab = build()
    before = list(vocab.tokens)

    added = vocab.add_texts(["python developer jobs in Coimbatore 25000"])

    assert added == ["python", "coimbatore"]
    assert vocab.tokens[:len(before)] == before
    assert vocab.token_to_id("python") == len(before)
    assert vocab.token_to_id("coimbatore") == len(before) + 1
    assert vocab.token_to_id("25000") == NUM_ID


def test_load_rejects_broken_files():
    broken_files = {
        "specials moved": {"format_version": 1, "size": 4, "tokens": ["<UNK>", "<PAD>", "<NUM>", "jobs"]},
        "duplicate word": {"format_version": 1, "size": 5, "tokens": ["<PAD>", "<UNK>", "<NUM>", "jobs", "jobs"]},
        "number stored": {"format_version": 1, "size": 4, "tokens": ["<PAD>", "<UNK>", "<NUM>", "30000"]},
        "empty word": {"format_version": 1, "size": 4, "tokens": ["<PAD>", "<UNK>", "<NUM>", ""]},
        "wrong size": {"format_version": 1, "size": 9, "tokens": ["<PAD>", "<UNK>", "<NUM>", "jobs"]},
        "wrong version": {"format_version": 2, "size": 4, "tokens": ["<PAD>", "<UNK>", "<NUM>", "jobs"]},
        "no tokens": {"format_version": 1, "size": 0},
    }

    with tempfile.TemporaryDirectory() as folder:
        for name, data in broken_files.items():
            path = os.path.join(folder, "broken.json")

            with open(path, "w", encoding="utf-8") as file:
                json.dump(data, file)

            try:
                Vocabulary.load(path)
                assert False, f"load() accepted a file with: {name}"
            except ValueError:
                pass


def test_import_prints_nothing():
    import importlib
    import vocabulary

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(vocabulary)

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
