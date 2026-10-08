"""
Tokenizer tests and examples.

Run:  python test_tokenizer.py
"""

import contextlib
import importlib
import io

import tokenizer
from tokenizer import (
    NUM,
    NUM_ID,
    PAD_ID,
    UNK,
    UNK_ID,
    create_vocab,
    decode,
    encode,
    tokenize,
)


# The small vocabulary every test uses
TRAINING_TEXTS = [
    "I need Vivo 400",
    "software developer",
    "full time software developer jobs in Madurai above 30000",
    "remote React developer",
    "developer salary 30k",
    "jobs for me",
    "5 lakh",
]

VOCAB = create_vocab(TRAINING_TEXTS)


EXAMPLES = [
    "I need Vivo 400",
    "software developer",
    "full time software developer jobs in Madurai above 30000",
    "remote React developer",
    "developer salary 30k",
    "jobs for me",
    "developer salary 5 lakh",
    # "python" and "coimbatore" are not in the vocabulary
    "python developer jobs in Coimbatore",
]


def show_examples():
    print("Vocabulary:", VOCAB)
    print()

    for text in EXAMPLES:
        tokens = tokenize(text)
        token_ids = encode(tokens, VOCAB)

        print("Text:     ", text)
        print("Tokens:   ", tokens)
        print("Token IDs:", token_ids)
        print("Decoded:  ", decode(token_ids, VOCAB))
        print()


# -------------------------
# Tests
# -------------------------

def test_special_tokens_have_fixed_ids():
    assert VOCAB["<PAD>"] == 0
    assert VOCAB["<UNK>"] == 1
    assert VOCAB["<NUM>"] == 2


def test_full_query():
    tokens = tokenize("full time software developer jobs in Madurai above 30000")

    assert tokens == [
        "full", "time", "software", "developer", "jobs", "in", "madurai", "above", "30000",
    ]

    token_ids = encode(tokens, VOCAB)

    assert UNK_ID not in token_ids
    assert token_ids[-1] == NUM_ID


def test_lowercase():
    assert tokenize("Remote REACT Developer") == ["remote", "react", "developer"]


def test_punctuation():
    assert tokenize("Jobs in Madurai, above 30000!") == ["jobs", "in", "madurai", "above", "30000"]
    assert tokenize("developer?? (remote)...") == ["developer", "remote"]
    assert tokenize("   ") == []
    assert tokenize("") == []


def test_hyphen_and_space_give_the_same_tokens():
    assert tokenize("full-time") == tokenize("full time") == ["full", "time"]


def test_numbers():
    assert tokenize("30000") == ["30000"]
    assert tokenize("30,000") == ["30000"]
    assert tokenize("1,00,000") == ["100000"]
    assert tokenize("30k") == tokenize("30 k") == ["30", "k"]
    assert tokenize("5 lakh") == tokenize("5lakh") == ["5", "lakh"]
    assert tokenize("4.5 lpa") == ["4.5", "lpa"]

    # Every number shares the <NUM> ID, even ones never seen in training
    assert encode(["30000", "35000", "4.5"], VOCAB) == [NUM_ID, NUM_ID, NUM_ID]


def test_letters_then_digits_stay_one_token():
    assert tokenize("Samsung S24") == ["samsung", "s24"]


def test_words_with_vowel_signs_stay_whole():
    assert tokenize("வேலை in Madurai") == ["வேலை", "in", "madurai"]
    assert tokenize("नौकरी") == ["नौकरी"]
    assert tokenize("développeur") == ["développeur"]


def test_skill_names_keep_their_symbols():
    assert tokenize("C++ C# Node.js .NET developer") == ["c++", "c#", "node.js", ".net", "developer"]


def test_unknown_word_becomes_unk_instead_of_keyerror():
    tokens = tokenize("python developer jobs in Coimbatore")

    # The old encode() raised KeyError here
    token_ids = encode(tokens, VOCAB)

    assert token_ids[0] == UNK_ID          # python
    assert token_ids[-1] == UNK_ID         # coimbatore
    assert token_ids[1] == VOCAB["developer"]
    assert decode(token_ids, VOCAB) == [UNK, "developer", "jobs", "in", UNK]


def test_decode_gives_back_known_words():
    tokens = tokenize("remote React developer")

    assert decode(encode(tokens, VOCAB), VOCAB) == tokens


def test_decode_shows_numbers_as_num():
    assert decode(encode(tokenize("salary 30k"), VOCAB), VOCAB) == ["salary", NUM, "k"]


def test_decode_skips_pad_and_handles_unknown_ids():
    assert decode([VOCAB["jobs"], PAD_ID, PAD_ID], VOCAB) == ["jobs"]
    assert decode([99999], VOCAB) == [UNK]


def test_same_input_always_gives_the_same_output():
    text = "Full-time software developer jobs in Madurai, above 30,000!"

    assert tokenize(text) == tokenize(text)
    assert create_vocab(TRAINING_TEXTS) == create_vocab(TRAINING_TEXTS)


def test_vocab_ids_are_unique_and_numbers_are_not_added():
    ids = list(VOCAB.values())

    assert len(ids) == len(set(ids))
    assert ids == list(range(len(ids)))
    assert "30000" not in VOCAB
    assert "400" not in VOCAB


def test_import_prints_nothing():
    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        importlib.reload(tokenizer)

    assert output.getvalue() == ""


def run_tests():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]

    failed = 0

    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except AssertionError as error:
            failed += 1
            print("FAIL", name, error)

    print()
    print(len(tests) - failed, "passed,", failed, "failed")

    return failed


if __name__ == "__main__":
    show_examples()
    raise SystemExit(run_tests())
