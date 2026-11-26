"""
Tokenizer for job-search queries.

    text  ->  tokenize()  ->  tokens      ["full", "time", "jobs", "in", "madurai", "above", "30000"]
    tokens -> encode()    ->  token IDs   [4, 5, 8, 9, 10, 11, 2]
    IDs   ->  decode()    ->  tokens      ["full", "time", "jobs", "in", "madurai", "above", "<NUM>"]

Three special tokens always have the same IDs:

    <PAD> = 0   fills short sentences up to a fixed length (embeddings.py
                keeps row 0 as all zeros for it)
    <UNK> = 1   any word the vocabulary has never seen, so encode() never
                crashes on new words
    <NUM> = 2   any number. "30000" and "35000" mean the same kind of thing
                to the model, so they share one ID. The real value stays in
                the tokens list, where later code can read it.
"""

import re
import unicodedata


PAD = "<PAD>"
UNK = "<UNK>"
NUM = "<NUM>"

PAD_ID = 0
UNK_ID = 1
NUM_ID = 2

SPECIAL_TOKENS = [PAD, UNK, NUM]


# A number: 400, 30000, 5.5 (thousands commas are removed before this is used)
NUMBER_PATTERN = re.compile(r"^\d+(\.\d+)?$")

# A number glued to letters: 30k, 5lakh, 10lpa, 2yrs
NUMBER_UNIT_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)([a-z]+)$")

# Thousands commas inside a number: 30,000 and 1,00,000 (Indian style)
THOUSANDS_COMMA_PATTERN = re.compile(r"(?<=\d),(?=\d)")


def is_number(token):
    return NUMBER_PATTERN.match(token) is not None


def is_word_char(char):
    """
    Letters and digits in any language, plus . + # for skill names.

    Vowel signs count as part of a word. In Tamil "வேலை" is வ + ே + ல + ை,
    and ே and ை are vowel signs (Unicode category "M", for mark). Without
    this, "வேலை" would fall apart into "வ" and "ல".
    """
    return char.isalnum() or unicodedata.category(char).startswith("M") or char in ".+#"


def tokenize(text):
    """
    Turn raw text into a list of lower-case tokens.

    - lower case:        "Madurai" -> "madurai"
    - punctuation:       "Madurai, above 30000!" -> "madurai", "above", "30000"
    - hyphen and slash:  "full-time" -> "full", "time" (same as "full time")
    - numbers:           "30,000" -> "30000"
                         "30k" -> "30", "k"    (same as "30 k")
                         "5lakh" -> "5", "lakh" (same as "5 lakh")
    - skill names keep their symbols: "c++", "c#", "node.js", ".net"

    The same text always gives the same tokens.
    """
    text = text.lower()

    # "30,000" -> "30000" before commas are treated as punctuation
    text = THOUSANDS_COMMA_PATTERN.sub("", text)

    # Everything except letters, digits and . + # becomes a space.
    # . + # are kept for now because skills use them (c++, c#, node.js).
    text = "".join(char if is_word_char(char) else " " for char in text)

    tokens = []

    for word in text.split():
        # A "." at the start or end is punctuation ("madurai." or "..."),
        # except ".net" style names that start with a dot and a letter.
        if word.startswith(".") and not re.match(r"^\.[a-z]", word):
            word = word.lstrip(".")
        word = word.rstrip(".")

        if word == "" or word.strip("+#") == "":
            continue

        # "30k" -> "30", "k". Letters followed by digits ("s24") stay whole.
        number_unit = NUMBER_UNIT_PATTERN.match(word)
        if number_unit:
            tokens.append(number_unit.group(1))
            tokens.append(number_unit.group(2))
            continue

        tokens.append(word)

    return tokens


def create_vocab(texts):
    """
    Build the vocabulary {token: id} from a list of training texts.

    The special tokens come first (IDs 0, 1, 2). Every other token gets the
    next free ID in the order it is first seen, so the same texts always give
    the same vocabulary. Numbers are not added: they all use <NUM>.
    """
    vocab = {}

    for token in SPECIAL_TOKENS:
        vocab[token] = len(vocab)

    for text in texts:
        for token in tokenize(text):
            if is_number(token):
                continue

            if token not in vocab:
                vocab[token] = len(vocab)

    return vocab


def encode(tokens, vocab):
    """
    Turn tokens into token IDs. Never raises KeyError:
    numbers -> <NUM>, words the vocabulary does not know -> <UNK>.
    """
    token_ids = []

    for token in tokens:
        if is_number(token):
            token_ids.append(NUM_ID)
        elif token in vocab:
            token_ids.append(vocab[token])
        else:
            token_ids.append(UNK_ID)

    return token_ids


def decode(token_ids, vocab):
    """
    Turn token IDs back into tokens.

    Known words come back exactly. Numbers come back as <NUM> and unknown
    words as <UNK>, because their ID does not remember which word it was.
    <PAD> is skipped. For the original words, keep the tokens list from
    tokenize().
    """
    id_to_token = {token_id: token for token, token_id in vocab.items()}

    tokens = []

    for token_id in token_ids:
        if token_id == PAD_ID:
            continue

        tokens.append(id_to_token.get(token_id, UNK))

    return tokens


def encode_text(text, vocab):
    """Shortcut: text -> tokens -> token IDs."""
    return encode(tokenize(text), vocab)


if __name__ == "__main__":
    # Runs only with `python tokenizer.py`, never on import.
    example_texts = [
        "I need Vivo 400",
        "full time software developer jobs in Madurai",
    ]

    example_vocab = create_vocab(example_texts)

    query = "Full-time software developer jobs in Madurai, above 30,000!"

    query_tokens = tokenize(query)
    query_ids = encode(query_tokens, example_vocab)

    print("Vocabulary:", example_vocab)
    print("Text:", query)
    print("Tokens:", query_tokens)
    print("Token IDs:", query_ids)
    print("Decoded:", decode(query_ids, example_vocab))

    query = "I need Samsung 500 in Trichy above 30000"

    tokens = tokenize(query)
    ids = encode(tokens, example_vocab)

    print("Tokens:", tokens)
    print("IDs:", ids)
